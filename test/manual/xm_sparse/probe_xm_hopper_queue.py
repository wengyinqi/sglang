"""Independent native-queue bring-up. The optional copy uses CPU-authored words.

The copy probe verifies native CE access to existing CUDA allocations and its
completion semaphore. GPU command production is checked by the separate model
protocol test. This script must start under LD_PRELOAD=libxm_hopper_queue.so.
"""

from __future__ import annotations

import argparse
import ctypes as c
import json
import os
import fcntl
from pathlib import Path
import time


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--copy", action="store_true")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--bytes", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.bytes < 1 or args.bytes > 1 << 20:
        parser.error("copy probe size must be between 1 byte and 1 MiB")
    cuda = c.CDLL("libcuda.so.1")
    provider = c.CDLL(None)
    provider.xm_hopper_create.argtypes = [c.c_int, c.POINTER(c.c_uint64)]
    provider.xm_hopper_publish.argtypes = [c.c_uint64, c.c_uint64, c.c_uint32]
    provider.xm_hopper_destroy.argtypes = [c.c_uint64]
    provider.xm_hopper_last_error.restype = c.c_char_p
    provider.xm_hopper_metadata.argtypes = [c.c_uint64]
    provider.xm_hopper_metadata.restype = c.c_char_p
    provider.xm_hopper_observer_metadata.restype = c.c_char_p
    cuda.cuCtxSetCurrent.argtypes = [c.c_void_p]
    cuda.cuMemHostAlloc.argtypes = [c.POINTER(c.c_void_p), c.c_size_t, c.c_uint]
    cuda.cuMemHostGetDevicePointer_v2.argtypes = [c.POINTER(c.c_uint64), c.c_void_p, c.c_uint]
    cuda.cuMemAlloc_v2.argtypes = [c.POINTER(c.c_uint64), c.c_size_t]
    cuda.cuMemFree_v2.argtypes = [c.c_uint64]
    cuda.cuMemFreeHost.argtypes = [c.c_void_p]
    cuda.cuMemcpyDtoH_v2.argtypes = [c.c_void_p, c.c_uint64, c.c_size_t]
    context = c.c_void_p()
    handle = c.c_uint64()
    hosts: list[c.c_void_p] = []
    device_allocation = c.c_uint64()
    copy_complete = False
    report: dict = {"command_producer": "cpu_probe_only", "payload_bytes": args.bytes}

    def check(result: int, label: str) -> None:
        if result:
            error = provider.xm_hopper_last_error()
            raise RuntimeError(f"{label}: status={result}; provider={error.decode() if error else ''}")

    def mapped(size: int) -> tuple[c.c_void_p, int]:
        cpu, gpu = c.c_void_p(), c.c_uint64()
        check(cuda.cuMemHostAlloc(c.byref(cpu), size, 2), "cuMemHostAlloc(mapped)")
        hosts.append(cpu)
        check(cuda.cuMemHostGetDevicePointer_v2(c.byref(gpu), cpu, 0), "mapped GPU VA")
        return cpu, gpu.value

    try:
        noarg_fd = os.open("/dev/null", os.O_RDONLY)
        try:
            raw_ioctl = provider.ioctl
            raw_ioctl.argtypes = [c.c_int, c.c_ulong]
            check(raw_ioctl(noarg_fd, 0x5451), "two-argument FIOCLEX ioctl")
            report["noarg_ioctl_passed"] = bool(
                fcntl.fcntl(noarg_fd, fcntl.F_GETFD) & fcntl.FD_CLOEXEC
            )
            if not report["noarg_ioctl_passed"]:
                raise AssertionError("FIOCLEX did not set close-on-exec")
        finally:
            os.close(noarg_fd)
        check(cuda.cuInit(0), "cuInit")
        check(cuda.cuDevicePrimaryCtxRetain(c.byref(context), args.device), "retain primary context")
        check(cuda.cuCtxSetCurrent(context), "set primary context")
        report["observer"] = json.loads(provider.xm_hopper_observer_metadata())
        check(provider.xm_hopper_create(args.device, c.byref(handle)), "create independent CE")
        report["created"] = True
        report["created_metadata"] = json.loads(provider.xm_hopper_metadata(handle.value))
        if args.copy:
            source_cpu, source_gpu = mapped(args.bytes)
            done_cpu, done_gpu = mapped(4)
            command_cpu, command_gpu = mapped(256)
            check(cuda.cuMemAlloc_v2(c.byref(device_allocation), args.bytes), "cuMemAlloc")
            source = (c.c_uint8 * args.bytes).from_address(source_cpu.value)
            expected = bytes((index * 17 + 11) & 255 for index in range(args.bytes))
            source[:] = expected
            done = c.c_uint32.from_address(done_cpu.value)
            done.value = 0

            def method(address: int, count: int) -> int:
                return (1 << 29) | (count << 16) | (4 << 13) | (address >> 2)

            words = [
                method(0, 1), 0xC8B5,
                method(0x400, 4), source_gpu >> 32, source_gpu & 0xFFFFFFFF,
                device_allocation.value >> 32, device_allocation.value & 0xFFFFFFFF,
                method(0x418, 1), args.bytes, method(0x300, 1), 0x182,
                method(0x240, 3), done_gpu >> 32, done_gpu & 0xFFFFFFFF, 1,
                method(0x300, 1), 0xC,
            ]
            command = (c.c_uint32 * len(words)).from_address(command_cpu.value)
            command[:] = words
            report["command_gpu_va"] = command_gpu
            report["extended_base_required"] = bool(command_gpu >> 40)
            check(provider.xm_hopper_publish(handle.value, command_gpu, len(words)), "publish native copy")
            deadline = time.monotonic() + args.timeout
            while done.value != 1 and time.monotonic() < deadline:
                time.sleep(0.001)
            if done.value != 1:
                # Preserve allocations until process exit if hardware has not
                # completed, rather than freeing memory still referenced by CE.
                raise TimeoutError("native CE completion timeout")
            copy_complete = True
            actual = (c.c_uint8 * args.bytes)()
            check(cuda.cuMemcpyDtoH_v2(actual, device_allocation, args.bytes), "inspect copied CUDA allocation")
            if bytes(actual) != expected:
                raise AssertionError("native CE payload differs from the original host data")
            report["copy_equal"] = True
            report["completion_word"] = done.value
        report["final_metadata"] = json.loads(provider.xm_hopper_metadata(handle.value))
        check(provider.xm_hopper_destroy(handle.value), "destroy only the independent CE")
        handle.value = 0
        report["destroyed"] = True
        report["passed"] = True
    except Exception as error:
        report["passed"] = False
        report["error"] = repr(error)
    finally:
        # On a submitted-copy timeout, let process teardown own cancellation.
        if not args.copy or copy_complete or not handle.value:
            if handle.value:
                provider.xm_hopper_destroy(handle.value)
            if device_allocation.value:
                cuda.cuMemFree_v2(device_allocation)
            for host in reversed(hosts):
                cuda.cuMemFreeHost(host)
            if context.value:
                cuda.cuDevicePrimaryCtxRelease_v2(args.device)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report))
    return 0 if report.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
