"""GPU native COPY/WAIT command buffers and CPU GPFIFO/doorbell publication.

Ring and stage addresses are fixed before capture. The Hopper RM publisher
shares CUDA's address space; model completion uses graph memory-operation
nodes. The earlier CUDA 13 segmented API mode is retained as a control.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

from sglang.jit_kernel.utils import cache_once

# A failed native close cannot prove DMA has stopped. Keep pinned buffers and
# tensor owners reachable until process teardown rather than recycling them.
_quarantined_engines = []


@cache_once
def native_module(device_index: int):
    if sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError("Quest CPU batch publication requires Linux NVIDIA CUDA")
    compiler = os.environ.get("SGLANG_XM_NVCC") or shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("Set SGLANG_XM_NVCC to the CUDA 13 compiler")
    source = Path(__file__).parent / "csrc" / "xm_bounds_batch.cu"
    segment_header = source.with_name("xm_bounds_segments.h")
    command_header = source.with_name("xm_dma_commands.h")
    capability = torch.cuda.get_device_capability(device_index)
    version = subprocess.run(
        [compiler, "--version"], check=True, capture_output=True, text=True
    ).stdout
    identity = hashlib.sha256(
        source.read_bytes() + segment_header.read_bytes() + command_header.read_bytes()
        + version.encode() + str(capability).encode()
    ).hexdigest()[:20]
    cache = Path(os.environ.get("SGLANG_XM_NATIVE_CACHE", "~/.cache/sglang/xm-native")).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / f"quest_bounds_batch_{identity}.so"
    if not library.is_file():
        temporary = cache / f"quest_bounds_batch_{identity}.{os.getpid()}.tmp.so"
        architecture = f"{capability[0]}{capability[1]}"
        cuda_root = Path(compiler).resolve().parent.parent
        command = [
            compiler, str(source), "-o", str(temporary), "-shared", "-std=c++17",
            "-O3", "-lineinfo", "--cudart=shared", "-Xcompiler", "-fPIC,-pthread",
            f"-L{cuda_root / 'lib' / 'stubs'}", "-lcuda", "-ldl",
            f"-gencode=arch=compute_{architecture},code=sm_{architecture}",
        ]
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("Quest CPU batch compilation failed:\n" + result.stdout + result.stderr)
        temporary.replace(library)
    module = ctypes.CDLL(str(library))
    u64, integer = ctypes.c_uint64, ctypes.c_int
    module.xm_batch_last_error.argtypes = []
    module.xm_batch_last_error.restype = ctypes.c_char_p
    module.xm_batch_provider_metadata.argtypes = [u64]
    module.xm_batch_provider_metadata.restype = ctypes.c_char_p
    declarations = {
        "xm_batch_mapped_pointer": [u64, integer, ctypes.POINTER(u64)],
        "xm_batch_create": [u64] * 3 + [integer] * 5 + [u64] * 10 + [integer, ctypes.POINTER(u64)],
        "xm_batch_begin": [u64, u64],
        "xm_batch_request": [u64, integer, u64, u64, integer, u64, integer, u64],
        "xm_batch_wait": [u64, integer, u64],
        "xm_batch_invalidate": [u64, integer, u64],
        "xm_batch_protect": [u64, integer, integer, u64],
        "xm_batch_mark_forward": [u64, u64, u64],
        "xm_batch_forward_target": [u64, ctypes.POINTER(u64)],
        "xm_batch_publish_wait": [u64, u64],
        "xm_batch_statistics": [u64, ctypes.POINTER(u64), integer],
        "xm_batch_destroy": [u64],
        "xm_batch_enable_gpu_commands": [u64],
        "xm_batch_command_metadata": [u64, ctypes.POINTER(u64)],
        "xm_batch_command_snapshot": [u64, integer, ctypes.POINTER(u64), ctypes.POINTER(ctypes.c_uint32), u64],
    }
    for name, arguments in declarations.items():
        function = getattr(module, name)
        function.argtypes, function.restype = arguments, integer
    module._xm_source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    module._xm_segment_header_sha256 = hashlib.sha256(segment_header.read_bytes()).hexdigest()
    module._xm_command_header_sha256 = hashlib.sha256(command_header.read_bytes()).hexdigest()
    module._xm_library_path = str(library)
    return module


def checked(module, name, *arguments):
    if getattr(module, name)(*arguments):
        message = module.xm_batch_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"{name}: {message}")


def mapped_host_pointer(backing: torch.Tensor, device_index: int) -> int:
    if backing.device.type != "cpu" or not backing.is_pinned() or not backing.is_contiguous():
        raise ValueError("Quest backing must be a contiguous pinned CPU tensor")
    module = native_module(device_index)
    pointer = ctypes.c_uint64()
    checked(module, "xm_batch_mapped_pointer", backing.data_ptr(), device_index, ctypes.byref(pointer))
    return pointer.value


class HostBatchCopyEngine:
    """Two reusable HBM stages, GPU page coverage, and a fixed descriptor ring."""

    def __init__(self, tier, *, queue_depth: int = 8, protect: bool = False,
                 segment_bytes: int = 1 << 20, command_producer: str = "cpu_ranges"):
        if not 2 <= queue_depth <= 1024:
            raise ValueError("Quest batch queue depth must be between 2 and 1024")
        if type(protect) is not bool or type(segment_bytes) is not int or not 0 < segment_bytes <= (1 << 63) - 1:
            raise ValueError("Quest priority must be boolean and segment bytes a positive int64")
        if command_producer not in ("cpu_ranges", "gpu_commands"):
            raise ValueError("Quest command producer must be cpu_ranges or gpu_commands")
        if command_producer == "gpu_commands" and segment_bytes > 0x7fffffff:
            raise ValueError("Hopper CE segment bytes must fit a signed 32-bit line length")
        if tier.stage_bounds.shape[0] != 2 or not tier.stage_bounds.is_contiguous():
            raise ValueError("Quest CPU batch transport requires exactly two contiguous stages")
        if (
            tier.backing_bounds.device.type != "cpu"
            or not tier.backing_bounds.is_pinned()
            or not tier.backing_bounds.is_contiguous()
            or tier.backing_bounds.dtype != torch.bfloat16
            or tier.stage_bounds.dtype != torch.bfloat16
            or tier.stage_bounds.device != torch.device(tier.device)
        ):
            raise ValueError("Quest batch transport requires pinned BF16 backing and BF16 GPU stages")
        self.tier = tier
        self.module = native_module(tier.device_index)
        self.device = tier.device
        self.queue_depth = queue_depth
        self.priority_enabled = protect
        self.segment_bytes = segment_bytes
        self.command_producer = command_producer
        shape = tier.backing_bounds.shape
        if len(shape) != 6 or shape[0] != tier.layers or shape[-1] != 2:
            raise ValueError("Quest backing layout must be [L,R,P,H,D,2]")
        _, self.requests, self.pages, heads, width, bound = shape
        if tier.stage_bounds.shape[1:] != shape[1:]:
            raise ValueError("Quest stage and backing page layouts must agree")
        self.page_bytes = heads * width * bound * tier.backing_bounds.element_size()
        self.epoch = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.cursor = torch.zeros_like(self.epoch)
        self.generations = torch.zeros(self.requests, dtype=torch.int64, device=self.device)
        self.stage_generations = torch.zeros((2, self.requests), dtype=torch.int64, device=self.device)
        self.coverage = torch.zeros((2, self.requests), dtype=torch.int32, device=self.device)
        self.stage_keys = torch.zeros(2, dtype=torch.int64, device=self.device)
        self.ready = torch.ones(2, dtype=torch.int32, device=self.device)
        self.counters = torch.zeros(17, dtype=torch.int64, device=self.device)
        self.gate = torch.zeros(5, dtype=torch.int32, device=self.device)
        self.tensor_owners = (
            tier.backing_bounds, tier.stage_bounds, self.epoch, self.cursor,
            self.generations, self.stage_generations, self.coverage,
            self.stage_keys, self.ready, self.counters, self.gate,
        )
        # State initialization must finish before the independent worker and any
        # captured model stream can use the stage semaphores.
        torch.cuda.current_stream(self.device).synchronize()
        handle = ctypes.c_uint64()
        checked(
            self.module, "xm_batch_create", tier.backing_bounds.data_ptr(),
            tier.stage_bounds.data_ptr(), self.page_bytes, self.requests,
            self.pages, tier.layers, queue_depth, tier.device_index,
            self.epoch.data_ptr(), self.cursor.data_ptr(), self.generations.data_ptr(),
            self.stage_generations.data_ptr(), self.coverage.data_ptr(),
            self.stage_keys.data_ptr(), self.ready.data_ptr(), self.counters.data_ptr(),
            self.gate.data_ptr(), self.segment_bytes, int(protect),
            ctypes.byref(handle),
        )
        self.handle = handle.value
        try:
            if command_producer == "gpu_commands":
                checked(self.module, "xm_batch_enable_gpu_commands", self.handle)
        except Exception:
            self.close()
            raise
        metadata = self._command_metadata()
        self.command_capacity_dwords = metadata[1]
        self.command_slot_stride_bytes = metadata[2]
        self.allocation_metadata = {
            "mapped_queue_bytes": queue_depth * self.command_slot_stride_bytes + 64,
            "command_capacity_dwords": self.command_capacity_dwords,
            "command_slot_stride_bytes": self.command_slot_stride_bytes,
            "allocated_prefetch_command_host_bytes": (
                queue_depth * self.command_capacity_dwords * 4 if command_producer == "gpu_commands" else 0
            ),
            "allocated_prefetch_rm_hbm_bytes": metadata[9],
            "allocated_prefetch_rm_host_bytes": metadata[10],
            "prefetch_rm_mmio_mapping_bytes": metadata[11],
        }
        provider = self.module.xm_batch_provider_metadata(self.handle)
        if provider is None:
            self.close()
            raise RuntimeError("Native publication provider metadata unavailable")
        self.provider_metadata = json.loads(provider)

    def _command_metadata(self):
        values = (ctypes.c_uint64 * 14)()
        checked(self.module, "xm_batch_command_metadata", self.handle, values)
        return list(values)

    def command_snapshot(self, slot):
        """Inspect a published/drained slot while the caller holds producers."""
        metadata = (ctypes.c_uint64 * 12)()
        words = (ctypes.c_uint32 * self.command_capacity_dwords)()
        checked(self.module, "xm_batch_command_snapshot", self.handle, slot, metadata,
                words, self.command_capacity_dwords)
        names = ("state", "ranges", "stage", "future", "key", "bytes", "dwords",
                 "copies", "checkpoints", "segments", "max_segment_bytes", "completed")
        return {**dict(zip(names, metadata)), "words": list(words[:metadata[6]])}

    def _stream(self, stream=None):
        if stream is None:
            stream = torch.cuda.current_stream(self.device)
        if torch.device(stream.device) != self.epoch.device:
            raise ValueError("Quest priority stream must belong to the compute device")
        return stream.cuda_stream

    def protect(self, protected: bool, operation: str = "attention", stream=None):
        if type(protected) is not bool or operation not in ("attention", "dispatch", "combine"):
            raise ValueError("Quest protected stage must be attention, dispatch, or combine")
        if not self.priority_enabled:
            if protected:
                raise ValueError("Quest CE priority is disabled")
            return
        checked(self.module, "xm_batch_protect", self.handle,
                ("attention", "dispatch", "combine").index(operation), int(protected), self._stream(stream))

    def begin_step(self):
        checked(self.module, "xm_batch_begin", self.handle, self._stream())

    def publication_target(self):
        target = ctypes.c_uint64()
        checked(self.module, "xm_batch_forward_target", self.handle, ctypes.byref(target))
        return target.value

    def mark_forward_end(self, active_count=None):
        if active_count is not None and (
            active_count.dtype != torch.int32 or active_count.device != self.epoch.device
            or not active_count.is_contiguous() or active_count.numel() != 1
        ):
            raise ValueError("Forward active count must be a one-element GPU int32 tensor")
        checked(self.module, "xm_batch_mark_forward", self.handle,
                active_count.data_ptr() if active_count is not None else 0, self._stream())

    def wait_forward_publication(self, target):
        checked(self.module, "xm_batch_publish_wait", self.handle, target)

    def request_layer(self, layer, req_indices, page_counts, active_count=None, *, next_step=False):
        if req_indices.dtype != torch.int64 or req_indices.device != self.epoch.device or not req_indices.is_contiguous():
            raise ValueError("Quest active request slots must be contiguous GPU int64")
        if page_counts.dtype != torch.int32 or page_counts.device != self.epoch.device or not page_counts.is_contiguous() or page_counts.numel() != self.requests:
            raise ValueError("Quest complete-page counts must be GPU int32 indexed by request slot")
        if active_count is not None and (active_count.dtype != torch.int32 or active_count.device != self.epoch.device or not active_count.is_contiguous() or active_count.numel() != 1):
            raise ValueError("Quest active count must be a one-element GPU int32 tensor")
        checked(
            self.module, "xm_batch_request", self.handle, layer,
            req_indices.data_ptr(), page_counts.data_ptr(), req_indices.numel(),
            active_count.data_ptr() if active_count is not None else 0,
            int(next_step), self._stream(),
        )

    def wait_layer(self, layer):
        checked(self.module, "xm_batch_wait", self.handle, layer, self._stream())

    def invalidate_request(self, req_pool_idx):
        checked(self.module, "xm_batch_invalidate", self.handle, req_pool_idx, self._stream())

    def statistics(self, *, synchronize=True):
        """Non-synchronizing snapshots read CPU worker atomics only."""
        values = (ctypes.c_uint64 * 17)()
        checked(self.module, "xm_batch_statistics", self.handle, values, int(synchronize))
        names = (
            "host_batch_api_calls", "completed_batches", "completed_bytes",
            "submitted_descriptors", "submitted_bytes", "future_batches",
            "future_submitted_bytes", "cpu_idle_polls", "errors",
            "cpu_submission_ns", "mapped_queue_bytes", "submitted_batches",
            "submitted_segments", "segment_descriptors", "checkpoint_commands",
            "completed_segments", "max_submitted_segment_bytes",
        )
        result = dict(zip(names, values))
        result.update(
            transport="gpu_descriptors_cpu_batch", batch_api="cuMemcpyBatchAsync",
            completion_dependency="cuda_graph_batch_memop", queue_depth=self.queue_depth,
            native_source_sha256=self.module._xm_source_sha256,
            native_segment_header_sha256=self.module._xm_segment_header_sha256,
            priority_enabled=self.priority_enabled, segment_bytes=self.segment_bytes,
            gpu_counters_synchronized=bool(synchronize),
        )
        command = self._command_metadata()
        result.update(self.allocation_metadata)
        result["command_producer"] = self.command_producer
        result["native_command_header_sha256"] = self.module._xm_command_header_sha256
        result.update(zip(("cpu_publication_batches", "doorbell_writes", "gpu_generated_copy_commands",
                           "gpu_generated_checkpoint_commands", "gpu_generated_command_dwords"), command[4:9]))
        result["cpu_publication_batches"] = command[12]
        result["doorbell_writes"] = command[13]
        provider = self.module.xm_batch_provider_metadata(self.handle)
        if provider is None:
            raise RuntimeError("Native publication provider metadata unavailable")
        result["publication_provider"] = json.loads(provider)
        if self.command_producer == "gpu_commands":
            result.update(transport="gpu_native_commands_cpu_doorbell", batch_api="hopper_rm_gpfifo",
                          publication_backend="hopper_rm_gpfifo", doorbell_backend="hopper_usermode_mmio")
        else:
            result.update(publication_backend="cuda_driver_segment_api", doorbell_backend="cuda_driver_internal")
        if synchronize:
            names = (
                "gpu_batches", "gpu_descriptors", "requested_bytes",
                "gpu_future_batches", "gpu_future_bytes", "empty_batches",
                "reused_requests", "delta_requests", "current_reused_requests",
                "queue_wait_cycles", "gpu_errors", "attention_pauses", "dispatch_pauses",
                "combine_pauses", "attention_resumes", "dispatch_resumes", "combine_resumes",
            )
            result.update(zip(names, self.counters.cpu().tolist()))
        return result

    def close(self):
        if self.handle:
            try:
                checked(self.module, "xm_batch_destroy", self.handle)
            except Exception:
                if not any(owner is self for owner in _quarantined_engines):
                    _quarantined_engines.append(self)
                raise
            self.handle = 0
            _quarantined_engines[:] = [owner for owner in _quarantined_engines if owner is not self]
