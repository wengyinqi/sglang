"""Stat and mincore only: no payload reads, advice, model execution or GPU query."""
import argparse
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import time


def identity(path):
    raw = path.read_bytes()
    return {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def require(value, message):
    if not value:
        raise ValueError(message)


def residency(fd, size):
    page = os.sysconf("SC_PAGE_SIZE")
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
    libc.mmap.restype = ctypes.c_void_p
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte)]
    libc.mincore.restype = ctypes.c_int
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    libc.munmap.restype = ctypes.c_int
    pages = math.ceil(size / page)
    address = libc.mmap(None, size, 0, 2, fd, 0)  # PROT_NONE, MAP_PRIVATE; no faults.
    require(address != ctypes.c_void_p(-1).value, "PROT_NONE mmap failed")
    try:
        vector = (ctypes.c_ubyte * pages)()
        require(libc.mincore(address, size, vector) == 0, "mincore failed")
        resident = sum(bool(value & 1) for value in vector)
    finally:
        require(libc.munmap(address, size) == 0, "munmap failed")
    return {"page_bytes": page, "pages": pages, "resident_pages": resident, "resident_page_bytes": resident * page, "scope": "Global file cache residency; not per-file NUMA or Active/Inactive attribution. PROT_NONE mapping did not read or fault model contents."}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Fresh readonly213 receipt required")
    require(identity(args.manifest)["sha256"] == args.manifest_sha256, "Historical verified model manifest changed")
    manifest = json.loads(args.manifest.read_text())
    require(manifest["status"] == "full-content-fingerprint" and manifest["full_checksum"] is True and manifest["revision"] == "144afc2f379b542fdd4e85a1fcd5e1f79112d95d", "Not the original full-content Qwen manifest")
    root = args.model_root.resolve(strict=True)
    require(not args.model_root.is_symlink(), "Model root symlink rejected")
    started = time.monotonic()
    weights = []
    for name, expected in manifest["files"].items():
        if expected["role"] != "weight":
            continue
        path = root / name
        require(path.parent == root and path.resolve(strict=True) == path and not path.is_symlink(), "Weight path escapes frozen model root")
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
        try:
            actual = os.fstat(descriptor)
            require(stat.S_ISREG(actual.st_mode) and actual.st_size == expected["size"] and actual.st_mtime_ns == expected["mtime_ns"], "Weight regular file/size/mtime differs from historical full-content fingerprint")
            weights.append({"path": str(path), "manifest_name": name, "historical_verified_sha256": expected["sha256"], "historical_verified_size": expected["size"], "actual_FD_fstat": {"dev": actual.st_dev, "ino": actual.st_ino, "size": actual.st_size, "mtime_ns": actual.st_mtime_ns, "ctime_ns": actual.st_ctime_ns, "mode": actual.st_mode}, "global_cache_residency": residency(descriptor, actual.st_size), "fresh_weight_content_hash": False})
        finally:
            os.close(descriptor)
    require(len(weights) == 16, "Expected all16 model shards")
    mappings, errors = [], []
    for directory in Path("/proc").iterdir():
        if not directory.name.isdecimal():
            continue
        try:
            matches = [line for line in (directory / "maps").read_text().splitlines() if str(root) + "/model-" in line]
            if matches:
                mappings.append({"pid": int(directory.name), "model_maps": matches})
        except OSError as error:
            if error.errno not in (2, 3):
                errors.append({"pid": int(directory.name), "errno": error.errno, "error": str(error)})
    result = {"kind": "readonly_verified_model_manifest_FD_mincore_probe213_v1", "status": "passed_stat_identity_and_readonly_global_cache_probe", "manifest": identity(args.manifest), "model_root": str(root), "weights": weights, "total_weight_bytes": sum(row["actual_FD_fstat"]["size"] for row in weights), "total_global_resident_page_bytes": sum(row["global_cache_residency"]["resident_page_bytes"] for row in weights), "visible_model_mappings": mappings, "proc_maps_read_errors": errors, "proc_maps_scan_complete": not errors, "fadvise_available": hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"), "fadvise_executed": False, "model_payload_read": False, "model_file_modified": False, "GPU_query_or_model_execution": False, "elapsed_seconds": time.monotonic() - started, "helper": identity(Path(__file__)), "scope": "Metadata equality preserves association with historical SHA; no fresh60GiB hash. mincore proves global cache residency only, not node0 Active(file) ownership. A following fresh bounded fadvise experiment must measure actual before/after NUMA and residency, retain failures and avoid unrelated files."}
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"receipt": identity(args.output), "weight_bytes": result["total_weight_bytes"], "global_resident_page_bytes": result["total_global_resident_page_bytes"], "visible_mapped_processes": len(mappings), "proc_permission_errors": len(errors), "fadvise_available": result["fadvise_available"], "elapsed_seconds": result["elapsed_seconds"]}))


if __name__ == "__main__":
    main()
