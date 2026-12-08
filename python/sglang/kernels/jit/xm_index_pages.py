"""GPU-produced byte-page DMA commands and CPU GPFIFO publication.

Both directions preserve the physical page ID and packed K/scale bytes.
The copy engine receives one GPU-produced command buffer per nonempty batch;
the publication CPU never reconstructs individual transfer commands.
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

from sglang.kernels.jit.utils import cache_once


_quarantined_engines = []


@cache_once
def native_module(device_index: int):
    if sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip:
        raise RuntimeError("Index page DMA requires Linux NVIDIA CUDA")
    compiler = os.environ.get("SGLANG_XM_NVCC") or shutil.which("nvcc")
    if not compiler:
        raise RuntimeError("Set SGLANG_XM_NVCC to the CUDA 13 compiler")
    source = Path(__file__).parent / "csrc" / "xm_index_pages.cu"
    header = source.with_name("xm_dma_commands.h")
    capability = torch.cuda.get_device_capability(device_index)
    version = subprocess.run(
        [compiler, "--version"], check=True, capture_output=True, text=True
    ).stdout
    digest = hashlib.sha256(
        source.read_bytes()
        + header.read_bytes()
        + version.encode()
        + str(capability).encode()
    ).hexdigest()[:20]
    cache = Path(
        os.environ.get("SGLANG_XM_NATIVE_CACHE", "~/.cache/sglang/xm-native")
    ).expanduser()
    cache.mkdir(parents=True, exist_ok=True)
    library = cache / f"index_pages_{digest}.so"
    if not library.is_file():
        temporary = cache / f"index_pages_{digest}.{os.getpid()}.tmp.so"
        architecture = f"{capability[0]}{capability[1]}"
        cuda_root = Path(compiler).resolve().parent.parent
        result = subprocess.run(
            [
                compiler,
                str(source),
                "-o",
                str(temporary),
                "-shared",
                "-std=c++17",
                "-O3",
                "-lineinfo",
                "--cudart=shared",
                "-Xcompiler",
                "-fPIC,-pthread",
                f"-L{cuda_root / 'lib' / 'stubs'}",
                "-lcuda",
                "-ldl",
                f"-gencode=arch=compute_{architecture},code=sm_{architecture}",
            ],
            capture_output=True,
            text=True,
        )
        if result.returncode:
            raise RuntimeError(
                "Index page DMA compilation failed:\n" + result.stdout + result.stderr
            )
        temporary.replace(library)
    module = ctypes.CDLL(str(library))
    u64, integer = ctypes.c_uint64, ctypes.c_int
    module.xm_pages_last_error.argtypes = []
    module.xm_pages_last_error.restype = ctypes.c_char_p
    module.xm_pages_provider_metadata.argtypes = [u64]
    module.xm_pages_provider_metadata.restype = ctypes.c_char_p
    declarations = {
        "xm_pages_mapped_pointer": [u64, integer, ctypes.POINTER(u64)],
        "xm_pages_create": [u64] * 3
        + [integer] * 5
        + [u64] * 11
        + [integer, ctypes.POINTER(u64)],
        "xm_pages_enable_gpu_commands": [u64],
        "xm_pages_begin": [u64, u64],
        "xm_pages_request": [
            u64,
            integer,
            integer,
            u64,
            u64,
            integer,
            integer,
            u64,
            u64,
            integer,
            u64,
            integer,
            integer,
            u64,
        ],
        "xm_pages_commit": [u64, integer, integer, u64, integer, u64, u64],
        "xm_pages_wait": [u64, integer, integer, u64],
        "xm_pages_invalidate": [u64, u64, integer, u64],
        "xm_pages_protect": [u64, integer, integer, u64],
        "xm_pages_mark_forward": [u64, u64, u64],
        "xm_pages_forward_target": [u64, ctypes.POINTER(u64)],
        "xm_pages_publish_wait": [u64, u64],
        "xm_pages_statistics": [u64, ctypes.POINTER(u64), integer],
        "xm_pages_direction_statistics": [u64, ctypes.POINTER(u64)],
        "xm_pages_command_metadata": [u64, ctypes.POINTER(u64)],
        "xm_pages_command_snapshot": [
            u64,
            integer,
            ctypes.POINTER(u64),
            ctypes.POINTER(ctypes.c_uint32),
            u64,
        ],
        "xm_pages_drain": [u64],
        "xm_pages_close_prepare": [u64],
        "xm_pages_destroy": [u64],
    }
    for name, arguments in declarations.items():
        function = getattr(module, name)
        function.argtypes, function.restype = arguments, integer
    module._xm_source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    module._xm_command_header_sha256 = hashlib.sha256(header.read_bytes()).hexdigest()
    module._xm_library_path = str(library)
    return module


def checked(module, name, *arguments):
    if getattr(module, name)(*arguments):
        message = module.xm_pages_last_error().decode("utf-8", errors="replace")
        raise RuntimeError(f"{name}: {message}")


class HostPageCopyEngine:
    """Two GPU stages backed by full-layer packed byte pages in pinned DDR."""

    def __init__(
        self,
        backing,
        stages,
        *,
        range_capacity=None,
        queue_depth=8,
        segment_bytes=1 << 20,
        protect=False,
    ):
        if (
            not isinstance(backing, torch.Tensor)
            or not isinstance(stages, torch.Tensor)
            or backing.ndim != 3
            or stages.ndim != 3
            or min(backing.shape) <= 0
            or stages.shape != (2, *backing.shape[1:])
            or backing.dtype != torch.uint8
            or stages.dtype != torch.uint8
            or backing.device.type != "cpu"
            or not backing.is_pinned()
            or stages.device.type != "cuda"
            or not backing.is_contiguous()
            or not stages.is_contiguous()
        ):
            raise ValueError("DMA requires pinned uint8[L,P,B] and CUDA uint8[2,P,B]")
        self.layers, self.pages, self.page_bytes = map(int, backing.shape)
        range_capacity = self.pages if range_capacity is None else range_capacity
        if type(range_capacity) is not int or not 1 <= range_capacity <= self.pages:
            raise ValueError("Range capacity must be a positive integer at most P")
        if type(queue_depth) is not int or not 2 <= queue_depth <= 1024:
            raise ValueError("DMA queue depth must be between 2 and 1024")
        if type(segment_bytes) is not int or not 0 < segment_bytes <= 0x7FFFFFFF:
            raise ValueError("DMA segment bytes must fit positive int32")
        if type(protect) is not bool:
            raise ValueError("DMA protection must be boolean")
        self.backing, self.stages = backing, stages
        self.device = stages.device
        self.device_index = self.device.index
        self.range_capacity, self.queue_depth = range_capacity, queue_depth
        self.segment_bytes, self.priority_enabled = segment_bytes, protect
        self.module = native_module(self.device_index)
        self.handle = 0
        self.epoch = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.cursor = torch.zeros_like(self.epoch)
        self.page_generations = torch.zeros(
            self.pages, dtype=torch.int64, device=self.device
        )
        self.stage_generations = torch.zeros(
            (2, self.pages), dtype=torch.int64, device=self.device
        )
        self.coverage = torch.zeros(
            (2, self.pages), dtype=torch.int32, device=self.device
        )
        self.keys = torch.zeros(2, dtype=torch.int64, device=self.device)
        self.ready = torch.ones((2, 2), dtype=torch.int32, device=self.device)
        self.counters = torch.zeros(30, dtype=torch.int64, device=self.device)
        self.gate = torch.zeros(5, dtype=torch.int32, device=self.device)
        # Native scratch layout: a 40-byte plan key and two packed page maps.
        words = (self.pages + 31) // 32
        self.scratch = torch.zeros(
            max(self.pages, 10 + 2 * words), dtype=torch.int32, device=self.device
        )
        self.tensor_owners = (
            backing,
            stages,
            self.epoch,
            self.cursor,
            self.page_generations,
            self.stage_generations,
            self.coverage,
            self.keys,
            self.ready,
            self.counters,
            self.gate,
            self.scratch,
        )
        torch.cuda.current_stream(self.device).synchronize()
        handle = ctypes.c_uint64()
        checked(
            self.module,
            "xm_pages_create",
            backing.data_ptr(),
            stages.data_ptr(),
            self.page_bytes,
            self.pages,
            self.layers,
            range_capacity,
            queue_depth,
            self.device_index,
            self.epoch.data_ptr(),
            self.cursor.data_ptr(),
            self.page_generations.data_ptr(),
            self.stage_generations.data_ptr(),
            self.coverage.data_ptr(),
            self.keys.data_ptr(),
            self.ready.data_ptr(),
            self.counters.data_ptr(),
            self.gate.data_ptr(),
            self.scratch.data_ptr(),
            segment_bytes,
            int(protect),
            ctypes.byref(handle),
        )
        self.handle = handle.value
        try:
            checked(self.module, "xm_pages_enable_gpu_commands", self.handle)
            backing_address = ctypes.c_uint64()
            checked(
                self.module,
                "xm_pages_mapped_pointer",
                backing.data_ptr(),
                self.device_index,
                ctypes.byref(backing_address),
            )
            self.backing_uva_ptr = backing_address.value
            metadata = self._command_metadata()
            self.command_capacity_dwords = metadata[1]
            self.command_slot_stride_bytes = metadata[2]
            self.allocation_metadata = {
                "allocated_prefetch_command_host_bytes": queue_depth * metadata[1] * 4,
                "allocated_prefetch_mapped_queue_host_bytes": queue_depth * metadata[2]
                + 64,
                "allocated_prefetch_rm_hbm_bytes": metadata[9],
                "allocated_prefetch_rm_host_bytes": metadata[10],
                "prefetch_rm_mmio_mapping_bytes": metadata[11],
            }
            self.provider_metadata = self._provider_metadata()
        except Exception:
            self.close()
            raise

    def _open(self):
        if not self.handle:
            raise RuntimeError("Index page DMA engine is closed")

    def _stream(self, stream=None):
        self._open()
        stream = torch.cuda.current_stream(self.device) if stream is None else stream
        if torch.device(stream.device) != self.device:
            raise ValueError("DMA producer stream must use the compute device")
        return stream.cuda_stream

    def _tensor(self, tensor, dtype, label, *, ndim=None):
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.dtype != dtype
            or tensor.device != self.device
            or not tensor.is_contiguous()
            or (ndim is not None and tensor.ndim != ndim)
        ):
            raise ValueError(f"{label} must be contiguous GPU {dtype}")
        if tensor.numel() > 0x7FFFFFFF:
            raise ValueError(f"{label} exceeds the int32 geometry")
        return tensor.data_ptr()

    def _count(self, count, label):
        if count is None:
            return 0
        pointer = self._tensor(count, torch.int32, label)
        if count.numel() != 1:
            raise ValueError(f"{label} must contain exactly one GPU int32")
        return pointer

    def _layer(self, layer, stage):
        if (
            type(layer) is not int
            or not 0 <= layer < self.layers
            or stage != (layer & 1)
        ):
            raise ValueError("DMA requires a DSA ordinal and its ordinal&1 stage")

    def begin_step(self, stream=None):
        checked(self.module, "xm_pages_begin", self.handle, self._stream(stream))

    def request_load(
        self,
        layer_ordinal,
        stage,
        page_table64,
        seqlens,
        active_count=None,
        *,
        next_step=False,
        write_locs=None,
        active_token_count=None,
        reuse_step_pages=False,
        stream=None,
    ):
        """Optionally share immutable table, lengths and row count until begin_step.

        Opted-in producers must stay on the model stream. Write locations can
        change between calls and are always selected separately from this plan.
        """
        self._layer(layer_ordinal, stage)
        table = self._tensor(page_table64, torch.int32, "Page table", ndim=2)
        lengths = self._tensor(seqlens, torch.int32, "Sequence lengths", ndim=1)
        if seqlens.numel() != page_table64.shape[0]:
            raise ValueError("Page table and sequence length rows differ")
        if type(next_step) is not bool:
            raise ValueError("next_step must be boolean")
        if type(reuse_step_pages) is not bool:
            raise ValueError("reuse_step_pages must be boolean")
        locs = tokens = 0
        if write_locs is not None:
            locs = self._tensor(write_locs, torch.int64, "Write locations", ndim=1)
            tokens = write_locs.numel()
        elif active_token_count is not None:
            raise ValueError("Active token count requires write locations")
        checked(
            self.module,
            "xm_pages_request",
            self.handle,
            layer_ordinal,
            stage,
            table,
            lengths,
            *page_table64.shape,
            self._count(active_count, "Active request count"),
            locs,
            tokens,
            self._count(active_token_count, "Active token count"),
            int(next_step),
            int(reuse_step_pages),
            self._stream(stream),
        )

    def commit_pages(
        self,
        layer_ordinal,
        stage,
        out_cache_loc,
        active_token_count=None,
        stream=None,
    ):
        self._layer(layer_ordinal, stage)
        locs = self._tensor(out_cache_loc, torch.int64, "Write locations", ndim=1)
        checked(
            self.module,
            "xm_pages_commit",
            self.handle,
            layer_ordinal,
            stage,
            locs,
            out_cache_loc.numel(),
            self._count(active_token_count, "Active token count"),
            self._stream(stream),
        )

    def _wait(self, direction, stage, stream):
        if type(stage) is not int or stage not in (0, 1):
            raise ValueError("DMA stage must be 0 or 1")
        checked(
            self.module,
            "xm_pages_wait",
            self.handle,
            direction,
            stage,
            self._stream(stream),
        )

    def wait_load(self, stage, stream=None):
        self._wait(0, stage, stream)

    def wait_writeback(self, stage, stream=None):
        self._wait(1, stage, stream)

    def invalidate_pages(self, physical_page_ids, stream=None):
        """Drain before page reuse; generation updates follow on the model stream."""
        pointer = self._tensor(
            physical_page_ids, torch.int32, "Physical page IDs", ndim=1
        )
        self.drain(stream=stream)
        checked(
            self.module,
            "xm_pages_invalidate",
            self.handle,
            pointer,
            physical_page_ids.numel(),
            self._stream(stream),
        )

    def publication_target(self):
        self._open()
        target = ctypes.c_uint64()
        checked(
            self.module, "xm_pages_forward_target", self.handle, ctypes.byref(target)
        )
        return target.value

    def mark_forward_end(self, active_count=None, stream=None):
        checked(
            self.module,
            "xm_pages_mark_forward",
            self.handle,
            self._count(active_count, "Forward active count"),
            self._stream(stream),
        )

    def wait_forward_publication(self, target):
        self._open()
        if type(target) is not int or target < 1:
            raise ValueError("Publication target must be a positive integer")
        checked(self.module, "xm_pages_publish_wait", self.handle, target)

    def drain(self, stream=None):
        """Publish producers before any host-blocking CUDA synchronization."""
        target = self.publication_target()
        self.mark_forward_end(stream=stream)
        self.wait_forward_publication(target)
        checked(self.module, "xm_pages_drain", self.handle)

    def protect(self, protected_operation, operation="attention", stream=None):
        operations = {"attention": 0, "dispatch": 1, "combine": 2}
        if (
            not self.priority_enabled
            or operation not in operations
            or type(protected_operation) is not bool
        ):
            raise ValueError(
                "Priority protection is disabled or the operation is invalid"
            )
        checked(
            self.module,
            "xm_pages_protect",
            self.handle,
            operations[operation],
            int(protected_operation),
            self._stream(stream),
        )

    def _command_metadata(self):
        self._open()
        values = (ctypes.c_uint64 * 14)()
        checked(self.module, "xm_pages_command_metadata", self.handle, values)
        return list(values)

    def _provider_metadata(self):
        provider = self.module.xm_pages_provider_metadata(self.handle)
        if provider is None:
            raise RuntimeError("Native index page publication metadata unavailable")
        return json.loads(provider)

    def command_snapshot(self, slot):
        if type(slot) is not int or not 0 <= slot < self.queue_depth:
            raise ValueError("Invalid DMA command ring slot")
        metadata = (ctypes.c_uint64 * 12)()
        words = (ctypes.c_uint32 * self.command_capacity_dwords)()
        checked(
            self.module,
            "xm_pages_command_snapshot",
            self.handle,
            slot,
            metadata,
            words,
            self.command_capacity_dwords,
        )
        names = (
            "state",
            "ranges",
            "ready_slot",
            "future",
            "key",
            "bytes",
            "dwords",
            "copies",
            "checkpoints",
            "segments",
            "max_segment_bytes",
            "completed",
        )
        result = dict(zip(names, metadata))
        result.update(
            stage=result["ready_slot"] % 2,
            direction="d2h" if result["ready_slot"] // 2 else "h2d",
            words=list(words[: metadata[6]]),
        )
        return result

    def statistics(self, *, synchronize=True):
        self._open()
        if synchronize:
            self.drain()
        values = (ctypes.c_uint64 * 17)()
        checked(self.module, "xm_pages_statistics", self.handle, values, 0)
        names = (
            "host_memcpy_api_calls",
            "completed_batches",
            "completed_bytes",
            "submitted_ranges",
            "submitted_bytes",
            "future_batches",
            "future_bytes",
            "cpu_idle_polls",
            "errors",
            "cpu_submission_ns",
            "mapped_queue_bytes",
            "submitted_batches",
            "submitted_segments",
            "copy_commands",
            "checkpoint_commands",
            "completed_segments",
            "max_segment_bytes",
        )
        result = dict(zip(names, values))
        directions = (ctypes.c_uint64 * 8)()
        checked(self.module, "xm_pages_direction_statistics", self.handle, directions)
        direction_names = (
            "submitted_h2d_batches",
            "submitted_h2d_bytes",
            "gpu_produced_h2d_copy_commands",
            "gpu_produced_h2d_command_dwords",
            "submitted_d2h_batches",
            "submitted_d2h_bytes",
            "gpu_produced_d2h_copy_commands",
            "gpu_produced_d2h_command_dwords",
        )
        result.update(zip(direction_names, directions))
        command = self._command_metadata()
        result.update(
            self.allocation_metadata,
            transport="gpu_native_commands_cpu_doorbell",
            publication_backend="hopper_rm_gpfifo",
            doorbell_backend="hopper_usermode_mmio",
            completion_dependency="cuda_graph_batch_memop",
            command_producer="gpu_commands",
            cpu_publication_batches=command[12],
            doorbell_writes=command[13],
            gpu_generated_copy_commands=command[6],
            gpu_generated_checkpoint_commands=command[7],
            gpu_generated_command_dwords=command[8],
            range_capacity=self.range_capacity,
            queue_depth=self.queue_depth,
            priority_enabled=self.priority_enabled,
            publication_provider=self._provider_metadata(),
            native_source_sha256=self.module._xm_source_sha256,
            native_command_header_sha256=self.module._xm_command_header_sha256,
            gpu_counters_synchronized=bool(synchronize),
        )
        if synchronize:
            gpu_names = (
                "gpu_batches",
                "gpu_ranges",
                "requested_bytes",
                "gpu_future_batches",
                "gpu_future_bytes",
                "empty_batches",
                "reused_pages",
                "delta_pages",
                "current_reused_pages",
                "queue_wait_cycles",
                "gpu_errors",
                "attention_pauses",
                "dispatch_pauses",
                "combine_pauses",
                "attention_resumes",
                "dispatch_resumes",
                "combine_resumes",
                "h2d_bytes",
                "d2h_bytes",
                "loaded_pages",
                "dirty_pages",
                "gpu_h2d_batches",
                "gpu_d2h_batches",
                "gpu_h2d_copy_commands",
                "gpu_d2h_copy_commands",
                "generation_invalidations",
                "gpu_h2d_command_dwords",
                "gpu_d2h_command_dwords",
                "gpu_page_plan_builds",
                "gpu_page_plan_reuses",
            )
            result.update(zip(gpu_names, self.counters.cpu().tolist()))
        return result

    def close(self):
        if self.handle:
            try:
                checked(self.module, "xm_pages_close_prepare", self.handle)
                self.drain()
                checked(self.module, "xm_pages_destroy", self.handle)
            except Exception:
                if not any(owner is self for owner in _quarantined_engines):
                    _quarantined_engines.append(self)
                raise
            self.handle = 0
            _quarantined_engines[:] = [
                owner for owner in _quarantined_engines if owner is not self
            ]
