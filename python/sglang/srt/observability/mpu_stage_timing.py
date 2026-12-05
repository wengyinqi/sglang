"""Opt-in CUDA timing for single-compute and Attention-DP4/EP4 experiments.

CUDA events are recorded on the stream executing forward, including graph
replay. No device synchronization or file writes occur in the forward wrapper.
Completed records are written when the scheduler becomes fully idle. Request
IDs allow an analyzer to exclude warmup and health-check traffic.
"""

import json
import os
import time
from collections import deque
from contextlib import contextmanager
from pathlib import Path


def describe_retained_gpu_pools(named_tensor_trees):
    """Describe explicitly selected retained pools using CPU tensor metadata only.

    The caller names the model-specific pools that must remain fixed. Storage
    bytes are deduplicated across aliases; stable allocation groups retain alias
    relationships without recording addresses. This never reads tensor values,
    copies KV payload, launches a kernel or synchronizes a device.
    """
    if not isinstance(named_tensor_trees, dict):
        raise TypeError("Retained GPU pools must be a named dictionary")
    shapes, storages = {}, {}

    def visit(path, value):
        if value is None:
            return
        if isinstance(value, dict):
            for key in sorted(value):
                if not isinstance(key, str) or not key:
                    raise TypeError("Retained pool names must be nonempty strings")
                visit(f"{path}.{key}" if path else key, value[key])
            return
        if isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                visit(f"{path}[{index}]", item)
            return
        if getattr(getattr(value, "device", None), "type", None) != "cuda":
            raise TypeError(f"Retained pool {path} must contain CUDA tensors")
        if path in shapes:
            raise ValueError(f"Ambiguous retained tensor path: {path}")
        storage = value.untyped_storage()
        storage_bytes = int(storage.nbytes())
        key = (str(value.device), storage.data_ptr(), storage_bytes)
        if key not in storages:
            storages[key] = (len(storages), storage_bytes)
        shapes[path] = {
            "shape": [int(size) for size in value.shape],
            "dtype": str(value.dtype),
            "stride": [int(size) for size in value.stride()],
            "storage_offset": int(value.storage_offset()),
            "storage_bytes": storage_bytes,
            "allocation_group": storages[key][0],
        }

    visit("", named_tensor_trees)
    return {
        "retained_gpu_pool_bytes": sum(size for _, size in storages.values()),
        "retained_gpu_pool_shapes": shapes,
    }


def collect_stage_capacity(
    allocator, coordinator, tp_rank, tp_size, *, model_type=None
):
    """Normalize per-rank pool facts without gathering across TP workers."""
    if coordinator is not None:
        capacity = coordinator.get_stage_capacity_info()
        if not isinstance(capacity, dict):
            raise ValueError("HiSparse coordinator must expose stage capacity facts")
        return {**capacity, "tp_rank": tp_rank, "tp_size": tp_size}
    pool = allocator.get_kvcache()
    size_bytes = pool.get_kv_size_bytes()
    if isinstance(size_bytes, tuple):
        size_bytes = sum(size_bytes)
    capacity = {
        "tp_rank": tp_rank,
        "tp_size": tp_size,
        "backing_store": "hbm",
        "physical_compute_slots": int(pool.size),
        "compute_kv_bytes": int(size_bytes),
        "backing_slots": None,
        "backing_kv_bytes": None,
        "requested_capacity_ratio": None,
        "effective_capacity_ratio": None,
        "storage_device_ids": [],
        "reserved_slots": 0,
        "used_slots": max(0, int(allocator.size - allocator.available_size())),
        "scope": "entire device KV pool (model-specific, may exclude recurrent state)",
    }
    if model_type == "gigachat4":
        dsa = getattr(pool, "full_kv_pool", None)
        mamba = getattr(pool, "mamba_pool", None)
        if (
            not getattr(pool, "use_dsa", False)
            or dsa is None
            or mamba is None
            or getattr(mamba, "linear_state_is_kda", True)
        ):
            raise ValueError("GigaChat4 named HBM pools require hybrid DSA/GDN storage")
        state = getattr(mamba, "mamba_cache", None)
        named = {
            "dsa.main_kv": getattr(dsa, "kv_buffer", None),
            "dsa.index_k_with_scale_buffer": getattr(
                dsa, "index_k_with_scale_buffer", None
            ),
            "gdn.state": {
                "conv": getattr(state, "conv", None),
                "temporal": getattr(state, "temporal", None),
            },
            "gdn.slot_metadata": {
                name: getattr(mamba, name, None)
                for name in (
                    "replayssm_write_pos",
                    "replayssm_spec_write_pos",
                    "replayssm_cache_base",
                    "replayssm_is_flush",
                )
            },
        }
        if any(
            value is None
            for value in (
                named["dsa.main_kv"],
                named["dsa.index_k_with_scale_buffer"],
                named["gdn.state"]["conv"],
                named["gdn.state"]["temporal"],
            )
        ):
            raise ValueError("GigaChat4 named HBM storage owners are missing")
        capacity.update(describe_retained_gpu_pools(named))
        capacity["retained_gpu_pool_scope"] = (
            "DSA main KV, packed index K/scales, GDN state and slot metadata"
        )
    return capacity


class MPUStageForwardTimer:
    def __init__(
        self,
        directory,
        metadata,
        *,
        event_factory=None,
        stream_getter=None,
        capacity_provider=None,
    ):
        if event_factory is None or stream_getter is None:
            import torch

            def event_factory():
                return torch.cuda.Event(enable_timing=True)

            stream_getter = torch.cuda.current_stream
        self._event_factory = event_factory
        self._stream_getter = stream_getter
        self._pending = deque()
        self._completed = []
        self._sequence = 0
        self._last_written_sequence = -1
        self._capacity_provider = capacity_provider
        self._last_capacity = None
        self._progress = None
        self._selector_runtime = metadata.get("selector_runtime")
        self._parallel_metadata = {
            key: metadata[key]
            for key in (
                "compute_world_size",
                "attn_dp_size",
                "attn_dp_rank",
                "attn_tp_size",
                "ep_size",
                "moe_tp_size",
                "parallel_strategy",
                "tensor_parallel_audit",
            )
            if key in metadata
        }
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / (
            f"forward-tp{metadata['tp_rank']}-pp{metadata['pp_rank']}"
            f"-dp{metadata['dp_rank']}-pid{os.getpid()}.jsonl"
        )
        # A trace must belong to exactly one scheduler lifetime.
        with self.path.open("x", encoding="utf-8") as output:
            output.write(
                json.dumps({"type": "session", "schema_version": 1, **metadata}) + "\n"
            )

    @classmethod
    def create(
        cls,
        directory,
        server_args,
        tp_rank,
        pp_rank,
        dp_rank,
        capacity_provider=None,
        model=None,
    ):
        if not directory:
            return None
        from sglang.srt.observability.mpu_parallel import (
            audit_model_tensor_parallelism,
            parallel_metadata,
        )

        parallel = parallel_metadata(server_args, tp_rank)
        if parallel["attn_dp_size"] > 1:
            if model is None:
                raise ValueError(
                    "DP+EP experiment timing requires a model partition audit"
                )
            parallel["tensor_parallel_audit"] = audit_model_tensor_parallelism(model)
        metadata = {
            **parallel,
            "selector_runtime": (
                {
                    key: getattr(model.config, key, None)
                    for key in (
                        "index_topk",
                        "index_kpool",
                        "index_head_dim",
                        "index_n_heads",
                        "index_topk_freq",
                        "index_topk_pattern",
                    )
                }
                if model is not None and hasattr(model, "config")
                else None
            ),
            "tp_rank": tp_rank,
            "pp_rank": pp_rank,
            "dp_rank": dp_rank,
            "tp_size": server_args.tp_size,
            "pp_size": server_args.pp_size,
            "dp_size": server_args.dp_size,
            "disaggregation_mode": server_args.disaggregation_mode,
            "enable_mixed_chunk": server_args.enable_mixed_chunk,
            "enable_two_batch_overlap": server_args.enable_two_batch_overlap,
            "speculative_algorithm": server_args.speculative_algorithm,
            "disable_overlap_schedule": server_args.disable_overlap_schedule,
            "prefill_max_requests": getattr(server_args, "prefill_max_requests", None),
            "disable_radix_cache": server_args.disable_radix_cache,
        }
        return cls(directory, metadata, capacity_provider=capacity_provider)

    def set_capacity_provider(self, provider):
        """Install an idle-only control-plane snapshot; never copy KV payload."""
        self._capacity_provider = provider

    @contextmanager
    def wrap(self, batch):
        stream = self._stream_getter()
        metadata = {
            "type": "forward",
            "sequence": self._sequence,
            "forward_mode": batch.forward_mode.name.lower(),
            "request_ids": [req.rid for req in batch.reqs],
            "extend_lens": (
                list(batch.extend_lens) if batch.forward_mode.name == "EXTEND" else None
            ),
            "seq_lens": (
                [int(value) for value in batch.seq_lens_cpu.tolist()]
                if getattr(batch, "seq_lens_cpu", None) is not None
                else None
            ),
            "actual_cuda_graph": None,
            "stream_id": stream.cuda_stream,
            "launch_monotonic_ns": time.monotonic_ns(),
            "success": False,
        }
        if self._parallel_metadata.get("attn_dp_size", 1) > 1:
            modes = getattr(batch, "mpu_dp_forward_modes", None)
            counts = getattr(batch, "mpu_dp_num_tokens", None)
            if modes is None or counts is None:
                raise ValueError("Missing metadata from the actual DP scheduler gather")
            metadata.update(dp_forward_modes=list(modes), dp_num_tokens=list(counts))
        self._sequence += 1
        start, end = self._event_factory(), self._event_factory()
        start.record(stream)
        try:
            yield metadata
            metadata["success"] = True
        finally:
            end.record(stream)
            ids = tuple(sorted(metadata["request_ids"]))
            previous = self._progress
            stable = (
                metadata["success"]
                and metadata["forward_mode"] in ("decode", "idle")
                and (ids or metadata["forward_mode"] == "idle")
                and previous is not None
                and previous["success"]
                and previous["forward_mode"] == metadata["forward_mode"]
                and tuple(previous["request_ids"]) == ids
                and previous["stream_id"] == metadata["stream_id"]
            )
            self._progress = {
                **self._parallel_metadata,
                "tp_rank": self._parallel_metadata.get("attn_dp_rank", 0),
                "dp_forward_modes": metadata.get("dp_forward_modes"),
                "dp_num_tokens": metadata.get("dp_num_tokens"),
                "sequence": metadata["sequence"],
                "forward_mode": metadata["forward_mode"],
                "request_ids": list(ids),
                "batch_size": len(ids),
                "stream_id": metadata["stream_id"],
                "launch_monotonic_ns": metadata["launch_monotonic_ns"],
                "success": metadata["success"],
                "consecutive_stable_decode_steps": (
                    previous["consecutive_stable_decode_steps"] + 1
                    if stable
                    else int(
                        metadata["success"]
                        and metadata["forward_mode"] in ("decode", "idle")
                        and (bool(ids) or metadata["forward_mode"] == "idle")
                    )
                ),
            }
            self._pending.append((start, end, metadata))
            self._collect(wait=False)

    def progress_snapshot(self):
        """Control-plane CPU metadata only; no event wait, KV read or file write."""
        return (
            None
            if self._progress is None
            else {**self._progress, "request_ids": list(self._progress["request_ids"])}
        )

    def _collect(self, *, wait):
        if wait and self._pending:
            # Only called at full scheduler idle, never on the active path.
            for _, end, _ in self._pending:
                end.synchronize()
        while self._pending:
            start, end, metadata = self._pending[0]
            if not end.query():
                break
            self._pending.popleft()
            metadata["cuda_seconds"] = start.elapsed_time(end) / 1000.0
            self._completed.append(metadata)

    def flush_idle(self):
        """Drain the final event and publish an explicit completeness marker."""
        self._collect(wait=True)
        capacity = self._capacity_provider() if self._capacity_provider else None
        comparable_capacity = capacity
        if capacity is not None:
            capacity = {**capacity, **self._parallel_metadata}
            comparable_capacity = dict(capacity)
            dma = capacity.get("index_cache_dma")
            if isinstance(dma, dict) and "cpu_idle_polls" in dma:
                # The publisher can poll without making progress or using capacity.
                dma = dict(dma)
                del dma["cpu_idle_polls"]
                comparable_capacity["index_cache_dma"] = dma
        if not self._completed and comparable_capacity == self._last_capacity:
            return
        with self.path.open("a", encoding="utf-8") as output:
            for record in self._completed:
                output.write(json.dumps(record) + "\n")
            if self._completed:
                self._last_written_sequence = self._completed[-1]["sequence"]
            if capacity is not None:
                output.write(
                    json.dumps(
                        {
                            "type": "capacity",
                            "after_sequence": self._last_written_sequence,
                            "capacity": capacity,
                        }
                    )
                    + "\n"
                )
                self._last_capacity = comparable_capacity
            output.write(
                json.dumps(
                    {
                        "type": "idle_flush",
                        "last_sequence": self._last_written_sequence,
                    }
                )
                + "\n"
            )
        self._completed.clear()
