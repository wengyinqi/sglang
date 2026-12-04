"""Independent memory diagnostics at real ModelRunner boundaries.

Importing performs no CUDA work. The wrapper installs hooks explicitly and
each spawned scheduler imports that wrapper again.
"""

import functools
import inspect
import json
import os
import subprocess
import time
from pathlib import Path
from types import BuiltinFunctionType, FunctionType, MethodType, ModuleType


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_tensor_inventory(named_tree):
    shapes, storages = {}, {}

    def visit(name, value):
        if value is None:
            return
        if isinstance(value, dict):
            for key, child in sorted(value.items()):
                visit(f"{name}.{key}" if name else str(key), child)
            return
        if isinstance(value, (list, tuple)):
            for index, child in enumerate(value):
                visit(f"{name}[{index}]", child)
            return
        if not callable(getattr(value, "untyped_storage", None)):
            return
        require(
            getattr(getattr(value, "device", None), "type", None) == "cuda",
            "Named memory owner must be a CUDA tensor",
        )
        storage = value.untyped_storage()
        size = int(storage.nbytes())
        key = (str(value.device), int(storage.data_ptr()), size)
        if key not in storages:
            storages[key] = {
                "allocation_group": len(storages),
                "storage_bytes": size,
                "device": str(value.device),
                "alias_names": [],
            }
        allocation = storages[key]
        allocation["alias_names"].append(name)
        shapes[name] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "storage_bytes": size,
            "allocation_group": allocation["allocation_group"],
            "device": str(value.device),
        }

    visit("", named_tree)
    return {
        "named_torch_bytes": sum(row["storage_bytes"] for row in storages.values()),
        "allocations": list(storages.values()),
        "named_shapes": shapes,
    }


def summarize_graph_pool(segments, pool_ids):
    """Join actual snapshot segments to observed CUDA graph pool IDs."""
    pools = {tuple(pool) for pool in pool_ids if pool is not None}
    if not pools or any("segment_pool_id" not in segment for segment in segments):
        return {
            "status": "not_observed",
            "pool_ids": [list(pool) for pool in sorted(pools)],
        }
    selected = [
        segment for segment in segments if tuple(segment["segment_pool_id"]) in pools
    ]
    for segment in selected:
        require(
            all(
                type(segment.get(key)) is int and segment[key] >= 0
                for key in ("total_size", "allocated_size", "active_size")
            ),
            "Invalid CUDA Graph segment accounting",
        )
    return {
        "status": "observed",
        "pool_ids": [list(pool) for pool in sorted(pools)],
        "segments": len(selected),
        "reserved_bytes": sum(segment["total_size"] for segment in selected),
        "allocated_bytes": sum(segment["allocated_size"] for segment in selected),
        "active_bytes": sum(segment["active_size"] for segment in selected),
        "source": "torch.cuda.memory_snapshot.segment_pool_id joined to actual CUDAGraph.pool()/global graph handle",
    }


class PhaseTracker:
    def __init__(self, batch_size=4, stable_steps=16):
        require(
            batch_size > 0 and stable_steps >= 16,
            "Memory stability requires positive B and at least 16 real steps",
        )
        self.batch_size, self.stable_steps = batch_size, stable_steps
        self.consecutive, self.request_indices = 0, None

    def observe(self, mode, request_indices, success=True):
        indices = tuple(sorted(request_indices))
        eligible = (
            success
            and mode == "decode"
            and len(indices) == self.batch_size
            and len(set(indices)) == len(indices)
        )
        if not eligible:
            self.consecutive, self.request_indices = 0, None
            return False
        self.consecutive = (
            self.consecutive + 1 if indices == self.request_indices else 1
        )
        self.request_indices = indices
        return self.consecutive >= self.stable_steps


def tensor_tree(owner, *, depth=3, exclude=(), seen=None):
    """Collect tensor attributes only from explicitly selected runtime owners."""
    if owner is None or isinstance(
        owner,
        (str, bytes, int, float, bool, type, ModuleType, FunctionType, BuiltinFunctionType, MethodType),
    ):
        return None
    if callable(inspect.getattr_static(owner, "untyped_storage", None)):
        return (
            owner
            if getattr(getattr(owner, "device", None), "type", None) == "cuda"
            else None
        )
    if depth < 0:
        return None
    seen = set() if seen is None else seen
    if id(owner) in seen:
        return None
    seen.add(id(owner))
    if isinstance(owner, dict):
        fields = {str(key): value for key, value in owner.items()}
    elif isinstance(owner, (list, tuple)):
        fields = {str(index): value for index, value in enumerate(owner)}
    else:
        try:
            fields = vars(owner)
        except TypeError:
            return None
    selected = {}
    for key, value in fields.items():
        if key in exclude:
            continue
        tree = tensor_tree(value, depth=depth - 1, exclude=exclude, seen=seen)
        if tree is not None:
            selected[str(key)] = tree
    return selected or None


def backend_quest(backend, seen=None):
    """Find the selector through the known decode/prefill backend wrappers."""
    if backend is None:
        return None
    seen = set() if seen is None else seen
    if id(backend) in seen:
        return None
    seen.add(id(backend))
    quest = getattr(backend, "quest", None)
    if quest is not None:
        return quest
    for field in ("decode_backend", "prefill_backend"):
        quest = backend_quest(getattr(backend, field, None), seen)
        if quest is not None:
            return quest
    return None


def named_runner_memory(runner):
    from sglang.srt.observability.quest_memory_ledger import (
        collect_quest_memory,
        cuda_attributes,
    )

    coordinator = getattr(runner, "hisparse_coordinator", None)
    pool = getattr(runner, "token_to_kv_pool", None)
    allocator = getattr(runner, "token_to_kv_pool_allocator", None)
    excluded = (
        "model_runner",
        "runner",
        "model",
        "coord",
        "coordinator",
        "req_to_token_pool",
        "token_to_kv_pool",
    )
    trees = {
        "model_parameters": {
            name: value
            for name, value in runner.model.named_parameters()
            if value.device.type == "cuda"
        },
        "model_buffers": {
            name: value
            for name, value in runner.model.named_buffers()
            if value.device.type == "cuda"
        },
        "kv_pool": cuda_attributes(pool) if pool is not None else {},
        "request_pool": cuda_attributes(runner.req_to_token_pool)
        if runner.req_to_token_pool is not None
        else {},
        "allocator": tensor_tree(allocator, exclude=excluded),
        "runner_buffers": cuda_attributes(runner),
        "attention_backend": tensor_tree(
            getattr(runner, "attn_backend", None), depth=4, exclude=excluded
        ),
        "graph_runner": tensor_tree(
            getattr(runner, "graph_runner", None), depth=4, exclude=excluded
        ),
    }
    cache = {}
    quest = (
        coordinator.quest_algorithm
        if coordinator is not None
        else backend_quest(getattr(runner, "attn_backend", None))
    )
    if quest is not None:
        # HBM Quest owns the same persistent selector through the backend.
        # Name it as cache metadata and deduplicate its backend aliases globally.
        trees["quest"] = cuda_attributes(
            quest, exclude=("_summary_req_indices", "_summary_active_count")
        )
        tier = getattr(quest, "bounds_tier", None)
        trees["quest_summary_tier"] = cuda_attributes(tier) if tier is not None else {}
    if coordinator is not None:
        trees["hisparse"] = cuda_attributes(coordinator)
        trees["backing_descriptors"] = cuda_attributes(
            coordinator.mem_pool_host, exclude=("shards", "_local_refs")
        )
        provider = getattr(coordinator, "xm_fused_memory_provider", None)
        trees["attention_backend_provider"] = provider() if callable(provider) else {}
        cache = collect_quest_memory(coordinator)
    inventory = unique_tensor_inventory(trees)
    external = {
        key: value
        for key, value in cache.items()
        if key
        in (
            "allocated_prefetch_rm_hbm_bytes",
            "allocated_prefetch_rm_host_bytes",
            "allocated_prefetch_command_host_bytes",
            "allocated_prefetch_mapped_queue_host_bytes",
            "prefetch_rm_mmio_mapping_bytes",
        )
    }
    inventory["named_external_hbm_bytes"] = external.get(
        "allocated_prefetch_rm_hbm_bytes", 0
    )
    inventory["external_native_allocations"] = external
    inventory["cache_memory_ledger"] = cache
    return inventory


def graph_pool_snapshot(torch, runner):
    from sglang.srt.model_executor.cuda_graph_runner import get_global_graph_memory_pool

    pools = []
    global_pool = get_global_graph_memory_pool()
    if global_pool is not None:
        pools.append(global_pool)
    graph_runner = getattr(runner, "graph_runner", None)
    for graph in getattr(graph_runner, "graphs", {}).values():
        if callable(getattr(graph, "pool", None)):
            pools.append(graph.pool())
    return summarize_graph_pool(torch.cuda.memory_snapshot(), pools)


def nvml_snapshot(uuid):
    started = time.monotonic_ns()
    command = [
        "nvidia-smi",
        "--query-gpu=uuid,memory.used,utilization.gpu,temperature.gpu,clocks.current.sm,clocks.current.memory,power.draw",
        "--format=csv,noheader,nounits",
    ]
    try:
        query = subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=5
        )
        import csv

        fields = (
            "uuid",
            "memory.used",
            "utilization.gpu",
            "temperature.gpu",
            "clocks.current.sm",
            "clocks.current.memory",
            "power.draw",
        )
        rows = [
            dict(zip(fields, (value.strip() for value in row), strict=True))
            for row in csv.reader(query.stdout.splitlines())
        ]
        matched = [
            row
            for row in rows
            if row["uuid"].lower().removeprefix("gpu-")
            == uuid.lower().removeprefix("gpu-")
        ]
        require(len(matched) == 1, "NVML sample does not uniquely match compute UUID")
        return {
            "status": "observed",
            "query_started_monotonic_ns": started,
            "query_finished_monotonic_ns": time.monotonic_ns(),
            "gpu": matched[0],
        }
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        return {
            "status": "not_observed",
            "query_started_monotonic_ns": started,
            "query_finished_monotonic_ns": time.monotonic_ns(),
            "error": str(error),
        }


class MemoryRecorder:
    def __init__(self, config, runner):
        import torch

        self.torch, self.runner, self.config = torch, runner, config
        self.tracker = PhaseTracker(
            config.get("batch_size", 4), config.get("stable_steps", 16)
        )
        self.sequence = 0
        self.prefill_seen, self.stable_samples = False, 0
        self.path = (
            Path(config["output_dir"])
            / f"memory-pid{os.getpid()}-tp{runner.tp_rank}.jsonl"
        )
        self.path.parent.mkdir(parents=True, exist_ok=True)
        properties = torch.cuda.get_device_properties(runner.gpu_id)
        self.uuid = str(properties.uuid)
        self.emit(
            {
                "type": "session",
                "pid": os.getpid(),
                "tp_rank": runner.tp_rank,
                "tp_size": runner.tp_size,
                "gpu_uuid": self.uuid,
                "compute_capability": [properties.major, properties.minor],
                "gpu_name": properties.name,
                "config": config,
                "hooks": [
                    "ModelRunner.kernel_warmup:enter",
                    "ModelRunner.init_device_graphs:exit",
                    "ModelRunner.forward:enter/exit",
                ],
                "timing_scope": "Independent synchronized memory diagnostic; not a formal latency/throughput sample",
            }
        )

    def emit(self, row):
        row["sequence"] = self.sequence
        self.sequence += 1
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    def snapshot(self, phase, boundary, hook, *, forward=None, reset_peak=False):
        torch, runner = self.torch, self.runner
        torch.cuda.synchronize(runner.gpu_id)
        started = time.monotonic_ns()
        inventory = named_runner_memory(runner)
        stats = {
            "allocated_bytes": torch.cuda.memory_allocated(runner.gpu_id),
            "reserved_bytes": torch.cuda.memory_reserved(runner.gpu_id),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(runner.gpu_id),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(runner.gpu_id),
        }
        row = {
            "type": "phase_snapshot",
            "phase": phase,
            "boundary": boundary,
            "hook": hook,
            "started_monotonic_ns": started,
            "gpu_uuid": self.uuid,
            "cuda_synchronized": True,
            "allocator": stats,
            "named_memory": inventory,
            "graph_pool": graph_pool_snapshot(torch, runner),
            "nvml": nvml_snapshot(self.uuid),
            "actual_forward": forward,
            "peak_reset_after_snapshot": reset_peak,
            "finished_monotonic_ns": time.monotonic_ns(),
        }
        self.emit(row)
        if reset_peak:
            torch.cuda.reset_peak_memory_stats(runner.gpu_id)
        return row


def install_hooks(config):
    """Install once in each normal/spawned process; existing core stays intact."""
    from sglang.srt.model_executor.model_runner import ModelRunner

    if getattr(ModelRunner, "_phase1_memory_hook_installed", False):
        return
    ModelRunner._phase1_memory_hook_installed = True

    def recorder(runner):
        value = getattr(runner, "_phase1_memory_recorder", None)
        if value is None:
            require(
                runner.device == "cuda" and runner.tp_size == 1 and runner.pp_size == 1,
                "Phase1 memory diagnostic requires one CUDA compute rank",
            )
            value = runner._phase1_memory_recorder = MemoryRecorder(config, runner)
        return value

    warmup, graphs, forward = (
        ModelRunner.kernel_warmup,
        ModelRunner.init_device_graphs,
        ModelRunner.forward,
    )

    @functools.wraps(warmup)
    def warmup_hook(runner, *args, **kwargs):
        recorder(runner).snapshot(
            "initialization",
            "complete",
            "ModelRunner.kernel_warmup:enter",
            reset_peak=True,
        )
        return warmup(runner, *args, **kwargs)

    @functools.wraps(graphs)
    def graphs_hook(runner, *args, **kwargs):
        result = graphs(runner, *args, **kwargs)
        recorder(runner).snapshot(
            "graph_warmup",
            "complete",
            "ModelRunner.init_device_graphs:exit",
            reset_peak=True,
        )
        return result

    @functools.wraps(forward)
    def forward_hook(runner, forward_batch, *args, **kwargs):
        state = recorder(runner)
        mode = (
            "decode"
            if forward_batch.forward_mode.is_decode()
            else ("prefill" if forward_batch.forward_mode.is_extend() else "other")
        )
        indices = forward_batch.req_pool_indices.detach().cpu().tolist()
        seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
        metadata = {
            "mode": mode,
            "actual_batch_size": forward_batch.batch_size,
            "request_pool_indices": indices,
            "forward_pass_id": runner.forward_pass_id + 1,
            "sequence_lengths": seq_lens_cpu.tolist()
            if seq_lens_cpu is not None
            else forward_batch.seq_lens.detach().cpu().tolist(),
            "extend_lengths": getattr(forward_batch, "extend_seq_lens_cpu", None),
        }
        candidate = (
            mode == "decode"
            and state.tracker.consecutive >= state.tracker.stable_steps
            and tuple(sorted(indices)) == state.tracker.request_indices
        )
        collect_decode = candidate and state.stable_samples < config.get(
            "decode_samples", 4
        )
        if mode == "prefill":
            state.snapshot(
                "prefill",
                "enter",
                "ModelRunner.forward:enter",
                forward=metadata,
                reset_peak=True,
            )
            state.prefill_seen = True
        elif collect_decode:
            state.snapshot(
                "stable_decode",
                "enter",
                "ModelRunner.forward:enter",
                forward=metadata,
                reset_peak=True,
            )
        try:
            result = forward(runner, forward_batch, *args, **kwargs)
        except BaseException:
            state.tracker.observe(mode, indices, success=False)
            raise
        stable = state.tracker.observe(mode, indices)
        metadata["consecutive_actual_decode_steps"] = state.tracker.consecutive
        metadata["actual_graph_enabled"] = bool(result.can_run_graph)
        metadata["graph_replay_batch"] = getattr(
            getattr(runner, "graph_runner", None), "bs", None
        )
        if mode == "prefill":
            state.snapshot(
                "prefill", "exit", "ModelRunner.forward:exit", forward=metadata
            )
        elif collect_decode and stable:
            state.snapshot(
                "stable_decode", "exit", "ModelRunner.forward:exit", forward=metadata
            )
            state.stable_samples += 1
        return result

    ModelRunner.kernel_warmup, ModelRunner.init_device_graphs, ModelRunner.forward = (
        warmup_hook,
        graphs_hook,
        forward_hook,
    )
