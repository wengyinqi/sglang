"""Pure-CPU logical tensor accounting for the frozen GigaChat4 HiSparse path.

No torch import, CUDA query, tensor value read or GPU synchronization is used.
These are shape * dtype calculations; they are not measured storage allocations.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess

SOURCE_COMMIT = "7515c13f21e0fc606e0da0cb5015a7ac693daec2"
MODEL_REVISION = "af4aac63c24348e7bcfce5c3b8fd57824364fb65"
FULL_ATTENTION_LAYERS = [3, 7, 11, 15, 19, 23, 27, 31]
PAGE_SIZE, DEVICE_BUFFER_SIZE, TOP_K = 64, 4096, 2048
SOURCE_FILES = (
    "python/sglang/srt/managers/hisparse_coordinator.py",
    "python/sglang/srt/mem_cache/allocator/hisparse.py",
    "python/sglang/srt/mem_cache/allocator/paged.py",
    "python/sglang/srt/mem_cache/memory_pool.py",
    "python/sglang/srt/mem_cache/allocation_sizing.py",
    "python/sglang/srt/mem_cache/kv_cache_configurator.py",
    "benchmark/gigachat4/stage.json",
    "benchmark/gigachat4/model-reference.json",
    "python/sglang/srt/runtime_context.py",
    "python/sglang/srt/arg_groups/overrides.py",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def positive_integer(value, name):
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def calculate(config):
    """Calculate fixed-owner logical bytes from four explicit runtime settings."""
    names = ("max_running_requests", "context_length", "physical_slots", "backing_ratio")
    settings = {name: positive_integer(config[name], name) for name in names}
    if settings["physical_slots"] % PAGE_SIZE:
        raise ValueError("physical_slots must be aligned to the 64-slot page size")
    R = settings["max_running_requests"] + 1
    C = settings["context_length"] + 4
    L, D, P, K = len(FULL_ATTENTION_LAYERS), DEVICE_BUFFER_SIZE, DEVICE_BUFFER_SIZE + PAGE_SIZE, TOP_K
    S = settings["physical_slots"] * settings["backing_ratio"]
    tensors = []

    def add(name, group, shape, dtype, itemsize, formula, source, initialization_only=False):
        nbytes = math.prod(shape) * itemsize
        tensors.append(dict(name=name, group=group, shape=shape, dtype=dtype,
                            logical_bytes=nbytes, logical_mib=nbytes / (1 << 20),
                            formula=formula, source=source,
                            initialization_only=initialization_only))

    coord = SOURCE_FILES[0]
    add("req_to_device_buffer", "hot_lru", [R, P], "int64", 8, "8*R*P", coord)
    add("req_device_buffer_tokens", "hot_lru", [L, R, P], "int32", 4, "4*L*R*P", coord)
    add("req_device_buffer_token_locs", "hot_lru", [L, R, P], "int32", 4, "4*L*R*P", coord)
    add("lru_slots", "hot_lru", [L, R, D], "int16", 2, "2*L*R*D", coord)
    add("_lru_init", "hot_lru", [D], "int16", 2, "2*D", coord)
    add("req_to_host_pool", "other_coordinator", [R, C + PAGE_SIZE], "int64", 8, "8*R*(C+page)", coord)
    add("top_k_device_locs_buffer", "other_coordinator", [R, K], "int32", 4, "4*R*K", coord)
    add("raw_indices_buffer", "other_coordinator", [R, K], "int32", 4, "4*R*K", coord)
    add("_device_buffer_arange_i32", "other_coordinator", [D], "int32", 4, "4*D", coord)
    add("num_real_reqs", "other_coordinator", [1], "int32", 4, "4", coord)
    add("full_to_hisparse_device_index_mapping", "full_to_hot_mapping", [S + PAGE_SIZE + 1],
        "int64", 8, "8*(physical_slots*backing_ratio+page+1)", SOURCE_FILES[1])
    add("req_to_token", "shared_request_mapping", [R, C], "int32", 4, "4*R*C", SOURCE_FILES[3])
    add("req_index_to_mamba_index_mapping", "shared_request_mapping", [R], "int32", 4, "4*R", SOURCE_FILES[3])
    # Free-list tensors are sliced and replaced during serving. Only the initial
    # logical lengths are determined from these four settings.
    add("logical_attn_allocator.free_pages", "initial_free_pages", [S // PAGE_SIZE],
        "int64", 8, "8*S/page", SOURCE_FILES[2], True)
    add("hisparse_attn_allocator.free_pages", "initial_free_pages", [settings["physical_slots"] // PAGE_SIZE],
        "int64", 8, "8*physical_slots/page", SOURCE_FILES[2], True)
    groups = {}
    for tensor in tensors:
        group = tensor["group"]
        groups[group] = groups.get(group, 0) + tensor["logical_bytes"]
    fixed = sum(groups[name] for name in ("hot_lru", "other_coordinator", "full_to_hot_mapping"))
    return dict(schema_version=1, kind="gigachat4_hisparse_metadata_logical_bytes", status="calculated",
                evidence_type="frozen_source_and_runtime_configuration_shape_arithmetic",
                config=settings,
                profile=dict(model="ai-sage/GigaChat4-37B-A4B", model_revision=MODEL_REVISION,
                             full_attention_layers=FULL_ATTENTION_LAYERS, page_size=PAGE_SIZE,
                             top_k=K, device_buffer_size=D, speculative=False, index_share=False,
                             linear_replayssm=False, parallel_strategy="single_compute", pd_mode=None),
                dimensions=dict(R=R, C=C, L=L, D=D, P=P, K=K, S=S,
                                R_definition="max_running_requests+1 dummy row",
                                C_definition="context_length+4 nonspeculative row headroom"),
                tensors=tensors, group_logical_bytes=groups,
                group_logical_mib={key: value / (1 << 20) for key, value in groups.items()},
                hisparse_fixed_metadata_logical_bytes=fixed,
                hisparse_fixed_metadata_logical_mib=fixed / (1 << 20),
                accounting_scope=dict(
                    fixed_subtotal_groups=["hot_lru", "other_coordinator", "full_to_hot_mapping"],
                    shared_request_mapping="present on both CPU DDR and HBM paths; reported separately",
                    initial_free_pages="initial logical lengths only; excluded from fixed subtotal",
                    excluded=["KV payload", "index K/scales", "GDN state", "model weights",
                              "GDN slot allocator and optional ping-pong mappings", "runtime free-list retained storage",
                              "attention backend buffers", "temporary workspace", "CUDA Graph pools",
                              "allocator allocated/reserved", "NVML device memory"],
                    units="MiB=2^20 bytes; logical bytes are not storage.nbytes or allocator allocation sizes"))


def config_from_server_info(path):
    info = json.loads(Path(path).read_text(encoding="utf-8"))
    states = info.get("internal_states", [])
    if len(states) != 1:
        raise ValueError("Expected exactly one single-compute worker in server-info")
    worker = states[0]
    for key in ("context_length", "max_running_requests", "max_total_tokens", "hisparse_config", "page_size",
                "enable_hisparse", "tp_size", "dp_size", "pp_size", "speculative_algorithm",
                "speculative_num_draft_tokens",
                "disaggregation_mode", "enable_pd_role_switch", "enable_linear_replayssm",
                "enable_linear_replayssm_spec", "json_model_override_args"):
        if key not in worker or key not in info:
            raise ValueError(f"Missing the top-level/live-worker scope field {key}")
        if worker[key] != info[key]:
            raise ValueError(f"Top-level and worker server-info disagree on {key}")
    if not info.get("enable_hisparse") or info.get("page_size") != PAGE_SIZE:
        raise ValueError("Expected the CPU DDR HiSparse 64-slot-page path")
    for key in ("tp_size", "dp_size", "pp_size"):
        if info.get(key) != 1:
            raise ValueError(f"Expected single-compute {key}=1")
    if (info.get("speculative_algorithm") is not None
            or info.get("disaggregation_mode") not in (None, "null")
            or info.get("enable_pd_role_switch")):
        raise ValueError("This accounting profile requires nonspeculative NoPD serving")
    for owner in (info, worker):
        for key in ("speculative_num_draft_tokens", "max_speculative_num_draft_tokens",
                    "_max_speculative_num_draft_tokens"):
            value = owner.get(key)
            if value is not None and (type(value) is not int or value != 0):
                raise ValueError("The fixed +4 context headroom requires no nonzero draft-token capacity")
    if info.get("enable_linear_replayssm") or info.get("enable_linear_replayssm_spec"):
        raise ValueError("This accounting profile does not include ReplaySSM metadata")
    overrides = info.get("json_model_override_args")
    overrides = json.loads(overrides) if isinstance(overrides, str) else overrides
    if overrides:
        raise ValueError("The fixed target shape profile requires no model configuration overrides")
    if info.get("revision") not in (None, MODEL_REVISION) or worker.get("revision") not in (None, MODEL_REVISION):
        raise ValueError("Runtime revision differs from the pinned target revision")
    if worker.get("effective_max_running_requests_per_dp") != info["max_running_requests"]:
        raise ValueError("Runtime request capacity differs from the requested single-worker capacity")
    sparse = info.get("hisparse_config")
    sparse = json.loads(sparse) if isinstance(sparse, str) else sparse
    if not isinstance(sparse, dict) or sparse.get("backing_store", "cpu") != "cpu":
        raise ValueError("Expected CPU DDR HiSparse backing")
    if sparse.get("top_k") != TOP_K or sparse.get("device_buffer_size") != DEVICE_BUFFER_SIZE:
        raise ValueError("Runtime TopK/hot buffer differs from the frozen accounting profile")
    memory = worker.get("memory_usage", {})
    physical = memory.get("token_capacity")
    if physical != info["max_total_tokens"]:
        raise ValueError("Observed physical token capacity differs from max_total_tokens")
    return dict(max_running_requests=info["max_running_requests"], context_length=info["context_length"],
                physical_slots=physical, backing_ratio=sparse["host_to_device_ratio"])


def source_identity(root):
    root = Path(root)
    subprocess.run(["git", "diff", "--quiet", SOURCE_COMMIT, "--", *SOURCE_FILES], cwd=root, check=True)
    files = {}
    for path in SOURCE_FILES:
        raw = subprocess.run(["git", "show", f"{SOURCE_COMMIT}:{path}"], cwd=root,
                             check=True, capture_output=True).stdout
        files[path] = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw),
                           byte_scope="Git revision blob, as exported by git archive")
    return dict(source_commit=SOURCE_COMMIT, source_root=str(root.resolve()), files=files,
                helper_sha256=sha256(__file__))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--server-info", type=Path)
    inputs.add_argument("--config", type=Path, help="JSON object containing the four accounting settings")
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--checkpoint-report", type=Path, required=True,
                        help="Pinned target checkpoint verification with full-attention layer IDs and TopK")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = config_from_server_info(args.server_info) if args.server_info else json.loads(args.config.read_text(encoding="utf-8"))
    result = calculate(config)
    result["source_identity"] = source_identity(args.source_root)
    input_path = args.server_info or args.config
    result["input_evidence"] = dict(path=str(input_path.resolve()), sha256=sha256(input_path),
                                    kind="server_info" if args.server_info else "explicit_configuration")
    if args.checkpoint_report:
        checkpoint = json.loads(args.checkpoint_report.read_text(encoding="utf-8"))
        if (checkpoint.get("status") != "passed" or checkpoint.get("revision") != MODEL_REVISION
                or checkpoint.get("repository") != "ai-sage/GigaChat4-37B-A4B"
                or checkpoint.get("full_attention_layers") != FULL_ATTENTION_LAYERS
                or checkpoint.get("index_topk") != TOP_K):
            raise ValueError("Checkpoint report differs from the pinned GigaChat4 shape profile")
        result["checkpoint_evidence"] = dict(path=str(args.checkpoint_report.resolve()), sha256=sha256(args.checkpoint_report))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(args.output),
                      "hot_lru_mib": result["group_logical_mib"]["hot_lru"],
                      "hisparse_fixed_metadata_mib": result["hisparse_fixed_metadata_logical_mib"]}))


if __name__ == "__main__":
    main()
