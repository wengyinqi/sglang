"""CPU-only source/API pin and explicit fresh R4 diagnostic argv preparation."""
import argparse
from dataclasses import asdict
import ast
import hashlib
import json
from pathlib import Path
from shadow214 import Recipe, MODEL_CONFIG_SHA, canonical, digest, require, estimated_cost
from record214 import MARKER, target_modules, validate_config


def file_id(path):
    data = Path(path).read_bytes()
    return {"path": str(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def ast_api_check(source):
    source = Path(source)
    required = {
        "python/sglang/srt/managers/schedule_batch.py": {"ScheduleBatch": ["init_new", "prepare_for_extend", "prepare_for_decode", "get_model_worker_batch"], "ModelWorkerBatch": []},
        "python/sglang/srt/mem_cache/memory_pool.py": {"ReqToTokenPool": ["alloc", "free"]},
        "python/sglang/srt/managers/hisparse_coordinator.py": {"HiSparseCoordinator": ["admit_request_into_staging", "collect_ready_reqs", "request_finished", "retract_req", "abort_staging_request", "map_last_loc_to_buffer"]},
        "python/sglang/srt/model_executor/model_runner.py": {"ModelRunner": ["forward", "sample"]},
        "python/sglang/srt/layers/attention/flashinfer_hisparse_backend.py": {"FlashInferHiSparseDecodeBackend": ["forward_decode", "_run_separate_attention", "_run_fused_attention"]},
        "python/sglang/srt/mem_cache/hisparse_memory_pool.py": {"HiSparseMHATokenToKVPool": ["set_kv_buffer"]},
        "python/sglang/srt/model_executor/forward_batch_info.py": {"ForwardBatch": ["init_new"]},
        "python/sglang/srt/server_args.py": {"ServerArgs": ["add_cli_args", "from_cli_args"], "PortArgs": ["init_new"]},
        "python/sglang/srt/sampling/sampling_params.py": {"SamplingParams": ["normalize"]},
        "python/sglang/srt/sampling/sampling_batch_info.py": {"SamplingBatchInfo": ["from_schedule_batch"]},
        "python/sglang/bench_one_batch.py": {"_TorchBenchRunner": [], "TreeCacheNamespace": []},
    }
    checks = []
    for relative, classes in required.items():
        path = source / relative
        tree = ast.parse(path.read_text(encoding="utf-8"))
        by_class = {c.name: c for c in tree.body if isinstance(c, ast.ClassDef)}
        for cls, methods in classes.items():
            require(cls in by_class, "Actual source class absent: " + cls)
            for method in methods:
                node = next((n for n in by_class[cls].body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == method), None)
                require(node is not None, "Actual source method absent: " + cls + "." + method)
                checks.append({"class": cls, "method": method, "source": relative, "line": node.lineno, "arguments": [a.arg for a in node.args.args]})
        if relative.endswith("bench_one_batch.py"):
            require(any(isinstance(n, ast.FunctionDef) and n.name == "load_model" for n in tree.body), "Actual benchmark load_model missing")
        checks.append({"source": file_id(path), "parse_success": True})
    return checks


def mutate_argv(original, changes, drop_flags=(), add=()):
    result, i = [], 0
    while i < len(original):
        arg = original[i]
        if arg in drop_flags:
            i += 1; continue
        if arg in changes:
            require(i + 1 < len(original), "Missing original argv value")
            value = changes[arg]
            if value is not None:
                result += [arg, value]
            i += 2; continue
        result.append(arg); i += 1
    return result + list(add)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, required=True)
    p.add_argument("--model-config", type=Path, required=True)
    p.add_argument("--request-rows", type=Path, required=True)
    p.add_argument("--original-plan152", type=Path, required=True)
    p.add_argument("--original-plan152-sha256", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--runtime-source-root", required=True)
    p.add_argument("--runtime-output-dir", required=True)
    p.add_argument("--runtime-tools-dir", required=True)
    p.add_argument("--runtime-model", default="/models/qwen")
    p.add_argument("--numa-nodes", type=int, nargs="+", required=True)
    p.add_argument("--port", type=int, default=30020)
    args = p.parse_args()
    require(json.loads((args.source_root / '.mpu-source.json').read_text()) == MARKER, "Frozen source marker differs")
    require(file_id(args.model_config)["sha256"] == MODEL_CONFIG_SHA, "Qwen config differs")
    require(file_id(args.original_plan152)["sha256"] == args.original_plan152_sha256, "Original reviewed server plan differs")
    rows = json.loads(args.request_rows.read_text())
    require(len(rows) == 4 and [r["input_row"] for r in rows] == [0, 1, 2, 3] and all(len(r["prompt_ids"]) == 16384 for r in rows), "First runtime diagnostic is fresh R4/16K/O512 only")
    for row in rows: row["input_sha256"] = digest(row["prompt_ids"])
    local = Path(__file__).parent
    config = {"kind": "source017_non_timed_same_trajectory_recording214_v1", "source_marker": MARKER, "source_root": args.runtime_source_root, "model_config_path": args.runtime_model + "/config.json", "model_config_sha256": MODEL_CONFIG_SHA, "request_rows": rows, "expected_output_tokens": 512, "seed": 1729, "output_dir": args.runtime_output_dir + "/target-record", "enable_attention_shadow": True, "compress_record": True, "target_expected_physical_cap": 79104, "target_named_budget_bytes": 8589934592, "record_module_sha256": file_id(local / "record214.py")["sha256"], "acquire_module_sha256": file_id(local / "acquire214.py")["sha256"], "reference_budget": {"cpu_backing_budget_bytes": 8 * 2**30, "GPU_persistent_bank_budget_bytes": 512 * 2**20, "GPU_transient_workspace_budget_bytes": 128 * 2**20, "CPU_reserved_free_bytes": 12 * 2**30, "GPU_reserved_free_bytes": 1 * 2**30, "expected_allowed_NUMA_nodes": args.numa_nodes}, "performance_result": False, "capacity_result": False}
    config["diagnostic_recipe"] = asdict(Recipe())
    config["diagnostic_recipe_sha256"] = digest(asdict(Recipe()))
    config["raw_module_sha256"] = file_id(local / "raw214.py")["sha256"]
    config["raw_evidence_budget"] = {"uncompressed_payload_budget_bytes": 16 * 2**30, "index_and_trajectory_budget_bytes": 8 * 2**30, "disk_reserved_free_bytes": 12 * 2**30, "CPU_record_transient_budget_bytes": 512 * 2**20, "CPU_offline_transient_budget_bytes": 512 * 2**20, "CPU_offline_reserved_free_bytes": 12 * 2**30, "expected_offline_allowed_NUMA_nodes": [1]}
    config["module_sha256"] = {module: file_id(args.source_root / relative)["sha256"] for module, relative in target_modules(config).items()}
    validate_config(config)
    reviewed = json.loads(args.original_plan152.read_text())
    server = reviewed["points"][0]["server_command"]
    require(server[1:3] == ["-m", "sglang.launch_server"], "Original server command changed")
    target = mutate_argv(server, {"--xm-correctness-cohort-timeout-seconds": None, "--model-path": args.runtime_model, "--port": str(args.port)}, drop_flags=("--xm-correctness-cohort-barrier",))
    baseline = mutate_argv(target[3:], {"--model-path": None}, add=("--disable-cuda-graph",))
    runtime_config = args.runtime_tools_dir + "/recording-config214.json"
    plan = {"kind": "source017_fresh_R4_non_timed_adapter_replay214_plan", "status": "CPU_prepared_GPU_not_authorized", "original_plan152": file_id(args.original_plan152), "target_server_argv": ["env", "PYTHONPATH=" + args.runtime_tools_dir + ":" + args.runtime_source_root + "/python", "XM_TRAJECTORY214_CONFIG=" + runtime_config, *target], "client_argv": [server[0], args.runtime_tools_dir + "/client214.py", "--config", runtime_config, "--endpoint", "http://127.0.0.1:" + str(args.port) + "/generate", "--output-dir", args.runtime_output_dir + "/client"], "independent_baseline_argv": ["env", "-u", "XM_TRAJECTORY214_CONFIG", "PYTHONPATH=" + args.runtime_tools_dir + ":" + args.runtime_source_root + "/python", server[0], args.runtime_tools_dir + "/replay214.py", "--record", args.runtime_output_dir + "/target-record/worker-pid<actual>/trajectory214.ndjson.gz", "--output", args.runtime_output_dir + "/independent-baseline214.json", "--execute-gpu", "--require-shadow", "--source-root", args.runtime_source_root, "--model-path", args.runtime_model, "--baseline-server-argv-json", args.runtime_tools_dir + "/baseline-server-argv214.json"], "reference_cost": estimated_cost(4), "reference_budget": config["reference_budget"], "target_retains_R14_cap79104": True, "target_cache_plus_backend_budget_bytes": 8589934592, "actual_client_concurrency": 4, "R4_cannot_promote_R14_capacity": True, "runtime_GPU_validation": False, "performance_result": False, "capacity_result": False, "full_model_greedy_proof": False, "original_fixed_reference_gates_still_required": True, "requires_original_owned_container_stop_and_NUMA_gate": True, "baseline_known_failclosed_scope": ["eager baseline only", "retract/abort unsupported", "mixed/spec/DP/CP unsupported", "recorded ready FIFO prefix fenced; deferred acts and mappings must remain unchanged", "all48x511 Graph COPY epochs and live slots/lengths required", "actual prefetch score-buffer bytes are not directly captured"]}
    plan["diagnostic_recipe"] = config["diagnostic_recipe"]
    plan["diagnostic_recipe_sha256"] = config["diagnostic_recipe_sha256"]
    plan["raw_evidence_budget"] = config["raw_evidence_budget"]
    plan["offline_numerical_replay_argv"] = [server[0], args.runtime_tools_dir + "/raw214.py", "--proof", args.runtime_output_dir + "/target-record/worker-pid<actual>/raw-proof214", "--recording-config", runtime_config, "--trajectory", args.runtime_output_dir + "/target-record/worker-pid<actual>/trajectory214.ndjson.gz", "--output", args.runtime_output_dir + "/independent-raw-attention214.json"]
    plan["offline_review_requires_target_model_stopped_and_owned_cleanup_passed"] = True
    plan["online_CPU_attention_oracle"] = False
    plan["raw_record_terminal_is_numerical_proof"] = False
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for name, value in (("recording-config214.json", config), ("baseline-server-argv214.json", baseline), ("runtime-plan214.json", plan), ("source-AST-API-checks214.json", ast_api_check(args.source_root))):
        (args.output_dir / name).write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__": main()
