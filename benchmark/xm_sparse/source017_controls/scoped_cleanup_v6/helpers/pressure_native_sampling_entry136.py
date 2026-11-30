"""Explicit external entry for source017 native pressure benchmarking.

Usage: this.py --xm-source-root ... --xm-input-json ... --xm-input-sha256 ...
 --xm-request-slots R --xm-native-trace-dir ... --xm-numeric-output-dir ...
 [--xm-reference-json ...] -- <unchanged native benchmark CLI options>
No server/model is launched here; the reviewed owner controls that process.
"""

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import pressure_stream_sampling135 as N
import source017_sampling_api112 as SAMPLING_API

BENCH_SHA = "bc9516dae79482b897bf9c0477a14034e9dc7952106d5514f223d0c009f16140"
MARKER = {
    "source_commit": "3ca21f0089b30e13b254491f2b086f073ad11f10",
    "source_archive_sha256": "0398ab41b5220aa08fc083a3668541483bd967638270cea31e06cd45a9368e84",
    "provenance": "git_archive",
}


def fixed_inputs(path, expected_sha, contract):
    N.require(N.identity(path)["sha256"] == expected_sha, "Frozen input file SHA differs")
    source = json.loads(Path(path).read_text())
    N.require(source.get("kind") == "mpu_frozen_token_ids" and source.get("input_len") == contract.input_len, "Frozen input bucket differs")
    rows = source.get("rows")
    N.require(isinstance(rows, list) and len(rows) >= contract.request_slots_R, "Missing frozen first-R rows")
    prompts = [row["input_ids"] for row in rows[:contract.request_slots_R]]
    for prompt in prompts:
        N.expected_body(prompt, contract)
    return prompts


def wait_idle(directory, rids, timeout=120):
    N.require(rids and all(isinstance(rid, str) and rid for rid in rids) and len(set(rids)) == len(rids), "Native pressure cannot bind idle without complete unique request IDs")
    deadline = time.monotonic() + timeout
    last = None
    while True:
        files = list(Path(directory).glob("forward-*.jsonl"))
        try:
            N.require(len(files) == 1, "Single-compute native pressure requires one rank trace")
            return N.native_idle_receipt(files[0], rids)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            last = error
        if time.monotonic() >= deadline:
            raise ValueError(f"Native pressure did not become request-bound idle: {last}")
        time.sleep(0.1)


def load_bench(root):
    root = Path(root).resolve()
    N.require(json.loads((root / ".mpu-source.json").read_text()) == MARKER, "Source017 marker differs")
    path = root / "python/sglang/bench_serving.py"
    N.require(N.identity(path)["sha256"] == BENCH_SHA, "Frozen native benchmark bytes differ")
    sys.path.insert(0, str(root / "python"))
    spec = importlib.util.spec_from_file_location("xm_pressure_native_bench034", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, path


def validate_native_args(args, options, contract):
    N.require(args.backend in ("sglang", "sglang-native") and args.dataset_name == "frozen-ids", "Require native frozen-IDs pressure backend")
    N.require(Path(args.dataset_path).resolve() == options.xm_input_json.resolve() and args.frozen_ids_sha256 == options.xm_input_sha256, "Native frozen input identity differs")
    N.require(args.num_prompts == args.max_concurrency == contract.request_slots_R, "Pressure requires N=C=R; actual batch remains observed")
    N.require(args.random_input_len == contract.input_len and args.random_output_len == contract.output_len and args.random_range_ratio == 1, "Pressure context/output shape differs")
    N.require(math.isinf(args.request_rate) and args.request_rate > 0 and args.tokenize_prompt, "Pressure requires one immediate frozen burst")
    N.require(not args.disable_stream and not args.disable_ignore_eos and not getattr(args, "fake_prefill", False), "Require real streaming full-length NoPD pressure")
    N.require(args.output_file and not Path(args.output_file).exists(), "Native output must be a new file")
    extras = json.loads(args.extra_request_body) if getattr(args, "extra_request_body", None) else {}
    N.require(set(extras) <= {"sampling_params"}, "Unreviewed pressure request body extras")
    args.extra_request_body = json.dumps({"sampling_params": {"temperature": 0.0, "max_new_tokens": contract.output_len, "ignore_eos": True, "sampling_seed": contract.seed}})
    args.seed = contract.seed
    args.warmup_requests = 0
    args.return_logprob = True
    args.return_routed_experts = False
    args.output_details = True
    args.logprob_start_len = -1
    args.top_logprobs_num = 0
    args.token_ids_logprob = None
    return args


def probe_server_stream_mode(info):
    N.require(isinstance(info, dict) and info.get("incremental_streaming_output") is False, "Actual server must expose incremental_streaming_output=false; incremental output is not covered")
    return {"status": "passed_actual_cumulative_stream_mode", "incremental_streaming_output": False, "mode_source": "Fresh native /server_info response from frozen source017", "scope": "Only cumulative native SSE is supported; incremental output is explicitly rejected"}


def run_and_capture_terminal(collector, bench, args, original_run, native_trace_dir):
    """Keep rejected/no-RID raw evidence when successful native idle is absent."""
    idle_failure = None
    try:
        with collector.install(bench):
            result = original_run(args)
        try:
            idle = wait_idle(native_trace_dir, [r.request_id for r in collector.requests])
        except (ValueError, OSError, json.JSONDecodeError) as error:
            idle_failure = error
            raise
        capture, record = collector.flush_after_native_idle(idle, native_output_path=args.output_file)
        N.require(capture["status"] == "passed_complete_capture", capture["failure"])
        return result, capture, record
    except BaseException as error:
        collector.save_failed_capture_after_native_attempt(native_attempt_closed=True, failure=type(error).__name__+': '+str(error), idle_failure=idle_failure, native_output_path=getattr(args, "output_file", None))
        raise


def main():
    N.require("--" in sys.argv, "Separate explicit XM options from native benchmark argv with --")
    split = sys.argv.index("--")
    parser = argparse.ArgumentParser()
    parser.add_argument("--xm-source-root", type=Path, required=True)
    parser.add_argument("--xm-model-config", type=Path, required=True)
    parser.add_argument("--xm-input-json", type=Path, required=True)
    parser.add_argument("--xm-input-sha256", required=True)
    parser.add_argument("--xm-request-slots", type=int, required=True)
    parser.add_argument("--xm-native-trace-dir", type=Path, required=True)
    parser.add_argument("--xm-numeric-output-dir", type=Path, required=True)
    parser.add_argument("--xm-reference-json", type=Path)
    options = parser.parse_args(sys.argv[1:split])
    native_argv = sys.argv[split+1:]
    contract = N.Contract(options.xm_request_slots)
    N.require(14 <= contract.request_slots_R <= 18, "Reviewed pressure frontier R is14..18; owner authorization remains per point")
    prompts = fixed_inputs(options.xm_input_json, options.xm_input_sha256, contract)
    bench, bench_path = load_bench(options.xm_source_root)
    sampling_API = SAMPLING_API.probe(options.xm_source_root, options.xm_model_config, SAMPLING_API.expected_sampling_params(contract))
    collector = N.Collector(prompts, contract, options.xm_numeric_output_dir, MARKER)
    collector.prepare_before_HTTP()
    sampling_API_path = options.xm_numeric_output_dir / "source017-sampling-API-probe.json"
    N.write_fsync_new(sampling_API_path, sampling_API)
    original_run = bench.run_benchmark

    def run_with_numeric(args):
        args = validate_native_args(args, options, contract)
        base_url = getattr(args, "base_url", None) or f"http://{args.host}:{args.port}"
        response = bench.requests.get(base_url.rstrip("/") + "/server_info", headers=bench.get_auth_headers(), timeout=10)
        N.require(response.status_code == 200, "Actual native server mode query failed")
        info = response.json()
        actual_server_seed = SAMPLING_API.check_actual_server_seed(info)
        mode = {"status": "failed_actual_stream_mode", "observed_incremental_streaming_output": info.get("incremental_streaming_output") if isinstance(info, dict) else None, "response_bytes_sha256": hashlib.sha256(response.content).hexdigest(), "response_bytes": len(response.content), "queried_monotonic_ns": time.monotonic_ns()}
        try:
            mode.update(probe_server_stream_mode(info))
        finally:
            N.write_fsync_new(options.xm_numeric_output_dir / "actual-server-stream-mode.json", mode)
        N.write_fsync_new(options.xm_numeric_output_dir / "external-native-configuration.json", {
            "kind": "explicit_source017_sampling_seed_native_config_rate_infinity_instrumentation_v2", "source_marker": MARKER,
            "benchmark": N.identity(bench_path), "adapter": N.identity(Path(N.__file__)),
            "entrypoint": N.identity(Path(__file__)), "input_source": N.identity(options.xm_input_json),
            "native_output_binding_tool": N.identity(Path(N.NATIVE_BINDING.__file__)),
            "native_config_special_value_contract": N.NATIVE_BINDING.SPECIAL,
            "contract": N.asdict(contract), "native_argv": native_argv,
            "actual_stream_mode": N.identity(options.xm_numeric_output_dir / "actual-server-stream-mode.json"),
            "sampling_params": json.loads(args.extra_request_body)["sampling_params"],
            "source_sampling_API_probe": N.identity(sampling_API_path),
            "seed_scope": SAMPLING_API.SEED_SCOPE,
            "actual_server_global_seed": actual_server_seed,
            "external_changes": {"seed": contract.seed, "return_logprob": True, "logprob_start_len": -1, "output_details": True, "warmup_requests": 0},
            "warmup_scope": "Server initialization/Graph capture precedes this standalone burst; no32-token client warmup is mixed into full512 numeric pressure",
            "timing_scope": "All pressure arms use identical LP and capture instrumentation; separate from earlier text-only O512 performance",
        })
        collector.set_native_configuration(options.xm_numeric_output_dir / "external-native-configuration.json")
        result, capture, capture_identity = run_and_capture_terminal(collector, bench, args, original_run, options.xm_native_trace_dir)
        timings = [N.frame_timing(r, contract, expected_prompt=prompts[index], native_output_binding=capture["native_output_binding"]) for index, r in enumerate(capture["requests"])]
        N.write_fsync_new(options.xm_numeric_output_dir / "HTTP-numeric-frame-timing.json", {"status": "passed_actual_HTTP_capture_timing", "capture": capture_identity, "requests": timings, "throughput_scope": "Use unmodified native benchmark JSON for all-request duration,total input/output throughput and native aggregate latency. This file supplies exact client token-arrival eligibility; no prefill subtraction is performed."})
        if options.xm_reference_json is not None:
            reference = json.loads(options.xm_reference_json.read_text())
            N.require(reference.get("source_marker") == MARKER and reference.get("arm") == "baseline" and reference.get("request_slots_R") == contract.request_slots_R, "Full-cohort original-FI reference identity differs")
            proof = {"status": "failed_full_output_numeric_reference", "capture": capture_identity, "reference": N.identity(options.xm_reference_json)}
            try:
                proof.update(N.compare_reference(capture, reference["input_ids"], reference["responses"]))
            except ValueError as error:
                proof["failure"] = str(error)
                N.write_fsync_new(options.xm_numeric_output_dir / "full512-reference-comparison.json", proof)
                raise
            N.write_fsync_new(options.xm_numeric_output_dir / "full512-reference-comparison.json", proof)
        return result

    bench.run_benchmark = run_with_numeric
    tree = ast.parse(bench_path.read_text())
    main_blocks = [node for node in tree.body if isinstance(node, ast.If) and ast.unparse(node.test) == "__name__ == '__main__'"]
    N.require(len(main_blocks) == 1, "Frozen native CLI main block differs")
    old_argv = sys.argv
    sys.argv = [str(bench_path), *native_argv]
    try:
        exec(compile(ast.Module(body=main_blocks[0].body, type_ignores=[]), str(bench_path), "exec"), bench.__dict__)
    finally:
        sys.argv = old_argv
        bench.run_benchmark = original_run


if __name__ == "__main__":
    main()
