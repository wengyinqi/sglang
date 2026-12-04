"""Independent, source-bound B4 memory capture; default only writes a plan."""

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

from phase1_campaign import ARMS, CORE_FINGERPRINT, ROOT, load, source_binding


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def make_plan(options):
    profile = load(
        Path(__file__).with_name("profile_decode.py"), "phase1_memory_profile_adapter"
    )
    analysis = load(Path(__file__).with_name("analyze.py"), "phase1_memory_analysis")
    proof = analysis.read(options.correctness_campaign)
    require(
        proof.get("status") == "success"
        and proof.get("phase") == "correctness"
        and proof.get("source_fingerprint") == CORE_FINGERPRINT,
        "Require the actual passed current-core correctness campaign",
    )
    observed = profile.CAMPAIGN.source_fingerprint()
    binding = source_binding(observed, execute=options.execute)
    cases = [case for case in proof["cases"] if case["arm"] == options.arm]
    require(
        len(cases) == 1 and cases[0].get("status") == "success",
        "Memory diagnostic arm lacks completed model correctness",
    )
    case = cases[0]
    native_path = (
        options.native_correctness
        or Path(case["stage_path"]).parent / "evidence/manifest.json"
    )
    if not native_path.is_file():
        native_path = (
            options.correctness_campaign.parent / case["id"] / "evidence/manifest.json"
        )
    native = analysis.read(native_path)
    require(
        native.get("stage") == case["stage"],
        "Raw native correctness used another arm recipe",
    )
    if options.execute:
        profile.receipt(options.correctness_campaign, options.arm, 16384)
    require(
        options.variant == "cpu" or options.arm == "baseline",
        "HBM Quest and Dense diagnostics use the baseline arm",
    )
    stage = copy.deepcopy(case["stage"])
    variant = options.variant
    if variant == "dense":
        # Dense has no Quest coordinator. Its observed B4 stability gate is
        # provided by the memory observer rather than the Quest decode hold.
        stage.pop("server_options", None)
        stage.get("xm_adaptation", {}).pop("cohort_protocol", None)
        stage["variants"]["hbm"] = {
            "server_args": ["--attention-backend", "flashinfer"],
            "hisparse_config": {},
        }
        variant = "hbm"
    stage_path = options.output_dir / "stage.json"
    native_arguments = profile.native_args(
        native,
        stage_path,
        options.output_dir / "unused-native",
        input_len=16384,
        batch=4,
        output_len=options.output_len,
    )
    if getattr(options, "workload", None):
        workload_identity = analysis.identity(options.workload)
        require(
            all(
                workload_identity[key] == proof["workload_identity"][key]
                for key in ("sha256", "bytes")
            ),
            "Diagnostic workload override differs from proven frozen workload bytes",
        )
        native_arguments[native_arguments.index("--workload") + 1] = str(
            options.workload
        )
    stage_tool = profile.PROFILE.STAGE
    # Parse the source-proven native settings without starting a server.
    write(stage_path, stage)
    parsed_stage, args = stage_tool.parse_args(native_arguments)
    args.port, args.num_prompts, args.warmup_requests, args.repeats = (
        options.port,
        4,
        0,
        1,
    )
    server_command = stage_tool.server_command(
        parsed_stage, args, variant, 16384, 2 if variant == "cpu" else None
    )
    require(
        server_command[1:3] == ["-m", "sglang.launch_server"],
        "Unexpected source server entrypoint",
    )
    wrapper = ROOT / "benchmark/xm_sparse/memory_server.py"
    server_command = [server_command[0], str(wrapper), *server_command[3:]]
    config_path = options.output_dir / "memory-config.json"
    config = {
        "schema_version": 1,
        "output_dir": str(options.output_dir / "memory-hooks"),
        "arm": options.arm,
        "variant": options.variant,
        "batch_size": 4,
        "stable_steps": 16,
        "decode_samples": 4,
        "input_tokens": 16384,
        "model": args.model,
        "revision": args.revision,
        "physical_compute_slots": args.max_total_tokens,
        "output_tokens": options.output_len,
        "cohort_decode_hold": options.variant != "dense",
        "model_core_fingerprint": observed,
        "planning_source_binding": binding,
        "correctness_receipt": analysis.identity(options.correctness_campaign),
        "native_correctness_receipt": analysis.identity(native_path),
        "workload_identity": proof["workload_identity"],
        "formal_performance_sample": False,
    }
    benchmark_command = profile.PROFILE.COMMON.benchmark_command(
        args, 16384, 4, 0, options.output_dir / "requests.jsonl"
    )
    return (
        {
            "status": "planned",
            "server_command": server_command,
            "benchmark_command": benchmark_command,
            "config": config,
            "config_path": str(config_path),
            "source_fingerprint": observed,
            "native_correctness_path": str(native_path),
            "arm": options.arm,
            "variant": options.variant,
            "output_tokens": options.output_len,
            "formal_performance_sample": False,
        },
        args,
        profile.PROFILE.COMMON,
    )


def execute(plan, args, common, output):
    require(sys.platform == "linux", "Independent memory execution requires Linux CUDA")
    process = None
    with (output / "memory-server.log").open("w", encoding="utf-8") as log:
        try:
            process = common.start_server(
                args,
                plan["server_command"],
                log,
                env_updates={"SGLANG_PHASE1_MEMORY_CONFIG": plan["config_path"]},
            )
            common.wait_ready(process, args.port, args.startup_timeout)
            subprocess.run(
                plan["benchmark_command"],
                cwd=ROOT,
                env=common.subprocess_env(),
                check=True,
                timeout=args.benchmark_timeout,
            )
            results = [
                json.loads(line)
                for line in (output / "requests.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            require(
                len(results) == 1,
                "Expected one complete memory diagnostic request cohort",
            )
            common.check_result(results[0], 4, 16384, plan["output_tokens"])
            info = common.request_json(args.port, "get_server_info")
            write(output / "server-info.json", info)
            current = load(
                Path(__file__).with_name("campaign.py"), "phase1_memory_post_source"
            ).source_fingerprint()
            require(
                current == plan["source_fingerprint"] == CORE_FINGERPRINT,
                "Actual model core changed during independent memory capture",
            )
            plan["source_fingerprint_after"] = current
            plan["status"] = "captured_pending_memory_review"
        finally:
            if process is not None and process.poll() is None:
                common.stop_server(process)
            write(output / "memory-capture.json", plan)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--correctness-campaign", type=Path, required=True)
    parser.add_argument("--native-correctness", type=Path)
    parser.add_argument("--workload", type=Path)
    parser.add_argument("--arm", choices=tuple(ARMS.values()), default="baseline")
    parser.add_argument("--variant", choices=("cpu", "hbm", "dense"), default="cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--output-len", type=int, default=64)
    parser.add_argument("--port", type=int, default=31001)
    parser.add_argument("--execute", action="store_true")
    options = parser.parse_args(argv)
    require(
        options.output_len >= 32,
        "Short memory capture needs at least 32 output tokens for the actual 16-step stable gate",
    )
    options.output_dir = options.output_dir.resolve()
    options.output_dir.mkdir(parents=True, exist_ok=False)
    plan, args, common = make_plan(options)
    write(options.output_dir / "memory-config.json", plan["config"])
    write(options.output_dir / "memory-capture.json", plan)
    if options.execute:
        execute(plan, args, common, options.output_dir)
    print(
        json.dumps(
            {"status": plan["status"], "arm": plan["arm"], "variant": plan["variant"]}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
