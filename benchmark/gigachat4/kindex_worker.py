"""Adapt accepted Giga gates to fixed state capacity and benchmark launcher."""

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location("giga_index_worker_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def launch_command(command, capacity):
    if command[:3] != [sys.executable, "-m", "sglang.launch_server"]:
        raise ValueError("Unexpected shared server launcher")
    result = command.copy()
    result[2] = "benchmark.gigachat4.kindex_server"
    for flag in ("--max-running-requests", "--cuda-graph-max-bs-decode"):
        if result.count(flag) != 1:
            raise ValueError("Expected one managed " + flag)
        result[result.index(flag) + 1] = str(capacity)
    result += ["--max-mamba-cache-size", str(capacity)]
    return result


def adapt(module, control):
    seen = set()

    def visit(value):
        if not isinstance(value, ModuleType) or id(value) in seen:
            return
        seen.add(id(value))
        if value.__file__ and Path(value.__file__).name == "stage.py":
            original = value.server_command

            def server(stage, *args, **kwargs):
                return launch_command(
                    original(stage, *args, **kwargs), control.request_capacity
                )

            value.server_command = server
        if value.__file__ and Path(value.__file__).name == "common.py":
            original_start = value.start_server

            def start(args, command, log, *, trace_dir=None, env_updates=None):
                env = dict(env_updates or {})
                env.update(
                    SGLANG_GIGA_KINDEX_COHORT_HOLD=str(control.cohort_hold),
                    SGLANG_GIGA_KINDEX_REQUEST_CAPACITY=str(control.request_capacity),
                )
                if control.owner_capture:
                    env["SGLANG_GIGA_KINDEX_OWNER_CAPTURE"] = "1"
                if trace_dir:
                    env["SGLANG_GIGA_KINDEX_RECEIPT_DIR"] = str(trace_dir)
                if control.task == "memory":
                    env["SGLANG_EXPERIMENT_MEMORY_DIR"] = str(
                        Path(args.output_dir) / "memory"
                    )
                    env["SGLANG_EXPERIMENT_MEMORY_CONTEXT"] = json.dumps(
                        {"family": "gigachat4", "arm": control.arm}
                    )
                return original_start(
                    args, command, log, trace_dir=trace_dir, env_updates=env
                )

            value.start_server = start
        for child in list(vars(value).values()):
            if isinstance(child, ModuleType) and getattr(child, "__file__", None):
                if "benchmark" in Path(child.__file__).parts:
                    visit(child)

    visit(module)
    if control.task == "profile":
        original_plan = module.plan

        def plan(*args, **kwargs):
            report = original_plan(*args, **kwargs)
            command = report["server_command"]
            position = command.index("-c") + 1
            command[position] = command[position].replace(
                "sglang.launch_server", "benchmark.gigachat4.kindex_server"
            )
            return report

        module.plan = plan


def parse_args(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--task",
        choices=("real-correctness", "lifecycle", "performance", "profile", "memory"),
        required=True,
    )
    parser.add_argument("--request-capacity", type=int, default=32)
    parser.add_argument("--cohort-hold", type=int, choices=(0, 1), default=0)
    parser.add_argument("--model-manifest", type=Path)
    parser.add_argument("--owner-capture", action="store_true")
    control, forwarded = parser.parse_known_args(argv)
    if control.request_capacity != 32:
        raise ValueError("Index experiment fixes server/state capacity at32")
    if control.task in {"real-correctness", "lifecycle"} and control.cohort_hold:
        raise ValueError("Correctness/lifecycle use ordinary serving admission")
    return control, forwarded


def main(argv=None):
    control, forwarded = parse_args(argv)
    paths = {
        "real-correctness": HERE / "real_workload_correctness.py",
        "lifecycle": HERE.parent / "mpu_stages/correctness.py",
        "performance": HERE.parent / "mpu_stages/run.py",
        "profile": HERE.parent / "mpu_stages/profile_decode.py",
        "memory": HERE / "kindex_memory.py",
    }
    module = load(control.task.replace("-", "_"), paths[control.task])
    stage_path = Path(forwarded[forwarded.index("--stage") + 1])
    stage = json.loads(stage_path.read_text(encoding="utf-8"))
    control.arm = (
        stage["id"].removeprefix("gigachat4-kindex-").removesuffix("-1gpu-0mpu")
    )
    adapt(module, control)
    if "--execute" in forwarded:
        gate = load("gate_identity", HERE / "real_workload_correctness.py")
        if control.task == "lifecycle":
            gate.register_target_config()
        elif control.task == "profile":
            from sglang.srt.environ import redirect_third_party_caches

            # Lifecycle imports SGLang during config registration; resolve the
            # same cache defaults before profiling records and inherits them.
            redirect_third_party_caches()
        # Profile arguments have their own parser; identity uses its common subset.
        excluded = {
            "--acceptance",
            "--profile-steps",
            "--profile-stable-steps",
            "--profile-batch-size",
            "--profile-concurrency",
        }
        cleaned, i = [], 0
        while i < len(forwarded):
            if forwarded[i] == "--calibration-mode":
                i += 1
            elif forwarded[i] in excluded:
                i += 2
            else:
                cleaned.append(forwarded[i])
                i += 1
        identity_stage, identity_args = gate.RUN.STAGE.parse_args(cleaned)
        current = gate.verify_target_model(
            identity_stage, identity_args, control.model_manifest
        )
    else:
        current = None
    if control.task == "real-correctness" and control.model_manifest:
        forwarded += ["--model-manifest", str(control.model_manifest)]
    sys.argv = [str(paths[control.task]), *forwarded]
    if control.task in {"real-correctness", "profile", "memory"}:
        result = module.main(forwarded)
    else:
        result = module.main()
    output = Path(forwarded[forwarded.index("--output-dir") + 1])
    if output.is_dir():
        record = {
            "schema_version": 1,
            "task": control.task,
            "arm": control.arm,
            "request_capacity": control.request_capacity,
            "state_slots": 33,
            "cohort_hold": bool(control.cohort_hold),
            "identity": current,
            "worker_sha256": load("campaign", HERE / "kindex_campaign.py").CHECK.sha(
                Path(__file__)
            ),
            "status": "planned"
            if current is None
            else "passed"
            if result in (None, 0)
            else "failed",
        }
        (output / "kindex-worker.json").write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
    return result


if __name__ == "__main__":
    raise SystemExit(main())
