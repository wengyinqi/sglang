"""Source-bound resident/on-demand/lookahead GigaChat4 index experiments."""

import argparse
import hashlib
import importlib.util
import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARMS = ("resident", "on-demand", "lookahead")
XM_ARMS = ARMS + tuple("fused-" + arm for arm in ARMS)
FUSION_ARMS = ("resident", "fused-resident")
FUSION_KEY = "xm_fused_retrieval_attention"
INDEX_KEYS = {
    "index_cache_transfer_backend",
    "index_cache_prefetch_mode",
    "index_cache_protect",
    "index_cache_segment_bytes",
    "index_cache_queue_depth",
}


def load(name, path=None):
    spec = importlib.util.spec_from_file_location(
        "giga_index_" + name, path or HERE / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN = load("shared_run", HERE.parent / "mpu_stages/run.py")
CHECK = RUN.load("checkpoint")
WORKLOAD = RUN.load("workload")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def identity(path):
    path = Path(path)
    return {"sha256": CHECK.sha(path), "bytes": path.stat().st_size}


def tool_identity():
    files = {}
    for path in sorted(HERE.iterdir()):
        if path.is_file() and path.suffix in {".py", ".json", ".sh"}:
            files[path.name] = identity(path)
    digest = hashlib.sha256()
    for name, value in sorted(files.items()):
        digest.update(name.encode() + b"\0" + bytes.fromhex(value["sha256"]))
    return {"sha256": digest.hexdigest(), "files": files}


def recipe(arm, *, ratio=2, segment=1048576, queue_depth=8):
    if arm not in XM_ARMS or type(ratio) is not int or ratio <= 0:
        raise ValueError("Invalid Giga index arm or backing ratio")
    if (
        type(segment) is not int
        or not 0 < segment <= 0x7FFFFFFF
        or type(queue_depth) is not int
        or not 2 <= queue_depth <= 1024
    ):
        raise ValueError("Invalid native segment/queue geometry")
    stage = read(HERE / "stage.json")
    stage["id"] = "gigachat4-kindex-" + arm + "-1gpu-0mpu"
    config = stage["variants"]["cpu"]["hisparse_config"]
    for key in INDEX_KEYS:
        config.pop(key, None)
    mode = arm.removeprefix("fused-")
    if mode != arm:
        config[FUSION_KEY] = True
    config["host_to_device_ratio"] = ratio
    if mode != "resident":
        config.update(
            index_cache_transfer_backend="gpu_commands",
            index_cache_prefetch_mode="on_demand"
            if mode == "on-demand"
            else "lookahead",
            index_cache_protect=False,
            index_cache_segment_bytes=segment,
            index_cache_queue_depth=queue_depth,
        )
    stage["defaults"].update(capacity_ratios=[ratio], cpu_capacity_ratio=ratio)
    return stage


def schedule(repeats, seed, arms=ARMS):
    if type(repeats) is not int or repeats < 3:
        raise ValueError("Timing requires at least three paired repeats")
    initial = list(arms)
    random.Random(seed).shuffle(initial)
    return [
        {
            "id": f"paired-r{repeat}",
            "repeat": repeat,
            "arm_order": initial[repeat % len(initial) :]
            + initial[: repeat % len(initial)],
            "status": "planned",
            "cases": [],
        }
        for repeat in range(repeats)
    ]


def forwarded(
    args, stage, output, *, length, count, concurrency, output_len, repeats=1, ratio=2
):
    values = [
        "--stage",
        str(stage),
        "--model",
        args.model,
        "--workload",
        str(args.workload),
        "--output-dir",
        str(output),
        "--input-lens",
        str(length),
        "--num-prompts",
        str(count),
        "--concurrencies",
        str(concurrency),
        "--output-len",
        str(output_len),
        "--repeats",
        str(repeats),
        "--capacity-ratios",
        str(ratio),
        "--cpu-capacity-ratio",
        str(ratio),
        "--max-total-tokens",
        str(args.physical_slots),
        "--port",
        str(args.port),
        "--chunked-prefill-size",
        "2048",
        "--prefill-max-requests",
        "1",
        "--mem-fraction-static",
        "0.8",
        "--seed",
        str(args.seed),
    ]
    if args.model_manifest:
        values += ["--model-manifest", str(args.model_manifest)]
    if args.revision:
        values += ["--revision", args.revision]
    return values


def worker_command(
    args,
    task,
    stage,
    output,
    *,
    length=16384,
    count=4,
    concurrency=4,
    output_len=512,
    repeats=1,
    ratio=2,
    cohort=False,
    extra=(),
):
    return [
        sys.executable,
        str(HERE / "kindex_worker.py"),
        "--task",
        task,
        "--request-capacity",
        str(args.request_capacity),
        "--cohort-hold",
        "1" if cohort else "0",
        *extra,
        *forwarded(
            args,
            stage,
            output,
            length=length,
            count=count,
            concurrency=concurrency,
            output_len=output_len,
            repeats=repeats,
            ratio=ratio,
        ),
    ]


def make_plan(args, *, arms=None):
    workload = WORKLOAD.load_manifest(args.workload, lengths=[16384, 32768], count=32)
    if args.request_capacity != 32:
        raise ValueError("The comparison fixes server request/state capacity at32")
    if args.physical_slots < 131072:
        raise ValueError("Correctness requires at least131072 requested slots")
    root = args.output_dir
    arms = (
        tuple(arms)
        if arms is not None
        else (
            FUSION_ARMS
            if getattr(args, "fusion_pair", False)
            else XM_ARMS
            if getattr(args, "xm", False)
            else ARMS
        )
    )
    if len(set(arms)) != len(arms) or not arms or not set(arms) <= set(XM_ARMS):
        raise ValueError("Invalid experiment arms")
    batch = getattr(args, "formal_batch", 4)
    stages = {arm: root / "recipes" / (arm + ".json") for arm in arms}
    correctness = []
    for arm in arms:
        for task in ("real-correctness", "lifecycle"):
            out = root / "correctness" / arm / task
            command = worker_command(
                args,
                task,
                stages[arm],
                out,
                length=32768,
                count=4,
                concurrency=2,
                output_len=80,
                repeats=3,
                extra=[
                    "--include-hbm",
                    *(["--lifecycle"] if task == "lifecycle" else []),
                ],
            )
            # Both buckets and both concurrency shapes are explicitly exercised.
            position = command.index("--input-lens")
            command[position + 1 : position + 2] = ["16384", "32768"]
            position = command.index("--concurrencies")
            command[position + 1 : position + 2] = ["1", "2"]
            correctness.append(
                {
                    "id": arm + "-" + task,
                    "arm": arm,
                    "task": task,
                    "output": str(out),
                    "command": command,
                    "status": "planned",
                }
            )
    blocks = schedule(args.repeats, args.seed, arms)
    for block in blocks:
        for arm in block["arm_order"]:
            out = root / "performance" / block["id"] / arm
            block["cases"].append(
                {
                    "id": block["id"] + "-" + arm,
                    "arm": arm,
                    "repeat": block["repeat"],
                    "output": str(out),
                    "status": "planned",
                    "command": worker_command(
                        args,
                        "performance",
                        stages[arm],
                        out,
                        concurrency=batch,
                        count=batch,
                        cohort=True,
                    ),
                }
            )
    diagnostics = []
    for arm in arms:
        for task in ("memory", "profile"):
            out = root / "diagnostics" / arm / task
            extra = []
            if task == "profile":
                extra = [
                    "--profile-steps",
                    "96",
                    "--profile-stable-steps",
                    "16",
                    "--profile-batch-size",
                    str(batch),
                    "--profile-concurrency",
                    str(batch),
                    "--acceptance",
                    str(root / "correctness" / arm / "profile-acceptance.json"),
                ]
            diagnostics.append(
                {
                    "id": arm + "-" + task,
                    "arm": arm,
                    "task": task,
                    "output": str(out),
                    "status": "planned",
                    "command": worker_command(
                        args,
                        task,
                        stages[arm],
                        out,
                        concurrency=batch,
                        count=batch,
                        output_len=256,
                        cohort=True,
                        extra=extra,
                    ),
                }
            )
    return {
        "schema_version": 1,
        "kind": "gigachat4_trained_kindex_campaign",
        "arms": list(arms),
        "status": "planned",
        "source": CHECK.source_fingerprint(REPO),
        "tools": tool_identity(),
        "workload": workload,
        "workload_identity": identity(args.workload),
        "settings": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "recipes": {
            arm: {"path": str(stages[arm]), "stage": recipe(arm)} for arm in arms
        },
        "correctness": correctness,
        "paired_blocks": blocks,
        "diagnostics": diagnostics,
        "capacity_contract": {
            "ratio": 8,
            "input_len": 32768,
            "output_len": 512,
            "num_documents": 32,
            "request_capacity": 32,
            "state_slots": 33,
            "client_concurrencies": [8, 16, 24],
            "repeats": 3,
            "calibration_points": 3 * len(arms),
            "target_points": 9 * len(arms),
            "initial_named_budget_proposal_bytes": 3 * 2**30,
            "selection": "actual owner calibration before budget selection",
            "cohort_hold": False,
        },
        "metric_contract": {
            "same_batch": batch,
            "same_documents": batch,
            "output_len": 512,
            "first_token_sse_unchanged": True,
            "profile_is_separate": True,
            "named_budget_includes_gdn_and_native_once": True,
        },
    }


def run_case(case, root):
    command = [*case["command"], "--execute"]
    log = root / (case["id"] + "-driver.log")
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.run(
            command, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT
        )
    case.update(
        status="success" if process.returncode == 0 else "failed",
        returncode=process.returncode,
    )
    if process.returncode:
        raise RuntimeError("Failed Giga index case " + case["id"])
    directory = Path(case["output"])
    case["receipt"] = CHECK.seal(directory)
    case["log_identity"] = identity(log)


def execute(args, manifest, path):
    if sys.platform != "linux":
        raise RuntimeError("Execution requires Linux CUDA")
    if (
        CHECK.source_fingerprint(REPO) != manifest["source"]
        or tool_identity() != manifest["tools"]
    ):
        raise ValueError("Source/tools changed after planning")
    with CHECK.exclusive(args.output_dir):
        manifest["status"] = "running"
        for case in manifest["correctness"]:
            run_case(case, args.output_dir)
            RUN.COMMON.write_manifest(path, manifest)
        load("kindex_review").review_correctness(manifest, write_acceptance=True)
        for block in manifest["paired_blocks"]:
            block["status"] = "running"
            for case in block["cases"]:
                run_case(case, args.output_dir)
                RUN.COMMON.write_manifest(path, manifest)
            block["status"] = "success"
            RUN.COMMON.write_manifest(path, manifest)
        for case in manifest["diagnostics"]:
            run_case(case, args.output_dir)
            RUN.COMMON.write_manifest(path, manifest)
        manifest["status"] = "success"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-manifest", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--request-capacity", type=int, default=32)
    parser.add_argument("--physical-slots", type=int, default=131072)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--port", type=int, default=31011)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--xm", action="store_true", help="Cross fusion with all three index paths"
    )
    modes.add_argument(
        "--fusion-pair",
        action="store_true",
        help="Compare fusion with resident index on both sides",
    )
    parser.add_argument("--formal-batch", type=int, choices=(1, 4), default=4)
    parser.add_argument("--execute", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    manifest = make_plan(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "recipes").mkdir()
    for item in manifest["recipes"].values():
        RUN.COMMON.write_manifest(Path(item["path"]), item["stage"])
    path = args.output_dir / "campaign.json"
    RUN.COMMON.write_manifest(path, manifest)
    if args.execute:
        try:
            execute(args, manifest, path)
        except (Exception, KeyboardInterrupt) as error:
            manifest.update(
                status="failed", error=str(error), error_type=type(error).__name__
            )
        finally:
            RUN.COMMON.write_manifest(path, manifest)
    print(path)
    return int(manifest["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
