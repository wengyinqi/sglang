"""Calibrate actual cache owners and compare throughput at a fixed HBM budget."""

import argparse
import copy
import importlib.util
import json
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name):
    spec = importlib.util.spec_from_file_location(
        "giga_index_capacity_" + name, HERE / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CAMPAIGN, MEMORY = load("kindex_campaign"), load("kindex_memory")
RUN, CHECK, read = CAMPAIGN.RUN, CAMPAIGN.CHECK, CAMPAIGN.read
CONCURRENCIES, PHYSICAL = (8, 16, 24), (65536, 98304, 131072)
XM_CAPACITY_PROTOCOL = "xm-c24"
XM_CAPACITY_ARMS = ("resident", "lookahead", "fused-resident", "fused-lookahead")
TARGET_REPEATS = 3
BACKENDS = {"attention_backend_owned", "decode_attention_backend_owned"}
EXCLUDED = {"model_weights", "model_buffers", "graph_live_owned"}


def capacity_matrix(manifest):
    protocol = manifest.get("capacity_protocol")
    if protocol is None:
        arms, concurrencies = CAMPAIGN.ARMS, CONCURRENCIES
    elif protocol == XM_CAPACITY_PROTOCOL:
        arms, concurrencies = XM_CAPACITY_ARMS, (24,)
        if "arms" not in manifest:
            raise ValueError("XM capacity manifest must identify its arms")
    else:
        raise ValueError(f"Unknown capacity protocol: {protocol}")
    if tuple(manifest.get("arms", arms)) != arms:
        raise ValueError("Capacity manifest arms differ from the protocol")
    return arms, concurrencies


def require_matrix(cases, fields, expected, label):
    observed = [tuple(case[field] for field in fields) for case in cases]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError(f"{label} do not match the complete capacity matrix")


def split_budget(snapshot):
    cache, backend = 0, 0
    for storage in snapshot["storages"]:
        if str(storage["device"]).split(":")[0] != "cuda":
            continue
        components = set(storage["components"]) - EXCLUDED
        if not components:
            continue
        if components <= BACKENDS:
            backend += storage["storage_bytes"]
        else:
            cache += storage["storage_bytes"]
    external = MEMORY.named_budget(snapshot)["native_external_bytes"]
    return {
        "cache_bytes": cache,
        "backend_bytes": backend,
        "external_bytes": external,
        "total_bytes": cache + backend + external,
    }


def calibrated_geometry(points, arm, named_budget):
    if len(points) != 3 or {point["client_concurrency"] for point in points} != set(
        CONCURRENCIES
    ):
        raise ValueError("Three actual owner calibrations are required per arm")
    points = sorted(points, key=lambda point: point["physical_compute_slots"])
    a, b, c = points
    if (
        not a["physical_compute_slots"]
        < b["physical_compute_slots"]
        < c["physical_compute_slots"]
    ):
        raise ValueError("Actual physical calibration slots did not increase")
    slope = Fraction(
        c["cache_bytes"] - a["cache_bytes"],
        c["physical_compute_slots"] - a["physical_compute_slots"],
    )
    fixed = Fraction(a["cache_bytes"]) - slope * a["physical_compute_slots"]
    if (
        slope <= 0
        or fixed < 0
        or fixed + slope * b["physical_compute_slots"] != b["cache_bytes"]
    ):
        raise ValueError(
            "Cache owner geometry is not affine; inspect actual shapes before selecting budget"
        )
    index_layers = 8 if arm.removeprefix("fused-") == "resident" else 2
    minimum_cell = 8 * 1152 + index_layers * 132 * 8
    if slope < minimum_cell:
        raise ValueError("Measured owner slope omits main KV or trained index payload")
    backend = max(point["backend_bytes"] for point in points)
    external = max(point["external_bytes"] for point in points)
    if len({point["external_bytes"] for point in points}) != 1:
        raise ValueError("Native fixed allocation changed between geometry points")
    available = Fraction(named_budget) - fixed - backend - external
    slots = int(available // slope) // 64 * 64
    if slots < 32768:
        raise ValueError("Selected budget cannot admit one32K prefill")
    return {
        "arm": arm,
        "cache_bytes_per_physical_slot": {
            "numerator": slope.numerator,
            "denominator": slope.denominator,
        },
        "fixed_cache_bytes": {
            "numerator": fixed.numerator,
            "denominator": fixed.denominator,
        },
        "worst_measured_backend_bytes": backend,
        "fixed_external_native_bytes": external,
        "selected_physical_slots": slots,
        "named_budget_bytes": named_budget,
        "source_geometry": {
            "dsa_layers": 8,
            "main_kv_bytes_per_token_per_layer": 1152,
            "index_gpu_layers": index_layers,
            "index_bytes_per_token_per_layer": 132,
            "backing_ratio": 8,
            "request_capacity": 32,
            "gdn_state_slots": 33,
        },
        "backend_not_fitted_as_physical_slope": True,
        "calibration_points": points,
    }


def memory_point(case):
    CHECK.verify(Path(case["output"]), case["receipt"])
    report = read(Path(case["output"]) / "manifest.json")
    if report.get("status") != "success" or len(report.get("capacity", [])) != 1:
        raise ValueError("Incomplete owner calibration")
    capacity = report["capacity"][0]
    snapshots = MEMORY.snapshots(Path(case["output"]) / "memory")
    initial = [
        row
        for row in snapshots
        if row["context"]["phase"] in {"initialization", "graph_warmup"}
    ]
    idle = [
        row
        for row in snapshots
        if row["context"]["phase"] == "idle" and row["context"].get("measured_workload")
    ]
    if (
        not initial
        or not idle
        or report.get("server_info", {}).get("max_running_requests") != 32
    ):
        raise ValueError("Missing initial/idle owners or final request capacity32")
    initial_split, idle_split = split_budget(initial[-1]), split_budget(idle[-1])
    MEMORY.state_capacity(idle[-1])
    if initial_split["cache_bytes"] != idle_split["cache_bytes"]:
        raise ValueError(
            "Persistent cache owners changed from Graph initialization to idle"
        )
    return {
        "id": case["id"],
        "arm": case["arm"],
        "client_concurrency": case["client_concurrency"],
        "physical_compute_slots": capacity["physical_compute_slots"],
        "cache_bytes": idle_split["cache_bytes"],
        "backend_bytes": max(
            initial_split["backend_bytes"], idle_split["backend_bytes"]
        ),
        "external_bytes": max(
            initial_split["external_bytes"], idle_split["external_bytes"]
        ),
        "initial_snapshot": initial[-1]["context"]["snapshot_id"],
        "idle_snapshot": idle[-1]["context"]["snapshot_id"],
    }


def calibration_plan(args):
    xm = getattr(args, "xm_capacity", False)
    arms = XM_CAPACITY_ARMS if xm else CAMPAIGN.ARMS
    manifest = CAMPAIGN.make_plan(args, arms=arms)
    manifest["kind"] = "gigachat4_index_owner_calibration"
    if xm:
        manifest["capacity_protocol"] = XM_CAPACITY_PROTOCOL
    for arm in arms:
        manifest["recipes"][arm]["stage"] = CAMPAIGN.recipe(arm, ratio=8)
    for case in manifest["correctness"]:
        command = case["command"]
        command[command.index("--capacity-ratios") + 1] = "8"
        command[command.index("--cpu-capacity-ratio") + 1] = "8"
    manifest["paired_blocks"], manifest["diagnostics"] = [], []
    cases = []
    for arm in arms:
        for concurrency, physical in zip(CONCURRENCIES, PHYSICAL):
            point_args = copy.copy(args)
            point_args.physical_slots = physical
            output = args.output_dir / arm / f"c{concurrency}-p{physical}"
            cases.append(
                {
                    "id": f"{arm}-c{concurrency}-p{physical}",
                    "arm": arm,
                    "client_concurrency": concurrency,
                    "requested_physical_slots": physical,
                    "output": str(output),
                    "status": "planned",
                    "command": CAMPAIGN.worker_command(
                        point_args,
                        "memory",
                        Path(manifest["recipes"][arm]["path"]),
                        output,
                        length=32768,
                        count=32,
                        concurrency=concurrency,
                        output_len=512,
                        ratio=8,
                        cohort=False,
                        extra=["--calibration-mode"],
                    ),
                }
            )
    manifest["cases"] = cases
    return manifest


def target_plan(calibration, output, named_budget):
    arms, concurrencies = capacity_matrix(calibration)
    if calibration.get("status") != "success":
        raise ValueError("Target planning requires completed owner calibrations")
    require_matrix(
        calibration["cases"],
        ("arm", "client_concurrency", "requested_physical_slots"),
        {
            (arm, concurrency, physical)
            for arm in arms
            for concurrency, physical in zip(CONCURRENCIES, PHYSICAL)
        },
        "Owner calibrations",
    )
    load("kindex_review").review_correctness(calibration)
    points = [memory_point(case) for case in calibration["cases"]]
    geometries = {
        arm: calibrated_geometry(
            [point for point in points if point["arm"] == arm], arm, named_budget
        )
        for arm in arms
    }
    args = argparse.Namespace(**calibration["settings"])
    args.workload = Path(args.workload)
    args.model_manifest = Path(args.model_manifest) if args.model_manifest else None
    cases = []
    for concurrency in concurrencies:
        for block in CAMPAIGN.schedule(TARGET_REPEATS, args.seed + concurrency, arms):
            for arm in block["arm_order"]:
                args.physical_slots = geometries[arm]["selected_physical_slots"]
                directory = output / f"c{concurrency}" / block["id"] / arm
                cases.append(
                    {
                        "id": f"{arm}-c{concurrency}-r{block['repeat']}",
                        "arm": arm,
                        "client_concurrency": concurrency,
                        "repeat": block["repeat"],
                        "output": str(directory),
                        "status": "planned",
                        "named_budget_bytes": named_budget,
                        "command": CAMPAIGN.worker_command(
                            args,
                            "performance",
                            Path(calibration["recipes"][arm]["path"]),
                            directory,
                            length=32768,
                            count=32,
                            concurrency=concurrency,
                            output_len=512,
                            ratio=8,
                            cohort=False,
                            extra=["--owner-capture"],
                        ),
                    }
                )
    manifest = {
        "schema_version": 1,
        "kind": "gigachat4_index_fixed_budget_capacity",
        "status": "planned",
        "source": calibration["source"],
        "tools": calibration["tools"],
        "workload_identity": calibration["workload_identity"],
        "geometries": geometries,
        "named_budget_bytes": named_budget,
        "request_capacity": 32,
        "state_slots": 33,
        "cases": cases,
        "cohort_hold": False,
    }
    if "capacity_protocol" in calibration:
        manifest.update(
            capacity_protocol=calibration["capacity_protocol"], arms=list(arms)
        )
    return manifest


def owner_points(case):
    result = []
    for path in Path(case["output"]).rglob("kindex-worker-*.jsonl"):
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            if row.get("type") == "index_owner_snapshot":
                MEMORY.state_capacity(row["snapshot"])
                budget = MEMORY.named_budget(row["snapshot"])
                capacity = row.get("capacity")
                if not capacity:
                    raise ValueError(
                        "Target owner snapshot lacks actual physical capacity"
                    )
                result.append(
                    {
                        "phase": row["snapshot"]["context"]["phase"],
                        "physical_compute_slots": capacity["physical_compute_slots"],
                        **budget,
                    }
                )
    if not {"initial", "idle"} <= {point["phase"] for point in result}:
        raise ValueError("Target has no independent initial/idle owner receipts")
    return result


def review_target(campaign):
    arms, concurrencies = capacity_matrix(campaign)
    expected = {
        (arm, concurrency, repeat)
        for arm in arms
        for concurrency in concurrencies
        for repeat in range(TARGET_REPEATS)
    }
    require_matrix(
        campaign["cases"], ("arm", "client_concurrency", "repeat"), expected, "Targets"
    )
    xm = campaign.get("capacity_protocol") == XM_CAPACITY_PROTOCOL
    if set(campaign["geometries"]) != set(arms):
        raise ValueError("Capacity geometries differ from the target arms")
    review = load("kindex_review")
    result = []
    for case in campaign["cases"]:
        if xm:
            worker = review.verify_case(case)
        else:
            CHECK.verify(Path(case["output"]), case["receipt"])
            worker = read(Path(case["output"]) / "kindex-worker.json")
        if (
            worker.get("cohort_hold") is not False
            or worker["identity"]["source"] != campaign["source"]
            or worker["identity"].get("workload_manifest_sha256")
            != campaign["workload_identity"]["sha256"]
        ):
            raise ValueError(
                "Capacity sample changed source or enabled the cohort hold"
            )
        points = owner_points(case)
        actual = max(point["total_bytes"] for point in points)
        slots = campaign["geometries"][case["arm"]]["selected_physical_slots"]
        if (
            any(point["physical_compute_slots"] != slots for point in points)
            or actual > campaign["named_budget_bytes"]
        ):
            raise ValueError(
                "Target actual allocation exceeded or changed the selected budget/slots"
            )
        report = read(Path(case["output"]) / "manifest.json")
        if xm and (
            report.get("status") != "success"
            or len(report["groups"]) != 1
            or len(report["groups"][0]["cases"]) != 1
        ):
            raise ValueError("Expected one complete fixed-budget sample per target")
        group = report["groups"][0]
        sample = group["cases"][0]
        if xm and (
            sample["concurrency"] != case["client_concurrency"]
            or group["input_len"] != 32768
            or group["ratio"] != 8
        ):
            raise ValueError(
                "Fixed-budget sample changed load, context or backing ratio"
            )
        native = review.native_proof(report, case["arm"])
        samples = RUN.ANALYZE.read_jsonl(sample["result_path"])
        if xm and len(samples) != 1:
            raise ValueError("Fixed-budget output was appended or incomplete")
        raw = samples[0]
        RUN.COMMON.check_result(raw, 32, 32768, 512)
        traces = RUN.ANALYZE.load_traces(group["trace_dir"])
        steady = RUN.load("steady_decode").analyze(raw, traces)
        result.append(
            {
                "id": case["id"],
                "arm": case["arm"],
                "client_concurrency": case["client_concurrency"],
                "repeat": case["repeat"],
                "actual_named_budget_bytes": actual,
                "actual_physical_slots": slots,
                "actual_stable_batch_distribution": sorted(
                    {window["actual_batch_size"] for window in steady["windows"]}
                ),
                "complete_request_output_throughput": raw["output_throughput"],
                "mean_ttft_ms": raw["mean_ttft_ms"],
                "mean_tpot_ms": raw["mean_tpot_ms"],
                "stable_decode": steady,
                "owner_boundaries": points,
            }
        )
        if xm:
            strict_tbt = steady["client"]["single_token_arrival_gap_ms"]
            result[-1].update(
                p99_ttft_ms=raw["p99_ttft_ms"],
                p99_tpot_ms=raw["p99_tpot_ms"],
                mean_tbt_ms=strict_tbt["mean"] if strict_tbt else None,
                p99_tbt_ms=strict_tbt["p99"] if strict_tbt else None,
                decode_only_estimate=RUN.ANALYZE.analyze(raw, traces)[
                    "decode_only_estimate"
                ],
                native_transfer=native,
            )
    return {
        "schema_version": 1,
        "status": "passed",
        "calibration_points": len(arms) * len(CONCURRENCIES),
        "target_points": len(expected),
        "points": result,
        "campaign": campaign,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    calibrate = sub.add_parser("calibrate")
    for name in ("model", "workload", "output-dir"):
        calibrate.add_argument(
            "--" + name, required=True, type=str if name == "model" else Path
        )
    calibrate.add_argument("--model-manifest", type=Path)
    calibrate.add_argument("--revision")
    calibrate.add_argument("--port", type=int, default=31011)
    calibrate.add_argument(
        "--xm-capacity",
        action="store_true",
        help="calibrate the four fusion/offload arms for the paired C24 targets",
    )
    calibrate.add_argument("--execute", action="store_true")
    target = sub.add_parser("plan")
    target.add_argument("--calibration", type=Path, required=True)
    target.add_argument("--output-dir", type=Path, required=True)
    target.add_argument("--named-budget-bytes", type=int, default=3 * 2**30)
    target.add_argument("--execute", action="store_true")
    review = sub.add_parser("review")
    review.add_argument("--campaign", type=Path, required=True)
    review.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.mode == "review":
        result = review_target(read(args.campaign))
        result["input_identities"] = [
            {"path": str(args.campaign.resolve()), **CAMPAIGN.identity(args.campaign)}
        ]
        RUN.COMMON.write_manifest(args.output, result)
        return 0
    if args.mode == "calibrate":
        args.request_capacity, args.physical_slots, args.repeats, args.seed = (
            32,
            131072,
            3,
            1729,
        )
        manifest = calibration_plan(args)
    else:
        manifest = target_plan(
            read(args.calibration), args.output_dir, args.named_budget_bytes
        )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.mode == "calibrate":
        (args.output_dir / "recipes").mkdir()
        for recipe in manifest["recipes"].values():
            RUN.COMMON.write_manifest(Path(recipe["path"]), recipe["stage"])
    path = args.output_dir / "campaign.json"
    RUN.COMMON.write_manifest(path, manifest)
    if args.execute:
        try:
            with CHECK.exclusive(args.output_dir):
                for case in manifest.get("correctness", []):
                    CAMPAIGN.run_case(case, args.output_dir)
                    RUN.COMMON.write_manifest(path, manifest)
                for case in manifest["cases"]:
                    CAMPAIGN.run_case(case, args.output_dir)
                    RUN.COMMON.write_manifest(path, manifest)
                manifest["status"] = "success"
        except Exception as error:
            manifest.update(
                status="failed", error=str(error), error_type=type(error).__name__
            )
        finally:
            RUN.COMMON.write_manifest(path, manifest)
    print(path)
    return int(manifest["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
