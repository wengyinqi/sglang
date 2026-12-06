"""Validate four preregistered C24 points at a 3 GiB named HBM owner budget."""

import argparse
import copy
import sys
from collections import Counter
from pathlib import Path

import kindex_campaign as campaign
import kindex_capacity as capacity
import kindex_review as review


RUN, CHECK, read = campaign.RUN, campaign.CHECK, campaign.read
write = RUN.COMMON.write_manifest
LENGTH, REQUESTS, CONCURRENCY, OUTPUT_LEN, RATIO = 32768, 32, 24, 256, 8
BUDGET, NEAR = 3 * 2**30, 4 * 2**20
SLOTS = {
    "resident": 84032,
    "lookahead": 130560,
    "fused-resident": 83456,
    "fused-lookahead": 129664,
}
FUSED_OWNER_DELTA = 10_306_560


def plan(args):
    campaign.WORKLOAD.load_manifest(args.workload, lengths=[LENGTH], count=REQUESTS)
    root = args.output_dir
    recipes, cases = {}, []
    for arm, slots in SLOTS.items():
        recipe = root / "recipes" / f"{arm}.json"
        recipes[arm] = {"path": str(recipe), "stage": campaign.recipe(arm, ratio=RATIO)}
        point_args = copy.copy(args)
        point_args.physical_slots = slots
        output = root / arm
        cases.append(
            {
                "id": f"{arm}-in{LENGTH}-c{CONCURRENCY}-r0",
                "arm": arm,
                "repeat": 0,
                "client_concurrency": CONCURRENCY,
                "requested_physical_slots": slots,
                "output": str(output),
                "status": "planned",
                "command": campaign.worker_command(
                    point_args,
                    "performance",
                    recipe,
                    output,
                    length=LENGTH,
                    count=REQUESTS,
                    concurrency=CONCURRENCY,
                    output_len=OUTPUT_LEN,
                    repeats=1,
                    ratio=RATIO,
                    cohort=False,
                    extra=["--owner-capture"],
                ),
            }
        )
    return {
        "schema_version": 1,
        "kind": "gigachat4_xm_fixed_budget_trial",
        "status": "planned",
        "source": CHECK.source_fingerprint(campaign.REPO),
        "tools": campaign.tool_identity(),
        "workload_identity": campaign.identity(args.workload),
        "recipes": recipes,
        "cases": cases,
        "protocol": {
            "mode": "NoPD",
            "request_capacity": 32,
            "state_slots": 33,
            "physical_slots": SLOTS,
            "input_len": LENGTH,
            "request_count": REQUESTS,
            "client_concurrency": CONCURRENCY,
            "output_len": OUTPUT_LEN,
            "backing_ratio": RATIO,
            "repeats": 1,
            "cohort_hold": False,
            "named_budget_bytes": BUDGET,
            "near_budget_tolerance_bytes": NEAR,
            "historically_measured_fused_increment_bytes": FUSED_OWNER_DELTA,
            "slot_selection": (
                "Preregistered predictions from prior R8 measured cache geometry "
                "and the current suite's measured fusion owners. This trial validates "
                "the four selected points; it does not fit a new calibration."
            ),
            "budget_scope": (
                "Named CUDA cache/backend tensor owners plus unique external native "
                "allocations. Model weights and graph-owned pools are tracked separately."
            ),
        },
    }


def check_budget(points, slots, budget=BUDGET):
    if not {"initial", "idle"} <= {point["phase"] for point in points}:
        raise ValueError("Both initial and idle owner snapshots are required")
    result = []
    for point in points:
        value = point["total_bytes"]
        if type(value) is not int or value <= 0:
            raise ValueError("Invalid actual named HBM owner bytes")
        if point["physical_compute_slots"] != slots:
            raise ValueError("Actual HBM slots differ from the preregistered point")
        result.append({**point, "headroom_bytes": budget - value})
    headroom = [point["headroom_bytes"] for point in result]
    return {
        "accepted": min(headroom) >= 0,
        "all_snapshots_within_4_mib": all(0 <= value <= NEAR for value in headroom),
        "max_named_bytes": max(point["total_bytes"] for point in result),
        "owner_boundaries": result,
    }


def batch_evidence(raw, traces):
    ids = set(raw["request_ids"])
    selected = [RUN.ANALYZE._selected(trace, ids) for trace in traces]
    (records,) = [group for group in selected if group]
    decode = [record for record in records if record["forward_mode"] == "decode"]
    by_batch = Counter(len(record["request_ids"]) for record in decode)
    if not by_batch or not 1 <= min(by_batch) <= max(by_batch) <= CONCURRENCY:
        raise ValueError("Invalid actual batch for the C24 decode trace")
    if sum(batch * steps for batch, steps in by_batch.items()) != REQUESTS * (
        OUTPUT_LEN - 1
    ):
        raise ValueError("Actual decode distribution does not account for every token")
    return {
        "forward_count_by_batch_size": dict(sorted(by_batch.items())),
        "decode_token_count_by_batch_size": {
            batch: batch * steps for batch, steps in sorted(by_batch.items())
        },
        "max_actual_decode_batch": max(by_batch),
        "all_actual_decode_steps_used_cuda_graph": all(
            record.get("actual_cuda_graph") is True for record in decode
        ),
    }


def recover_case(case, manifest):
    worker = review.verify_case(case)
    identity = worker["identity"]
    if (
        worker["cohort_hold"] is not False
        or identity["source"] != manifest["source"]
        or identity["workload_manifest_sha256"]
        != manifest["workload_identity"]["sha256"]
    ):
        raise ValueError("Trial changed source/workload identity or used cohort hold")
    arm = case["arm"]
    output = Path(case["output"])
    report = read(output / "manifest.json")
    (group,) = report["groups"]
    (sample,) = group["cases"]
    settings = report["settings"]
    slots = SLOTS[arm]
    if (
        report["status"] != "success"
        or group["status"] != "success"
        or sample["status"] != "success"
        or group["variant"] != "cpu"
        or group["ratio"] != RATIO
        or group["input_len"] != LENGTH
        or sample["concurrency"] != CONCURRENCY
        or settings["output_len"] != OUTPUT_LEN
        or settings["num_prompts"] != REQUESTS
        or settings["max_total_tokens"] != slots
        or not group["decode_cuda_graph_enabled"]
    ):
        raise ValueError("Trial execution differs from the preregistered configuration")
    initial, idle = group["capacity"], sample["idle_capacity"]
    for boundary in (initial, idle):
        (rank,) = boundary
        if rank["physical_compute_slots"] != slots or rank["backing_store"] != "cpu":
            raise ValueError(
                "Measured capacity differs from the selected CPU DDR point"
            )
        RUN.verify_retained_pools(rank, required=True)
        named = rank["retained_gpu_pool_shapes"]
        keys = (
            "dsa.xm_fused_attention_workspace.output",
            "dsa.xm_fused_attention_workspace.split_states",
            "dsa.xm_fused_main_kv_host_locs",
        )
        if set(keys).intersection(named) != (
            set(keys) if arm.startswith("fused-") else set()
        ):
            raise ValueError("Actual fusion owners differ from the selected arm")
    budget = check_budget(capacity.owner_points(case), slots)
    native = review.native_proof(report, arm)
    (raw,) = RUN.ANALYZE.read_jsonl(sample["result_path"])
    RUN.COMMON.check_result(raw, REQUESTS, LENGTH, OUTPUT_LEN)
    traces = RUN.ANALYZE.load_traces(group["trace_dir"])
    native_analysis = RUN.ANALYZE.analyze(raw, traces)
    steady = review.STEADY.analyze(raw, traces)
    batches = batch_evidence(raw, traces)
    return {
        "arm": arm,
        "status": "accepted" if budget["accepted"] else "over_budget",
        "identity": identity,
        "actual_physical_slots": slots,
        "actual_backing_slots": idle[0]["backing_slots"],
        "budget": budget,
        "actual_decode_batch": batches,
        "stable_batch_sizes": sorted(
            {window["actual_batch_size"] for window in steady["windows"]}
        ),
        "stable_windows": steady["windows"],
        "end_to_end": native_analysis["end_to_end"],
        "e2e_request_latency_ms": steady["client"]["request_latency_ms"],
        "tbt_ms": steady["client"]["single_token_arrival_gap_ms"],
        "all_frames_single_token": steady["client"]["all_frames_single_token"],
        "decode_only_estimate": native_analysis["decode_only_estimate"],
        "native_transfer": native,
    }


def summarize(manifest):
    expected = tuple(SLOTS)
    if tuple(case["arm"] for case in manifest["cases"]) != expected:
        raise ValueError("Trial does not contain the four preregistered arms in order")
    rows = [recover_case(case, manifest) for case in manifest["cases"]]
    if any(row["identity"] != rows[0]["identity"] for row in rows[1:]):
        raise ValueError(
            "The four services did not share source/model/workload identity"
        )
    accepted = all(row["status"] == "accepted" for row in rows)
    return {
        "status": "passed" if accepted else "rejected_over_budget",
        "rows": rows,
        "all_arms_within_4_mib": all(
            row["budget"]["all_snapshots_within_4_mib"] for row in rows
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--revision")
    parser.add_argument("--port", type=int, default=31011)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    args.workload = args.workload.resolve()
    args.model_manifest = args.model_manifest.resolve()
    args.output_dir = args.output_dir.resolve()
    args.request_capacity, args.seed = 32, 1729
    root = args.output_dir
    manifest = plan(args)
    root.mkdir(parents=True, exist_ok=False)
    (root / "recipes").mkdir()
    for item in manifest["recipes"].values():
        write(Path(item["path"]), item["stage"])
    path = root / "campaign.json"
    write(path, manifest)
    print(path, flush=True)
    if not args.execute:
        return 0
    try:
        if sys.platform != "linux":
            raise RuntimeError("Trial execution requires Linux CUDA")
        manifest["status"] = "running"
        for case in manifest["cases"]:
            campaign.run_case(case, root)
            case["trial_result"] = recover_case(case, manifest)
            write(path, manifest)
        result = summarize(manifest)
        write(root / "report.json", result)
        manifest["status"] = result["status"]
        return 0 if result["status"] == "passed" else 2
    except Exception as error:
        manifest.update(
            status="failed", error=str(error), error_type=type(error).__name__
        )
        raise
    finally:
        write(path, manifest)


if __name__ == "__main__":
    raise SystemExit(main())
