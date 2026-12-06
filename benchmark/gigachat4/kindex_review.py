"""Replay three-arm source/output/actual-batch evidence without CUDA."""

import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location("giga_index_review_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CAMPAIGN = load("campaign", HERE / "kindex_campaign.py")
RUN, CHECK, read = CAMPAIGN.RUN, CAMPAIGN.CHECK, CAMPAIGN.read
REAL = load("real_gate", HERE / "real_workload_correctness.py")
MATCH = load("match", HERE / "match_decode_windows.py")
STEADY = RUN.load("steady_decode")
COMPARE = RUN.load("comparison")


def native_proof(report, arm):
    arm = arm.removeprefix("fused-")
    if arm == "resident":
        return {"status": "resident", "native_transfer_expected": False}
    records = []
    for group in report.get("groups", []):
        if group.get("variant") == "hbm":
            continue
        for path in Path(group["trace_dir"]).glob("kindex-worker-*.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                value = json.loads(line)
                if value.get("type") == "index_cache_statistics":
                    records.append(value)
    if not records:
        raise ValueError("Native arm has no actual idle transfer statistics")
    value = max(records, key=lambda row: row["after_sequence"])["statistics"]
    expected_mode = "on_demand" if arm == "on-demand" else "lookahead"
    for key, expected in {
        "transfer_backend": "gpu_commands",
        "prefetch_mode": expected_mode,
        "command_producer": "gpu_commands",
        "publication_backend": "hopper_rm_gpfifo",
        "doorbell_backend": "hopper_usermode_mmio",
        "gpu_counters_synchronized": True,
        "host_memcpy_api_calls": 0,
        "errors": 0,
        "gpu_errors": 0,
    }.items():
        if value.get(key) != expected:
            raise ValueError("Native mechanism proof differs: " + key)
    checkpoints = value.get("gpu_generated_checkpoint_commands")
    if value.get("priority_enabled") is False:
        if checkpoints != 0:
            raise ValueError(
                "Unprotected native path unexpectedly emitted priority checkpoints"
            )
    elif value.get("priority_enabled") is True:
        if type(checkpoints) is not int or checkpoints <= 0:
            raise ValueError(
                "Protected native path has no actual semaphore checkpoints"
            )
    else:
        raise ValueError("Native proof lacks the actual priority configuration")
    for key in (
        "gpu_generated_copy_commands",
        "gpu_generated_command_dwords",
        "cpu_publication_batches",
        "doorbell_writes",
        "h2d_bytes",
        "d2h_bytes",
    ):
        if type(value.get(key)) is not int or value[key] <= 0:
            raise ValueError("Missing positive actual native counter: " + key)
    for key in ("h2d_bytes", "d2h_bytes"):
        if value[key] % 8448:
            raise ValueError(
                "Native transfer bytes do not preserve complete index pages"
            )
        direction = key.removesuffix("_bytes")
        if value.get("submitted_" + key) != value[key]:
            raise ValueError("GPU and CPU direction byte counters disagree")
        if value.get("gpu_" + direction + "_copy_commands") != value.get(
            "gpu_produced_" + direction + "_copy_commands"
        ):
            raise ValueError("GPU and published command-buffer copy counts disagree")
    if value.get("submitted_bytes") != value.get("completed_bytes"):
        raise ValueError("Native transfer was not fully drained at the idle boundary")
    if value["submitted_bytes"] != value["h2d_bytes"] + value["d2h_bytes"]:
        raise ValueError("Total native bytes disagree with the two transfer directions")
    if arm == "lookahead" and value.get("gpu_future_batches", 0) <= 0:
        raise ValueError("Lookahead arm did not produce future page batches")
    return {"status": "passed", "statistics": value}


def verify_case(case):
    if case.get("status") != "success":
        raise ValueError("Case is incomplete: " + case["id"])
    CHECK.verify(Path(case["output"]), case["receipt"])
    worker = read(Path(case["output"]) / "kindex-worker.json")
    if (
        worker.get("status") != "passed"
        or worker.get("arm") != case["arm"]
        or worker.get("request_capacity") != 32
    ):
        raise ValueError("Worker did not execute the requested source/capacity/arm")
    return worker


def review_correctness(campaign, *, write_acceptance=False):
    arms = tuple(campaign.get("arms", CAMPAIGN.ARMS))
    reports, identities = {}, []
    for case in campaign["correctness"]:
        worker = verify_case(case)
        identity = worker["identity"]
        if (
            identity.get("source") != campaign["source"]
            or identity.get("workload_manifest_sha256")
            != campaign["workload_identity"]["sha256"]
        ):
            raise ValueError("Correctness source/workload differs from the campaign")
        identities.append(
            {
                key: identity.get(key)
                for key in (
                    "source_commit",
                    "source",
                    "model_content_fingerprint",
                    "model_manifest_sha256",
                    "workload_manifest_sha256",
                )
            }
        )
        path = Path(case["output"]) / "manifest.json"
        report = read(path)
        if report.get("status") != "success" or any(
            group.get("status") != "success" for group in report["groups"]
        ):
            raise ValueError("Correctness report is incomplete")
        if case["task"] == "real-correctness":
            validation = REAL.validate_results(path)
            if validation["status"] != "passed":
                raise ValueError(
                    "Real-document evidence replay failed: "
                    + validation.get("error", "unknown")
                )
        else:
            step = {
                "id": "correctness",
                "kind": "model",
                "expected_model_stage": report["stage"],
            }
            accepted = RUN.load("acceptance").external_result(
                step, {"report": str(path)}, 0
            )
            if accepted["status"] != "passed":
                raise ValueError(
                    "Lifecycle replay failed: " + accepted.get("reason", "unknown")
                )
            if write_acceptance:
                step.update(
                    status="passed",
                    commands=[{"report": str(path)}],
                    results=[accepted],
                )
                envelope = {
                    "status": "passed",
                    "stage": report["stage"],
                    "runtime": report["runtime"],
                    "steps": [step],
                    "evidence_scope": {"target_model_correctness_executed": True},
                }
                target = Path(case["output"]).parent / "profile-acceptance.json"
                RUN.COMMON.write_manifest(target, envelope)
        reports[(case["arm"], case["task"])] = report
        if case["task"] == "real-correctness":
            native_proof(report, case["arm"])
    if not identities or any(value != identities[0] for value in identities):
        raise ValueError(
            "Correctness arms did not share source/model/workload identity"
        )
    reference = reports[("resident", "real-correctness")]
    pairs = []
    for arm in arms[1:]:
        target = reports[(arm, "real-correctness")]
        for left, right in zip(reference["groups"], target["groups"]):
            if (left["variant"], left["eager"]) != (
                right["variant"],
                right["eager"],
            ) or len(left["cases"]) != len(right["cases"]):
                raise ValueError("Cross-arm correctness shape changed")
            for a, b in zip(left["cases"], right["cases"]):
                fields = ("input_len", "concurrency", "repeat", "documents")
                if any(a[field] != b[field] for field in fields):
                    raise ValueError("Cross-arm documents/concurrency/length changed")
                compared = COMPARE.compare(
                    [a["normalized_outputs"]], [b["normalized_outputs"]], 0.02
                )
                pairs.append(
                    {
                        "status": "passed",
                        "arm": arm,
                        "variant": left["variant"],
                        "eager": left["eager"],
                        **compared,
                    }
                )
    return {
        "status": "passed",
        "arms": len(arms),
        "cross_arm_comparisons": pairs,
        "identity": identities[0],
    }


def performance_sample(case, campaign):
    worker = verify_case(case)
    if not worker["cohort_hold"]:
        raise ValueError("Formal same-batch sample did not enable the decode hold")
    report = read(Path(case["output"]) / "manifest.json")
    native_proof(report, case["arm"])
    groups = report["groups"]
    if (
        report["status"] != "success"
        or len(groups) != 1
        or len(groups[0]["cases"]) != 1
    ):
        raise ValueError("Expected one complete native sample per arm/repeat")
    group, point = groups[0], groups[0]["cases"][0]
    raw = RUN.ANALYZE.read_jsonl(point["result_path"])
    if len(raw) != 1:
        raise ValueError("Native performance output was appended or incomplete")
    raw = raw[0]
    batch = campaign["metric_contract"]["same_batch"]
    RUN.COMMON.check_result(raw, batch, 16384, 512)
    if (
        worker["identity"].get("source") != campaign["source"]
        or worker["identity"].get("workload_manifest_sha256")
        != campaign["workload_identity"]["sha256"]
    ):
        raise ValueError("Formal sample changed source/workload")
    workload = Path(report["settings"]["workload"])
    bucket, unused = CAMPAIGN.WORKLOAD.bucket(workload, 16384)
    rows = read(bucket)["rows"][:batch]
    mapping = MATCH.request_mapping(raw, rows, 16384)
    traces = RUN.ANALYZE.load_traces(group["trace_dir"])
    steady = STEADY.analyze(raw, traces, min_steps=16, edge_trim_steps=4)
    records = [RUN.ANALYZE._selected(trace, set(mapping)) for trace in traces]
    records = [rows for rows in records if rows]
    if len(records) != 1:
        raise ValueError("Formal sample has ambiguous scheduler traces")
    intervals = MATCH.interval_index(records[0], mapping, steady["windows"])
    if not intervals or any(
        value["actual_batch"] != batch for value in intervals.values()
    ):
        raise ValueError("Formal sample lacks the requested constant-batch windows")
    return {
        "key": (16384, batch, case["repeat"]),
        "arm": case["arm"],
        "mapping": mapping,
        "intervals": intervals,
        "raw": raw,
        "client_latency": steady["client"],
        "evidence": {"output": case["output"], "receipt": case["receipt"]},
    }


def review_performance(campaign):
    pairs, metrics = [], []
    arms = tuple(campaign.get("arms", CAMPAIGN.ARMS))
    batch = campaign["metric_contract"]["same_batch"]
    contrasts = [
        ("resident", "on-demand"),
        ("on-demand", "lookahead"),
        ("resident", "lookahead"),
    ]
    if arms == CAMPAIGN.FUSION_ARMS:
        contrasts = [arms]
    if arms == CAMPAIGN.XM_ARMS:
        contrasts += [(arm, "fused-" + arm) for arm in CAMPAIGN.ARMS]
        contrasts += [
            ("fused-resident", "fused-on-demand"),
            ("fused-on-demand", "fused-lookahead"),
            ("resident", "fused-lookahead"),
        ]
    for block in campaign["paired_blocks"]:
        if (
            block.get("status") != "success"
            or {case["arm"] for case in block["cases"]} != set(arms)
            or len(block["cases"]) != len(arms)
        ):
            raise ValueError("Incomplete paired block")
        samples = {
            case["arm"]: performance_sample(case, campaign) for case in block["cases"]
        }
        for left, right in contrasts:
            compared = MATCH.compare_pair(samples[left], samples[right])
            if (
                compared["status"] != "matched"
                or not compared["all_generated_texts_equal"]
            ):
                raise ValueError(
                    "Same-batch comparison lacks matched output/interval evidence"
                )
            windows = []
            for window in compared["windows"]:
                windows.append(
                    {
                        "actual_batch": window["actual_batch"],
                        "left": window["cpu"],
                        "right": window["hbm"],
                        "left_decode_ordinals": window["left_decode_ordinals"],
                        "right_decode_ordinals": window["right_decode_ordinals"],
                        "cuda_cost_change_fraction": window["hbm"][
                            "cuda_forward_seconds"
                        ]
                        / window["cpu"]["cuda_forward_seconds"]
                        - 1,
                        "scheduler_throughput_change_fraction": window["hbm"][
                            "scheduler_tokens_per_second"
                        ]
                        / window["cpu"]["scheduler_tokens_per_second"]
                        - 1,
                    }
                )
            pairs.append(
                {
                    "repeat": block["repeat"],
                    "left_arm": left,
                    "right_arm": right,
                    "request_texts_equal": True,
                    "windows": windows,
                }
            )
        for arm, sample in samples.items():
            raw = sample["raw"]
            metrics.append(
                {
                    "arm": arm,
                    "repeat": block["repeat"],
                    "client_concurrency": batch,
                    "actual_batch": batch,
                    "mean_ttft_ms": raw["mean_ttft_ms"],
                    "mean_tpot_ms": raw["mean_tpot_ms"],
                    "p99_ttft_ms": sample["client_latency"]["ttft_ms"]["p99"],
                    "p99_tpot_ms": sample["client_latency"]["request_average_tpot_ms"][
                        "p99"
                    ],
                    "mean_tbt_ms": (
                        sample["client_latency"].get("single_token_arrival_gap_ms")
                        or {}
                    ).get("mean"),
                    "p99_tbt_ms": (
                        sample["client_latency"].get("single_token_arrival_gap_ms")
                        or {}
                    ).get("p99"),
                    "complete_request_output_throughput": raw["output_throughput"],
                    "client_latency": sample["client_latency"],
                }
            )
    return {
        "status": "passed",
        "paired_blocks": len(campaign["paired_blocks"]),
        "pairs": pairs,
        "client_metrics": metrics,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    campaign = read(args.campaign)
    result = {
        "schema_version": 1,
        "status": "passed",
        "correctness": review_correctness(campaign),
        "performance": review_performance(campaign),
    }
    RUN.COMMON.write_manifest(args.output, result)
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
