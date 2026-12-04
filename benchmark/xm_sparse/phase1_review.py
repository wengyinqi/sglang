"""Strict raw review for the current six-arm, three-repeat same-cohort run."""

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from phase1_campaign import ARMS, CORE_COMMIT, CORE_FINGERPRINT, PAIRS, ROOT, load


def require(condition, message):
    if not condition:
        raise ValueError(message)


def native_transfer_receipt(capacity, arm):
    offload = arm.startswith("gpucommand-")
    receipt = capacity.get("xm_quest_summary_offload")
    if not offload:
        require(
            receipt is None, "Non-offload arm unexpectedly owns a summary transport"
        )
        return None
    require(
        isinstance(receipt, dict), "Native arm is missing the actual transport receipt"
    )
    for field, expected in {
        "mechanism": "gpu_commands_cpu_batch_publication",
        "command_producer": "gpu_commands",
        "publication_backend": "hopper_rm_gpfifo",
        "doorbell_backend": "hopper_usermode_mmio",
        "native_graph_count": 0,
        "segment_bytes": 1048576,
        "priority_enabled": arm.endswith("-protected"),
        "prefetch_mode": "on_demand"
        if arm == ARMS["native-on-demand"]
        else "lookahead",
    }.items():
        require(
            receipt.get(field) == expected, f"Actual native transport mismatch: {field}"
        )
    counters = receipt.get("counters", {})
    for field in ("errors", "gpu_errors", "host_batch_api_calls"):
        require(counters.get(field) == 0, f"Native transport error/fallback: {field}")
    publications = counters.get("cpu_publication_batches")
    require(
        type(publications) is int and publications > 0, "No actual native publication"
    )
    require(
        publications
        == counters.get("doorbell_writes")
        == counters.get("submitted_batches")
        == counters.get("completed_batches"),
        "Native batch/publication/doorbell completion mismatch",
    )
    byte_count = counters.get("requested_bytes")
    require(
        type(byte_count) is int
        and byte_count > 0
        and byte_count
        == counters.get("submitted_bytes")
        == counters.get("completed_bytes"),
        "Native byte counters do not conserve",
    )
    copies, waits = (
        counters.get("gpu_generated_copy_commands"),
        counters.get("gpu_generated_checkpoint_commands"),
    )
    protected = arm.endswith("-protected")
    require(
        type(copies) is int
        and copies > 0
        and type(waits) is int
        and (waits > 0 if protected else waits == 0),
        "GPU COPY/priority checkpoint counts differ from the selected arm",
    )
    require(
        counters.get("gpu_generated_command_dwords")
        == 14 * publications + 9 * copies + 6 * waits,
        "GPU native dword count disagrees with the published command format",
    )
    if protected:
        require(
            receipt.get("priority_mechanism") == "ce_gpu_command_semaphore_gate"
            and counters.get("attention_pauses", 0) > 0
            and counters.get("attention_pauses") == counters.get("attention_resumes"),
            "Protected arm has no balanced actual attention gates",
        )
    return {
        "arm": arm,
        "transport": receipt["mechanism"],
        "publication_backend": receipt["publication_backend"],
        "counters": counters,
        "counter_scope": "Idle cumulative snapshot includes initialization/capture and benchmark warmup; reported separately from measured-request HTTP timing.",
    }


def validate_samples(samples, *, batch, output_len):
    expected = set(ARMS.values())
    require(len(samples) == 18, "Require all six arms and three completed repeats")
    observed = Counter((row["arm"], row["repeat"]) for row in samples)
    require(
        observed == Counter((arm, repeat) for arm in expected for repeat in range(3)),
        "Incomplete or duplicated six-arm three-repeat campaign",
    )
    for row in samples:
        require(
            row["input_len"] == 16384 and row["client_concurrency"] == batch,
            "Context/concurrency differs",
        )
        require(row["graph_enabled"] is True, "Actual decode Graph is not enabled")
        distribution = row["actual_decode_batch_distribution"]
        require(
            distribution == {str(batch): output_len - 1},
            "Decode did not retain the complete actual batch",
        )
        intervals = row["_intervals"]
        require(len(intervals) >= 16, "Too few complete matched decode intervals")
        require(
            all(value["actual_batch_size"] == batch for value in intervals.values()),
            "Stable intervals contain a different batch",
        )


def review(options):
    analysis = load(Path(__file__).with_name("analyze.py"), "phase1_analysis")
    client = load(Path(__file__).with_name("client_paired_effects.py"), "phase1_client")
    campaign, samples, artifacts, excluded, commits = analysis.collect_campaign(
        options.campaign, evidence_root=options.evidence_root
    )
    require(
        campaign.get("status") == "success" and campaign.get("phase") == "performance",
        "Formal campaign did not complete",
    )
    require(not excluded, "Formal campaign has excluded cases")
    require(
        campaign.get("source_fingerprint") == CORE_FINGERPRINT, "Model core changed"
    )
    require(
        commits == [CORE_COMMIT],
        "Native execution source differs from the frozen core commit",
    )
    validate_samples(samples, batch=options.batch_size, output_len=options.output_len)
    proof = analysis.read(options.correctness_campaign)
    require(
        proof.get("status") == "success"
        and proof.get("phase") == "correctness"
        and proof.get("source_fingerprint") == CORE_FINGERPRINT
        and proof.get("workload_identity") == campaign.get("workload_identity"),
        "Same-source/same-workload correctness receipt is missing",
    )
    require(
        {case["arm"] for case in proof.get("cases", [])} == set(ARMS.values())
        and all(case.get("status") == "success" for case in proof["cases"]),
        "Correctness did not finish all six arms",
    )
    require(
        proof.get("settings", {}).get("input_lens") == [16384] * options.batch_size
        and proof.get("settings", {}).get("xm_correctness_cohort_barrier") is True,
        "Correctness used a different complete request cohort",
    )
    require(
        campaign.get("correctness_gate", {}).get("sha256")
        == analysis.identity(options.correctness_campaign)["sha256"],
        "Performance does not bind this exact correctness receipt",
    )
    root = options.evidence_root or options.campaign.parent
    receipts = []
    for outer in campaign["cases"]:
        native = analysis.read(root / outer["id"] / "evidence" / "manifest.json")
        require(
            len(native["groups"]) == 1, "Expected one CPU-DDR group per timing case"
        )
        group = native["groups"][0]
        require(
            group["decode_cuda_graph_enabled"] is True,
            "Native group did not execute Graph",
        )
        require(
            native["settings"]["max_total_tokens"] == options.max_total_tokens,
            "Physical KV allocation differs",
        )
        require(native["settings"]["cpu_capacity_ratio"] == 2, "Backing ratio differs")
        capacity = group["cases"][0]["idle_capacity"][0]
        receipt = native_transfer_receipt(capacity, outer["arm"])
        if receipt:
            receipt["case_id"] = outer["id"]
            receipts.append(receipt)
        if "resident-full" in outer["arm"]:
            shapes = capacity.get("xm_fused_backend_memory", {}).get(
                "retained_gpu_pool_shapes", {}
            )
            require(
                "resident_pipeline_stats" in shapes,
                "Actual resident-full owner is missing",
            )
            require(
                not any("score" in name for name in shapes),
                "Full fusion still retains a score workspace",
            )
    report = analysis.analyze_campaign(
        options.campaign, evidence_root=options.evidence_root, comparisons=PAIRS
    )
    require(
        len(report["same_actual_batch_comparisons"]) == len(PAIRS),
        "Not all explicit comparisons have matched intervals",
    )
    require(
        {
            (row["baseline"], row["changed"])
            for row in report["same_actual_batch_comparisons"]
        }
        == set(PAIRS),
        "Derived comparison table differs from the explicit phase1 pairs",
    )
    require(
        all(
            row["paired_repeats"] == 3
            for row in report["same_actual_batch_comparisons"]
        ),
        "A matched comparison lacks three repeats",
    )
    output = options.output_dir
    output.mkdir(parents=True, exist_ok=False)
    analysis.write_outputs(report, output, plot=options.plot)
    arguments = SimpleNamespace(
        tool_root=ROOT,
        campaign=options.campaign,
        evidence_root=options.evidence_root,
        saved_analysis=output / "analysis.json",
        expected_native_source=CORE_COMMIT,
        expected_core_sha256=CORE_FINGERPRINT["sha256"],
        input_lens=[16384],
        output_len=options.output_len,
        client_concurrency=options.batch_size,
        arms=tuple(ARMS.values()),
        pairs=PAIRS,
        effect_metrics=(
            "http_mean_tbt_ms",
            "request_tpot_ms",
            "client_ttft_ms",
            "complete_output_tokens_per_s",
        ),
    )
    # write_outputs emits analysis.json; strict HTTP derivation reopens raw SSE.
    effects = client.derive(arguments)
    (output / "http-paired-effects.json").write_text(
        json.dumps(effects, indent=2) + "\n", encoding="utf-8"
    )
    (output / "native-transport-receipts.json").write_text(
        json.dumps(receipts, indent=2) + "\n", encoding="utf-8"
    )
    receipt = {
        "status": "passed",
        "model_core_commit": CORE_COMMIT,
        "model_core_fingerprint": CORE_FINGERPRINT,
        "samples": len(samples),
        "actual_batch": options.batch_size,
        "comparison_pairs": PAIRS,
        "comparison_table_rows": len(report["same_actual_batch_comparisons"]),
        "correctness_receipt": analysis.identity(options.correctness_campaign),
        "formal_performance_campaign": analysis.identity(options.campaign),
        "native_transport_cases": len(receipts),
        "raw_artifacts": artifacts,
        "independent_nsight_status": "pending_separate_capture",
    }
    (output / "phase1-review.json").write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8"
    )
    return receipt


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--correctness-campaign", type=Path, required=True)
    parser.add_argument("--evidence-root", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, choices=(4, 8), default=4)
    parser.add_argument("--output-len", type=int, default=512)
    parser.add_argument("--max-total-tokens", type=int, default=98304)
    parser.add_argument("--plot", action="store_true")
    options = parser.parse_args(argv)
    result = review(options)
    print(
        json.dumps(
            {
                key: result[key]
                for key in (
                    "status",
                    "samples",
                    "actual_batch",
                    "native_transport_cases",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
