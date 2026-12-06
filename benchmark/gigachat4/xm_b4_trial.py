"""Initial four-arm B4 comparison, reusing one service start per arm."""

import argparse
import random
from pathlib import Path

import kindex_campaign as campaign
import kindex_review as review
from xm_smoke_review import owner_bytes

ARMS = ("resident", "lookahead", "fused-resident", "fused-lookahead")


def inspect(case, args):
    worker = review.verify_case(case)
    report = campaign.read(Path(case["output"]) / "manifest.json")
    (group,) = report["groups"]
    (owner,) = group["capacity"]
    bucket, _ = campaign.WORKLOAD.bucket(args.workload, 16384)
    rows = campaign.read(bucket)["rows"][:4]
    traces = campaign.RUN.ANALYZE.load_traces(group["trace_dir"])
    samples, paired = [], {}
    fused_bytes = owner_bytes(owner, "dsa.xm_fused_attention_workspace") + owner_bytes(
        owner, "dsa.xm_fused_main_kv_host_locs"
    )
    if bool(fused_bytes) != case["arm"].startswith("fused-"):
        raise ValueError("Actual fusion allocator owner disagrees with the arm")
    if len(group["cases"]) != args.repeats or not group["decode_cuda_graph_enabled"]:
        raise ValueError("Expected all repeated requests on the CUDA Graph")
    for point in group["cases"]:
        (raw,) = campaign.RUN.ANALYZE.read_jsonl(point["result_path"])
        campaign.RUN.COMMON.check_result(raw, 4, 16384, args.output_len)
        mapping = review.MATCH.request_mapping(raw, rows, 16384)
        steady = review.STEADY.analyze(raw, traces)
        selected = [
            campaign.RUN.ANALYZE._selected(trace, set(mapping)) for trace in traces
        ]
        (records,) = [selected_rows for selected_rows in selected if selected_rows]
        intervals = review.MATCH.interval_index(records, mapping, steady["windows"])
        intervals = {
            signature: item
            for signature, item in intervals.items()
            if item["actual_batch"] == 4
        }
        if not intervals:
            raise ValueError("A repeat does not have measured stable B4")
        repeat = point["repeat"]
        paired[repeat] = {
            "key": (16384, 4, repeat),
            "mapping": mapping,
            "intervals": intervals,
            "evidence": {"case": case["id"]},
        }
        samples.append(
            {
                "repeat": repeat,
                "ttft_ms": raw["mean_ttft_ms"],
                "tpot_ms": raw["mean_tpot_ms"],
                "tbt_ms": steady["client"]["single_token_arrival_gap_ms"],
                "output_throughput": raw["output_throughput"],
                "decode_estimate": point["analysis"]["decode_only_estimate"],
            }
        )
    return (
        {
            "arm": case["arm"],
            "identity": worker["identity"],
            "physical_slots": owner["physical_compute_slots"],
            "retained_gpu_pool_bytes": owner["retained_gpu_pool_bytes"],
            "index_hbm_bytes": owner_bytes(owner, "dsa.index_k_with_scale_buffer"),
            "fusion_hbm_bytes": fused_bytes,
            "native": review.native_proof(report, case["arm"]),
            "samples": samples,
        },
        paired,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-manifest", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3, choices=range(1, 5))
    parser.add_argument("--output-len", type=int, default=256, choices=(128, 256, 512))
    args = parser.parse_args()
    args.request_capacity, args.physical_slots = 32, 131072
    args.port, args.revision, args.seed = 31011, None, 1729
    arms = list(ARMS)
    random.Random(args.seed).shuffle(arms)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    summary = {
        "status": "running",
        "actual_batch": 4,
        "client_concurrency": 4,
        "input_length": 16384,
        "output_length": args.output_len,
        "repeats_per_service": args.repeats,
        "arm_order": arms,
        "source": campaign.CHECK.source_fingerprint(campaign.REPO),
        "arms": [],
        "contrasts": [],
    }
    paired = {}
    path = root / "trial.json"
    try:
        for arm in arms:
            recipe = root / (arm + ".json")
            campaign.RUN.COMMON.write_manifest(recipe, campaign.recipe(arm))
            output = root / arm
            case = {
                "id": arm,
                "arm": arm,
                "output": str(output),
                "command": campaign.worker_command(
                    args,
                    "performance",
                    recipe,
                    output,
                    count=4,
                    concurrency=4,
                    output_len=args.output_len,
                    repeats=args.repeats,
                    cohort=True,
                ),
            }
            campaign.run_case(case, root)
            arm_result, paired[arm] = inspect(case, args)
            summary["arms"].append({**arm_result, "sealed_case": case})
            campaign.RUN.COMMON.write_manifest(path, summary)
        if any(
            row["identity"] != summary["arms"][0]["identity"] for row in summary["arms"]
        ):
            raise ValueError("Arms changed frozen source, model or workload")
        for left, right in (
            ("resident", "fused-resident"),
            ("resident", "lookahead"),
            ("fused-resident", "fused-lookahead"),
            ("lookahead", "fused-lookahead"),
            ("resident", "fused-lookahead"),
        ):
            for repeat in range(args.repeats):
                summary["contrasts"].append(
                    {
                        "left": left,
                        "right": right,
                        **review.MATCH.compare_pair(
                            paired[left][repeat], paired[right][repeat]
                        ),
                    }
                )
        summary["status"] = "completed"
    except Exception as error:
        summary.update(status="failed", error=str(error))
        raise
    finally:
        campaign.RUN.COMMON.write_manifest(path, summary)


if __name__ == "__main__":
    main()
