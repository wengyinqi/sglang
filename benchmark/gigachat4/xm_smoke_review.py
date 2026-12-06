"""Review archived real-model XM smoke runs and emit a portable matched table."""

import argparse
import json
from pathlib import Path

import kindex_campaign as campaign
import kindex_review as review


def owner_bytes(capacity, fragment):
    by_storage = {}
    for name, record in capacity["retained_gpu_pool_shapes"].items():
        if fragment in name:
            by_storage[record["allocation_group"]] = record["storage_bytes"]
    return sum(by_storage.values())


def summarize(root):
    receipt = campaign.read(root / "smoke.json")
    if receipt["status"] != "passed":
        raise ValueError("The complete XM smoke matrix has not passed")
    out, matched = [], {}
    identity = None
    for entry in receipt["arms"]:
        case = entry["case"]
        arm = case["arm"]
        point = root / arm
        # The offline review runs under the same results mount as the campaign.
        if point != Path(case["output"]):
            raise ValueError("Review from the original results mount")
        worker = review.verify_case(case)
        if identity is None:
            identity = worker["identity"]
        if identity != worker["identity"]:
            raise ValueError("Source, model, or workload differs across arms")
        report = campaign.read(point / "manifest.json")
        (group,) = report["groups"]
        (sample,) = group["cases"]
        (raw,) = campaign.RUN.ANALYZE.read_jsonl(sample["result_path"])
        if raw != entry["raw"] or review.native_proof(report, arm) != entry["native"]:
            raise ValueError("Smoke summary differs from sealed files")
        length, output_len = 16384, 48
        campaign.RUN.COMMON.check_result(raw, 1, length, output_len)
        traces = campaign.RUN.ANALYZE.load_traces(group["trace_dir"])
        workload = Path(report["settings"]["workload"])
        bucket, _ = campaign.WORKLOAD.bucket(workload, length)
        mapping = review.MATCH.request_mapping(
            raw, campaign.read(bucket)["rows"][:1], length
        )
        steady = review.STEADY.analyze(raw, traces, min_steps=16, edge_trim_steps=4)
        selected = [
            campaign.RUN.ANALYZE._selected(trace, set(mapping)) for trace in traces
        ]
        (records,) = [rows for rows in selected if rows]
        intervals = review.MATCH.interval_index(records, mapping, steady["windows"])
        if not intervals or any(
            step["actual_batch"] != 1 for step in intervals.values()
        ):
            raise ValueError("No stable B1 decode evidence")
        matched[arm] = {
            "key": (length, 1, 0),
            "mapping": mapping,
            "intervals": intervals,
            "evidence": {"case": case["id"]},
        }
        stats = entry["native"].get("statistics", {})
        (capacity,) = group["capacity"]
        fused_workspace = owner_bytes(capacity, "dsa.xm_fused_attention_workspace")
        fused_addresses = owner_bytes(capacity, "dsa.xm_fused_main_kv_host_locs")
        if bool(fused_workspace and fused_addresses) != arm.startswith("fused-"):
            raise ValueError(
                "The fused workspace and address table disagree with the arm"
            )
        if not group["decode_cuda_graph_enabled"]:
            raise ValueError("XM smoke requires CUDA Graph decode on all arms")
        out.append(
            {
                "arm": arm,
                "ttft_ms": raw["mean_ttft_ms"],
                "tpot_ms": raw["mean_tpot_ms"],
                "tbt_ms": steady["client"]["single_token_arrival_gap_ms"],
                "output_tokens_per_second": raw["output_throughput"],
                "nopd_decode_estimate_tokens_per_second": sample["analysis"][
                    "decode_only_estimate"
                ]["decode_throughput_tokens_per_second"],
                "physical_compute_slots": capacity["physical_compute_slots"],
                "backing_slots": capacity["backing_slots"],
                "retained_gpu_pool_bytes": capacity.get("retained_gpu_pool_bytes"),
                "index_hbm_bytes": owner_bytes(
                    capacity, "dsa.index_k_with_scale_buffer"
                ),
                "fused_workspace_hbm_bytes": fused_workspace,
                "fused_address_table_hbm_bytes": fused_addresses,
                "native_transfer": {
                    key: stats[key]
                    for key in (
                        "h2d_bytes",
                        "d2h_bytes",
                        "gpu_generated_copy_commands",
                        "cpu_publication_batches",
                        "doorbell_writes",
                        "gpu_future_batches",
                    )
                    if key in stats
                },
            }
        )
    contrasts = []
    for left, right in (
        ("resident", "fused-resident"),
        ("fused-resident", "fused-lookahead"),
        ("resident", "fused-lookahead"),
    ):
        if left in matched and right in matched:
            contrasts.append(
                {
                    "left": left,
                    "right": right,
                    **review.MATCH.compare_pair(matched[left], matched[right]),
                }
            )
    return {
        "scope": "Single real 16K document per arm, 48 generated tokens, one repeat",
        "identity": identity,
        "arms": out,
        "contrasts": contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.smoke)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
