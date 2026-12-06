"""Black-white tables and figures from accepted trained-index experiments."""

import argparse
import csv
import importlib.util
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent


def module(name):
    spec = importlib.util.spec_from_file_location(
        "giga_index_report_" + name, HERE / (name + ".py")
    )
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def rows(accepted, memory):
    result = []
    for arm in memory:
        samples = [
            row
            for row in accepted["performance"]["client_metrics"]
            if row["arm"] == arm
        ]
        phases = memory[arm]["snapshots"]
        idle = [
            snapshot for snapshot in phases if snapshot["context"]["phase"] == "idle"
        ][-1]
        regions = [
            region
            for region in idle["logical_regions"]
            if str(region["device"]).startswith("cuda")
        ]
        keys = sum(
            region["logical_content_bytes"]
            for region in regions
            if region["content"] == "indexer_k_vectors"
        )
        scales = sum(
            region["logical_content_bytes"]
            for region in regions
            if region["content"] == "indexer_k_scales"
        )
        result.append(
            {
                "arm": arm,
                "gpu_index_k_mib": keys / 2**20,
                "gpu_index_scale_mib": scales / 2**20,
                "gpu_index_total_mib": (keys + scales) / 2**20,
                "named_cache_and_backend_mib": memory[arm]["idle_named_budget"][
                    "total_bytes"
                ]
                / 2**20,
                "mean_ttft_ms": mean(sample["mean_ttft_ms"] for sample in samples),
                "mean_tpot_ms": mean(sample["mean_tpot_ms"] for sample in samples),
                "mean_tbt_ms": (
                    mean(sample["mean_tbt_ms"] for sample in samples)
                    if all(sample.get("mean_tbt_ms") is not None for sample in samples)
                    else None
                ),
                "mean_complete_request_output_tokens_per_second": mean(
                    sample["complete_request_output_throughput"] for sample in samples
                ),
            }
        )
    baseline = result[0]
    for row in result:
        row["index_hbm_saved_mib"] = (
            baseline["gpu_index_total_mib"] - row["gpu_index_total_mib"]
        )
        row["net_named_cache_saved_mib"] = (
            baseline["named_cache_and_backend_mib"] - row["named_cache_and_backend_mib"]
        )
        row["tpot_change_vs_resident_percent"] = 100 * (
            row["mean_tpot_ms"] / baseline["mean_tpot_ms"] - 1
        )
        row["throughput_change_vs_resident_percent"] = 100 * (
            row["mean_complete_request_output_tokens_per_second"]
            / baseline["mean_complete_request_output_tokens_per_second"]
            - 1
        )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--capacity-review", type=Path)
    args = parser.parse_args(argv)
    campaign = json.loads(args.campaign.read_text(encoding="utf-8"))
    review = module("kindex_review")
    arms = tuple(campaign.get("arms", review.CAMPAIGN.ARMS))
    batch = campaign["metric_contract"]["same_batch"]
    accepted = {
        "correctness": review.review_correctness(campaign),
        "performance": review.review_performance(campaign),
    }
    memory = {}
    diagnostics = {}
    input_identities = [
        {
            "path": str(args.campaign.resolve()),
            **review.CAMPAIGN.identity(args.campaign),
        }
    ]
    for case in campaign["diagnostics"]:
        review.verify_case(case)
        directory = Path(case["output"])
        for relative in case["receipt"]:
            artifact = directory / relative
            if artifact.is_file():
                input_identities.append(
                    {
                        "path": str(artifact.resolve()),
                        **review.CAMPAIGN.identity(artifact),
                    }
                )
        if case["task"] == "memory":
            memory[case["arm"]] = module("kindex_memory").review(
                directory / "memory", expected_batch=batch
            )
        elif case["task"] == "profile":
            profile = json.loads(
                (directory / "profile.json").read_text(encoding="utf-8")
            )
            traces = review.RUN.ANALYZE.load_traces(directory / "forward-trace")
            diagnostics[case["arm"]] = module("kindex_diagnostics").analyze(
                directory / "decode.sqlite",
                profile,
                traces,
                dependency_spans=any(arm.startswith("fused-") for arm in arms),
            )
            roles = diagnostics[case["arm"]]["roles"]
            fused = case["arm"].startswith("fused-")
            if fused != ("fused_retrieval_attention" in roles):
                raise ValueError(
                    "Configured fusion differs from the measured kernel path"
                )
            if fused and "hisparse_resolve" in roles:
                raise ValueError(
                    "Fused decode still executes the standalone payload resolve kernel"
                )
    if set(memory) != set(arms) or set(diagnostics) != set(arms):
        raise ValueError("Missing arm memory or profiling evidence")
    table = rows(accepted, memory)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir / "trained-index-summary.csv").open(
        "w", newline="", encoding="utf-8-sig"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "black",
            "text.color": "black",
            "axes.labelcolor": "black",
        }
    )
    figure, axes = plt.subplots(1, 3, figsize=(11, 3.6), layout="constrained")
    labels = [arm.replace("fused-", "Fused\n") for arm in memory]
    hatches = ["", "///", "xxx", "..", "++", "\\\\"]
    for axis, key, title in zip(
        axes,
        (
            "gpu_index_total_mib",
            "mean_tpot_ms",
            "mean_complete_request_output_tokens_per_second",
        ),
        ("Index K + scale (MiB)", "Client TPOT (ms)", "Output throughput (tok/s)"),
    ):
        bars = axis.bar(
            labels,
            [row[key] for row in table],
            color="white",
            edgecolor="black",
            linewidth=1.2,
        )
        for bar, hatch in zip(bars, hatches):
            bar.set_hatch(hatch)
            axis.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{bar.get_height():.2f}",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        axis.set_title(title, fontsize=11)
        axis.margins(y=0.2)
    figure.savefig(args.output_dir / "trained-index-ablation.pdf")
    figure.savefig(args.output_dir / "trained-index-ablation.png", dpi=220)
    plt.close(figure)
    output = {
        "status": "passed",
        "source": campaign["source"],
        "workload_identity": campaign["workload_identity"],
        "table": table,
        "accepted": accepted,
        "memory": memory,
        "diagnostics": diagnostics,
        "input_identities": input_identities,
    }
    for case in campaign["correctness"] + [
        case for block in campaign["paired_blocks"] for case in block["cases"]
    ]:
        for relative in case["receipt"]:
            artifact = Path(case["output"]) / relative
            if artifact.is_file():
                input_identities.append(
                    {
                        "path": str(artifact.resolve()),
                        **review.CAMPAIGN.identity(artifact),
                    }
                )
    if args.capacity_review:
        claimed = json.loads(args.capacity_review.read_text(encoding="utf-8"))
        capacity = module("kindex_capacity").review_target(claimed["campaign"])
        if claimed["points"] != capacity["points"]:
            raise ValueError(
                "Capacity review differs from independently replayed raw evidence"
            )
        input_identities.append(
            {
                "path": str(args.capacity_review.resolve()),
                **review.CAMPAIGN.identity(args.capacity_review),
            }
        )
        if capacity.get("status") != "passed" or capacity.get("target_points") != len(
            capacity["campaign"]["cases"]
        ):
            raise ValueError("Capacity figure requires all accepted target points")
        output["capacity"] = capacity
        figure, axis = plt.subplots(figsize=(6, 3.8), layout="constrained")
        for arm, marker in zip(
            capacity["campaign"]["geometries"], ("o", "s", "^", "v", "D", "x")
        ):
            selected = [point for point in capacity["points"] if point["arm"] == arm]
            loads = sorted({point["client_concurrency"] for point in selected})
            values = [
                mean(
                    point["complete_request_output_throughput"]
                    for point in selected
                    if point["client_concurrency"] == load
                )
                for load in loads
            ]
            axis.plot(
                loads,
                values,
                color="black",
                marker=marker,
                markerfacecolor="white",
                label=arm,
            )
        axis.set(xlabel="Client concurrency", ylabel="Output throughput (tok/s)")
        axis.legend(frameon=False)
        figure.savefig(args.output_dir / "trained-index-capacity.pdf")
        figure.savefig(args.output_dir / "trained-index-capacity.png", dpi=220)
        plt.close(figure)
    (args.output_dir / "trained-index-report.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf-8"
    )
    print(args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
