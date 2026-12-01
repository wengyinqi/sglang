"""Qwen/Quest GPU descriptors and CPU batch-publication ablations.

Reuse the existing source/workload-bound correctness and performance gates,
with distinct recipes for the old device-graph and new CPU-batch transports.
"""

import importlib.util
import argparse
from pathlib import Path
import sys


def load_campaign(*, segment_bytes=1 << 20):
    if type(segment_bytes) is not int or not 0 < segment_bytes <= (1 << 63) - 1:
        raise ValueError("Prefetch segment bytes must be a positive integer")
    path = Path(__file__).with_name("campaign.py")
    spec = importlib.util.spec_from_file_location("quest_batch_campaign_base", path)
    campaign = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(campaign)
    original_recipe = campaign.recipe
    original_parse = campaign.parse
    original_make_plan = campaign.make_plan
    campaign.BASE_COMMIT = "5d1c8c55f2fe16733671165c76b3bd8d3bca2ddb"
    campaign.ARMS = {
        "baseline": (False, False, "none", False),
        "devicegraph-prefetch": (False, True, "lookahead", False),
        "batched-on-demand": (False, True, "on_demand", False),
        "batched-prefetch": (False, True, "lookahead", False),
        "batched-prefetch-protected": (False, True, "lookahead", True),
        "batched-combined": (True, True, "lookahead", False),
        "batched-combined-protected": (True, True, "lookahead", True),
    }

    def recipe(arm, *, budget=None, cohort_barrier=False):
        stage = original_recipe(arm, budget=budget, cohort_barrier=cohort_barrier)
        backend = "cpu_batch" if arm.startswith("batched-") else "device_graph"
        stage["variants"]["cpu"]["hisparse_config"][
            "xm_quest_transfer_backend"
        ] = backend
        config = stage["variants"]["cpu"]["hisparse_config"]
        if backend == "cpu_batch":
            config["xm_prefetch_segment_bytes"] = segment_bytes
        stage["xm_adaptation"].update(
            transfer_backend=backend,
            producer=(
                "GPU complete-page descriptors"
                if backend == "cpu_batch"
                else "GPU device-graph launch"
            ),
            publication=(
                "CPU worker cuMemcpyBatchAsync"
                if backend == "cpu_batch"
                else "CUDA child memcpy graph"
            ),
            transfer_scope=(
                "live complete Quest min/max pages"
                if backend == "cpu_batch"
                else "preallocated summary tensor"
            ),
            priority_mechanism=(
                "ce_segment_stream_memory_gate"
                if backend == "cpu_batch" and config["xm_prefetch_protect"]
                else "independent_copy_stream" if backend == "cpu_batch" else "disabled"
            ),
            priority_operations=(
                ["attention", "dispatch", "combine"]
                if backend == "cpu_batch" and config["xm_prefetch_protect"]
                else []
            ),
            segment_bytes=segment_bytes if backend == "cpu_batch" else None,
            batching_scope=(
                "GPU logical list; CPU submits one batch API call per byte-bounded CE segment"
                if backend == "cpu_batch"
                else "CUDA child memcpy graph"
            ),
        )
        if not stage["variants"]["cpu"]["hisparse_config"]["xm_quest_bounds_offload"]:
            stage["xm_adaptation"].update(
                producer="disabled", publication="disabled", transfer_scope="disabled"
            )
        return stage

    def parse(argv=None):
        nonlocal segment_bytes
        parser = argparse.ArgumentParser(add_help=False)
        parser.add_argument("--prefetch-segment-bytes", type=int, default=segment_bytes)
        options, remaining = parser.parse_known_args(
            sys.argv[1:] if argv is None else argv
        )
        if not 0 < options.prefetch_segment_bytes <= (1 << 63) - 1:
            parser.error("Prefetch segment bytes must be positive")
        segment_bytes = options.prefetch_segment_bytes
        args = original_parse(remaining)
        args.prefetch_segment_bytes = segment_bytes
        return args

    def make_plan(args):
        plan = original_make_plan(args)
        plan["settings"]["xm_prefetch_segment_bytes"] = segment_bytes
        plan["settings"]["priority_ablation"] = {
            "scope": "Same CPU segment byte budget with CE protection disabled or enabled",
            "logical_batches": "GPU descriptor lists",
            "physical_segments": "CPU cuMemcpyBatchAsync submissions",
        }
        return plan

    campaign.recipe = recipe
    campaign.parse = parse
    campaign.make_plan = make_plan
    return campaign


if __name__ == "__main__":
    load_campaign().main()
