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
        "fused": (True, False, "none", False),
        "fused-resident-first": (True, False, "none", False),
        "fused-resident-full": (True, False, "none", False),
        "devicegraph-prefetch": (False, True, "lookahead", False),
        "batched-on-demand": (False, True, "on_demand", False),
        "batched-prefetch": (False, True, "lookahead", False),
        "batched-prefetch-protected": (False, True, "lookahead", True),
        "batched-combined": (True, True, "lookahead", False),
        "batched-combined-protected": (True, True, "lookahead", True),
        "gpucommand-on-demand": (False, True, "on_demand", False),
        "gpucommand-prefetch": (False, True, "lookahead", False),
        "gpucommand-prefetch-protected": (False, True, "lookahead", True),
        "gpucommand-combined": (True, True, "lookahead", False),
        "gpucommand-combined-protected": (True, True, "lookahead", True),
        "gpucommand-combined-resident-first": (True, True, "lookahead", False),
        "gpucommand-combined-resident-first-protected": (True, True, "lookahead", True),
        "gpucommand-combined-resident-full": (True, True, "lookahead", False),
        "gpucommand-combined-resident-full-protected": (True, True, "lookahead", True),
    }

    def recipe(arm, *, budget=None, cohort_barrier=False):
        stage = original_recipe(arm, budget=budget, cohort_barrier=cohort_barrier)
        gpu_commands = arm.startswith("gpucommand-")
        if gpu_commands and segment_bytes > 0x7FFFFFFF:
            raise ValueError("gpu_commands segment bytes must fit a positive int32")
        backend = (
            "cpu_batch"
            if gpu_commands or arm.startswith("batched-")
            else "device_graph"
        )
        command_producer = "gpu_commands" if gpu_commands else "cpu_ranges"
        stage["variants"]["cpu"]["hisparse_config"][
            "xm_quest_transfer_backend"
        ] = backend
        config = stage["variants"]["cpu"]["hisparse_config"]
        if backend == "cpu_batch":
            config["xm_prefetch_segment_bytes"] = segment_bytes
            config["xm_prefetch_command_producer"] = command_producer
        stage["xm_adaptation"].update(
            transfer_backend=backend,
            command_producer=command_producer if backend == "cpu_batch" else None,
            producer=(
                "GPU byte-bounded copy and semaphore command buffer"
                if gpu_commands
                else (
                    "GPU complete-page descriptors"
                    if backend == "cpu_batch"
                    else "GPU device-graph launch"
                )
            ),
            publication=(
                "CPU publishes one prebuilt mixed command batch through Hopper RM GPFIFO"
                if gpu_commands
                else (
                    "CPU worker cuMemcpyBatchAsync"
                    if backend == "cpu_batch"
                    else "CUDA child memcpy graph"
                )
            ),
            required_publication_backend=("hopper_rm_gpfifo" if gpu_commands else None),
            per_operation_api_fallback_allowed=False if gpu_commands else None,
            transfer_scope=(
                "live complete Quest min/max pages"
                if backend == "cpu_batch"
                else "preallocated summary tensor"
            ),
            priority_mechanism=(
                "ce_gpu_command_semaphore_gate"
                if gpu_commands and config["xm_prefetch_protect"]
                else (
                    "ce_segment_stream_memory_gate"
                    if backend == "cpu_batch" and config["xm_prefetch_protect"]
                    else (
                        "independent_copy_stream"
                        if backend == "cpu_batch"
                        else "disabled"
                    )
                )
            ),
            priority_operations=(
                ["attention", "dispatch", "combine"]
                if backend == "cpu_batch" and config["xm_prefetch_protect"]
                else []
            ),
            segment_bytes=segment_bytes if backend == "cpu_batch" else None,
            batching_scope=(
                "GPU command list; CPU batch publication with one doorbell per nonempty list"
                if gpu_commands
                else (
                    "GPU logical list; CPU submits one batch API call per byte-bounded CE segment"
                    if backend == "cpu_batch"
                    else "CUDA child memcpy graph"
                )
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
            "scope": "Same segment byte budget with CE protection disabled or enabled",
            "logical_batches": "GPU descriptor lists",
            "cpu_ranges": "CPU cuMemcpyBatchAsync submission per segment",
            "gpu_commands": "GPU segment commands; CPU mixed-command batch publication",
        }
        return plan

    campaign.recipe = recipe
    campaign.parse = parse
    campaign.make_plan = make_plan
    return campaign


if __name__ == "__main__":
    load_campaign().main()
