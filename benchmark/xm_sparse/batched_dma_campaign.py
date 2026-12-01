"""Qwen/Quest GPU descriptors and CPU batch-publication ablations.

Reuse the existing source/workload-bound correctness and performance gates,
with distinct recipes for the old device-graph and new CPU-batch transports.
"""

import importlib.util
from pathlib import Path


def load_campaign():
    path = Path(__file__).with_name("campaign.py")
    spec = importlib.util.spec_from_file_location("quest_batch_campaign_base", path)
    campaign = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(campaign)
    original_recipe = campaign.recipe
    campaign.BASE_COMMIT = "5d1c8c55f2fe16733671165c76b3bd8d3bca2ddb"
    campaign.ARMS = {
        "baseline": (False, False, "none", False),
        "devicegraph-prefetch": (False, True, "lookahead", False),
        "batched-on-demand": (False, True, "on_demand", False),
        "batched-prefetch": (False, True, "lookahead", False),
        "batched-combined": (True, True, "lookahead", False),
    }

    def recipe(arm, *, budget=None, cohort_barrier=False):
        stage = original_recipe(arm, budget=budget, cohort_barrier=cohort_barrier)
        backend = "cpu_batch" if arm.startswith("batched-") else "device_graph"
        stage["variants"]["cpu"]["hisparse_config"]["xm_quest_transfer_backend"] = (
            backend
        )
        stage["xm_adaptation"].update(
            transfer_backend=backend,
            producer="GPU complete-page descriptors"
            if backend == "cpu_batch"
            else "GPU device-graph launch",
            publication="CPU worker cudaMemcpyBatchAsync"
            if backend == "cpu_batch"
            else "CUDA child memcpy graph",
            transfer_scope="live complete Quest min/max pages"
            if backend == "cpu_batch"
            else "preallocated summary tensor",
        )
        if not stage["variants"]["cpu"]["hisparse_config"]["xm_quest_bounds_offload"]:
            stage["xm_adaptation"].update(
                producer="disabled", publication="disabled", transfer_scope="disabled"
            )
        return stage

    campaign.recipe = recipe
    return campaign


if __name__ == "__main__":
    load_campaign().main()
