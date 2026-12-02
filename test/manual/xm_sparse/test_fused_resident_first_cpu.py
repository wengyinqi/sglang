"""Portable resident-first configuration, recipe and HBM accounting guards."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CONFIG = load(
    "test/manual/xm_sparse/test_config_and_campaign.py", "resident_first_config_helpers"
)
MEMORY = load(
    "python/sglang/srt/mem_cache/sparsity/quest_memory.py", "resident_first_memory"
)
BATCHED = load(
    "benchmark/xm_sparse/batched_dma_campaign.py", "resident_first_batch_campaign"
).load_campaign()


@pytest.mark.parametrize("value", ["true", 1, None])
def test_resident_first_rejects_non_boolean_configuration(value):
    with pytest.raises(ValueError, match="must be a boolean"):
        CONFIG.parse(
            dict(
                algorithm="quest",
                xm_fused_retrieval_attention=True,
                xm_fused_resident_first=value,
            )
        )


def test_resident_first_requires_fused_path_and_remains_an_explicit_control():
    with pytest.raises(ValueError, match="requires fused"):
        CONFIG.parse(dict(algorithm="quest", xm_fused_resident_first=True))
    selected = CONFIG.parse(
        dict(algorithm="quest", xm_fused_retrieval_attention=True)
    )
    resident = CONFIG.parse(
        dict(
            algorithm="quest",
            xm_fused_retrieval_attention=True,
            xm_fused_resident_first=True,
        )
    )
    assert selected.xm_fused_resident_first is False
    assert resident.xm_fused_resident_first is True
    assert not resident.sparse_extra_config


@pytest.mark.parametrize(
    "selected_arm,resident_arm,protected",
    [
        ("fused", "fused-resident-first", False),
        ("gpucommand-combined", "gpucommand-combined-resident-first", False),
        (
            "gpucommand-combined-protected",
            "gpucommand-combined-resident-first-protected",
            True,
        ),
    ],
)
def test_recipes_change_only_tile_order_in_cpu_configuration(
    selected_arm, resident_arm, protected
):
    old = BATCHED.recipe(selected_arm)
    new = BATCHED.recipe(resident_arm)
    old_config = old["variants"]["cpu"]["hisparse_config"]
    new_config = dict(new["variants"]["cpu"]["hisparse_config"])
    assert new_config.pop("xm_fused_resident_first") is True
    assert new_config == old_config
    assert new["variants"]["hbm"] == old["variants"]["hbm"]
    parsed = CONFIG.parse(new["variants"]["cpu"]["hisparse_config"])
    assert parsed.xm_fused_resident_first is True
    assert parsed.xm_prefetch_protect is protected
    if resident_arm.startswith("gpucommand-"):
        assert parsed.xm_prefetch_command_producer == "gpu_commands"
        assert new["xm_adaptation"]["required_publication_backend"] == "hopper_rm_gpfifo"


@pytest.mark.parametrize("max_reqs,top_k", [(1, 128), (4, 2048), (12, 2048)])
def test_order_owners_are_reserved_once_in_hbm_budget(max_reqs, top_k):
    dimensions = dict(
        top_k=top_k,
        quest_page_size=64,
        start_layer=0,
        end_layer=48,
        max_reqs=max_reqs,
        max_context_len=32768,
        kv_heads=4,
        head_dim=128,
        device_buffer_size=2048,
        device_token_capacity=max_reqs * 2048,
        xm_fused_retrieval_attention=True,
    )
    selected = MEMORY.estimate_quest_auxiliary_bytes(**dimensions)
    resident = MEMORY.estimate_quest_auxiliary_bytes(
        **dimensions, xm_fused_resident_first=True
    )
    # This estimator reserves cache/selector metadata. FP32 QK scores and the
    # split diagnostic belong to attention workspace, like the existing partials;
    # the backend inventory and its separate accounting cover those owners.
    assert resident - selected == 4 * max_reqs * (top_k + 1)
    with pytest.raises(ValueError, match="requires fused"):
        MEMORY.estimate_quest_auxiliary_bytes(
            **(dimensions | {"xm_fused_retrieval_attention": False}),
            xm_fused_resident_first=True,
        )
