"""Portable resident-first configuration, recipe and HBM accounting guards."""

import ast
import importlib.util
from pathlib import Path
from typing import Sequence

import pytest
import torch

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


@pytest.mark.parametrize("value", ["true", 1, None])
def test_full_attention_rejects_non_boolean_configuration(value):
    with pytest.raises(ValueError, match="must be a boolean"):
        CONFIG.parse(dict(
            algorithm="quest", xm_fused_retrieval_attention=True,
            xm_fused_resident_first=True, xm_fused_resident_full_attention=value,
        ))


def test_full_attention_requires_resident_first_and_remains_an_explicit_control():
    with pytest.raises(ValueError, match="requires"):
        CONFIG.parse(dict(
            algorithm="quest", xm_fused_retrieval_attention=True,
            xm_fused_resident_full_attention=True,
        ))
    with pytest.raises(ValueError, match="requires"):
        CONFIG.parse(dict(
            algorithm="quest", xm_fused_resident_first=True,
            xm_fused_resident_full_attention=True,
        ))
    two_stage = CONFIG.parse(dict(
        algorithm="quest", xm_fused_retrieval_attention=True,
        xm_fused_resident_first=True,
    ))
    full = CONFIG.parse(dict(
        algorithm="quest", xm_fused_retrieval_attention=True,
        xm_fused_resident_first=True, xm_fused_resident_full_attention=True,
    ))
    assert two_stage.xm_fused_resident_full_attention is False
    assert full.xm_fused_resident_full_attention is True
    assert not full.sparse_extra_config


@pytest.mark.parametrize("two_stage_arm,full_arm", [
    ("fused-resident-first", "fused-resident-full"),
    ("gpucommand-combined-resident-first", "gpucommand-combined-resident-full"),
    ("gpucommand-combined-resident-first-protected", "gpucommand-combined-resident-full-protected"),
])
def test_full_attention_recipes_preserve_two_stage_comparison_controls(two_stage_arm, full_arm):
    old = BATCHED.recipe(two_stage_arm)
    new = BATCHED.recipe(full_arm)
    config = dict(new["variants"]["cpu"]["hisparse_config"])
    assert config.pop("xm_fused_resident_full_attention") is True
    assert config == old["variants"]["cpu"]["hisparse_config"]
    assert new["variants"]["hbm"] == old["variants"]["hbm"]
    parsed = CONFIG.parse(new["variants"]["cpu"]["hisparse_config"])
    assert parsed.xm_fused_resident_first and parsed.xm_fused_resident_full_attention


def test_full_attention_does_not_double_charge_resident_order_metadata():
    dimensions = dict(
        top_k=2048, quest_page_size=64, start_layer=0, end_layer=48,
        max_reqs=4, max_context_len=32768, kv_heads=4, head_dim=128,
        device_buffer_size=2048, device_token_capacity=4 * 2048,
        xm_fused_retrieval_attention=True, xm_fused_resident_first=True,
    )
    two_stage = MEMORY.estimate_quest_auxiliary_bytes(**dimensions)
    full = MEMORY.estimate_quest_auxiliary_bytes(
        **dimensions, xm_fused_resident_full_attention=True
    )
    assert full == two_stage
    with pytest.raises(ValueError, match="requires"):
        MEMORY.estimate_quest_auxiliary_bytes(
            **(dimensions | {"xm_fused_resident_first": False}),
            xm_fused_resident_full_attention=True,
        )


@pytest.fixture
def cpu_workspace_type():
    """Execute actual owner allocation on CPU without importing a CUDA JIT."""
    source = ROOT / "python/sglang/jit_kernel/fused_hisparse_tma_mma.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    definition = next(item for item in tree.body if getattr(item, "name", None) == "FusedHiSparseTMAMMAWorkspace")

    class Parent:
        def __init__(self, *, device, max_bs, top_k, **unused):
            self.device = device
            self.max_bs, self.top_k = max_bs, top_k

        def memory_usage(self):
            return {}

    namespace = dict(
        torch=torch, Sequence=Sequence, FusedHiSparseTMAWorkspace=Parent,
        NUM_Q_HEADS=32, NUM_KV_HEADS=4, NUM_SPLITS=16,
    )
    exec(compile(ast.Module(body=[definition], type_ignores=[]), str(source), "exec"), namespace)
    return namespace["FusedHiSparseTMAMMAWorkspace"]


@pytest.mark.parametrize("max_bs,top_k", [(1, 128), (4, 2048), (12, 2048)])
def test_full_attention_actual_owner_allocation_eliminates_hbm_score_workspace(cpu_workspace_type, max_bs, top_k):
    common = dict(
        device=torch.device("cpu"), max_bs=max_bs, top_k=top_k,
        hot_buffer_size=top_k, item_size_bytes=1024,
        host_k_layers=[], host_v_layers=[], resident_first=True,
    )
    two_stage = cpu_workspace_type(**common)
    full = cpu_workspace_type(**common, resident_full_attention=True)
    assert full.resident_logits is None and full.resident_split_qk_mean is None
    assert full.resident_pipeline_stats.shape == (max_bs, 4, 16, 4)
    assert full.resident_pipeline_stats.dtype == torch.int32
    old_usage, usage = two_stage.memory_usage(), full.memory_usage()
    assert usage["resident_order_indices_bytes"] == old_usage["resident_order_indices_bytes"] == max_bs * top_k * 4
    assert usage["resident_order_counts_bytes"] == old_usage["resident_order_counts_bytes"] == max_bs * 4
    assert old_usage["resident_logits_workspace_bytes"] == max_bs * 32 * top_k * 4
    assert usage.get("resident_logits_workspace_bytes", 0) == 0
    assert usage.get("resident_split_qk_mean_bytes", 0) == 0
    assert usage["resident_pipeline_stats_bytes"] == max_bs * 4 * 16 * 4 * 4


@pytest.mark.parametrize("value", ["true", 1, None])
def test_full_attention_workspace_rejects_non_boolean_mode(cpu_workspace_type, value):
    with pytest.raises(ValueError, match="boolean"):
        cpu_workspace_type(
            device=torch.device("cpu"), max_bs=1, top_k=2048,
            hot_buffer_size=2048, item_size_bytes=1024, host_k_layers=[], host_v_layers=[],
            resident_first=True, resident_full_attention=value,
        )


def test_full_attention_workspace_rejects_mode_without_resident_first(cpu_workspace_type):
    with pytest.raises(ValueError, match="requires"):
        cpu_workspace_type(
            device=torch.device("cpu"), max_bs=1, top_k=2048,
            hot_buffer_size=2048, item_size_bytes=1024, host_k_layers=[], host_v_layers=[],
            resident_full_attention=True,
        )
