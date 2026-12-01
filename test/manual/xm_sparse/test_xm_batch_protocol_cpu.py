"""CPU checks of actual batch-transport lifecycle and backend call ordering.

These execute the repository methods with CPU tensors and control-flow fakes;
the companion CUDA tests validate descriptor production and physical copies.
"""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call
from dataclasses import dataclass, field
from typing import Optional
import json
import math

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
ALGORITHM_SOURCE = (
    ROOT / "python/sglang/srt/mem_cache/sparsity/algorithms/quest_algorithm.py"
)
BACKEND_SOURCE = (
    ROOT / "python/sglang/srt/layers/attention/flashinfer_hisparse_backend.py"
)
spec = importlib.util.spec_from_file_location(
    "quest_batch_protocol_under_test", ALGORITHM_SOURCE
)
algorithm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(algorithm)


def actual_method(source, owner_name, method_name, **namespace):
    tree = ast.parse(source.read_text(encoding="utf-8"))
    owner = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == owner_name
    )
    method = next(
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name == method_name
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            method,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return namespace[method_name]


def test_begin_masks_padded_duplicate_slots_and_finish_publishes_after_finalization():
    quest = algorithm.QuestAlgorithm(
        128,
        64,
        torch.device("cpu"),
        xm_bounds_offload=True,
        xm_prefetch_mode="lookahead",
        xm_transfer_backend="cpu_batch",
    )
    quest._step_transfer_req_buf = torch.zeros(8, dtype=torch.int64)
    quest._step_transfer_row_const = torch.arange(8)
    quest.running_page_idx = torch.tensor([4, 0, 2, 0, 0, 0, 0, 3], dtype=torch.int32)
    requests = torch.tensor([7, 2, 0, 0], dtype=torch.int64)
    lengths = torch.tensor([255, 129, 0, 321], dtype=torch.int32)
    active_count = torch.tensor([2], dtype=torch.int32)
    trace = Mock()
    quest.bounds_tier = SimpleNamespace(
        begin_step=trace.begin,
        prefetch_next_step=trace.prefetch,
        engine=SimpleNamespace(mark_forward_end=trace.mark_forward_end),
    )
    quest.update_decode_representations_fused = trace.update
    quest.maybe_finalize_decode_representations = trace.finalize
    pointers = object()
    locations = torch.tensor([20, 21, 22, 23], dtype=torch.int64)

    quest.begin_summary_step(requests, lengths, active_count)
    assert quest._summary_req_indices.tolist() == [7, 2, -1, -1]
    assert requests.tolist() == [7, 2, 0, 0]
    assert (
        quest._summary_req_indices.data_ptr() == quest._step_transfer_req_buf.data_ptr()
    )
    assert quest._summary_active_count is active_count
    quest.finish_summary_step(pointers, locations)
    assert trace.mock_calls == [
        call.begin(),
        call.update(
            pointers, quest._summary_req_indices, locations, active_count=active_count
        ),
        call.finalize(quest._summary_req_indices, active_count=active_count),
        call.prefetch(quest._summary_req_indices, quest.running_page_idx, active_count),
        call.mark_forward_end(active_count),
    ]


@pytest.mark.parametrize("prefetch_mode", ["on_demand", "lookahead"])
def test_batch_finish_requires_request_epoch_before_any_summary_write(prefetch_mode):
    quest = algorithm.QuestAlgorithm(
        128,
        64,
        torch.device("cpu"),
        xm_bounds_offload=True,
        xm_prefetch_mode=prefetch_mode,
        xm_transfer_backend="cpu_batch",
    )
    quest.update_decode_representations_fused = Mock()
    quest.maybe_finalize_decode_representations = Mock()
    with pytest.raises(RuntimeError, match="begin_summary_step"):
        quest.finish_summary_step(object(), object())
    quest.update_decode_representations_fused.assert_not_called()
    quest.maybe_finalize_decode_representations.assert_not_called()


@pytest.mark.parametrize("fused", [False, True])
def test_real_backend_finishes_summary_once_after_last_attention(fused):
    forward = actual_method(
        BACKEND_SOURCE, "FlashInferHiSparseDecodeBackend", "forward_decode", torch=torch
    )
    trace = Mock()
    active_count = torch.tensor([2], dtype=torch.int32)
    pointers = object()
    locations = torch.tensor([20, 21, 22, 23], dtype=torch.int64)
    pool = SimpleNamespace(
        set_kv_buffer=trace.write_kv,
        k_data_ptrs=pointers,
        _resolve_write_loc=Mock(return_value=locations),
    )
    quest = SimpleNamespace(
        start_layer=2,
        end_layer=6,
        bounds_tier=object(),
        xm_transfer_backend="cpu_batch",
        xm_prefetch_protect=False,
        begin_summary_step=trace.begin,
        finish_summary_step=trace.finish,
        retrieve_topk=Mock(return_value=(torch.zeros(4, 128), None)),
    )
    backend = SimpleNamespace(
        _current_bs=4,
        _cached_sm_scale=1.0,
        _cached_logits_soft_cap=0.0,
        _prefetch_protection_ready=set(),
        coord=SimpleNamespace(num_real_reqs=active_count),
        quest=quest,
        xm_fused_retrieval_attention=fused,
        _run_fused_attention=trace.attention,
        _run_separate_attention=trace.attention,
    )
    batch = SimpleNamespace(
        req_pool_indices=torch.tensor([7, 2, 0, 0]),
        seq_lens=torch.tensor([64, 63, 0, 0]),
        out_cache_loc=torch.tensor([40, 41, 42, 43]),
        token_to_kv_pool=pool,
    )
    for layer_id in range(2, 6):
        forward(
            backend,
            object(),
            object(),
            object(),
            SimpleNamespace(layer_id=layer_id),
            batch,
            save_kv_cache=True,
        )
    trace.begin.assert_called_once_with(
        batch.req_pool_indices,
        batch.seq_lens,
        active_count,
        resolved_write_locs=locations,
    )
    trace.finish.assert_called_once_with(pointers, locations)
    assert trace.attention.call_count == 4
    assert trace.write_kv.call_count == 4
    names = [entry[0] for entry in trace.mock_calls]
    assert names == [
        "begin",
        "write_kv",
        "attention",
        "write_kv",
        "attention",
        "write_kv",
        "attention",
        "write_kv",
        "attention",
        "finish",
    ]


@pytest.mark.parametrize("condition", ["attention_failure", "no_kv_write"])
def test_real_backend_does_not_publish_without_completed_token_attention(condition):
    forward = actual_method(
        BACKEND_SOURCE, "FlashInferHiSparseDecodeBackend", "forward_decode", torch=torch
    )
    finish = Mock()
    attention = Mock(return_value="output")
    if condition == "attention_failure":
        attention.side_effect = RuntimeError("injected attention failure")
    quest = SimpleNamespace(
        start_layer=2,
        end_layer=6,
        xm_transfer_backend="cpu_batch",
        xm_prefetch_protect=False,
        finish_summary_step=finish,
        retrieve_topk=Mock(return_value=(None, None)),
    )
    backend = SimpleNamespace(
        _current_bs=2,
        _cached_sm_scale=1.0,
        _cached_logits_soft_cap=0.0,
        _prefetch_protection_ready=set(),
        quest=quest,
        xm_fused_retrieval_attention=True,
        _run_fused_attention=attention,
    )
    batch = SimpleNamespace(
        req_pool_indices=torch.tensor([7, 2]),
        seq_lens=torch.tensor([64, 63]),
        out_cache_loc=torch.tensor([40, 41]),
        token_to_kv_pool=SimpleNamespace(set_kv_buffer=Mock()),
    )
    args = (backend, object(), object(), object(), SimpleNamespace(layer_id=5), batch)
    if condition == "attention_failure":
        with pytest.raises(RuntimeError, match="injected attention failure"):
            forward(*args, save_kv_cache=True)
    else:
        assert forward(*args, save_kv_cache=False) == "output"
    finish.assert_not_called()


@pytest.mark.parametrize(
    "requests,lengths,locations,expected",
    [
        ([0, 0, 0, 0], [1, 1, 1, 1], [0, 0, 0, 0], [-1, -1, -1, -1]),
        ([7, 2, 0, 0], [255, 129, 1, 1], [20, 0, 0, 0], [7, -1, -1, -1]),
        ([7, 2, 5, 0], [255, 129, 0, 1], [20, 21, 22, 0], [7, 2, -1, -1]),
    ],
)
def test_begin_excludes_unresolved_model_graph_writes(
    requests,
    lengths,
    locations,
    expected,
):
    quest = algorithm.QuestAlgorithm(
        128,
        64,
        torch.device("cpu"),
        xm_bounds_offload=True,
        xm_prefetch_mode="lookahead",
        xm_transfer_backend="cpu_batch",
    )
    quest._step_transfer_req_buf = torch.zeros(8, dtype=torch.int64)
    quest._step_transfer_row_const = torch.arange(8)
    quest.bounds_tier = SimpleNamespace(begin_step=Mock())
    backing_pointer = quest._step_transfer_req_buf.data_ptr()
    quest.begin_summary_step(
        torch.tensor(requests, dtype=torch.int64),
        torch.tensor(lengths, dtype=torch.int32),
        torch.tensor([4], dtype=torch.int32),
        resolved_write_locs=torch.tensor(locations, dtype=torch.int64),
    )
    assert quest._summary_req_indices.tolist() == expected
    assert quest._summary_req_indices.data_ptr() == backing_pointer
    quest.bounds_tier.begin_step.assert_called_once()


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def top_definition(path, name, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    node = next(node for node in tree.body if getattr(node, "name", None) == name)
    exec(
        compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace
    )
    return namespace[name]


def test_cpu_batch_protection_and_segmentation_are_real_configuration_fields():
    base = ROOT / "python/sglang/srt/mem_cache/sparsity"
    config_type = top_definition(
        base / "core/sparse_coordinator.py",
        "SparseConfig",
        dict(dataclass=dataclass, field=field, Optional=Optional, math=math),
    )
    parser = top_definition(
        base / "factory.py",
        "_parse_sparse_config",
        dict(json=json, math=math, SparseConfig=config_type),
    )
    config = dict(
        algorithm="quest",
        xm_quest_bounds_offload=True,
        xm_quest_prefetch_mode="lookahead",
        xm_quest_transfer_backend="cpu_batch",
        xm_prefetch_protect=True,
        xm_prefetch_segment_bytes=4096,
    )
    result = parser(
        SimpleNamespace(hisparse_config=json.dumps(config), enable_hisparse=True)
    )
    assert result.xm_prefetch_protect is True
    assert result.xm_prefetch_segment_bytes == 4096
    assert not result.sparse_extra_config
    quest = algorithm.QuestAlgorithm(
        128,
        64,
        torch.device("cpu"),
        xm_bounds_offload=True,
        xm_prefetch_mode="lookahead",
        xm_transfer_backend="cpu_batch",
        xm_prefetch_protect=True,
        xm_prefetch_segment_bytes=4096,
    )
    assert quest.xm_prefetch_protect is True
    assert quest.xm_prefetch_segment_bytes == 4096
    for value in (0, -1, True, 1.5, 1 << 63):
        config["xm_prefetch_segment_bytes"] = value
        with pytest.raises(ValueError, match="segment"):
            parser(
                SimpleNamespace(
                    hisparse_config=json.dumps(config), enable_hisparse=True
                )
            )


def test_priority_stream_and_operation_forwarding_preserves_device_graph_contract():
    native = Mock()
    stream = object()
    tier_method = actual_method(
        ALGORITHM_SOURCE.with_name("quest_bounds_batch_tier.py"),
        "QuestBoundsBatchTier",
        "set_protected",
    )
    tier = SimpleNamespace(protect=True, engine=SimpleNamespace(protect=native))
    tier_method(tier, True, operation="dispatch", stream=stream)
    tier_method(tier, False, operation="dispatch", stream=stream)
    assert native.mock_calls == [
        call(True, operation="dispatch", stream=stream),
        call(False, operation="dispatch", stream=stream),
    ]
    tier.protect = False
    tier_method(tier, True, operation="attention", stream=stream)
    assert native.call_count == 2
    for backend in ("cpu_batch", "device_graph"):
        quest = algorithm.QuestAlgorithm(
            128,
            64,
            torch.device("cpu"),
            xm_bounds_offload=True,
            xm_prefetch_mode="lookahead",
            xm_transfer_backend=backend,
            xm_prefetch_protect=True,
        )
        forwarded = Mock()
        quest.bounds_tier = SimpleNamespace(set_protected=forwarded)
        quest.set_prefetch_protected(True, operation="combine", stream=stream)
        if backend == "cpu_batch":
            forwarded.assert_called_once_with(True, operation="combine", stream=stream)
        else:
            forwarded.assert_called_once_with(True)


def test_cpu_batch_memory_reserves_priority_state_and_extended_counters():
    memory = load_module(
        ROOT / "python/sglang/srt/mem_cache/sparsity/quest_memory.py",
        "priority_memory_cpu",
    )
    dims = (128, 64, 0, 4, 8, 512, 2, 32)
    device_graph = memory.estimate_quest_storage_bytes(*dims, xm_bounds_offload=True)
    cpu_batch = memory.estimate_quest_storage_bytes(
        *dims,
        xm_bounds_offload=True,
        xm_transfer_backend="cpu_batch",
    )
    # Fixed native/tier state 204 + 44R replaces DeviceGraph's 116 bytes.
    assert cpu_batch - device_graph == 204 + 44 * 8 - 116


def test_protected_campaign_uses_same_segment_cap_and_binds_correctness(tmp_path):
    wrapper = load_module(
        ROOT / "benchmark/xm_sparse/batched_dma_campaign.py",
        "priority_campaign_cpu",
    )
    campaign = wrapper.load_campaign(segment_bytes=4096)
    for plain, protected in (
        ("batched-prefetch", "batched-prefetch-protected"),
        ("batched-combined", "batched-combined-protected"),
    ):
        configs = [
            campaign.recipe(arm)["variants"]["cpu"]["hisparse_config"]
            for arm in (plain, protected)
        ]
        assert [config["xm_prefetch_segment_bytes"] for config in configs] == [
            4096,
            4096,
        ]
        assert [config["xm_prefetch_protect"] for config in configs] == [False, True]
    proof = tmp_path / "correctness.json"
    wrong_recipe = wrapper.load_campaign().recipe(
        "batched-prefetch-protected", cohort_barrier=True
    )
    proof.write_text(
        json.dumps(
            dict(
                status="success",
                phase="correctness",
                source_fingerprint={"sha256": "same"},
                workload_identity=None,
                settings=dict(
                    model="local-model",
                    input_lens=[512],
                    disable_cuda_graph=False,
                    xm_correctness_cohort_barrier=True,
                ),
                cases=[
                    dict(
                        arm="batched-prefetch-protected",
                        status="success",
                        stage=wrong_recipe,
                    )
                ],
            )
        ),
        encoding="utf-8",
    )
    args = SimpleNamespace(
        correctness_campaign=proof,
        model="local-model",
        input_lens=[512],
        disable_cuda_graph=False,
        arms=["batched-prefetch-protected"],
    )
    with pytest.raises(ValueError, match="exact cohort control recipe"):
        campaign.correctness_gate(
            args,
            dict(
                source_fingerprint={"sha256": "same"},
                workload_identity=None,
            ),
        )


def test_segment_cli_is_written_to_the_bound_campaign_plan(tmp_path):
    wrapper = load_module(
        ROOT / "benchmark/xm_sparse/batched_dma_campaign.py",
        "priority_cli_cpu",
    )
    campaign = wrapper.load_campaign()
    args = campaign.parse(
        [
            "--model",
            "local-model",
            "--workload",
            str(tmp_path / "workload.json"),
            "--output-dir",
            str(tmp_path / "result"),
            "--input-lens",
            "512",
            "--concurrencies",
            "1",
            "--repeats",
            "1",
            "--prefetch-segment-bytes",
            "4096",
            "--arms",
            "batched-prefetch",
            "batched-prefetch-protected",
        ]
    )
    plan = campaign.make_plan(args)
    assert plan["settings"]["xm_prefetch_segment_bytes"] == 4096
    assert len(plan["cases"]) == 2
    for case in plan["cases"]:
        assert (
            case["stage"]["variants"]["cpu"]["hisparse_config"][
                "xm_prefetch_segment_bytes"
            ]
            == 4096
        )
        assert case["stage"]["xm_adaptation"]["segment_bytes"] == 4096


def test_priority_gpu_state_has_one_named_allocation_despite_owner_aliases():
    ledger_test = load_module(
        ROOT / "test/manual/mpu_stages/test_quest_memory_ledger.py",
        "priority_ledger_fixture_cpu",
    )
    coordinator = ledger_test.fixture("cpu")
    gate = ledger_test.Tensor(901, 20, (5,))
    coordinator.quest_algorithm.bounds_tier = SimpleNamespace(
        backing_bounds=ledger_test.Tensor(902, 128, kind="cpu"),
        priority_gate=gate,
        transfer_tensor_owners=(gate, gate),
    )
    result = ledger_test.LEDGER.collect_quest_memory(coordinator)
    assert result["allocated_prefetch_priority_state_bytes"] == 20
    shapes = result["retained_gpu_pool_shapes"]
    gate_allocation = shapes["quest.bounds_tier.priority_gate"]["allocation_group"]
    for key in (
        "quest.bounds_tier.transfer_tensor_owners.0",
        "quest.bounds_tier.transfer_tensor_owners.1",
    ):
        assert shapes[key]["allocation_group"] == gate_allocation
