"""CPU checks of actual batch-transport lifecycle and backend call ordering.

These execute the repository methods with CPU tensors and control-flow fakes;
the companion CUDA tests validate descriptor production and physical copies.
"""

import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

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
