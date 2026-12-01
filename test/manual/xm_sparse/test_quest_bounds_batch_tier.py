"""Real GPU-descriptor / CPU batch-copy summary transport correctness.

Linux/H800:
    PYTHONPATH=python pytest -q test/manual/xm_sparse/test_quest_bounds_batch_tier.py

The CUDA cases exercise the native producer and CPU publisher, without model
weights. They cover active full-page byte counts, stage reuse, request lifetime,
cross-step repairs, and eager / CUDA Graph score and selection parity.
"""

import importlib.util
from pathlib import Path
import sys
import time

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
ALGORITHMS = ROOT / "python/sglang/srt/mem_cache/sparsity/algorithms"
spec = importlib.util.spec_from_file_location(
    "quest_batch_configuration_under_test", ALGORITHMS / "quest_algorithm.py"
)
portable_algorithm = importlib.util.module_from_spec(spec)
spec.loader.exec_module(portable_algorithm)

GPU = pytest.mark.skipif(
    sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip,
    reason="Native GPU descriptor / CPU batch publishing requires Linux/NVIDIA",
)


def test_unknown_summary_transfer_backend_fails_before_allocating_storage():
    with pytest.raises(ValueError, match="backend"):
        portable_algorithm.QuestAlgorithm(
            128,
            64,
            torch.device("cpu"),
            xm_bounds_offload=True,
            xm_prefetch_mode="lookahead",
            xm_transfer_backend="unrecognized_transport",
        )


def make_pair(mode="on_demand", *, max_reqs=8):
    from sglang.srt.mem_cache.sparsity.algorithms.quest_algorithm import QuestAlgorithm

    reference = QuestAlgorithm(128, 64, torch.device("cuda"))
    tiered = QuestAlgorithm(
        128,
        64,
        torch.device("cuda"),
        xm_bounds_offload=True,
        xm_prefetch_mode=mode,
        xm_transfer_backend="cpu_batch",
    )
    for quest in (reference, tiered):
        quest.init_storage(2, 6, max_reqs, 512, 2, 32)
    return reference, tiered


def seed_requests(pair, lengths):
    """Use the actual mapped-host writers for each sparse request slot."""
    torch.manual_seed(771)
    keys = [
        torch.randn(1024, 2, 32, dtype=torch.bfloat16, device="cuda") for _ in range(8)
    ]
    pointers = torch.tensor(
        [key.data_ptr() for key in keys], dtype=torch.int64, device="cuda"
    )
    for request, length in lengths.items():
        indices = torch.arange(length, dtype=torch.int64, device="cuda")
        for quest in pair:
            quest.update_prefill_representations_fused(request, pointers, indices)
    torch.cuda.synchronize()
    return keys, pointers


def assert_persistent_state_equal(reference, tiered):
    torch.cuda.synchronize()
    for name in (
        "page_k_bounds",
        "running_k_min",
        "running_k_max",
        "running_token_count",
        "running_page_idx",
    ):
        torch.testing.assert_close(
            getattr(tiered, name).cpu(),
            getattr(reference, name).cpu(),
            atol=0,
            rtol=0,
            msg=name,
        )


def assert_selection_equal(expected, actual, lengths):
    for wanted, obtained in zip(expected, actual):
        torch.testing.assert_close(obtained, wanted, atol=0, rtol=0)
    for positions, actual_len, length in zip(
        actual[0].tolist(), actual[1].tolist(), lengths.tolist()
    ):
        assert actual_len == min(max(length, 0), 128)
        meaningful = positions[:actual_len]
        assert len(set(meaningful)) == len(meaningful)
        if meaningful:
            assert 0 <= min(meaningful) <= max(meaningful) < length


def counter_delta(tier, initial):
    final = tier.statistics()["counters"]
    return {name: final[name] - initial.get(name, 0) for name in final}


def read_without_lookahead(tier, layer, requests, page_counts, active_count):
    """Exercise a single native batch, excluding the tier's lookahead policy."""
    tier.engine.request_layer(layer, requests, page_counts, active_count)
    tier.engine.wait_layer(layer)
    return tier.stage_bounds[layer % 2 : layer % 2 + 1]


def assert_requested_prefixes(reference, stage, layer, requests, page_counts):
    torch.cuda.synchronize()
    for request in requests:
        complete = int(page_counts[request].item())
        torch.testing.assert_close(
            stage[0, request, :complete].cpu(),
            reference.page_k_bounds[layer, request, :complete].cpu(),
            atol=0,
            rtol=0,
        )


@GPU
def test_on_demand_uses_sparse_active_rows_and_only_complete_page_ranges():
    reference, tiered = make_pair()
    try:
        seed_requests((reference, tiered), {7: 193, 2: 65, 5: 321, 0: 129})
        tier = tiered.bounds_tier
        marker = 99
        tier.stage_bounds.fill_(marker)
        requests = torch.tensor([7, 2, 5, 0], dtype=torch.int64, device="cuda")
        active_count = torch.tensor([2], dtype=torch.int32, device="cuda")
        initial = tier.statistics()["counters"]
        tier.begin_step()
        stage = read_without_lookahead(
            tier, 0, requests, tiered.running_page_idx, active_count
        )
        assert_requested_prefixes(
            reference, stage, 0, [7, 2], tiered.running_page_idx
        )
        torch.cuda.synchronize()
        # Even populated inactive request slots are excluded by active_count.
        assert stage[0, [0, 5]].eq(marker).all().item()
        assert stage[0, 7, 3:].eq(marker).all().item()
        assert stage[0, 2, 1:].eq(marker).all().item()
        page_bytes = tier.backing_bounds[0, 0, 0].numel() * 2
        delta = counter_delta(tier, initial)
        assert delta["gpu_descriptors"] == 2
        assert delta["requested_bytes"] == 4 * page_bytes
        assert delta["completed_bytes"] == 4 * page_bytes
        assert delta["host_batch_api_calls"] == 1
        assert delta["errors"] == 0
        assert delta["completed_bytes"] < tier.backing_bounds[0].numel() * 2

        # Reordering the same request set does not recopy its covered ranges.
        initial = tier.statistics()["counters"]
        requests[:2].copy_(torch.tensor([2, 7], device="cuda"))
        stage = read_without_lookahead(
            tier, 0, requests, tiered.running_page_idx, active_count
        )
        assert_requested_prefixes(
            reference, stage, 0, [2, 7], tiered.running_page_idx
        )
        delta = counter_delta(tier, initial)
        assert delta["gpu_descriptors"] == 0
        assert delta["completed_bytes"] == 0
        assert delta["host_batch_api_calls"] == 0
        assert delta["reused_requests"] >= 2
    finally:
        tiered.close()


@GPU
@pytest.mark.parametrize("empty_kind", ["zero_active", "zero_pages", "empty_rows"])
def test_empty_active_work_never_submits_a_dma_copy(empty_kind):
    reference, tiered = make_pair()
    try:
        seed_requests((reference, tiered), {7: 193, 2: 129})
        tier = tiered.bounds_tier
        requests = torch.tensor([7, 2], dtype=torch.int64, device="cuda")
        active_count = torch.tensor([2], dtype=torch.int32, device="cuda")
        if empty_kind == "zero_active":
            active_count.zero_()
        elif empty_kind == "zero_pages":
            tiered.running_page_idx.zero_()
        else:
            requests = torch.empty(0, dtype=torch.int64, device="cuda")
            active_count.zero_()
        initial = tier.statistics()["counters"]
        tier.begin_step()
        read_without_lookahead(
            tier, 0, requests, tiered.running_page_idx, active_count
        )
        torch.cuda.synchronize()
        delta = counter_delta(tier, initial)
        assert delta["gpu_descriptors"] == 0
        assert delta["requested_bytes"] == 0
        assert delta["completed_bytes"] == 0
        assert delta["host_batch_api_calls"] == 0
        assert delta["errors"] == 0
    finally:
        tiered.close()


@GPU
def test_future_early_layers_reuse_and_repair_new_pages_and_requests():
    reference, tiered = make_pair("lookahead")
    try:
        _, pointers = seed_requests(
            (reference, tiered), {7: 255, 2: 129, 5: 65}
        )
        tier = tiered.bounds_tier
        requests = torch.tensor([7, 2], dtype=torch.int64, device="cuda")
        active_count = torch.tensor([2], dtype=torch.int32, device="cuda")
        tier.begin_step()
        for layer in range(reference.num_layers):
            stage = read_without_lookahead(
                tier, layer, requests, tiered.running_page_idx, active_count
            )
            assert_requested_prefixes(
                reference, stage, layer, [7, 2], tiered.running_page_idx
            )

        initial = tier.statistics()["counters"]
        tier.prefetch_next_step(requests, tiered.running_page_idx, active_count)
        # Publish one new full page after the future descriptors have captured
        # their existing 3+2-page coverage. Next-step demand must repair it.
        growing_request = torch.tensor([7], dtype=torch.int64, device="cuda")
        location = torch.tensor([400], dtype=torch.int64, device="cuda")
        for quest in (reference, tiered):
            quest.update_decode_representations_fused(
                pointers, growing_request, location
            )
            quest.maybe_finalize_decode_representations(growing_request)
        assert_persistent_state_equal(reference, tiered)
        assert tiered.running_page_idx[7].item() == 4

        requests = torch.tensor([2, 7, 5], dtype=torch.int64, device="cuda")
        active_count.fill_(3)
        tier.begin_step()
        for layer in range(reference.num_layers):
            stage = read_without_lookahead(
                tier, layer, requests, tiered.running_page_idx, active_count
            )
            assert_requested_prefixes(
                reference, stage, layer, [2, 7, 5], tiered.running_page_idx
            )
        page_bytes = tier.backing_bounds[0, 0, 0].numel() * 2
        delta = counter_delta(tier, initial)
        # Future early stages: 2*(3+2); repairs: 2*(1+1);
        # later demand layers: 2*(4+2+1) complete pages.
        assert delta["requested_bytes"] == 28 * page_bytes
        assert delta["completed_bytes"] == 28 * page_bytes
        assert delta["gpu_descriptors"] == 14
        assert delta["host_batch_api_calls"] == 6
        assert delta["future_batches"] >= 2
        assert delta["delta_requests"] >= 2
        assert delta["reused_requests"] >= 2
        assert delta["errors"] == 0
    finally:
        tiered.close()


@GPU
def test_request_generation_reuse_discards_old_future_coverage():
    reference, tiered = make_pair("lookahead")
    try:
        keys, pointers = seed_requests((reference, tiered), {7: 321, 2: 129})
        tier = tiered.bounds_tier
        requests = torch.tensor([7, 2], dtype=torch.int64, device="cuda")
        active_count = torch.tensor([2], dtype=torch.int32, device="cuda")
        tier.begin_step()
        for layer in range(reference.num_layers):
            read_without_lookahead(
                tier, layer, requests, tiered.running_page_idx, active_count
            )
        tier.prefetch_next_step(requests, tiered.running_page_idx, active_count)
        # The request slot now belongs to a shorter request with different K.
        for quest in (reference, tiered):
            quest.invalidate_request(7)
        for key in keys:
            key.add_(2)
        for quest in (reference, tiered):
            quest.update_prefill_representations_fused(
                7, pointers, torch.arange(129, device="cuda")
            )
        assert_persistent_state_equal(reference, tiered)
        tier.begin_step()
        for layer in range(reference.num_layers):
            stage = read_without_lookahead(
                tier, layer, requests, tiered.running_page_idx, active_count
            )
            assert_requested_prefixes(
                reference, stage, layer, [7, 2], tiered.running_page_idx
            )
        assert not tiered.page_valid[:, 7, 2:].any().item()
        assert tier.statistics()["counters"]["errors"] == 0
    finally:
        tiered.close()


@GPU
@pytest.mark.parametrize("mode", ["on_demand", "lookahead"])
@pytest.mark.parametrize("captured", [False, True])
def test_eager_and_graph_replay_match_valid_page_scores_and_topk(mode, captured):
    from sglang.srt.mem_cache.sparsity.algorithms.quest_score_kernel import quest_score

    reference, tiered = make_pair(mode)
    try:
        seed_requests((reference, tiered), {7: 255, 2: 193, 0: 321})
        requests = torch.tensor([7, 2, 0], dtype=torch.int64, device="cuda")
        lengths = torch.tensor([255, 193, 0], dtype=torch.int32, device="cuda")
        active_count = torch.tensor([2], dtype=torch.int32, device="cuda")
        queries = torch.randn(3, 8, 32, device="cuda")
        queries[:, 1] = -queries[:, 0]
        queries[2].zero_()
        pages = torch.arange(reference.max_pages_per_req, device="cuda")[None, :]

        def step():
            for quest in (reference, tiered):
                quest.prepare_step(lengths, begin_summary_step=False)
            tiered.begin_summary_step(requests, lengths, active_count)
            outputs = []
            full_page_count = reference.running_page_idx[requests, None]
            valid = (pages < full_page_count) & (lengths[:, None] > 0)
            for layer in range(reference.start_layer, reference.end_layer):
                expected = reference.retrieve_topk(queries, layer, requests, lengths)
                actual = tiered.retrieve_topk(queries, layer, requests, lengths)
                offset = layer - reference.start_layer
                stage = tiered.bounds_tier.stage_bounds[offset % 2 : offset % 2 + 1]
                expected_score = quest_score(
                    queries.float(), reference.page_k_bounds, requests, offset
                )
                actual_score = quest_score(queries.float(), stage, requests, 0)
                # Unrequested partial / tail pages never enter the comparison.
                # Clones retain each parity stage before its later reuse.
                outputs.append(
                    (
                        expected,
                        actual,
                        expected_score.masked_fill(~valid, float("-inf")).clone(),
                        actual_score.masked_fill(~valid, float("-inf")).clone(),
                    )
                )
            return outputs

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        if captured:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = step()
            torch.cuda.synchronize()
        initial = tiered.summary_offload_statistics()["counters"]
        for swapped in (False, True, False):
            requests.copy_(
                torch.tensor([2, 7, 0] if swapped else [7, 2, 0], device="cuda")
            )
            lengths.copy_(
                torch.tensor([193, 255, 0] if swapped else [255, 193, 0], device="cuda")
            )
            queries.add_(0.015625)
            if captured:
                graph.replay()
            else:
                outputs = step()
            torch.cuda.synchronize()
            for expected, actual, expected_score, actual_score in outputs:
                assert_selection_equal(expected, actual, lengths)
                torch.testing.assert_close(actual_score, expected_score, atol=0, rtol=0)
        tier = tiered.bounds_tier
        page_bytes = tier.backing_bounds[0, 0, 0].numel() * 2
        delta = counter_delta(tier, initial)
        assert delta["completed_bytes"] == 3 * reference.num_layers * 6 * page_bytes
        assert delta["gpu_descriptors"] == 3 * reference.num_layers * 2
        assert delta["host_batch_api_calls"] == 3 * reference.num_layers
        assert delta["errors"] == 0
        assert not tier.statistics()["copies_preallocated_request_and_context_rows"]
        assert tier.statistics()["native_graph_count"] == 0
    finally:
        tiered.close()


@GPU
def test_finish_step_finalizes_once_and_excludes_zero_length_padded_slots():
    reference, tiered = make_pair("lookahead")
    try:
        _, pointers = seed_requests((reference, tiered), {7: 63, 2: 62, 0: 190})
        requests = torch.tensor([7, 2, 0, 0], dtype=torch.int64, device="cuda")
        lengths = torch.tensor([64, 63, 0, 0], dtype=torch.int32, device="cuda")
        active_count = torch.tensor([2], dtype=torch.int32, device="cuda")
        locations = torch.tensor([400, 401, 402, 403], dtype=torch.int64, device="cuda")
        for expected_counts in ((0, 63), (1, 0)):
            tiered.begin_summary_step(requests, lengths, active_count)
            tiered.finish_summary_step(pointers, locations)
            reference.update_decode_representations_fused(
                pointers, requests[:2], locations[:2]
            )
            reference.maybe_finalize_decode_representations(requests[:2])
            assert_persistent_state_equal(reference, tiered)
            assert tuple(tiered.running_token_count[[7, 2]].tolist()) == expected_counts
            assert tiered.running_token_count[0].item() == 62
            assert tiered._summary_req_indices.tolist() == [7, 2, -1, -1]
            lengths[:2].add_(1)
        assert tiered.running_page_idx[[7, 2]].tolist() == [1, 1]
    finally:
        tiered.close()


@GPU
def test_dummy_graph_write_locations_preserve_state_then_accept_real_requests():
    reference, tiered = make_pair("lookahead")
    try:
        # A populated slot makes accidental dummy transfers and finalization
        # observable immediately, instead of waiting for a whole page to fill.
        keys, pointers = seed_requests((reference, tiered), {0: 191, 7: 63, 2: 62})
        requests = torch.zeros(4, dtype=torch.int64, device="cuda")
        lengths = torch.ones(4, dtype=torch.int32, device="cuda")
        active_count = torch.tensor([4], dtype=torch.int32, device="cuda")
        locations = torch.zeros(4, dtype=torch.int64, device="cuda")
        queries = torch.zeros(4, 8, 32, device="cuda")
        initial = tiered.summary_offload_statistics()["counters"]

        def step():
            tiered.prepare_step(lengths, begin_summary_step=False)
            tiered.begin_summary_step(
                requests, lengths, active_count, resolved_write_locs=locations
            )
            for layer in range(tiered.start_layer, tiered.end_layer):
                tiered.retrieve_topk(queries, layer, requests, lengths)
            tiered.finish_summary_step(pointers, locations)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(2):
                step()
        torch.cuda.current_stream().wait_stream(stream)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            step()
        for _ in range(4):
            graph.replay()
            assert_persistent_state_equal(reference, tiered)
            assert tiered._summary_req_indices.tolist() == [-1, -1, -1, -1]
        delta = counter_delta(tiered.bounds_tier, initial)
        assert delta["gpu_descriptors"] == 0
        assert delta["requested_bytes"] == 0
        assert delta["completed_bytes"] == 0
        assert delta["host_batch_api_calls"] == 0
        assert delta["gpu_errors"] == 0
        assert delta["errors"] == 0

        # Replay the same captured graph with real resolved rows. The two
        # loc=0 rows stay excluded despite positive lengths and num_real=4.
        requests.copy_(torch.tensor([7, 2, 0, 0], device="cuda"))
        lengths.copy_(torch.tensor([64, 63, 1, 1], device="cuda"))
        locations.copy_(torch.tensor([400, 401, 0, 0], device="cuda"))
        for expected_counts in ((0, 63), (1, 0)):
            graph.replay()
            reference.update_decode_representations_fused(
                pointers, requests[:2], locations[:2]
            )
            reference.maybe_finalize_decode_representations(requests[:2])
            assert_persistent_state_equal(reference, tiered)
            assert tiered._summary_req_indices.tolist() == [7, 2, -1, -1]
            assert tuple(tiered.running_token_count[[7, 2]].tolist()) == expected_counts
            assert tiered.running_token_count[0].item() == 63
            assert tiered.running_page_idx[0].item() == 2
            lengths[:2].add_(1)
        delta = counter_delta(tiered.bounds_tier, initial)
        assert delta["gpu_descriptors"] > 0
        assert delta["completed_bytes"] > 0
        assert delta["host_batch_api_calls"] > 0
        assert delta["gpu_errors"] == 0
        assert delta["errors"] == 0
    finally:
        tiered.close()


@GPU
def test_two_entry_native_queue_survives_repeated_stage_reuse_and_close():
    from sglang.srt.mem_cache.sparsity.algorithms.quest_bounds_batch_tier import (
        QuestBoundsBatchTier,
    )

    tier = QuestBoundsBatchTier(
        (4, 8, 8, 2, 32, 2), "cuda", prefetch_mode="on_demand", queue_depth=2
    )
    try:
        tier.backing_bounds[..., 0].fill_(-2)
        tier.backing_bounds[..., 1].fill_(3)
        requests = torch.tensor([7, 2, 5], dtype=torch.int64, device="cuda")
        page_counts = torch.zeros(8, dtype=torch.int32, device="cuda")
        page_counts[requests] = torch.tensor([3, 2, 1], dtype=torch.int32, device="cuda")
        active_count = torch.tensor([3], dtype=torch.int32, device="cuda")
        initial = tier.statistics()["counters"]
        for _ in range(20):
            tier.begin_step()
            for layer in range(tier.layers):
                stage = read_without_lookahead(
                    tier, layer, requests, page_counts, active_count
                )
                # Device-side consumers keep the stream dependency in the
                # stress sequence; no CPU synchronization per layer is needed.
                assert stage.is_cuda
                stage[:, 7, :3].clone()
        torch.cuda.synchronize()
        page_bytes = tier.backing_bounds[0, 0, 0].numel() * 2
        delta = counter_delta(tier, initial)
        assert delta["completed_bytes"] == 20 * tier.layers * 6 * page_bytes
        assert delta["gpu_descriptors"] == 20 * tier.layers * 3
        assert delta["host_batch_api_calls"] == 20 * tier.layers
        assert delta["errors"] == 0
    finally:
        tier.close()
        tier.close()
    assert tier.closed


@GPU
def test_synchronized_statistics_remain_stable_while_cpu_worker_polls_idle():
    reference, tiered = make_pair("on_demand")
    try:
        seed_requests((reference, tiered), {7: 193, 2: 129})
        tier = tiered.bounds_tier
        requests = torch.tensor([7, 2], dtype=torch.int64, device="cuda")
        active_count = torch.tensor([2], dtype=torch.int32, device="cuda")
        tier.begin_step()
        stage = read_without_lookahead(
            tier, 0, requests, tiered.running_page_idx, active_count
        )
        assert_requested_prefixes(
            reference, stage, 0, [7, 2], tiered.running_page_idx
        )
        completed = tier.statistics(synchronize=True)
        assert completed["counters"]["host_batch_api_calls"] == 1
        assert completed["counters"]["completed_bytes"] > 0
        assert "cpu_idle_polls" not in completed
        assert "cpu_idle_polls" not in completed["counters"]

        live_before = tier.statistics(synchronize=False)
        assert "cpu_idle_polls" in live_before
        assert "cpu_idle_polls" in live_before["counters"]
        deadline = time.monotonic() + 1
        while True:
            # Keep the real publisher alive and let its idle poll count move;
            # no new request or DMA is issued between capacity snapshots.
            time.sleep(0.01)
            live_after = tier.statistics(synchronize=False)
            if live_after["cpu_idle_polls"] > live_before["cpu_idle_polls"]:
                break
            assert time.monotonic() < deadline, "CPU worker stopped idle polling"
        assert tier.statistics(synchronize=True) == completed
        assert live_after["counters"]["host_batch_api_calls"] == 1
        assert live_after["counters"]["completed_bytes"] == completed["completed_bytes"]
        assert live_after["counters"]["errors"] == 0
    finally:
        tiered.close()
