"""Native CE segment waits and GPU stage semaphores on Linux/NVIDIA."""

import sys
import time

import pytest
import torch


pytestmark = pytest.mark.skipif(
    sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip,
    reason="Real CE priority tests require Linux NVIDIA CUDA",
)


def make_tier(*, protect=True, segment_bytes=4096):
    from sglang.srt.mem_cache.sparsity.algorithms.quest_bounds_batch_tier import (
        QuestBoundsBatchTier,
    )

    tier = QuestBoundsBatchTier(
        (4, 4, 64, 2, 32, 2), "cuda", prefetch_mode="lookahead",
        protect=protect, segment_bytes=segment_bytes,
    )
    values = torch.arange(tier.backing_bounds.numel(), dtype=torch.int64) % 101
    tier.backing_bounds.copy_(values.reshape(tier.backing_bounds.shape))
    tier.stage_bounds.fill_(-123)
    requests = torch.tensor([3, 0, 2], dtype=torch.int64, device="cuda")
    pages = torch.tensor([37, 0, 53, 64], dtype=torch.int32, device="cuda")
    tier._test_stage_snapshot = torch.empty_like(tier.stage_bounds, device="cpu", pin_memory=True)
    tier._test_gate_snapshot = torch.empty(5, dtype=torch.int32, device="cpu", pin_memory=True)
    torch.cuda.synchronize()
    return tier, requests, pages


def paused_snapshot(tier):
    # Allocate both host destinations before closing CE. Observation itself
    # only queues D2H copies and a model-stream wait, never a GPU allocation.
    tier._test_stage_snapshot.copy_(tier.stage_bounds, non_blocking=True)
    tier._test_gate_snapshot.copy_(tier.priority_gate, non_blocking=True)
    torch.cuda.current_stream().synchronize()
    return tier._test_stage_snapshot, tier._test_gate_snapshot


def wait_submitted(tier, target=1):
    deadline = time.monotonic() + 5
    while True:
        counters = tier.statistics(synchronize=False)["counters"]
        if counters["submitted_batches"] >= target:
            return counters
        assert time.monotonic() < deadline, "CPU publisher did not publish GPU descriptors"
        time.sleep(0.001)


def assert_payload(tier, requests, pages, layer=0):
    for request in requests.tolist():
        count = pages[request].item()
        torch.testing.assert_close(
            tier.stage_bounds[layer % 2, request, :count].cpu(),
            tier.backing_bounds[layer, request, :count], atol=0, rtol=0,
        )
        assert tier.stage_bounds[layer % 2, request, count:].eq(-123).all().item()
    assert tier.stage_bounds[layer % 2, 1].eq(-123).all().item()


@pytest.mark.parametrize("operation", ["attention", "dispatch", "combine"])
def test_each_stage_holds_ce_until_gpu_resume(operation):
    tier, requests, pages = make_tier()
    try:
        tier.set_protected(True, operation=operation)
        torch.cuda.synchronize()
        tier.begin_step()
        tier.engine.request_layer(0, requests, pages)
        torch.cuda.current_stream().synchronize()
        pending = wait_submitted(tier)
        assert pending["submitted_segments"] > 1
        assert pending["checkpoint_commands"] == pending["submitted_segments"]
        assert pending["completed_batches"] == 0
        # No fresh GPU allocation inside a closed-gate window: cudaMalloc may
        # synchronize every stream, including the intentionally waiting CE.
        stage_snapshot, gate_snapshot = paused_snapshot(tier)
        assert stage_snapshot[0].eq(-123).all().item()
        assert gate_snapshot[0].item() == 1 << ("attention", "dispatch", "combine").index(operation)
        tier.set_protected(False, operation=operation)
        tier.engine.wait_layer(0)
        torch.cuda.synchronize()
        assert_payload(tier, requests, pages)
        counters = tier.statistics()["counters"]
        assert counters["submitted_batches"] == counters["gpu_batches"] == counters["completed_batches"] == 1
        assert counters["host_batch_api_calls"] == counters["submitted_segments"] == counters["completed_segments"]
        assert counters["requested_bytes"] == counters["submitted_bytes"] == counters["completed_bytes"]
        assert tier.statistics()["max_submitted_segment_bytes"] <= 4096
        assert counters[operation + "_pauses"] == counters[operation + "_resumes"] == 1
        assert counters["errors"] == counters["gpu_errors"] == 0
    finally:
        tier.close()


def test_nested_same_stage_and_overlapping_stages_do_not_resume_early():
    tier, requests, pages = make_tier()
    try:
        tier.set_protected(True)
        tier.set_protected(True)
        tier.set_protected(True, operation="dispatch")
        tier.begin_step()
        tier.engine.request_layer(0, requests, pages)
        torch.cuda.current_stream().synchronize()
        wait_submitted(tier)
        tier.set_protected(False)
        torch.cuda.current_stream().synchronize()
        assert paused_snapshot(tier)[1][0].item() == 3
        tier.set_protected(False)
        torch.cuda.current_stream().synchronize()
        stage_snapshot, gate_snapshot = paused_snapshot(tier)
        assert gate_snapshot[0].item() == 2
        assert stage_snapshot[0].eq(-123).all().item()
        tier.set_protected(False, operation="dispatch")
        tier.engine.wait_layer(0)
        assert_payload(tier, requests, pages)
        counters = tier.statistics()["counters"]
        assert counters["attention_pauses"] == counters["attention_resumes"] == 2
        assert counters["dispatch_pauses"] == counters["dispatch_resumes"] == 1
    finally:
        tier.close()


def test_model_graph_captures_gpu_gate_updates_and_replays_with_ce_waits():
    tier, requests, pages = make_tier()
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            tier.begin_step()
            tier.engine.request_layer(0, requests, pages)
            tier.engine.wait_layer(0)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            tier.begin_step()
            tier.engine.request_layer(0, requests, pages)
            for operation in ("attention", "dispatch", "combine"):
                tier.set_protected(True, operation=operation)
                torch.cuda._sleep(100000)
                tier.set_protected(False, operation=operation)
            tier.engine.wait_layer(0)
        initial = tier.statistics()["counters"]
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        assert_payload(tier, requests, pages)
        final = tier.statistics()["counters"]
        for operation in ("attention", "dispatch", "combine"):
            assert final[operation + "_pauses"] - initial[operation + "_pauses"] == 5
            assert final[operation + "_resumes"] - initial[operation + "_resumes"] == 5
        assert final["checkpoint_commands"] == final["submitted_segments"]
        assert tier.priority_gate.eq(0).all().item()
    finally:
        tier.close()


@pytest.mark.parametrize("synchronize_before_close", [False, True])
def test_close_releases_abandoned_or_still_queued_protected_stage(synchronize_before_close):
    tier, requests, pages = make_tier()
    tier.begin_step()
    torch.cuda._sleep(1000000)
    tier.set_protected(True, operation="combine")
    tier.engine.request_layer(0, requests, pages, next_step=True)
    if synchronize_before_close:
        torch.cuda.current_stream().synchronize()
        wait_submitted(tier)
    start = time.monotonic()
    tier.close()
    assert time.monotonic() - start < 5
    assert tier.engine.handle == 0
    assert tier.priority_gate[0].item() == 0
    tier.close()


def test_unprotected_control_uses_identical_segment_budget_without_ce_waits():
    tier, requests, pages = make_tier(protect=False)
    try:
        tier.begin_step()
        tier.engine.request_layer(0, requests, pages)
        tier.engine.wait_layer(0)
        assert_payload(tier, requests, pages)
        counters = tier.statistics()["counters"]
        assert counters["host_batch_api_calls"] == counters["submitted_segments"] > 1
        assert counters["checkpoint_commands"] == 0
        assert tier.statistics()["max_submitted_segment_bytes"] <= 4096
        assert counters["submitted_batches"] == counters["completed_batches"] == 1
        assert tier.priority_gate.eq(0).all().item()
    finally:
        tier.close()


def test_parallel_scope_release_does_not_wait_later_summary_work_on_first_stream():
    from sglang.srt.mem_cache.sparsity.prefetch_priority import prefetch_priority_scope

    tier, requests, pages = make_tier()
    try:
        first, last = torch.cuda.Stream(), torch.cuda.Stream()
        first.wait_stream(torch.cuda.current_stream())
        last.wait_stream(torch.cuda.current_stream())
        scope_first = prefetch_priority_scope("dispatch", device=0, stream=first)
        scope_last = prefetch_priority_scope("dispatch", device=0, stream=last)
        scope_first.__enter__()
        scope_last.__enter__()
        with torch.cuda.stream(first):
            torch.cuda._sleep(100000)
            scope_first.__exit__(None, None, None)
            tier.begin_step()
            tier.engine.request_layer(0, requests, pages)
            # This later summary wait cannot be captured in the last scope's
            # completion dependency: CE is still held by that last scope.
            tier.engine.wait_layer(0)
        with torch.cuda.stream(last):
            torch.cuda._sleep(100000)
            scope_last.__exit__(None, None, None)
        torch.cuda.synchronize()
        assert_payload(tier, requests, pages)
        counters = tier.statistics()["counters"]
        assert counters["dispatch_pauses"] == counters["dispatch_resumes"] == 1
        assert tier.priority_gate.eq(0).all().item()
    finally:
        tier.close()


def test_registry_event_pool_reuses_events_in_captured_model_graph():
    from sglang.srt.mem_cache.sparsity.prefetch_priority import prefetch_priority_scope

    tier, requests, pages = make_tier()
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for operation in ("attention", "dispatch", "combine"):
                with prefetch_priority_scope(operation, device=0):
                    torch.cuda._sleep(10000)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            tier.begin_step()
            tier.engine.request_layer(0, requests, pages)
            for _ in range(2):
                for operation in ("attention", "dispatch", "combine"):
                    with prefetch_priority_scope(operation, device=0):
                        torch.cuda._sleep(10000)
            tier.engine.wait_layer(0)
        initial = tier.statistics()["counters"]
        for _ in range(3):
            graph.replay()
        torch.cuda.synchronize()
        assert_payload(tier, requests, pages)
        final = tier.statistics()["counters"]
        for operation in ("attention", "dispatch", "combine"):
            assert final[operation + "_pauses"] - initial[operation + "_pauses"] == 6
            assert final[operation + "_resumes"] - initial[operation + "_resumes"] == 6
        assert tier.priority_gate.eq(0).all().item()
    finally:
        tier.close()


def test_graph_publication_fence_returns_before_protected_tail_and_payload_complete():
    tier, requests, pages = make_tier()
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        tail = torch.cuda.Event()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            tier.begin_step()
            tier.set_protected(True, operation="combine")
            tier.engine.request_layer(0, requests, pages, next_step=True)
            tier.engine.mark_forward_end()
            torch.cuda._sleep(100000000)
            tier.set_protected(False, operation="combine")
        target = tier.engine.publication_target()
        graph.replay()
        tail.record()
        tier.engine.wait_forward_publication(target)
        # Commands are published, while GPU compute and gated CE payload are
        # still outstanding. The fence did not synchronize payload completion.
        assert not tail.query()
        assert tier.statistics(synchronize=False)["counters"]["completed_batches"] == 0
        tail.synchronize()
        tier.engine.wait_layer(0)
        assert_payload(tier, requests, pages)
        counters = tier.statistics()["counters"]
        assert counters["submitted_batches"] == counters["completed_batches"] == 1
    finally:
        tier.close()
