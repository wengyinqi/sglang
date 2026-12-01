"""Real Hopper native commandbuffer production and single-doorbell publication.

Opt in only after the RM publisher's standalone CE probe succeeds. This suite
uses the portable CPU test's independent native-word decoder, never an encoder
to manufacture expected GPU command contents.
"""

import os
import sys
import time

import pytest
import torch

from test_xm_dma_commands_cpu import decode_hopper_methods


pytestmark = pytest.mark.skipif(
    os.environ.get("SGLANG_RUN_XM_NATIVE_COMMAND_GPU_TESTS") != "1"
    or sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip,
    reason="Requires opt-in Linux Hopper GPU and verified native RM command publisher",
)

MARKER = -123


def make_tier(*, protect=True, queue_depth=8, mode="lookahead"):
    from sglang.srt.mem_cache.sparsity.algorithms.quest_bounds_batch_tier import QuestBoundsBatchTier

    tier = QuestBoundsBatchTier(
        (4, 4, 64, 2, 32, 2), "cuda", prefetch_mode=mode,
        protect=protect, queue_depth=queue_depth, segment_bytes=4096,
        command_producer="gpu_commands",
    )
    values = torch.arange(tier.backing_bounds.numel(), dtype=torch.int64) % 101
    tier.backing_bounds.copy_(values.reshape(tier.backing_bounds.shape))
    tier.stage_bounds.fill_(MARKER)
    requests = torch.tensor([3, 0, 2, -1], dtype=torch.int64, device="cuda")
    pages = torch.tensor([37, 0, 53, 64], dtype=torch.int32, device="cuda")
    active = torch.tensor([3], dtype=torch.int32, device="cuda")
    tier._test_stage_host = torch.empty_like(tier.stage_bounds, device="cpu", pin_memory=True)
    tier._test_gate_host = torch.empty(5, dtype=torch.int32, device="cpu", pin_memory=True)
    tier._test_source_address = int(tier.backing_uva_ptr.item())
    torch.cuda.synchronize()
    info = tier.statistics()
    assert info["command_producer"] == "gpu_commands"
    assert info["publication_backend"] == "hopper_rm_gpfifo"
    assert info["doorbell_backend"] == "hopper_usermode_mmio"
    assert info["counters"]["host_batch_api_calls"] == 0
    return tier, requests, pages, active


def wait_published(tier, target):
    deadline = time.monotonic() + 5
    while True:
        counters = tier.statistics(synchronize=False)["counters"]
        if (counters["cpu_publication_batches"] >= target
                and counters["doorbell_writes"] >= target
                and counters["submitted_batches"] >= target):
            return counters
        assert time.monotonic() < deadline, "Native RM publisher did not accept commandbuffer"
        time.sleep(0.001)


def paused_snapshot(tier):
    # Host destinations were allocated before closing the gate. This readback
    # issues no cudaMalloc or global synchronization on the waiting CE channel.
    tier._test_stage_host.copy_(tier.stage_bounds, non_blocking=True)
    tier._test_gate_host.copy_(tier.priority_gate, non_blocking=True)
    torch.cuda.current_stream().synchronize()
    return tier._test_stage_host, tier._test_gate_host


def counter_delta(tier, initial):
    final = tier.statistics()["counters"]
    return {key: final[key] - initial.get(key, 0) for key in final}


def assert_publication_conservation(counters, tier):
    assert counters["host_batch_api_calls"] == 0
    assert counters["cpu_publication_batches"] == counters["doorbell_writes"] == counters["submitted_batches"]
    assert counters["submitted_batches"] == counters["gpu_batches"] == counters["completed_batches"]
    assert counters["requested_bytes"] == counters["submitted_bytes"] == counters["completed_bytes"]
    assert counters["submitted_descriptors"] == counters["gpu_descriptors"]
    assert counters["gpu_generated_copy_commands"] == counters["segment_descriptors"]
    assert counters["gpu_generated_checkpoint_commands"] == counters["checkpoint_commands"]
    assert counters["submitted_segments"] == counters["completed_segments"]
    assert counters["errors"] == counters["gpu_errors"] == 0
    # These fields come from the RM provider's actual GPFIFO/MMIO publication,
    # rather than the Engine bookkeeping that consumes GPU header counters.
    current = tier.statistics()
    provider = current["publication_provider"]
    assert provider["publications"] == current["counters"]["cpu_publication_batches"]
    assert provider["native_doorbell_writes"] == current["counters"]["doorbell_writes"]
    assert provider["published_dwords"] == current["counters"]["gpu_generated_command_dwords"]
    assert provider["gpfifo_entries_per_publication"] == 2
    assert provider["cpu_transfer_interpretations"] == provider["cuda_owned_queue_writes"] == 0


def assert_command_snapshot(tier, snapshot, layer, ranges, *, protected=True):
    """Check native words against independently computed complete-page ranges.

    ranges maps request slot to (first_complete_page, page_count); GPU atomic
    compaction may reorder requests, so byte-pair coverage is order independent.
    """
    assert snapshot["dwords"] == len(snapshot["words"]) <= tier.engine.command_capacity_dwords
    assert snapshot["stage"] == layer % 2
    assert snapshot["ranges"] == sum(count > 0 for _, count in ranges.values())
    operations = decode_hopper_methods(snapshot["words"])
    ready_address = tier.engine.ready.data_ptr() + (layer % 2) * 4
    assert operations[-2] == {"kind": "release", "address": ready_address, "value": 1}
    completion_address = operations[-1]["address"]
    assert completion_address > 0 and completion_address % 4 == 0
    assert completion_address not in (ready_address, tier.engine.gate.data_ptr())
    copies = [x for x in operations[:-2] if x["kind"] == "copy"]
    waits = [x for x in operations[:-2] if x["kind"] == "wait"]
    assert all(x["address"] == tier.engine.gate.data_ptr() for x in waits)
    assert snapshot["copies"] == len(copies)
    assert snapshot["checkpoints"] == len(waits)
    assert snapshot["dwords"] == 14 + 9 * len(copies) + 6 * len(waits)
    page_bytes = tier.engine.page_bytes
    request_bytes = tier.engine.pages * page_bytes
    layer_bytes = tier.engine.requests * request_bytes
    wanted = set()
    for request, (first_page, count) in ranges.items():
        offset = request * request_bytes + first_page * page_bytes
        source = tier._test_source_address + layer * layer_bytes + offset
        destination = tier.stage_bounds.data_ptr() + (layer % 2) * layer_bytes + offset
        wanted.update((source + byte, destination + byte) for byte in range(count * page_bytes))
    actual = [(copy["source"] + byte, copy["destination"] + byte)
              for copy in copies for byte in range(copy["bytes"])]
    assert len(actual) == len(set(actual)) == len(wanted)
    assert set(actual) == wanted
    assert snapshot["bytes"] == len(wanted)
    segments, used, acquired = [], 0, False
    for operation in operations[:-2]:
        if operation["kind"] == "wait":
            assert protected and not acquired and used == 0
            acquired = True
        else:
            if protected and used == 0:
                assert acquired
            assert 0 < operation["bytes"] <= tier.segment_bytes - used
            used += operation["bytes"]
            if used == tier.segment_bytes:
                segments.append(used)
                used, acquired = 0, False
    if used:
        segments.append(used)
    assert snapshot["segments"] == len(segments)
    assert snapshot["max_segment_bytes"] == max(segments, default=0)
    assert len(waits) == (len(segments) if protected else 0)


def assert_payload(tier, layer, counts):
    torch.cuda.synchronize()
    for request, count in counts.items():
        torch.testing.assert_close(tier.stage_bounds[layer % 2, request, :count].cpu(),
                                   tier.backing_bounds[layer, request, :count], atol=0, rtol=0)
        assert tier.stage_bounds[layer % 2, request, count:].eq(MARKER).all().item()
    inactive = set(range(tier.engine.requests)) - set(counts)
    for request in inactive:
        assert tier.stage_bounds[layer % 2, request].eq(MARKER).all().item()


@pytest.mark.parametrize("operation", ["attention", "dispatch", "combine"])
def test_gpu_produces_copy_and_semaphore_words_and_cpu_publishes_once_while_ce_is_held(operation):
    tier, requests, pages, active = make_tier()
    try:
        tier.set_protected(True, operation=operation)
        torch.cuda.current_stream().synchronize()
        tier.begin_step()
        tier.engine.request_layer(0, requests, pages, active)
        tier.engine.mark_forward_end(active)
        torch.cuda.current_stream().synchronize()
        pending = wait_published(tier, 1)
        assert pending["cpu_publication_batches"] == pending["doorbell_writes"] == 1
        assert pending["host_batch_api_calls"] == pending["completed_batches"] == 0
        snapshot = tier.engine.command_snapshot(0)
        assert snapshot["state"] == 2 and snapshot["completed"] == 0
        assert_command_snapshot(tier, snapshot, 0, {3: (0, 64), 0: (0, 37), 2: (0, 53)})
        stage, gate = paused_snapshot(tier)
        assert stage[0].eq(MARKER).all().item()
        assert gate[0].item() == 1 << ("attention", "dispatch", "combine").index(operation)
        tier.set_protected(False, operation=operation)
        tier.engine.wait_layer(0)
        assert_payload(tier, 0, {3: 64, 0: 37, 2: 53})
        final = tier.statistics()["counters"]
        assert_publication_conservation(final, tier)
        assert tier.statistics()["max_submitted_segment_bytes"] <= 4096
        drained = tier.engine.command_snapshot(0)
        assert drained["state"] == 0 and drained["completed"] == 1
        assert drained["words"] == snapshot["words"]
    finally:
        tier.close()


def test_graph_replay_keeps_fixed_buffer_capacity_with_large_small_zero_large_active_prefix():
    tier, requests, pages, active = make_tier(queue_depth=2)
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            tier.begin_step()
            tier.engine.request_layer(0, requests, pages, active)
            tier.engine.wait_layer(0)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            tier.begin_step()
            tier.engine.request_layer(0, requests, pages, active)
            tier.engine.wait_layer(0)
        fixed = (requests.data_ptr(), pages.data_ptr(), active.data_ptr(),
                 tier.engine.command_capacity_dwords, tier.engine.command_slot_stride_bytes)
        counts = []
        for active_count in (4, 1, 0, 4):
            tier.stage_bounds.fill_(MARKER)
            active.fill_(active_count)
            initial = tier.statistics()["counters"]
            graph.replay()
            torch.cuda.synchronize()
            delta = counter_delta(tier, initial)
            assert_publication_conservation(delta, tier)
            assert tier.statistics()["max_submitted_segment_bytes"] <= 4096
            assert (requests.data_ptr(), pages.data_ptr(), active.data_ptr(),
                    tier.engine.command_capacity_dwords, tier.engine.command_slot_stride_bytes) == fixed
            if active_count == 0:
                assert delta["cpu_publication_batches"] == delta["gpu_generated_command_dwords"] == 0
                assert delta["requested_bytes"] == 0
                assert tier.stage_bounds[0].eq(MARKER).all().item()
                counts.append(0)
                continue
            assert delta["cpu_publication_batches"] == 1
            slot = (int(tier.engine.cursor.item()) - 1) % tier.engine.queue_depth
            snapshot = tier.engine.command_snapshot(slot)
            selected = {3: 64} if active_count == 1 else {3: 64, 0: 37, 2: 53}
            assert_command_snapshot(tier, snapshot, 0, {request: (0, count) for request, count in selected.items()})
            assert_payload(tier, 0, selected)
            counts.append(snapshot["dwords"])
        assert counts[0] > counts[1] > counts[2] and counts[3] > counts[1]
    finally:
        tier.close()


def test_future_coverage_reuses_then_transfers_only_new_pages_and_new_request_generation():
    tier, requests, pages, active = make_tier()
    try:
        active.fill_(2)
        pages[3] = 3
        pages[0] = 2
        tier.begin_step()
        tier.engine.request_layer(0, requests, pages, active, next_step=True)
        tier.engine.wait_layer(0)
        assert_payload(tier, 0, {3: 3, 0: 2})
        initial = tier.statistics()["counters"]
        tier.begin_step()
        tier.engine.request_layer(0, requests, pages, active)
        tier.engine.wait_layer(0)
        reused = counter_delta(tier, initial)
        assert reused["cpu_publication_batches"] == reused["requested_bytes"] == 0
        assert reused["reused_requests"] >= 2
        pages[3] = 4
        initial = tier.statistics()["counters"]
        tier.engine.request_layer(0, requests, pages, active)
        tier.engine.wait_layer(0)
        delta = counter_delta(tier, initial)
        assert_publication_conservation(delta, tier)
        assert tier.statistics()["max_submitted_segment_bytes"] <= 4096
        assert delta["requested_bytes"] == tier.engine.page_bytes
        assert delta["delta_requests"] == 1
        snapshot = tier.engine.command_snapshot(1)
        assert_command_snapshot(tier, snapshot, 0, {3: (3, 1)})
        assert_payload(tier, 0, {3: 4, 0: 2})
        tier.stage_bounds[0, 3].fill_(MARKER)
        tier.backing_bounds[0, 3, :2].fill_(17)
        tier.engine.invalidate_request(3)
        pages[3] = 2
        initial = tier.statistics()["counters"]
        tier.engine.request_layer(0, requests, pages, active)
        tier.engine.wait_layer(0)
        delta = counter_delta(tier, initial)
        assert_publication_conservation(delta, tier)
        assert tier.statistics()["max_submitted_segment_bytes"] <= 4096
        assert delta["requested_bytes"] == 2 * tier.engine.page_bytes
        assert_command_snapshot(tier, tier.engine.command_snapshot(2), 0, {3: (0, 2)})
        assert_payload(tier, 0, {3: 2, 0: 2})
    finally:
        tier.close()


def test_two_slot_ring_reuses_gpu_command_memory_only_after_completion():
    tier, requests, pages, active = make_tier(queue_depth=2)
    try:
        active.fill_(1)
        previous_key = 0
        capacity = tier.engine.command_capacity_dwords
        for iteration in range(12):
            count = 1 + iteration % 3
            tier.backing_bounds[0, 3].fill_(iteration + 1)
            tier.stage_bounds.fill_(MARKER)
            pages[3] = count
            tier.begin_step()
            tier.engine.request_layer(0, requests, pages, active)
            tier.engine.wait_layer(0)
            assert_payload(tier, 0, {3: count})
            counters = tier.statistics()["counters"]
            assert_publication_conservation(counters, tier)
            assert tier.statistics()["max_submitted_segment_bytes"] <= 4096
            snapshot = tier.engine.command_snapshot(iteration % 2)
            assert snapshot["state"] == 0 and snapshot["completed"] == 1
            assert snapshot["key"] > previous_key
            assert tier.engine.command_capacity_dwords == capacity
            assert_command_snapshot(tier, snapshot, 0, {3: (0, count)})
            previous_key = snapshot["key"]
        assert tier.statistics()["counters"]["doorbell_writes"] == 12
    finally:
        tier.close()


def test_graph_publication_fence_returns_before_protected_tail_and_native_payload_completion():
    tier, requests, pages, active = make_tier()
    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            tier.begin_step()
            tier.set_protected(True, operation="combine")
            tier.engine.request_layer(0, requests, pages, active, next_step=True)
            tier.engine.mark_forward_end(active)
            torch.cuda._sleep(100000000)
            tier.set_protected(False, operation="combine")
        tail = torch.cuda.Event()
        target = tier.engine.publication_target()
        graph.replay()
        tail.record()
        tier.engine.wait_forward_publication(target)
        assert not tail.query()
        pending = tier.statistics(synchronize=False)["counters"]
        assert pending["cpu_publication_batches"] == pending["doorbell_writes"] == 1
        assert pending["completed_batches"] == 0 and pending["host_batch_api_calls"] == 0
        snapshot = tier.engine.command_snapshot(0)
        assert snapshot["future"] == 1 and snapshot["completed"] == 0
        assert_command_snapshot(tier, snapshot, 0, {3: (0, 64), 0: (0, 37), 2: (0, 53)})
        tail.synchronize()
        tier.engine.wait_layer(0)
        assert_payload(tier, 0, {3: 64, 0: 37, 2: 53})
        assert_publication_conservation(tier.statistics()["counters"], tier)
        assert tier.statistics()["max_submitted_segment_bytes"] <= 4096
    finally:
        tier.close()


@pytest.mark.parametrize("synchronize_before_close", [False, True])
def test_close_releases_native_ce_waits_and_queued_late_protection_without_freeing_live_commands(synchronize_before_close):
    tier, requests, pages, active = make_tier()
    tier.begin_step()
    torch.cuda._sleep(1000000)
    tier.set_protected(True, operation="combine")
    tier.engine.request_layer(0, requests, pages, active, next_step=True)
    if synchronize_before_close:
        torch.cuda.current_stream().synchronize()
        wait_published(tier, 1)
    start = time.monotonic()
    tier.close()
    assert time.monotonic() - start < 5
    assert tier.engine.handle == 0
    assert tier.priority_gate[0].item() == 0
    tier.close()


def test_unprotected_native_control_has_no_acquire_commands_and_still_one_doorbell():
    tier, requests, pages, active = make_tier(protect=False)
    try:
        tier.begin_step()
        tier.engine.request_layer(0, requests, pages, active)
        tier.engine.wait_layer(0)
        assert_payload(tier, 0, {3: 64, 0: 37, 2: 53})
        assert_command_snapshot(tier, tier.engine.command_snapshot(0), 0,
                                {3: (0, 64), 0: (0, 37), 2: (0, 53)}, protected=False)
        counters = tier.statistics()["counters"]
        assert_publication_conservation(counters, tier)
        assert tier.statistics()["max_submitted_segment_bytes"] <= 4096
        assert counters["doorbell_writes"] == 1
        assert counters["gpu_generated_checkpoint_commands"] == 0
    finally:
        tier.close()


def test_layers_one_and_two_publish_two_held_stages_with_distinct_ready_and_completion_addresses():
    tier, requests, pages, active = make_tier(queue_depth=2)
    try:
        tier.set_protected(True, operation="dispatch")
        torch.cuda.current_stream().synchronize()
        tier.begin_step()
        for layer in (1, 2):
            tier.engine.request_layer(layer, requests, pages, active)
        tier.engine.mark_forward_end(active)
        torch.cuda.current_stream().synchronize()
        pending = wait_published(tier, 2)
        assert pending["cpu_publication_batches"] == pending["doorbell_writes"] == 2
        assert pending["completed_batches"] == 0
        snapshots = [tier.engine.command_snapshot(slot) for slot in (0, 1)]
        ranges = {3: (0, 64), 0: (0, 37), 2: (0, 53)}
        for layer, snapshot in zip((1, 2), snapshots):
            assert snapshot["state"] == 2 and snapshot["completed"] == 0
            assert_command_snapshot(tier, snapshot, layer, ranges)
        decoded = [decode_hopper_methods(snapshot["words"]) for snapshot in snapshots]
        assert decoded[0][-2]["address"] != decoded[1][-2]["address"]
        assert decoded[0][-1]["address"] != decoded[1][-1]["address"]
        stage, gate = paused_snapshot(tier)
        assert stage.eq(MARKER).all().item()
        assert gate[0].item() == 2
        tier.set_protected(False, operation="dispatch")
        for layer in (1, 2):
            tier.engine.wait_layer(layer)
            assert_payload(tier, layer, {3: 64, 0: 37, 2: 53})
        counters = tier.statistics()["counters"]
        assert_publication_conservation(counters, tier)
        assert tier.statistics()["max_submitted_segment_bytes"] <= 4096
        assert counters["gpu_generated_command_dwords"] == sum(x["dwords"] for x in snapshots)
        for slot, original in enumerate(snapshots):
            retired = tier.engine.command_snapshot(slot)
            assert retired["state"] == 0 and retired["completed"] == 1
            assert retired["words"] == original["words"]
    finally:
        tier.close()


def test_native_nested_same_stage_and_overlapping_stage_keep_ce_held_until_last_release():
    tier, requests, pages, active = make_tier()
    try:
        tier.set_protected(True, operation="attention")
        tier.set_protected(True, operation="attention")
        tier.set_protected(True, operation="combine")
        tier.begin_step()
        tier.engine.request_layer(0, requests, pages, active)
        torch.cuda.current_stream().synchronize()
        wait_published(tier, 1)
        assert_command_snapshot(tier, tier.engine.command_snapshot(0), 0,
                                {3: (0, 64), 0: (0, 37), 2: (0, 53)})
        tier.set_protected(False, operation="attention")
        stage, gate = paused_snapshot(tier)
        assert gate.tolist() == [5, 0, 1, 0, 1]
        assert stage[0].eq(MARKER).all().item()
        assert tier.statistics(synchronize=False)["counters"]["completed_batches"] == 0
        tier.set_protected(False, operation="attention")
        stage, gate = paused_snapshot(tier)
        assert gate.tolist() == [4, 0, 0, 0, 1]
        assert stage[0].eq(MARKER).all().item()
        assert tier.statistics(synchronize=False)["counters"]["completed_batches"] == 0
        tier.set_protected(False, operation="combine")
        tier.engine.wait_layer(0)
        assert_payload(tier, 0, {3: 64, 0: 37, 2: 53})
        counters = tier.statistics()["counters"]
        assert_publication_conservation(counters, tier)
        assert tier.statistics()["max_submitted_segment_bytes"] <= 4096
        assert counters["attention_pauses"] == counters["attention_resumes"] == 2
        assert counters["combine_pauses"] == counters["combine_resumes"] == 1
        assert tier.priority_gate.eq(0).all().item()
    finally:
        tier.close()


def test_native_parallel_scope_last_owner_release_excludes_first_stream_later_summary_wait():
    from sglang.srt.mem_cache.sparsity.prefetch_priority import prefetch_priority_scope

    tier, requests, pages, active = make_tier()
    first, last = torch.cuda.Stream(), torch.cuda.Stream()
    first.wait_stream(torch.cuda.current_stream())
    last.wait_stream(torch.cuda.current_stream())
    scope_first = scope_last = None
    first_closed = last_closed = False
    try:
        scope_first = prefetch_priority_scope("dispatch", device=0, stream=first)
        scope_last = prefetch_priority_scope("dispatch", device=0, stream=last)
        scope_first.__enter__()
        scope_last.__enter__()
        with torch.cuda.stream(first):
            torch.cuda._sleep(100000)
            scope_first.__exit__(None, None, None)
            first_closed = True
            tier.begin_step()
            tier.engine.request_layer(0, requests, pages, active)
            # Eager wait_layer has a CPU publication fence. GPU production is
            # already ahead of this wait, so publication progresses while the
            # remaining owner keeps the native CE commandbuffer paused.
            tier.engine.wait_layer(0)
        pending = wait_published(tier, 1)
        assert pending["completed_batches"] == 0
        snapshot = tier.engine.command_snapshot(0)
        assert snapshot["state"] == 2 and snapshot["completed"] == 0
        assert_command_snapshot(tier, snapshot, 0, {3: (0, 64), 0: (0, 37), 2: (0, 53)})
        stage, gate = paused_snapshot(tier)
        assert stage[0].eq(MARKER).all().item() and gate[0].item() == 2
        with torch.cuda.stream(last):
            scope_last.__exit__(None, None, None)
            last_closed = True
        torch.cuda.synchronize()
        assert_payload(tier, 0, {3: 64, 0: 37, 2: 53})
        counters = tier.statistics()["counters"]
        assert_publication_conservation(counters, tier)
        assert tier.statistics()["max_submitted_segment_bytes"] <= 4096
        assert counters["dispatch_pauses"] == counters["dispatch_resumes"] == 1
        assert tier.priority_gate.eq(0).all().item()
    finally:
        if scope_first is not None and not first_closed:
            with torch.cuda.stream(first):
                scope_first.__exit__(None, None, None)
        if scope_last is not None and not last_closed:
            with torch.cuda.stream(last):
                scope_last.__exit__(None, None, None)
        tier.close()


def test_two_pending_future_slots_backpressure_next_step_graph_then_reuse_without_new_publication():
    tier, requests, pages, active = make_tier(queue_depth=2)
    try:
        demand_stream, release_stream = torch.cuda.Stream(), torch.cuda.Stream()
        demand_stream.wait_stream(torch.cuda.current_stream())
        release_stream.wait_stream(torch.cuda.current_stream())
        demand_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(demand_graph, stream=demand_stream):
            tier.begin_step()
            for layer in (0, 1):
                tier.engine.request_layer(layer, requests, pages, active)
                tier.engine.wait_layer(layer)
            tier.engine.mark_forward_end(active)
        demand_done = torch.cuda.Event()
        initial = tier.statistics()["counters"]
        tier.set_protected(True, operation="combine")
        torch.cuda.current_stream().synchronize()
        tier.begin_step()
        for layer in (0, 1):
            tier.engine.request_layer(layer, requests, pages, active, next_step=True)
        tier.engine.mark_forward_end(active)
        torch.cuda.current_stream().synchronize()
        pending = wait_published(tier, 2)
        assert pending["completed_batches"] == 0
        snapshots = [tier.engine.command_snapshot(slot) for slot in (0, 1)]
        for layer, snapshot in enumerate(snapshots):
            assert snapshot["state"] == 2 and snapshot["completed"] == 0 and snapshot["future"] == 1
            assert_command_snapshot(tier, snapshot, layer, {3: (0, 64), 0: (0, 37), 2: (0, 53)})
        target = tier.engine.publication_target()
        with torch.cuda.stream(demand_stream):
            demand_graph.replay()
            demand_done.record()
        assert not demand_done.query()
        still_pending = tier.statistics(synchronize=False)["counters"]
        assert still_pending["cpu_publication_batches"] == still_pending["doorbell_writes"] == 2
        assert still_pending["completed_batches"] == 0
        for slot, snapshot in enumerate(snapshots):
            blocked = tier.engine.command_snapshot(slot)
            assert blocked["state"] == 2 and blocked["completed"] == 0
            assert blocked["words"] == snapshot["words"] and blocked["key"] == snapshot["key"]
        with torch.cuda.stream(release_stream):
            tier.set_protected(False, operation="combine")
        demand_done.synchronize()
        tier.engine.wait_forward_publication(target)
        for layer in (0, 1):
            assert_payload(tier, layer, {3: 64, 0: 37, 2: 53})
        delta = counter_delta(tier, initial)
        assert_publication_conservation(delta, tier)
        assert tier.statistics()["max_submitted_segment_bytes"] <= 4096
        assert delta["cpu_publication_batches"] == delta["doorbell_writes"] == delta["gpu_batches"] == 2
        assert delta["gpu_generated_command_dwords"] == sum(snapshot["dwords"] for snapshot in snapshots)
        assert delta["gpu_future_batches"] == 2 and delta["reused_requests"] >= 6
        for slot, snapshot in enumerate(snapshots):
            retired = tier.engine.command_snapshot(slot)
            assert retired["state"] == 0 and retired["completed"] == 1
            assert retired["words"] == snapshot["words"]
    finally:
        tier.close()
