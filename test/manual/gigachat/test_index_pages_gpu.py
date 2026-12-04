"""Real Hopper byte-page H2D/D2H, Graph, generation and priority acceptance."""

import os
import sys

import pytest
import torch

from test_index_dma_commands_cpu import decode_hopper_methods


pytestmark = pytest.mark.skipif(
    os.environ.get("SGLANG_RUN_INDEX_PAGES_GPU_TESTS") != "1"
    or sys.platform != "linux"
    or not torch.cuda.is_available()
    or torch.version.hip,
    reason="Requires opt-in Linux Hopper and preloaded pinned native RM publisher",
)

PAGE_BYTES = 8448
MARKER = 0xEE


def make_engine(*, protect=False, depth=16):
    from sglang.kernels.jit.xm_index_pages import HostPageCopyEngine

    backing = torch.empty(
        (4, 24, PAGE_BYTES), dtype=torch.uint8, device="cpu", pin_memory=True
    )
    pattern = (
        torch.arange(backing.numel(), dtype=torch.int64).remainder(251).to(torch.uint8)
    )
    backing.copy_(pattern.reshape_as(backing))
    stages = torch.full((2, 24, PAGE_BYTES), MARKER, dtype=torch.uint8, device="cuda")
    engine = HostPageCopyEngine(
        backing,
        stages,
        range_capacity=24,
        queue_depth=depth,
        segment_bytes=4096,
        protect=protect,
    )
    stage_host = torch.empty_like(stages, device="cpu", pin_memory=True)
    gate_host = torch.empty(5, dtype=torch.int32, device="cpu", pin_memory=True)
    return engine, stage_host, gate_host


def gpu_i32(values):
    return torch.tensor(values, dtype=torch.int32, device="cuda")


def gpu_locs(values):
    return torch.tensor(values, dtype=torch.int64, device="cuda")


def conserved(engine):
    stats = engine.statistics()
    assert stats["host_memcpy_api_calls"] == 0
    assert (
        stats["cpu_publication_batches"]
        == stats["doorbell_writes"]
        == stats["submitted_batches"]
    )
    assert (
        stats["submitted_batches"] == stats["completed_batches"] == stats["gpu_batches"]
    )
    assert (
        stats["submitted_bytes"] == stats["completed_bytes"] == stats["requested_bytes"]
    )
    assert stats["h2d_bytes"] + stats["d2h_bytes"] == stats["requested_bytes"]
    assert stats["h2d_bytes"] == stats["submitted_h2d_bytes"]
    assert stats["d2h_bytes"] == stats["submitted_d2h_bytes"]
    assert stats["gpu_h2d_batches"] == stats["submitted_h2d_batches"]
    assert stats["gpu_d2h_batches"] == stats["submitted_d2h_batches"]
    assert stats["gpu_h2d_copy_commands"] == stats["gpu_produced_h2d_copy_commands"]
    assert stats["gpu_d2h_copy_commands"] == stats["gpu_produced_d2h_copy_commands"]
    assert stats["gpu_ranges"] == stats["submitted_ranges"]
    assert stats["gpu_generated_copy_commands"] == stats["copy_commands"]
    assert stats["gpu_generated_checkpoint_commands"] == stats["checkpoint_commands"]
    assert stats["errors"] == stats["gpu_errors"] == 0
    provider = stats["publication_provider"]
    assert provider["publications"] == stats["cpu_publication_batches"]
    assert provider["native_doorbell_writes"] == stats["doorbell_writes"]
    assert provider["published_dwords"] == stats["gpu_generated_command_dwords"]
    assert (
        provider["cpu_transfer_interpretations"]
        == provider["cuda_owned_queue_writes"]
        == 0
    )
    return stats


def assert_commands(engine, snapshot, layer, pages, direction):
    operations = decode_hopper_methods(snapshot["words"])
    stage = layer & 1
    slot = (2 if direction == "d2h" else 0) + stage
    assert snapshot["stage"] == stage and snapshot["direction"] == direction
    assert operations[-2] == {
        "kind": "release",
        "address": engine.ready.data_ptr() + slot * 4,
        "value": 1,
    }
    assert operations[-1]["kind"] == "release"
    copies = [row for row in operations[:-2] if row["kind"] == "copy"]
    waits = [row for row in operations[:-2] if row["kind"] == "wait"]
    expected = set()
    for page in pages:
        host = engine.backing_uva_ptr + (layer * engine.pages + page) * PAGE_BYTES
        gpu = engine.stages.data_ptr() + (stage * engine.pages + page) * PAGE_BYTES
        source, destination = (gpu, host) if direction == "d2h" else (host, gpu)
        expected.update(
            (source + byte, destination + byte) for byte in range(PAGE_BYTES)
        )
    actual = [
        (row["source"] + byte, row["destination"] + byte)
        for row in copies
        for byte in range(row["bytes"])
    ]
    assert len(actual) == len(set(actual)) == len(expected)
    assert set(actual) == expected
    assert snapshot["bytes"] == len(expected)
    assert snapshot["copies"] == len(copies)
    assert snapshot["checkpoints"] == len(waits)
    assert len(waits) == (snapshot["segments"] if engine.priority_enabled else 0)
    assert all(row["address"] == engine.gate.data_ptr() for row in waits)
    assert snapshot["max_segment_bytes"] <= engine.segment_bytes
    assert (
        snapshot["dwords"]
        == len(snapshot["words"])
        == 14 + 9 * len(copies) + 6 * len(waits)
    )
    # Fragmented input order is ignored: only physical neighbors form a range.
    ordered = sorted(pages)
    ranges = sum(
        index == 0 or page != ordered[index - 1] + 1
        for index, page in enumerate(ordered)
    )
    assert snapshot["ranges"] == ranges


@pytest.mark.parametrize("protect", [False, True])
def test_full_packed_K_scale_pages_roundtrip_fragmentation_dirty_boundary_and_host_visibility(
    protect,
):
    engine, stage_host, _ = make_engine(protect=protect)
    table = gpu_i32([[8, 2, 9, 13, 17], [13, 2, 4, 19, 18]])
    lengths = gpu_i32([4 * 64 - 3, 3 * 64])
    locations = gpu_locs([2 * 64 + 63, 17 * 64 + 2, 2 * 64 + 1, -1])
    active_rows, active_tokens = gpu_i32([2]), gpu_i32([3])
    selected = {2, 4, 8, 9, 13, 17}
    expected = engine.backing.clone()
    try:
        engine.begin_step()
        engine.request_load(
            0,
            0,
            table,
            lengths,
            active_rows,
            write_locs=locations,
            active_token_count=active_tokens,
        )
        engine.wait_load(0)
        stage_host.copy_(engine.stages, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        for page in range(engine.pages):
            if page in selected:
                torch.testing.assert_close(
                    stage_host[0, page], expected[0, page], atol=0, rtol=0
                )
            else:
                assert stage_host[0, page].eq(MARKER).all().item()
        for page, token, value in ((2, 63, 73), (17, 2, 29), (2, 1, 111)):
            engine.stages[0, page, :8192].view(64, 128)[token].fill_(value)
            engine.stages[0, page, 8192:].view(torch.float32)[token] = 1.25
            expected[0, page, :8192].view(64, 128)[token].fill_(value)
            expected[0, page, 8192:].view(torch.float32)[token] = 1.25
        engine.commit_pages(0, 0, locations, active_tokens)
        engine.wait_writeback(0)
        engine.drain()
        # No CPU copy from stages fabricates the result: this is native D2H into
        # the original pinned backing, including every unaffected K/scale byte.
        torch.testing.assert_close(engine.backing, expected, atol=0, rtol=0)
        assert_commands(engine, engine.command_snapshot(0), 0, selected, "h2d")
        assert_commands(engine, engine.command_snapshot(1), 0, {2, 17}, "d2h")
        stats = conserved(engine)
        assert stats["h2d_bytes"] == len(selected) * PAGE_BYTES
        assert stats["d2h_bytes"] == 2 * PAGE_BYTES
        assert stats["loaded_pages"] == len(selected) and stats["dirty_pages"] == 2
    finally:
        engine.close()


def test_cross_step_prefetch_reuses_old_pages_fills_new_dirty_page_and_invalidates_generation():
    engine, _, _ = make_engine()
    table, lengths = gpu_i32([[2, 4, 7, 9]]), gpu_i32([128])
    write = gpu_locs([2 * 64])
    try:
        engine.begin_step()
        for ordinal in range(4):
            engine.request_load(ordinal, ordinal & 1, table, lengths, write_locs=write)
            engine.wait_load(ordinal & 1)
            engine.stages[ordinal & 1, 2, 0] = ordinal + 10
            engine.commit_pages(ordinal, ordinal & 1, write)
        # All current commits precede these two future loads in the same ring
        # and CE FIFO. A late current-step writeback cannot overwrite prefetch.
        engine.request_load(0, 0, table, lengths, next_step=True)
        engine.request_load(1, 1, table, lengths, next_step=True)
        engine.drain()
        assert engine.stages[0, 2, 0].item() == 10
        assert engine.stages[1, 2, 0].item() == 11
        first = conserved(engine)
        assert first["gpu_future_batches"] == 2
        engine.begin_step()
        write.fill_(7 * 64 + 1)
        engine.request_load(0, 0, table, lengths, write_locs=write)
        engine.wait_load(0)
        second = conserved(engine)
        assert second["h2d_bytes"] - first["h2d_bytes"] == PAGE_BYTES
        assert second["delta_pages"] - first["delta_pages"] == 1
        assert second["current_reused_pages"] - first["current_reused_pages"] == 2
        torch.testing.assert_close(
            engine.stages[0, 7].cpu(), engine.backing[0, 7], atol=0, rtol=0
        )
        engine.backing[0, 2, 0] = 99
        engine.invalidate_pages(gpu_i32([2]))
        engine.request_load(0, 0, table, lengths, write_locs=write)
        engine.wait_load(0)
        third = conserved(engine)
        assert third["h2d_bytes"] - second["h2d_bytes"] == PAGE_BYTES
        assert engine.stages[0, 2, 0].item() == 99
    finally:
        engine.close()


def test_graph_replay_changes_lengths_page_ids_padding_and_last_page_without_cpu_metadata_reads():
    engine, _, _ = make_engine()
    table, lengths = gpu_i32([[2, 4, 8, 9]]), gpu_i32([64])
    write, rows, tokens = gpu_locs([2 * 64]), gpu_i32([1]), gpu_i32([1])
    value = torch.tensor([123], dtype=torch.uint8, device="cuda")
    expected = engine.backing.clone()

    def body():
        engine.begin_step()
        engine.request_load(
            0, 0, table, lengths, rows, write_locs=write, active_token_count=tokens
        )
        engine.wait_load(0)
        safe = write.clamp_min(0)
        byte = (safe // 64) * PAGE_BYTES + (safe % 64) * 128
        engine.stages[0].view(-1).scatter_(0, byte, value)
        engine.commit_pages(0, 0, write, tokens)
        engine.mark_forward_end()

    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            body()
        engine.drain(stream=stream)
        expected[0, 2, 0] = 123
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            body()
        fixed = (
            engine.stages.data_ptr(),
            engine.backing.data_ptr(),
            engine.ready.data_ptr(),
            table.data_ptr(),
            lengths.data_ptr(),
            write.data_ptr(),
            engine.command_capacity_dwords,
        )
        for active, length, loc, physical_pages in (
            (1, 64, 2 * 64, [2, 4, 8, 9]),
            (1, 129, 8 * 64, [4, 2, 8, 9]),
            (0, 0, -1, [9, 8, 4, 2]),
            (1, 64, 9 * 64 + 63, [4, 8, 2, 9]),
        ):
            table.copy_(gpu_i32([physical_pages]))
            rows.fill_(active)
            tokens.fill_(active)
            lengths.fill_(length)
            write.fill_(loc)
            before = conserved(engine)
            graph.replay()
            engine.drain()
            after = conserved(engine)
            if active:
                expected[0, loc // 64, (loc % 64) * 128] = 123
            else:
                assert after["requested_bytes"] == before["requested_bytes"]
            torch.testing.assert_close(engine.backing, expected, atol=0, rtol=0)
            assert fixed == (
                engine.stages.data_ptr(),
                engine.backing.data_ptr(),
                engine.ready.data_ptr(),
                table.data_ptr(),
                lengths.data_ptr(),
                write.data_ptr(),
                engine.command_capacity_dwords,
            )
    finally:
        engine.close()


@pytest.mark.parametrize("operation", ["attention", "dispatch", "combine"])
def test_gpu_command_checkpoints_pause_native_CE_and_one_cpu_publication_drives_batch(
    operation,
):
    engine, stage_host, gate_host = make_engine(protect=True)
    table, lengths = gpu_i32([[8, 2, 9, 13]]), gpu_i32([256])
    try:
        engine.protect(True, operation)
        torch.cuda.current_stream().synchronize()
        target = engine.publication_target()
        engine.begin_step()
        engine.request_load(0, 0, table, lengths)
        engine.mark_forward_end()
        engine.wait_forward_publication(target)
        pending = engine.statistics(synchronize=False)
        assert pending["cpu_publication_batches"] == pending["doorbell_writes"] == 1
        assert pending["completed_batches"] == 0
        snapshot = engine.command_snapshot(0)
        assert snapshot["completed"] == 0
        assert_commands(engine, snapshot, 0, {2, 8, 9, 13}, "h2d")
        stage_host.copy_(engine.stages, non_blocking=True)
        gate_host.copy_(engine.gate, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        assert stage_host.eq(MARKER).all().item()
        assert gate_host[0].item() == 1 << ("attention", "dispatch", "combine").index(
            operation
        )
        engine.protect(False, operation)
        engine.wait_load(0)
        conserved(engine)
    finally:
        engine.close()
