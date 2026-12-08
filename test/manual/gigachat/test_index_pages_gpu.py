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
    # Independent physical-range oracle, including order and partial segments
    # straddling ranges. Checking only the byte set would miss reordered COPYs
    # or waits at the wrong boundary.
    ranges = []
    for page in sorted(pages):
        if ranges and ranges[-1][1] == page:
            ranges[-1][1] += 1
        else:
            ranges.append([page, page + 1])
    pending = 0
    expected = []
    for first, end in ranges:
        host = engine.backing_uva_ptr + (layer * engine.pages + first) * PAGE_BYTES
        gpu = engine.stages.data_ptr() + (stage * engine.pages + first) * PAGE_BYTES
        source, destination = (gpu, host) if direction == "d2h" else (host, gpu)
        offset = 0
        while offset < (end - first) * PAGE_BYTES:
            if pending == 0 and engine.priority_enabled:
                expected.append({"kind": "wait", "address": engine.gate.data_ptr()})
            amount = min(
                (end - first) * PAGE_BYTES - offset, engine.segment_bytes - pending
            )
            expected.append(
                {
                    "kind": "copy",
                    "source": source + offset,
                    "destination": destination + offset,
                    "bytes": amount,
                }
            )
            pending = (pending + amount) % engine.segment_bytes
            offset += amount
    assert operations[:-2] == expected
    total = len(pages) * PAGE_BYTES
    assert snapshot["bytes"] == total
    assert snapshot["copies"] == len(copies)
    assert snapshot["checkpoints"] == len(waits)
    assert len(waits) == (snapshot["segments"] if engine.priority_enabled else 0)
    assert all(row["address"] == engine.gate.data_ptr() for row in waits)
    assert (
        snapshot["segments"]
        == (total + engine.segment_bytes - 1) // engine.segment_bytes
    )
    assert snapshot["max_segment_bytes"] == min(total, engine.segment_bytes)
    assert (
        snapshot["dwords"]
        == len(snapshot["words"])
        == 14 + 9 * len(copies) + 6 * len(waits)
    )
    assert snapshot["ranges"] == len(ranges)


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


@pytest.mark.parametrize("protect", [False, True])
def test_page_runs_cross_bitmap_words_keep_physical_order_and_coalesce(protect):
    from sglang.kernels.jit.xm_index_pages import HostPageCopyEngine

    pages = 4133  # Includes a partial word and more than one CTA's worth of words.
    back = torch.empty((1, pages, PAGE_BYTES), dtype=torch.uint8, pin_memory=True)
    pattern = torch.arange(pages).remainder(200).to(torch.uint8)
    back.copy_(pattern.view(1, -1, 1))
    stages = torch.full(
        (2, pages, PAGE_BYTES), MARKER, dtype=torch.uint8, device="cuda"
    )
    engine = HostPageCopyEngine(
        back, stages, queue_depth=8, segment_bytes=3 * PAGE_BYTES + 116, protect=protect
    )
    # A long run spans several complete words; smaller runs span lane 31/0,
    # a CTA warp assignment boundary and the last partial bitmap word.
    ordered = sorted(
        {0, 1024, 2047, 4093, 4131, 4132}.union(
            range(27, 106), range(126, 130), range(4095, 4101)
        )
    )
    reverse = ordered[::-1]
    row0 = reverse + [31, 32]
    row1 = [32, 4095, 0, 1024, 4132]
    # Poison inactive columns and an inactive row to detect accidental reads.
    columns = len(row0) + 2
    table = gpu_i32(
        [row + [pages + 1] * (columns - len(row)) for row in (row0, row1, [])]
    )
    lens = gpu_i32([len(row0) * 64 - 3, len(row1) * 64, columns * 64])
    dirty = {0, 31, 32, 127, 128, 4094, 4095, 4096, 4132}
    locations = [4132, 32, 4096, 0, 31, 32, 4095, 128, 127, 4094]
    locs = gpu_locs([page * 64 + 1 for page in locations] + [-1, pages * 64])
    active_rows, active_tokens = gpu_i32([2]), gpu_i32([len(locations) + 1])
    selected = set(ordered) | dirty
    changed = {31, 32, 4096, 4132}
    try:
        engine.begin_step()
        engine.request_load(
            0,
            0,
            table,
            lens,
            active_rows,
            write_locs=locs,
            active_token_count=active_tokens,
        )
        engine.wait_load(0)
        assert_commands(engine, engine.command_snapshot(0), 0, selected, "h2d")
        expected = torch.full((pages,), MARKER, dtype=torch.uint8)
        idx = sorted(selected)
        expected[idx] = pattern[idx]
        torch.testing.assert_close(stages[0, :, 0].cpu(), expected, atol=0, rtol=0)
        before = conserved(engine)
        assert before["loaded_pages"] == len(selected)

        # Same generation: all requested pages hit, so no ring entry is sent.
        engine.request_load(
            0,
            0,
            table,
            lens,
            active_rows,
            write_locs=locs,
            active_token_count=active_tokens,
        )
        engine.wait_load(0)
        reused = conserved(engine)
        assert reused["submitted_batches"] == before["submitted_batches"]
        assert reused["current_reused_pages"] - before["current_reused_pages"] == len(
            selected
        )

        # Invalidate selected pages across packed words; the rest still hit.
        back[0, sorted(changed), 0] = 211
        engine.invalidate_pages(gpu_i32(sorted(changed)))
        engine.request_load(
            0,
            0,
            table,
            lens,
            active_rows,
            write_locs=locs,
            active_token_count=active_tokens,
        )
        engine.wait_load(0)
        assert_commands(engine, engine.command_snapshot(1), 0, changed, "h2d")
        delta = conserved(engine)
        assert delta["delta_pages"] - reused["delta_pages"] == len(changed)
        assert stages[0, sorted(changed), 0].eq(211).all().item()

        stages[0, sorted(dirty), 128] = 219
        engine.commit_pages(0, 0, locs, active_tokens)
        engine.wait_writeback(0)
        engine.drain()
        assert_commands(engine, engine.command_snapshot(2), 0, dirty, "d2h")
        assert back[0, sorted(dirty), 128].eq(219).all().item()
        assert conserved(engine)["dirty_pages"] == len(dirty)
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


def test_step_page_plan_rebuilds_on_graph_replay_and_does_not_cache_write_pages():
    engine, stage_host, _ = make_engine()
    poison = engine.pages + 1
    table = gpu_i32([[1, poison, poison, poison], [poison] * 4])
    lengths = gpu_i32([64, -1])
    write = gpu_locs([17 * 64 + 1, poison * 64])
    rows, tokens = gpu_i32([1]), gpu_i32([1])
    expected = torch.full_like(stage_host, MARKER)

    def body():
        engine.begin_step()
        engine.request_load(
            0,
            0,
            table,
            lengths,
            rows,
            write_locs=write,
            active_token_count=tokens,
            reuse_step_pages=True,
        )
        engine.wait_load(0)
        # Future-step prefetch uses the same read selection but must not
        # inherit the write-only pages included by the first producer.
        engine.request_load(
            1, 1, table, lengths, rows, next_step=True, reuse_step_pages=True
        )
        engine.wait_load(1)
        engine.mark_forward_end(rows)

    def check_payloads(read_pages, write_only_pages):
        for stage, pages in enumerate((read_pages | write_only_pages, read_pages)):
            indices = sorted(pages)
            if indices:
                expected[stage, indices] = engine.backing[stage, indices]
        stage_host.copy_(engine.stages, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        torch.testing.assert_close(stage_host, expected, atol=0, rtol=0)

    try:
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            body()
        engine.drain(stream=stream)
        check_payloads({1}, {17})
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            body()
        for page_ids, lens, locs, nrows, ntokens, read_pages, write_pages in (
            (
                [[2, 4, 8, poison], [4, poison, poison, poison]],
                [129, 64],
                [9 * 64, 16 * 64],
                2,
                2,
                {2, 4, 8},
                {9, 16},
            ),
            ([[poison] * 4] * 2, [-1, -1], [poison * 64] * 2, 0, 0, set(), set()),
            (
                [[5, 6, poison, poison], [poison] * 4],
                [65, -1],
                [-1, 12 * 64],
                1,
                2,
                {5, 6},
                {12},
            ),
        ):
            table.copy_(gpu_i32(page_ids))
            lengths.copy_(gpu_i32(lens))
            write.copy_(gpu_locs(locs))
            rows.fill_(nrows)
            tokens.fill_(ntokens)
            before = conserved(engine)
            graph.replay()
            after = conserved(engine)
            assert (
                after["h2d_bytes"] - before["h2d_bytes"]
                == (2 * len(read_pages) + len(write_pages)) * PAGE_BYTES
            )
            if nrows:
                assert (
                    after["gpu_page_plan_builds"] - before["gpu_page_plan_builds"] == 1
                )
                assert (
                    after["gpu_page_plan_reuses"] - before["gpu_page_plan_reuses"] == 1
                )
            check_payloads(read_pages, write_pages)
    finally:
        engine.close()


def test_step_page_plan_checks_tensor_identity_and_still_filters_generation():
    engine, stage_host, _ = make_engine()
    table = gpu_i32([[2, 4, 11], [3, 6, 7]])
    lengths, rows = gpu_i32([64, 128]), gpu_i32([1])
    other_table = gpu_i32([[9, 4, 11], [3, 6, 7]])
    both_rows, other_lengths = gpu_i32([2]), gpu_i32([128, 64])
    write = gpu_locs([5 * 64 + 7])
    expected = torch.full_like(stage_host[0], MARKER)

    def load(table, lengths, rows, copied, *, reuse=True, reused=False, **kwargs):
        before = conserved(engine)
        if reuse:
            kwargs["reuse_step_pages"] = True
        engine.request_load(0, 0, table, lengths, rows, **kwargs)
        engine.wait_load(0)
        after = conserved(engine)
        assert after["h2d_bytes"] - before["h2d_bytes"] == len(copied) * PAGE_BYTES
        assert after["gpu_page_plan_builds"] - before["gpu_page_plan_builds"] == int(
            reuse and not reused
        )
        assert after["gpu_page_plan_reuses"] - before["gpu_page_plan_reuses"] == int(
            reused
        )
        if copied:
            slot = before["gpu_batches"] % engine.queue_depth
            assert_commands(engine, engine.command_snapshot(slot), 0, copied, "h2d")
        copied = sorted(copied)
        expected[copied] = engine.backing[0, copied]
        stage_host.copy_(engine.stages, non_blocking=True)
        torch.cuda.current_stream().synchronize()
        torch.testing.assert_close(stage_host[0], expected, atol=0, rtol=0)

    try:
        engine.begin_step()
        load(table, lengths, rows, {2})
        load(table, lengths, rows, {5}, reused=True, write_locs=write)
        load(table, lengths, rows, set(), reused=True)
        # The bitmap selects the same page after slot invalidation, but the
        # stale stage generation must trigger a fresh copy of its backing.
        engine.backing[0, 2, 0] = 253
        engine.invalidate_pages(gpu_i32([2]))
        load(table, lengths, rows, {2}, reused=True)

        # Change just one selection input per call within the same epoch.
        load(other_table, lengths, rows, {9})
        load(other_table, lengths, both_rows, {3, 6})
        load(other_table, other_lengths, both_rows, {4})
        # The default API always reads its inputs, even if a previously opted-in
        # request supplied the same tensors earlier in this eager step.
        other_table[0, 0] = 8
        load(other_table, other_lengths, both_rows, {8}, reuse=False)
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
