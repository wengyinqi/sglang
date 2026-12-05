"""Exercise GLM KPool scoring and the HiSparse/MPU resolver on one H800."""

import os
import sys

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("SGLANG_TEST_GLM53_LAYOUT") != "1",
    reason="Requires explicit single-GPU GLM layout acceptance",
)


def test_glm53_kpool_packed_scoring_and_mpu_resolve():
    import torch
    import deep_gemm

    from sglang.kernels.ops.attention.dsa.kpool_topk_transform import (
        fast_kpool_topk_transform_fused,
    )
    from sglang.kernels.ops.kvcache.mpu import transfer_records
    from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
        build_pooled_page_table_64,
        compute_pooled_write_locs,
        gather_index_k_scale_prefix_into,
    )
    from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
    from sglang.srt.mem_cache.mpu_glm import (
        HiSparseMLAMPUPool,
        validate_glm_kpool_layout,
    )

    assert sys.platform == "linux" and torch.cuda.device_count() >= 1
    assert torch.cuda.get_device_capability(0) == (9, 0)
    torch.cuda.set_device(0)
    dev = "cuda:0"
    page, kpool, layers, head_dim = 256, 4, 11, 128
    slots, hot, topk, tail = 8192, 4096, 2048, 3
    width, index_page = topk + tail, page // kpool
    pool = DSATokenToKVPool(
        size=slots,
        page_size=page,
        kv_lora_rank=512,
        dtype=torch.bfloat16,
        qk_rope_head_dim=0,
        layer_num=layers,
        device=dev,
        index_head_dim=head_dim,
        enable_memory_saver=False,
        kv_cache_dim=512,
        index_buf_size=slots,
        index_kpool=kpool,
    )
    validate_glm_kpool_layout(pool)
    assert pool.index_page_size == index_page == 64
    buffers = pool.kv_buffer
    assert all(b.shape == (slots + page, 1, 512) for b in buffers)
    assert all(b[0].nbytes == 1024 for b in buffers)
    packed = pool.get_index_k_with_scale_buffer(0)
    assert packed.shape == (slots // page + 1, 8448)
    assert packed.dtype == torch.uint8

    pages = torch.arange(slots // page, device=dev, dtype=torch.int32)
    token_offsets = torch.arange(page, device=dev, dtype=torch.int64)
    ids = torch.arange(slots, device=dev, dtype=torch.int64)
    groups = torch.arange(slots // kpool, device=dev, dtype=torch.int64)
    channels = torch.arange(512, device=dev)
    subpages = torch.arange(kpool, device=dev, dtype=torch.int32)

    def slots_for(page_ids):
        return (page_ids[:, None] * page + token_offsets).flatten()

    def subpages_for(page_ids):
        return (page_ids[:, None] * kpool + subpages).flatten()

    index_order = (pages * 9 + 11) % pages.numel()
    table64 = subpages_for(index_order)[None].repeat(2, 1)
    pooled_table = build_pooled_page_table_64(table64, kpool)
    torch.testing.assert_close(pooled_table[0], index_order, rtol=0, atol=0)
    single = build_pooled_page_table_64(table64[:1, :kpool], kpool)
    assert single.item() == index_order[0].item() and single.stride(-1) == 1
    loc = compute_pooled_write_locs(table64[0], groups, kpool)
    expected_loc = index_order[groups // index_page].long() * index_page
    torch.testing.assert_close(loc, expected_loc + groups % index_page)

    keys = 1.0 + (groups[:, None] + torch.arange(head_dim, device=dev)[None]) % 7 / 8
    # Score order is controlled by K scale. Channel zero contributes exactly 1.
    keys[:, 0] = 1.0
    keys = keys.to(torch.float8_e4m3fn)
    scales = torch.empty(groups.numel(), device=dev)
    scales.copy_(1 + groups / 8192)
    for layer in range(layers):
        pool.set_index_k_scale_buffer(layer, loc, keys, scales + layer)
        buf = pool.get_index_k_with_scale_buffer(layer)
        assert buf.shape == packed.shape
        read_k, read_s = pool.get_index_k_scale_buffer(
            layer,
            torch.tensor([65], device=dev, dtype=torch.int32),
            pooled_table[:1, :2].contiguous(),
            65,
            65,
        )
        torch.testing.assert_close(
            read_k.view(torch.uint8), keys[:65].view(torch.uint8)
        )
        torch.testing.assert_close(
            read_s.flatten().view(torch.float32), scales[:65] + layer
        )
    edge = torch.tensor([63, 64], device=dev)
    storage_pages, offsets = loc[edge] // index_page, loc[edge] % index_page
    torch.testing.assert_close(
        packed[:, :8192].view(-1, index_page, head_dim)[storage_pages, offsets],
        keys.view(torch.uint8)[edge],
    )
    torch.testing.assert_close(
        packed.view(torch.float32)[storage_pages, 2048 + offsets], scales[edge]
    )
    assert not packed[-1].any()

    backing = [torch.empty_like(b[:slots]) for b in buffers]
    mpu = HiSparseMLAMPUPool.__new__(HiSparseMLAMPUPool)
    mpu._closed = False
    mpu.size, mpu.local_slots, mpu.token_stride_size = slots, slots + page, 1024
    mpu.peer_data_ptrs = torch.tensor([b.data_ptr() for b in backing], device=dev)
    mpu.local_data_ptrs = torch.tensor([b.data_ptr() for b in buffers], device=dev)

    def pattern(tokens, layer):
        values = ((tokens[:, None] * 13 + channels + layer * 7) % 251).to(
            torch.bfloat16
        )[:, None, :]
        values[:, 0, 0] = tokens % 128
        values[:, 0, 1] = tokens // 128
        return values

    for layer, buf in enumerate(buffers):
        buf[:slots].copy_(pattern(ids, layer))
    resident_order = slots_for((pages * 13 + 5) % pages.numel())
    host_map = torch.empty_like(ids)

    def backup(page_shift, local_map):
        host_map.copy_(slots_for((pages * 17 + page_shift) % pages.numel()))
        transfer_records(
            mpu.peer_data_ptrs,
            mpu.local_data_ptrs,
            host_map,
            local_map,
            peer_slots=mpu.size,
            local_slots=mpu.local_slots,
            item_bytes=1024,
            to_peer=True,
        )

    backup(3, ids)
    coordinator = HiSparseCoordinator.__new__(HiSparseCoordinator)
    coordinator.is_mpu, coordinator.is_dsv4_hisparse = True, False
    coordinator.skip_io = coordinator.enable_prefetch = False
    coordinator.full_attention_layer_id_mapping = {7: 0}
    coordinator.top_k, coordinator.num_tail_slots = width, tail
    coordinator.device_buffer_size, coordinator.swap_in_block_size = hot, 256
    coordinator.item_size_bytes = 1024
    coordinator.mem_pool_device, coordinator.mem_pool_host = pool, mpu
    coordinator.req_to_host_pool = host_map.view(1, -1)
    coordinator.num_real_reqs = torch.ones(1, device=dev, dtype=torch.int32)
    hot_ids = torch.arange(hot, device=dev, dtype=torch.int32)
    hot_locs = resident_order[:hot]
    coordinator.req_device_buffer_tokens = torch.empty(
        (layers, 1, hot + 1), device=dev, dtype=torch.int32
    )
    coordinator.req_device_buffer_token_locs = (
        torch.cat((hot_locs, ids.new_tensor([slots])))
        .int()
        .view(1, 1, -1)
        .repeat(layers, 1, 1)
    )
    lru_init = hot_ids.to(torch.int16).view(1, 1, -1)
    coordinator.lru_slots = lru_init.repeat(layers, 1, 1)
    coordinator.top_k_device_locs_buffer = torch.empty(
        (2, width), device=dev, dtype=torch.int32
    )
    coordinator._miss_src = torch.full(
        (2, width), slots * 2, device=dev, dtype=torch.int64
    )
    coordinator._miss_dst = torch.full(
        (2, width), slots * 2, device=dev, dtype=torch.int32
    )
    coordinator._miss_count = torch.full((2,), width, device=dev, dtype=torch.int32)
    reqs = torch.tensor([0, 123456], device=dev, dtype=torch.int64)
    seqs = torch.empty(2, device=dev, dtype=torch.int32)
    query = torch.zeros((2, 1, 64, head_dim), device=dev)
    query[..., 0] = 1
    query = query.to(torch.float8_e4m3fn)
    weights = torch.full((2, 64), 1 / 64, device=dev)
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    gathered_k = torch.empty((65, head_dim), device=dev, dtype=torch.uint8)
    gathered_s = torch.empty(65, device=dev)

    def prepare(seq, band, *, reset=True, change_order=False):
        nonlocal index_order
        seqs.fill_(seq)
        scales.copy_(1 + groups / 8192)
        for start in ((250, 1250) if band == 0 else (600, 1500)):
            scales[start : start + 256].add_(4)
        if change_order:
            index_order = (pages * 5 + 21) % pages.numel()
            table64.copy_(subpages_for(index_order)[None].expand_as(table64))
            # Copy from the original-token row order before resetting hot rows.
            for layer, buf in enumerate(buffers):
                buf[:slots].copy_(pattern(ids, layer))
            backup(19, ids)
        if reset:
            for layer, buf in enumerate(buffers):
                buf[hot_locs] = pattern(ids[:hot], layer)
                buf[slots : slots + 1] = pattern(ids[seq - 1 : seq], layer)
            coordinator.req_device_buffer_tokens[..., :hot].copy_(hot_ids)
            coordinator.req_device_buffer_tokens[..., hot].fill_(seq - 1)
            coordinator.lru_slots.copy_(lru_init)

    def pipeline():
        table = build_pooled_page_table_64(table64, kpool)
        write_locs = compute_pooled_write_locs(table64[0], groups, kpool)
        pool.set_index_k_scale_buffer(0, write_locs, keys, scales)
        gather_index_k_scale_prefix_into(
            pool, packed, table[0], 65, gathered_k, gathered_s
        )
        group_lengths = seqs // kpool
        context = group_lengths.view(-1, 1)
        schedule = deep_gemm.get_paged_mqa_logits_metadata(context, index_page, num_sms)
        scores = deep_gemm.fp8_paged_mqa_logits(
            query,
            packed.view(-1, index_page, 1, 132),
            weights,
            context,
            table,
            schedule,
            slots // kpool,
            clean_logits=False,
        )
        selected = fast_kpool_topk_transform_fused(
            scores, group_lengths, kpool=kpool, topk=topk, seq_lens=seqs
        )
        resolved = coordinator.swap_in_selected_pages(reqs, seqs, selected, 7)
        coordinator._run_copy_only_kernel(reqs.numel(), 10)
        return scores, selected, resolved

    def check(result, seq, expected_misses=None):
        scores, selected, resolved = result
        group_count = seq // kpool
        # A one-channel query with positive weights gives exactly K[0] * scale.
        reference = keys[:group_count, 0].float() * scales[:group_count]
        torch.testing.assert_close(
            scores[0, :group_count], reference, rtol=1e-5, atol=1e-6
        )
        torch.testing.assert_close(gathered_k, keys[:65].view(torch.uint8))
        torch.testing.assert_close(gathered_s, scales[:65])
        count = min(group_count, topk // kpool)
        history = count * kpool
        best = reference.topk(count).indices
        expected = (best[:, None] * kpool + subpages).flatten().sort().values
        assert selected.shape == resolved.shape == (2, width)
        torch.testing.assert_close(selected[0, :history].long().sort().values, expected)
        assert selected[0, history : history + seq % kpool].tolist() == list(
            range(seq - seq % kpool, seq)
        )
        valid = history + seq % kpool
        assert (selected[0, valid:] == -1).all()
        assert (resolved[0, valid:] == -1).all() and (resolved[1] == -1).all()
        tokens, locations = selected[0, :valid].long(), resolved[0, :valid].long()
        assert (torch.isin(locations, hot_locs) | (locations == slots)).all()
        for layer in (0, 10):
            torch.testing.assert_close(
                buffers[layer][locations], pattern(tokens, layer), rtol=0, atol=0
            )
        misses = coordinator._miss_count[0].item()
        if expected_misses is not None:
            assert misses == expected_misses
        if misses:
            src = coordinator._miss_src[0, :misses]
            dst = coordinator._miss_dst[0, :misses].long()
            dst_positions = (dst[:, None] == hot_locs).int().argmax(dim=1)
            loaded_tokens = coordinator.req_device_buffer_tokens[
                0, 0, dst_positions
            ].long()
            torch.testing.assert_close(src, host_map[loaded_tokens])
        return misses

    prepare(7299, 0)
    check(pipeline(), 7299, 1026)
    assert (coordinator.req_device_buffer_tokens[0, 0, :hot] >= hot).any()
    check(pipeline(), 7299, 0)
    prepare(7299, 1, reset=False)
    assert check(pipeline(), 7299) > 0
    prepare(7299, 0)
    pipeline()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = pipeline()
    for i, seq in enumerate(
        (
            7297,
            7298,
            7299,
            64,
            65,
            66,
            67,
            255,
            256,
            257,
            2047,
            2048,
            2049,
            2050,
            2051,
            4095,
            4096,
            4097,
        )
    ):
        prepare(seq, 0, change_order=i == 1)
        graph.replay()
        expected_misses = (
            seq % kpool + 1023 if seq > 7000 else (0 if seq <= hot else None)
        )
        check(captured, seq, expected_misses)
    before = [buffers[layer].clone() for layer in (0, 10)]
    coordinator.num_real_reqs.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert (captured[2] == -1).all()
    for saved, layer in zip(before, (0, 10)):
        torch.testing.assert_close(buffers[layer], saved, rtol=0, atol=0)
