"""Hopper acceptance for the actual HiSparse planner and fused GigaChat4 MLA."""

import math

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip
    or torch.cuda.get_device_capability()[0] != 9,
    reason="Requires NVIDIA Hopper",
)


def test_gigachat_mla_fuses_hot_and_backing_and_refills_during_graph_replay():
    from sglang.kernels.ops.attention.gigachat_mla_fused import (
        GigaChatMLAFusedWorkspace,
    )
    from sglang.kernels.ops.kvcache.hisparse import load_cache_to_device_buffer_mla

    device = torch.device("cuda", torch.cuda.current_device())
    batch, k, hot, seq, short = 3, 512, 512, 800, 11
    gen = torch.Generator().manual_seed(57)
    backing = torch.empty((batch * seq, 1, 576), dtype=torch.bfloat16, pin_memory=True)
    backing.copy_(torch.randn(backing.shape, generator=gen) * 0.12)
    hot_map_cpu = torch.arange(batch * (hot + 1), dtype=torch.int32).view(batch, hot + 1)
    host_map_cpu = torch.arange(batch * seq, dtype=torch.int64).view(batch, seq)
    token_cpu = torch.arange(hot + 1, dtype=torch.int32).repeat(batch, 1)
    token_cpu[:, -1] = seq - 1
    selected_cpu = torch.full((batch, k), -1, dtype=torch.int32)
    selected_cpu[0, 0::2] = torch.arange(0, hot, 2)
    selected_cpu[0, 1::2] = torch.arange(hot, hot + k // 2)
    selected_cpu[0, 3] = -1
    selected_cpu[0, 255] = seq
    selected_cpu[0, -1] = seq - 1
    selected_cpu[1, :short] = torch.tensor([2, 1, -1, 8, 0, 3, 4, 6, 5, 10, 7])
    selected_cpu[2, :k] = torch.arange(k)
    expected_host = torch.full((batch, k), -1, dtype=torch.int64)
    misses = (selected_cpu[0] >= hot) & (selected_cpu[0] < seq - 1)
    expected_host[0, misses] = selected_cpu[0, misses].to(torch.int64)

    def gpu(cpu):
        return cpu.to(device)

    q = gpu((torch.randn((batch, 32, 576), generator=gen) * 0.17).bfloat16())
    hot_map, host_map, selected = map(gpu, (hot_map_cpu, host_map_cpu, selected_cpu))
    original_hbm = gpu(
        backing[host_map_cpu.gather(1, token_cpu.long()).flatten()].contiguous()
    )
    hbm = original_hbm.clone()
    token = gpu(token_cpu)
    initial_lru = torch.arange(hot, dtype=torch.int16, device=device).repeat(batch, 1)
    lru = initial_lru.clone()
    initial_token = token.clone()
    lengths = torch.tensor([seq, short, seq], dtype=torch.int32, device=device)
    lens_clipped = lengths.clamp_max(k)
    reqs = torch.arange(batch, dtype=torch.int64, device=device)
    real = torch.tensor([2], dtype=torch.int32, device=device)
    dev_plan = torch.full_like(selected, -5)
    src_plan = torch.full_like(selected, -5, dtype=torch.int64)
    # Keep plan row pitch different from device slots to exercise the ABI.
    column_host = torch.full((batch, k + 8), -7, dtype=torch.int64, device=device)[:, :k]
    cnt_plan = torch.full((batch,), -3, dtype=torch.int32, device=device)
    ws = GigaChatMLAFusedWorkspace(
        host_layers=(backing,), device=device, max_bs=batch, num_q_heads=32, top_k=k
    )
    scale = 1.0 / math.sqrt(576)

    def invoke():
        load_cache_to_device_buffer_mla(
            selected, token, host_map, hot_map, backing, hbm, dev_plan, reqs,
            lengths, lru, 1152, k, hot, num_real_reqs=real, miss_src=src_plan,
            miss_dst=dst_plan, miss_count=cnt_plan, skip_io=True,
            top_k_host_locs=column_host,
        )
        return ws.forward(
            q[..., :512], q[..., 512:], hbm, backing, dev_plan, column_host,
            lens_clipped, real, scale,
        )

    def reset(count):
        hbm.copy_(original_hbm)
        lru.copy_(initial_lru)
        token.copy_(initial_token)
        real.fill_(count)

    def assert_outputs(out, count):
        slots = dev_plan.cpu()
        h = hbm.cpu()
        known = original_hbm.cpu()
        on_host = column_host.cpu()
        for req, length in enumerate((seq, short, seq)):
            if req >= count:
                assert (slots[req] == -1).all()
                assert (on_host[req] == -1).all()
                assert (out[req] == 0).all()
                continue
            ids = selected_cpu[req].to(torch.int64)
            valid = (ids >= 0) & (ids < length)
            actual_host = expected_host[req]
            if req == 0:
                actual_host = torch.where(actual_host >= 0, actual_host + seq * req, -1)
            assert torch.equal(on_host[req], actual_host)
            assert (slots[req, ~valid] == -1).all()
            kv = backing[host_map_cpu[req, ids[valid]], 0]
            ref_q = q[req].cpu().float()
            reference = ((ref_q @ kv.float().T) * scale).softmax(dim=-1) @ kv[:, :512].float()
            torch.testing.assert_close(out[req].cpu().float(), reference, atol=4e-4, rtol=2e-2)
            torch.testing.assert_close(h[slots[req, valid], 0], kv, atol=0, rtol=0)
            if req == 0:
                nmiss = int(misses.sum())
                assert cnt_plan[req].item() == nmiss
                assert torch.equal(src_plan[req, :nmiss].cpu().sort().values, actual_host[misses].sort().values)
                assert torch.equal(dst_plan[req, :nmiss].cpu().sort().values, slots[req, misses].sort().values)
                known[slots[req, misses], 0] = kv[misses[valid]]
        torch.testing.assert_close(h, known, atol=0, rtol=0)

    dst_plan = torch.full_like(selected, -5)
    out = invoke()
    assert_outputs(out, 2)
    # Same selection now hits the earlier evictions. Refill is persistent.
    prior = out.clone()
    out = invoke()
    assert (column_host == -1).all()
    assert cnt_plan[0].item() == 0
    torch.testing.assert_close(out, prior, atol=4e-4, rtol=2e-2)

    reset(2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = invoke()
    for count in (1, 3, 2):
        reset(count)
        graph.replay()
        assert_outputs(out, count)
