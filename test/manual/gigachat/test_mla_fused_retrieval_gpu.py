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


@pytest.mark.parametrize("tma_stages", (1, 2))
@pytest.mark.parametrize("reuse_qk", (False, True), ids=("duplicated-qk", "shared-qk"))
def test_gigachat_mla_fuses_hot_and_backing_and_refills_during_graph_replay(
    tma_stages, reuse_qk
):
    from sglang.kernels.ops.attention.gigachat_mla_fused import (
        GigaChatMLAFusedWorkspace,
    )
    from sglang.kernels.ops.kvcache.hisparse import load_cache_to_device_buffer_mla

    device = torch.device("cuda", torch.cuda.current_device())
    batch, k, hot, seq, short = 3, 512, 512, 800, 11
    gen = torch.Generator().manual_seed(57)
    backing = torch.empty((batch * seq, 1, 576), dtype=torch.bfloat16, pin_memory=True)
    backing.copy_(torch.randn(backing.shape, generator=gen) * 0.12)
    hot_map_cpu = torch.arange(batch * (hot + 1), dtype=torch.int32).view(
        batch, hot + 1
    )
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
    column_host = torch.full((batch, k + 8), -7, dtype=torch.int64, device=device)[
        :, :k
    ]
    cnt_plan = torch.full((batch,), -3, dtype=torch.int32, device=device)
    ws = GigaChatMLAFusedWorkspace(
        host_layers=(backing,),
        device=device,
        max_bs=batch,
        num_q_heads=32,
        top_k=k,
        tma_stages=tma_stages,
        reuse_qk=reuse_qk,
    )
    assert (ws.tma_stages, ws.reuse_qk) == (tma_stages, reuse_qk)
    scale = 1.0 / math.sqrt(576)

    def invoke():
        load_cache_to_device_buffer_mla(
            selected,
            token,
            host_map,
            hot_map,
            backing,
            hbm,
            dev_plan,
            reqs,
            lengths,
            lru,
            1152,
            k,
            hot,
            num_real_reqs=real,
            miss_src=src_plan,
            miss_dst=dst_plan,
            miss_count=cnt_plan,
            skip_io=True,
            top_k_host_locs=column_host,
        )
        return ws.forward(
            q[..., :512],
            q[..., 512:],
            hbm,
            backing,
            dev_plan,
            column_host,
            lens_clipped,
            real,
            scale,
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
            reference = ((ref_q @ kv.float().T) * scale).softmax(dim=-1) @ kv[
                :, :512
            ].float()
            torch.testing.assert_close(
                out[req].cpu().float(), reference, atol=4e-4, rtol=2e-2
            )
            torch.testing.assert_close(h[slots[req, valid], 0], kv, atol=0, rtol=0)
            if req == 0:
                nmiss = int(misses.sum())
                assert cnt_plan[req].item() == nmiss
                assert torch.equal(
                    src_plan[req, :nmiss].cpu().sort().values,
                    actual_host[misses].sort().values,
                )
                assert torch.equal(
                    dst_plan[req, :nmiss].cpu().sort().values,
                    slots[req, misses].sort().values,
                )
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
    assert torch.equal(out.view(torch.int16), prior.view(torch.int16))

    reset(2)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = invoke()
    for count in (1, 3, 0, 2):
        reset(count)
        graph.replay()
        assert_outputs(out, count)


@pytest.mark.parametrize(
    "k, lengths_cpu, range_hint",
    (
        pytest.param(16, (1, 15, 16), 0, id="short-1-15-16"),
        pytest.param(64, (63, 64), 24, id="tile-63-64-wide"),
        pytest.param(80, (64, 65, 80), 64, id="tail-64-65-80-wide"),
        pytest.param(2048, (2047, 2048), 0, id="full-random"),
        pytest.param(2048, (2048,), 8, id="full-range-8"),
        pytest.param(2048, (2048,), 24, id="full-range-24"),
        pytest.param(2048, (2048,), 64, id="full-range-64"),
    ),
)
@pytest.mark.parametrize("tma_stages", (1, 2))
@pytest.mark.parametrize("reuse_qk", (False, True), ids=("duplicated-qk", "shared-qk"))
def test_gigachat_mla_numeric_delta_vs_compiled_fa3(
    k, lengths_cpu, range_hint, tma_stages, reuse_qk
):
    """Hold selected BF16 Q/KV and logical column order fixed across backends."""
    from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
    from sglang.kernels.ops.attention.gigachat_mla_fused import (
        GigaChatMLAFusedWorkspace,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator().manual_seed(1729)
    batch = len(lengths_cpu)
    # The 512 latent dimensions are absorbed. The scale uses the unabsorbed
    # QK width, as in the real model, rather than 512 + 64.
    scale = 1.0 / math.sqrt(192)
    q_cpu = torch.randn((batch, 32, 576), generator=gen) * 0.50
    kv_cpu = torch.randn((batch * k, 1, 576), generator=gen) * 0.75
    selection_cpu = torch.stack(
        [torch.randperm(k, generator=gen) + req * k for req in range(batch)]
    )
    if range_hint:
        # In addition to random scores, vary one RoPE component. Alternate
        # the sign by head to test both signs of the logits. Scatter peak
        # scores over the selected positions, including a tail tile and both
        # backing locations.
        q_cpu[..., 512] = torch.where(torch.arange(32) % 2 == 0, 1.0, -1.0)
        for req, length in enumerate(lengths_cpu):
            kv_cpu[selection_cpu[req, :length], 0, 512] = (
                torch.linspace(-range_hint / 2, range_hint / 2, length) / scale
            )
    q_cpu = q_cpu.bfloat16()
    kv_cpu = kv_cpu.bfloat16()
    # Keep backing and hot physical addresses distinct. Selected K/V contents
    # are identical even though the planner sends the kernel different slots.
    host_shift = 17
    backing = torch.empty_like(kv_cpu, pin_memory=True)
    backing.copy_(kv_cpu.roll(host_shift, dims=0))
    q = q_cpu.to(device)
    original_hbm = kv_cpu.to(device)
    hbm = original_hbm.clone()
    hot_plan = selection_cpu.to(device=device, dtype=torch.int32)
    host_plan = torch.full((batch, k), -1, dtype=torch.int64, device=device)
    cols = torch.arange(k)[None, :]
    miss = (cols < torch.tensor(lengths_cpu)[:, None]) & (
        (cols + torch.arange(batch)[:, None]) % 2 == 0
    )
    miss_slots = selection_cpu[miss]
    mixed_plan_cpu = torch.full((batch, k), -1, dtype=torch.int64)
    mixed_plan_cpu[miss] = (miss_slots + host_shift) % (batch * k)
    mixed_plan = mixed_plan_cpu.to(device)
    hbm[miss_slots.to(device)] = 13.0
    lengths = torch.tensor(lengths_cpu, dtype=torch.int32, device=device)
    real = torch.tensor([batch], dtype=torch.int32, device=device)
    cu_q = torch.arange(batch + 1, dtype=torch.int32, device=device)
    cu_k = torch.cat((lengths.new_zeros(1), lengths.cumsum(0, dtype=torch.int32)))

    # Use the production deterministic FA3 split count and an untouched
    # HBM copy so a refill mismatch cannot contaminate the reference.
    fa3 = flash_attn_with_kvcache(
        q=q[..., 512:],
        k_cache=original_hbm[:, None, :, 512:],
        v_cache=original_hbm[:, None, :, :512],
        qv=q[..., :512],
        page_table=hot_plan,
        cache_seqlens=lengths,
        cu_seqlens_q=cu_q,
        cu_seqlens_k_new=cu_k,
        max_seqlen_q=1,
        softmax_scale=scale,
        causal=True,
        num_splits=1,
    ).cpu()

    ws = GigaChatMLAFusedWorkspace(
        host_layers=(backing,),
        device=device,
        max_bs=batch,
        num_q_heads=32,
        top_k=k,
        tma_stages=tma_stages,
        reuse_qk=reuse_qk,
    )
    assert (ws.tma_stages, ws.reuse_qk) == (tma_stages, reuse_qk)

    def fused(rows, plan):
        return ws.forward(
            q[..., :512],
            q[..., 512:],
            rows,
            backing,
            hot_plan,
            plan,
            lengths,
            real,
            scale,
        ).cpu()

    resident = fused(original_hbm, host_plan)
    mixed = fused(hbm, mixed_plan)
    assert torch.equal(hbm.view(torch.int16), original_hbm.view(torch.int16))
    # Routing the same records through pinned DDR must not reorder the logical
    # softmax tiles or change where the BF16 probability rounding happens.
    assert torch.equal(resident.view(torch.int16), mixed.view(torch.int16))

    references, ranges = [], []
    for req, length in enumerate(lengths_cpu):
        kv64 = kv_cpu[selection_cpu[req, :length], 0].double()
        scores = q_cpu[req].double() @ kv64.T * scale
        references.append(scores.softmax(dim=-1) @ kv64[:, :512])
        ranges.append(scores.amax(dim=-1) - scores.amin(dim=-1))
        if length == 1:
            torch.testing.assert_close(
                mixed[req],
                kv64[:, :512].to(torch.bfloat16).expand_as(mixed[req]),
                atol=0,
                rtol=0,
            )
    ref = torch.stack(references)
    logit_ranges = torch.cat(ranges)
    print(
        f"top_k={k} lengths={lengths_cpu} range_hint={range_hint} actual_logit_range "
        f"min={logit_ranges.min():.3f} median={logit_ranges.median():.3f} "
        f"max={logit_ranges.max():.3f}"
    )
    for label, lhs, rhs in (
        ("fa3_1_split/ref64", fa3, ref),
        ("fused_resident/ref64", resident, ref),
        ("fused_resident/fa3_1_split", resident, fa3),
        ("fused_mixed/fused_resident", mixed, resident),
    ):
        delta = lhs.double() - rhs.double()
        absmax = delta.abs().max().item()
        rmse = delta.square().mean().sqrt().item()
        relative_l2 = (
            (delta.flatten(1).norm(dim=1) / rhs.double().flatten(1).norm(dim=1))
            .max()
            .item()
        )
        same_bf16 = (
            (lhs.view(torch.int16) == rhs.bfloat16().view(torch.int16))
            .double()
            .mean()
            .item()
        )
        print(
            f"{label}: max_abs={absmax:.8f} rmse={rmse:.8f} "
            f"max_request_relative_l2={relative_l2:.8f} same_bf16={same_bf16:.6f}"
        )
        assert math.isfinite(relative_l2) and relative_l2 < 0.01, label

    # This is the deterministic SM90 FA3 specialization, not FA3's auto-split
    # path. A rounding change must be visible even when its FP64 error is small.
    assert torch.equal(resident.view(torch.int16), fa3.view(torch.int16))
