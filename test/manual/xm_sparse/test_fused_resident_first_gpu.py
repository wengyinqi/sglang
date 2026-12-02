"""Resident-first QK production, canonical PV, refill and BF16 numerics.

The metadata oracle is independent of the CUDA sorter. A raw-QK producer probe
distinguishes whole-request ordering from sorting inside each old split while
the consumer retains the original selected order and canonical Split-K output.
The model acceptance remains exact greedy tokens and logprob error <= 0.02.
"""

import json
import os
import sys

import pytest
import torch


GPU = pytest.mark.skipif(
    os.environ.get("SGLANG_RUN_XM_TMA_GPU_TESTS") != "1"
    or sys.platform != "linux" or not torch.cuda.is_available() or torch.version.hip,
    reason="Requires opt-in Linux NVIDIA SM90 MMA/TMA execution",
)
TOPK = 2048
ATOL = 0.003
RTOL = 0.02


def stable_request_order(host_locs, device_locs, actual):
    valid = [position for position in range(actual) if device_locs[position] >= 0]
    return ([position for position in valid if host_locs[position] == -1]
            + [position for position in valid if host_locs[position] >= 0])


def selected_position_partitions(device_locs, actual, chunk, *, compact_first):
    """Reference arithmetic domains, independent of the CUDA scheduler.

    HiSparse splits selected positions before removing invalid entries;
    the per-request FlashInfer oracle receives one compact KV sequence.
    Equal attention inputs therefore need not have equal BF16 reduction groups.
    """
    if compact_first:
        valid = [position for position in range(actual) if device_locs[position] >= 0]
        return [valid[first:first + chunk] for first in range(0, len(valid), chunk)]
    groups = [[position for position in range(first, min(actual, first + chunk))
               if device_locs[position] >= 0] for first in range(0, actual, chunk)]
    return [group for group in groups if group]


def assert_resident_order(order, counts, host_locs, device_locs, actual, real):
    for request, row in enumerate(order):
        expected = stable_request_order(host_locs[request], device_locs[request], actual[request]) if request < real else []
        assert counts[request] == len(expected)
        assert row[:len(expected)] == expected
        assert row[len(expected):] == [-1] * (len(row) - len(expected))
        assert len(expected) == len(set(expected))
        if request < real:
            assert set(expected) == {i for i in range(actual[request]) if device_locs[request][i] >= 0}
        else:
            assert not expected


def test_independent_oracle_rejects_ordering_only_inside_old_splits():
    host = [index if index % 2 else -1 for index in range(2048)]
    device = list(range(2048))
    expected = stable_request_order(host, device, 2048)
    assert expected == list(range(0, 2048, 2)) + list(range(1, 2048, 2))
    for chunk in (128, 256, 512):
        local = []
        for first in range(0, 2048, chunk):
            local.extend(first + x for x in stable_request_order(host[first:first + chunk], device[first:first + chunk], chunk))
        assert set(local) == set(expected) and local != expected
        with pytest.raises(AssertionError):
            assert_resident_order([local], [2048], [host], [device], [2048], 1)


def test_independent_oracle_preserves_stability_and_ignores_invalid_and_padded_rows():
    host = [-1, 71, -1, 91, 999999, -1, 111]
    device = [12, 17, 18, 19, -1, 21, 22]
    order = stable_request_order(host, device, 7)
    assert order == [0, 2, 5, 1, 3, 6]
    assert_resident_order([order + [-1], [-1] * 7], [6, 0], [host, [999999] * 7],
                          [device, [999999] * 7], [7, 7], 1)


def test_numeric_reference_domain_detects_forced_chunks_and_cross_split_invalid_holes():
    device = list(range(2048))
    assert selected_position_partitions(device, 2048, 128, compact_first=False) == selected_position_partitions(device, 2048, 128, compact_first=True)
    assert selected_position_partitions(device, 2048, 256, compact_first=False) != selected_position_partitions(device, 2048, 128, compact_first=True)
    device[7] = -1
    original = selected_position_partitions(device, 2048, 128, compact_first=False)
    compact = selected_position_partitions(device, 2048, 128, compact_first=True)
    assert len(original[0]) == 127 and len(compact[0]) == 128
    assert original != compact
    # Removing a row only from the final split preserves preceding groups.
    device = list(range(145))
    device[140] = -1
    assert selected_position_partitions(device, 145, 128, compact_first=False) == selected_position_partitions(device, 145, 128, compact_first=True)


class ResidentCase:
    batch = 4

    def __init__(self, *, full_attention=False):
        if torch.cuda.get_device_capability() != (9, 0):
            pytest.skip("SM90 required")
        from sglang.jit_kernel.fused_hisparse_tma_mma import FusedHiSparseTMAMMAWorkspace
        from test_fused_flashinfer_numeric_gpu import qk_norm_rope

        torch.manual_seed(827)
        torch.backends.cuda.matmul.allow_tf32 = False
        self.device = torch.device("cuda", torch.cuda.current_device())
        self.full_attention = full_attention
        self.rows = self.batch * TOPK
        self.host_k = torch.empty((self.rows, 4, 128), dtype=torch.bfloat16, pin_memory=True)
        self.host_v = torch.empty_like(self.host_k, pin_memory=True)
        self.host_k.copy_(qk_norm_rope(self.host_k.shape, torch.arange(self.rows), 1.0))
        self.host_v.copy_(torch.randn(self.host_v.shape).to(torch.bfloat16))
        self.q = qk_norm_rope((self.batch, 32, 128), torch.arange(self.batch), 1.0).to(self.device)
        self.hot = {name: (torch.empty_like(self.host_k, device=self.device),
                           torch.empty_like(self.host_v, device=self.device)) for name in ("on", "off")}
        common = dict(device=self.device, max_bs=self.batch, top_k=TOPK, hot_buffer_size=TOPK,
                      item_size_bytes=1024, host_k_layers=[self.host_k], host_v_layers=[self.host_v])
        self.on = FusedHiSparseTMAMMAWorkspace(
            **common, resident_first=True, resident_full_attention=full_attention
        )
        self.off = FusedHiSparseTMAMMAWorkspace(**common, resident_first=False)
        self.actual = torch.empty(self.batch, dtype=torch.int32, device=self.device)
        self.real = torch.empty(1, dtype=torch.int32, device=self.device)
        self.fi_workspace = None
        self.configure([TOPK] * self.batch, ["interleaved"] * self.batch, self.batch)

    def configure(self, lengths, patterns, real, invalid=None, host_offset=911):
        self.lengths, self.real_count = list(lengths), real
        self.devices, self.hosts = [], []
        for request, (length, pattern) in enumerate(zip(lengths, patterns)):
            physical = [request * TOPK + (position * 37 + 17) % TOPK for position in range(TOPK)]
            hosts = []
            for position, destination in enumerate(physical):
                hit = (pattern == "hits" or pattern == "interleaved" and position % 2 == 0
                       or pattern == "late-hits" and position >= TOPK // 2
                       or pattern == "reverse" and position % 2 == 1
                       or pattern == "frontier" and 32 <= position % 128 < 80)
                hosts.append(-1 if hit else request * TOPK + (destination % TOPK + host_offset) % TOPK)
            for position in range(length, TOPK):
                physical[position], hosts[position] = self.rows + 111, self.rows + 333
            if request >= real:
                physical = [self.rows + 111] * TOPK
                hosts = [self.rows + 333] * TOPK
            for position in (invalid or {}).get(request, ()):
                physical[position], hosts[position] = -1, self.rows + 333
            self.devices.append(physical)
            self.hosts.append(hosts)
        device_tensor = torch.tensor(self.devices, dtype=torch.int32, device=self.device)
        host_tensor = torch.tensor(self.hosts, dtype=torch.int64, device=self.device)
        self.actual.copy_(torch.tensor(lengths, dtype=torch.int32, device=self.device))
        self.real.fill_(real)
        self.before = []
        for key, workspace in (("on", self.on), ("off", self.off)):
            workspace.device_locs.copy_(device_tensor)
            workspace.miss_host_locs.copy_(host_tensor)
            k, v = self.hot[key]
            k.copy_(self.host_k)
            v.copy_(self.host_v)
            destinations = [self.devices[r][p] for r in range(real) for p in range(lengths[r])
                            if self.devices[r][p] >= 0 and self.hosts[r][p] >= 0]
            if destinations:
                indices = torch.tensor(destinations, dtype=torch.int64, device=self.device)
                k[indices] = 9
                v[indices] = -9
            self.before.append((k.clone(), v.clone()))
        self.on.resident_order.fill_(777)
        self.on.resident_order_counts.fill_(777)
        # Every replay must refresh valid scores. Invalid positions may retain
        # this poison, so finite outputs also verify that they are not read.
        if self.on.resident_logits is not None:
            self.on.resident_logits.fill_(float("nan"))
            self.on.resident_split_qk_mean.fill_(float("nan"))
        if self.full_attention:
            self.on.resident_pipeline_stats.fill_(-777)
        self.on.kv_chunk_size.fill_(128)
        self.off.kv_chunk_size.fill_(128)

    def run(self, workspace, key, soft_cap=0.0):
        k, v = self.hot[key]
        return workspace.run(self.q, hot_k=k, hot_v=v, layer_id=0,
                             actual_lens=self.actual, num_real_reqs=self.real,
                             scaling=128**-0.5, logits_soft_cap=soft_cap)

    def check_order_and_plans(self):
        assert_resident_order(self.on.resident_order.cpu().tolist(), self.on.resident_order_counts.cpu().tolist(),
                              self.hosts, self.devices, self.lengths, self.real_count)
        for workspace in (self.on, self.off):
            assert workspace.device_locs.cpu().tolist() == self.devices
            assert workspace.miss_host_locs.cpu().tolist() == self.hosts
        assert self.actual.cpu().tolist() == self.lengths and self.real.item() == self.real_count

    def source_rows(self, request):
        return [self.hosts[request][position] if self.hosts[request][position] >= 0 else self.devices[request][position]
                for position in range(self.lengths[request]) if self.devices[request][position] >= 0]

    def fp32_reference(self, soft_cap):
        expected = torch.zeros((self.batch, 32, 128), dtype=torch.float32)
        q = self.q.cpu().float().reshape(self.batch, 4, 8, 128)
        for request in range(self.real_count):
            source = self.source_rows(request)
            if not source:
                continue
            keys = self.host_k[source].float()
            values = self.host_v[source].float()
            scores = torch.einsum("had,thd->hat", q[request], keys) * (128**-0.5)
            if soft_cap:
                scores = soft_cap * torch.tanh(scores / soft_cap)
            expected[request] = torch.einsum("hat,thd->had", scores.softmax(-1), values).reshape(32, 128)
        return expected

    def check_resident_qk_production(self):
        logits = self.on.resident_logits.cpu()
        means = self.on.resident_split_qk_mean.cpu()
        assert logits.dtype == means.dtype == torch.float32
        assert logits.shape == (self.batch, 32, TOPK)
        assert means.shape == (self.batch, 4, 16)
        expected_means = torch.zeros_like(means)
        q = self.q.cpu().float().reshape(self.batch, 4, 8, 128)
        chunk = int(self.on.kv_chunk_size.item())
        for request in range(self.real_count):
            positions = [position for position in range(self.lengths[request])
                         if self.devices[request][position] >= 0]
            if not positions:
                continue
            sources = self.source_rows(request)
            # No scaling or softcap: scores are scattered to original selected
            # positions, independently of the producer's traversal order.
            raw = torch.einsum("had,thd->hat", q[request], self.host_k[sources].float())
            selected_logits = logits[request, :, positions]
            assert selected_logits.isfinite().all().item()
            torch.testing.assert_close(selected_logits, raw.reshape(32, len(positions)),
                                       atol=ATOL, rtol=RTOL)
            position_to_row = {position: row for row, position in enumerate(positions)}
            order = stable_request_order(self.hosts[request], self.devices[request], self.lengths[request])
            for split in range(16):
                produced = order[split * chunk:(split + 1) * chunk]
                if produced:
                    rows = [position_to_row[position] for position in produced]
                    expected_means[request, :, split] = raw[:, 0, rows].mean(-1)
        assert means.isfinite().all().item()
        torch.testing.assert_close(means, expected_means, atol=ATOL, rtol=RTOL)

    def check_full_attention_schedule(self):
        stats = self.on.resident_pipeline_stats.cpu()
        assert stats.dtype == torch.int32
        assert stats.shape == (self.batch, 4, 16, 4)
        chunk = int(self.on.kv_chunk_size.item())
        for request in range(self.batch):
            for split in range(16):
                first = split * chunk
                positions = ([position for position in range(first, min(self.lengths[request], first + chunk))
                              if self.devices[request][position] >= 0]
                             if request < self.real_count else [])
                tiles = [positions[offset:offset + 32] for offset in range(0, len(positions), 32)]
                if tiles:
                    candidates = set(range(min(4, len(tiles))))
                    def priority(tile):
                        hits = sum(self.hosts[request][position] == -1 for position in tiles[tile])
                        return (hits == len(tiles[tile]), hits, -tile)
                    chosen = max(candidates, key=priority)
                    hits = sum(self.hosts[request][position] == -1 for position in tiles[chosen])
                    expected = [chosen, hits, len(tiles)]
                    remaining = set(range(len(tiles)))
                    reorder_count = 0
                    while candidates:
                        selected = max(candidates, key=priority)
                        reorder_count += selected != min(remaining)
                        remaining.remove(selected)
                        candidates.remove(selected)
                        if selected + 4 < len(tiles):
                            candidates.add(selected + 4)
                else:
                    expected = [-1, 0, 0]
                    reorder_count = 0
                assert stats[request, :, split, :3].tolist() == [expected] * 4
                reorders = stats[request, :, split, 3]
                assert reorders.tolist() == [reorder_count] * 4
        assert self.on.resident_logits is None
        assert self.on.resident_split_qk_mean is None

    def flashinfer_reference(self, soft_cap):
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        if self.fi_workspace is None:
            self.fi_workspace = torch.empty(384 << 20, dtype=torch.uint8, device=self.device)
        expected = torch.zeros((self.batch, 32, 128), dtype=torch.bfloat16, device=self.device)
        for request in range(self.real_count):
            source = self.source_rows(request)
            if not source:
                continue
            keys = self.host_k[source].to(self.device).unsqueeze(1)
            values = self.host_v[source].to(self.device).unsqueeze(1)
            indptr = torch.tensor([0, len(source)], dtype=torch.int32, device=self.device)
            indices = torch.arange(len(source), dtype=torch.int32, device=self.device)
            last_page = torch.ones(1, dtype=torch.int32, device=self.device)
            wrapper = BatchDecodeWithPagedKVCacheWrapper(self.fi_workspace, kv_layout="NHD", use_tensor_cores=True)
            wrapper.plan(indptr=indptr, indices=indices, last_page_len=last_page,
                         num_qo_heads=32, num_kv_heads=4, head_dim=128, page_size=1,
                         sm_scale=128**-0.5, logits_soft_cap=soft_cap,
                         data_type=torch.bfloat16, q_data_type=torch.bfloat16, non_blocking=False)
            expected[request:request + 1] = wrapper.run(self.q[request:request + 1], (keys, values))
        return expected.cpu().float()

    def reference_grouping(self):
        from sglang.jit_kernel.fused_hisparse_tma import flashinfer_compatible_kv_chunk_size

        chunk = int(self.on.kv_chunk_size.item())
        requests = []
        for request in range(self.real_count):
            devices, length = self.devices[request], self.lengths[request]
            valid_count = sum(devices[position] >= 0 for position in range(length))
            # The independent wrapper above plans each request as a separate
            # batch. This helper matches that frozen FA2 scheduler, rather
            # than borrowing the forced chunk of the kernel under test.
            fi_chunk = flashinfer_compatible_kv_chunk_size([valid_count], self.on.num_sms)
            tested = selected_position_partitions(devices, length, chunk, compact_first=False)
            oracle = selected_position_partitions(devices, length, fi_chunk, compact_first=True)
            requests.append(dict(
                request=request, tested_kv_chunk_size=chunk,
                flashinfer_kv_chunk_size=fi_chunk,
                tested_split_valid_counts=[len(group) for group in tested],
                flashinfer_split_valid_counts=[len(group) for group in oracle],
                invalid_selected_positions=[position for position in range(length) if devices[position] < 0],
                partition_match=tested == oracle,
            ))
        return dict(
            tested="split_selected_positions_then_compact_valid_rows",
            flashinfer="single_request_batch_compact_then_frozen_FA2_split",
            tile_rows=32, compute_warp="canonical_tile_modulo_four",
            requests=requests,
        )

    def check_refill(self):
        for key, initial in zip(("on", "off"), self.before):
            expected_k, expected_v = [value.clone() for value in initial]
            for request in range(self.real_count):
                hit_sources = {self.devices[request][position] for position in range(self.lengths[request])
                               if self.devices[request][position] >= 0 and self.hosts[request][position] == -1}
                misses = [(self.devices[request][position], self.hosts[request][position])
                          for position in range(self.lengths[request])
                          if self.devices[request][position] >= 0 and self.hosts[request][position] >= 0]
                assert not hit_sources.intersection(destination for destination, _ in misses)
                if misses:
                    destinations, sources = zip(*misses)
                    indices = torch.tensor(destinations, dtype=torch.int64, device=self.device)
                    expected_k[indices] = self.host_k[list(sources)].to(self.device)
                    expected_v[indices] = self.host_v[list(sources)].to(self.device)
            torch.testing.assert_close(self.hot[key][0], expected_k, rtol=0, atol=0)
            torch.testing.assert_close(self.hot[key][1], expected_v, rtol=0, atol=0)

    def check_numeric(self, on_output, off_output, soft_cap=0.0, flashinfer=True):
        actual = on_output.cpu().float()
        original = off_output.cpu().float()
        assert actual.isfinite().all().item() and original.isfinite().all().item()
        if self.full_attention:
            # Check the requested fusion against the identical BF16 arithmetic
            # domain before consulting any independent differently partitioned
            # oracle. No tolerance is used for this comparison.
            torch.testing.assert_close(actual, original, rtol=0, atol=0)
            torch.testing.assert_close(self.on.partial[:self.real_count].cpu(),
                                       self.off.partial[:self.real_count].cpu(), rtol=0, atol=0)
            self.check_full_attention_schedule()
        else:
            self.check_resident_qk_production()
        fp32 = self.fp32_reference(soft_cap)
        for observed in (actual, original):
            torch.testing.assert_close(observed, fp32, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(actual, original, atol=ATOL, rtol=RTOL)
        torch.testing.assert_close(self.on.partial[:self.real_count].cpu(),
                                   self.off.partial[:self.real_count].cpu(), atol=ATOL, rtol=RTOL)
        receipt = {"kind": "resident_first_same_qkv", "real": self.real_count, "actual_lens": self.lengths,
                   "resident_full_attention": self.full_attention,
                   "max_abs_vs_fp32": float((actual - fp32).abs().max()),
                   "max_abs_vs_original_order": float((actual - original).abs().max()),
                   "kernel_atol": ATOL, "kernel_rtol": RTOL}
        receipt["reference_grouping"] = self.reference_grouping()
        receipt["exact_canonical_output_and_partial_asserted"] = self.full_attention
        if flashinfer:
            reference = self.flashinfer_reference(soft_cap)
            receipt["max_abs_vs_flashinfer"] = float((actual - reference).abs().max())
            comparisons = []
            for group in receipt["reference_grouping"]["requests"]:
                request = group["request"]
                comparisons.append(dict(
                    request=request, partition_match=group["partition_match"],
                    tolerance_asserted=group["partition_match"],
                    max_abs_full=float((actual[request] - reference[request]).abs().max()),
                    max_abs_original=float((original[request] - reference[request]).abs().max()),
                    full_within_existing_tolerance=bool(torch.isclose(actual[request], reference[request], atol=ATOL, rtol=RTOL).all()),
                    original_within_existing_tolerance=bool(torch.isclose(original[request], reference[request], atol=ATOL, rtol=RTOL).all()),
                ))
            receipt["flashinfer_comparisons"] = comparisons
            # Preserve the measured mismatch in the receipt even if a later
            # same-domain assertion fails. Different-domain rows are still
            # measured and retain the unchanged-tolerance pass/fail result.
            print(json.dumps(receipt), flush=True)
            for comparison in comparisons:
                if comparison["partition_match"]:
                    request = comparison["request"]
                    torch.testing.assert_close(actual[request], reference[request], atol=ATOL, rtol=RTOL)
                    torch.testing.assert_close(original[request], reference[request], atol=ATOL, rtol=RTOL)
        assert actual[self.real_count:].eq(0).all().item()
        if not flashinfer:
            print(json.dumps(receipt), flush=True)


@pytest.fixture
def resident_case():
    case = ResidentCase()
    try:
        yield case
    finally:
        torch.cuda.synchronize()


@GPU
@pytest.mark.parametrize("patterns,lengths,real,chunk,soft_cap,invalid", [
    (["hits"] * 4, [2048, 257, 65, 129], 4, 128, 0.0, None),
    (["misses"] * 4, [2048, 145, 17, 0], 3, 128, 0.0, None),
    (["interleaved"] * 4, [2048, 257, 65, 99], 3, 128, 0.0, None),
    (["late-hits", "reverse", "interleaved", "hits"], [2048, 145, 65, 33], 4, 256, 3.0, None),
    (["interleaved"] * 4, [2048, 145, 65, 211], 3, 128, 0.0, {0: (7, 128, 129, 257), 1: (2, 130), 2: (5,)}),
])
def test_whole_request_order_same_selected_qkv_matches_original_flashinfer_fp32_and_refill(
    resident_case, patterns, lengths, real, chunk, soft_cap, invalid,
):
    case = resident_case
    case.configure(lengths, patterns, real, invalid)
    case.on.kv_chunk_size.fill_(chunk)
    case.off.kv_chunk_size.fill_(chunk)
    q_before = case.q.clone()
    on = case.run(case.on, "on", soft_cap).clone()
    off = case.run(case.off, "off", soft_cap).clone()
    case.check_order_and_plans()
    torch.testing.assert_close(case.q, q_before, rtol=0, atol=0)
    case.check_refill()
    case.check_numeric(on, off, soft_cap)


@GPU
def test_producer_qk_means_prove_global_partition_and_canonical_zero_pv_not_local_sort(resident_case):
    case = resident_case
    case.host_k.fill_(-1)
    case.host_v.zero_()
    physical_hits = [(position * 37 + 17) % TOPK for position in range(0, TOPK, 2)]
    case.host_k[physical_hits] = 1
    case.q.fill_(1)
    case.configure([TOPK, 145, 65, 211], ["interleaved"] * 4, 1, host_offset=0)
    case.on.partial.fill_(float("nan"))
    on = case.run(case.on, "on").clone()
    off = case.run(case.off, "off").clone()
    case.check_order_and_plans()
    case.check_resident_qk_production()
    producer_means = case.on.resident_split_qk_mean[0].cpu()
    torch.testing.assert_close(producer_means[:, :8], torch.full_like(producer_means[:, :8], 128), atol=0.00001, rtol=0)
    torch.testing.assert_close(producer_means[:, 8:], torch.full_like(producer_means[:, 8:], -128), atol=0.00001, rtol=0)
    assert case.on.resident_split_qk_mean[1:].eq(0).all().item()
    partial = case.on.partial[0].cpu()
    assert partial.shape[1] == 16
    # A per-old-split producer sees 64 positive and 64 negative keys, giving
    # raw-QK means of zero. Global production gives +128 then -128 above.
    # V=0 makes both canonical consumers' partial numerators and outputs zero.
    torch.testing.assert_close(partial[:, :, :128], torch.zeros_like(partial[:, :, :128]), atol=0.00001, rtol=0)
    torch.testing.assert_close(case.off.partial[0, :, :, :128].cpu(), torch.zeros_like(partial[:, :, :128]), atol=0.00001, rtol=0)
    torch.testing.assert_close(case.on.partial[:case.real_count].cpu(),
                               case.off.partial[:case.real_count].cpu(), atol=ATOL, rtol=RTOL)
    torch.testing.assert_close(on, off, atol=0.00001, rtol=0)
    case.check_refill()


@GPU
def test_direct_gpu_order_builder_clears_padding_and_keeps_cross_split_stable_permutation(resident_case):
    case = resident_case
    case.configure([2048, 145, 65, 211], ["reverse", "hits", "misses", "interleaved"], 3,
                   {0: (127, 128, 511), 1: (33,), 2: (2,)})
    case.on._module.build_resident_order(case.on.miss_host_locs, case.on.device_locs,
                                         case.actual, case.real, case.on.resident_order,
                                         case.on.resident_order_counts, case.rows, case.rows)
    case.check_order_and_plans()
    usage = case.on.memory_usage()
    assert usage["resident_order_indices_bytes"] == case.batch * TOPK * 4
    assert usage["resident_order_counts_bytes"] == case.batch * 4
    assert usage["resident_logits_workspace_bytes"] == case.batch * 32 * TOPK * 4
    assert usage["resident_split_qk_mean_bytes"] == case.batch * 4 * 16 * 4


@GPU
def test_graph_rebuilds_order_for_changed_hits_misses_lengths_and_real_batch_without_old_tail(resident_case):
    case = resident_case
    for _ in range(3):
        case.run(case.on, "on")
    torch.cuda.synchronize()
    case.configure([TOPK] * 4, ["interleaved"] * 4, 4)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = case.run(case.on, "on")
    addresses = (case.on.resident_order.data_ptr(), case.on.resident_order_counts.data_ptr(),
                 case.on.resident_logits.data_ptr(), case.on.resident_split_qk_mean.data_ptr(),
                 case.on.device_locs.data_ptr(), case.on.miss_host_locs.data_ptr(), output.data_ptr())
    phases = [
        ([2048, 257, 65, 145], ["reverse", "hits", "misses", "interleaved"], 4),
        ([145, 65, 257, 129], ["misses", "hits", "reverse", "interleaved"], 2),
        ([211, 33, 2048, 145], ["hits"] * 4, 0),
        ([2048, 145, 65, 257], ["late-hits", "reverse", "interleaved", "misses"], 4),
    ]
    for lengths, patterns, real in phases:
        torch.cuda.synchronize()
        case.host_k.add_(0.03125)
        case.host_v.add_(0.125)
        case.configure(lengths, patterns, real, {0: (7,), 1: (33,)})
        graph.replay()
        actual = output.clone()
        original = case.run(case.off, "off").clone()
        case.check_order_and_plans()
        case.check_refill()
        case.check_numeric(actual, original, flashinfer=False)
        assert addresses == (case.on.resident_order.data_ptr(), case.on.resident_order_counts.data_ptr(),
                             case.on.resident_logits.data_ptr(), case.on.resident_split_qk_mean.data_ptr(),
                             case.on.device_locs.data_ptr(), case.on.miss_host_locs.data_ptr(), output.data_ptr())


@GPU
@pytest.mark.parametrize("full_attention", [False, True])
def test_planonly_victims_lru_and_original_selection_remain_unchanged_with_newest_resident_hit(full_attention):
    from test_fused_hisparse_tma_gpu import TestFusedHiSparseTMAGPU
    from sglang.jit_kernel.fused_hisparse_tma_mma import FusedHiSparseTMAMMAWorkspace

    TestFusedHiSparseTMAGPU.setUpClass()
    case = TestFusedHiSparseTMAGPU(methodName="test_mixed_newest_softcap_and_repeated_hits")
    case.setUp()
    try:
        case.workspace = FusedHiSparseTMAMMAWorkspace(
            device=case.device, max_bs=case.batch, top_k=case.topk, hot_buffer_size=case.hot,
            item_size_bytes=1024, host_k_layers=tuple(case.host[0]), host_v_layers=tuple(case.host[1]),
            collect_metrics=True, resident_first=True, resident_full_attention=full_attention,
        )
        selected = [token for index in range(1024) for token in (index, 2500 + index)]
        selected[-1] = case.seq - 1
        case.top[:2] = torch.tensor(selected, dtype=torch.int32, device=case.device)
        case.reset_hot()
        case.plan()
        plans = (case.workspace.device_locs.clone(), case.workspace.miss_host_locs.clone(),
                 case.tokens.clone(), case.lru.clone(), case.locations.clone(), case.top.clone())
        output = case.fused()
        for actual, expected in zip((case.workspace.device_locs, case.workspace.miss_host_locs,
                                     case.tokens, case.lru, case.locations, case.top), plans):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert_resident_order(case.workspace.resident_order.cpu().tolist(),
                              case.workspace.resident_order_counts.cpu().tolist(),
                              plans[1].cpu().tolist(), plans[0].cpu().tolist(),
                              case.actual.cpu().tolist(), int(case.real.item()))
        host_plan, device_plan = plans[1].cpu().tolist(), plans[0].cpu().tolist()
        for request in range(2):
            hits = {device_plan[request][position] for position in range(TOPK) if host_plan[request][position] == -1}
            misses = {device_plan[request][position] for position in range(TOPK) if host_plan[request][position] >= 0}
            assert not hits.intersection(misses)
            assert int(case.workspace.device_locs[request, -1]) == int(case.locations[request, case.hot])
        case.check(output)
    finally:
        case.tearDown()


@pytest.fixture
def full_resident_case():
    case = ResidentCase(full_attention=True)
    try:
        yield case
    finally:
        torch.cuda.synchronize()


@GPU
@pytest.mark.parametrize("patterns,lengths,real,chunk,soft_cap,invalid", [
    (["hits"] * 4, [2048, 257, 65, 129], 4, 128, 0.0, None),
    (["misses"] * 4, [2048, 145, 17, 0], 3, 128, 0.0, None),
    (["interleaved"] * 4, [2048, 257, 65, 99], 3, 128, 0.0, None),
    (["frontier"] * 4, [2048, 257, 65, 99], 4, 256, 0.0, None),
    (["frontier", "reverse", "interleaved", "hits"], [2048, 145, 65, 33], 4, 512, 3.0, None),
    (["frontier"] * 4, [2048, 145, 65, 211], 3, 128, 0.0,
     {0: (7, 128, 129, 257), 1: (2, 130), 2: (5,)}),
])
@pytest.mark.parametrize("q_gain", [1.0, 4.0])
def test_full_attention_frontier_priority_preserves_canonical_numeric_output_and_refill(
    full_resident_case, patterns, lengths, real, chunk, soft_cap, invalid, q_gain,
):
    case = full_resident_case
    case.q.mul_(q_gain)
    case.configure(lengths, patterns, real, invalid)
    case.on.kv_chunk_size.fill_(chunk)
    case.off.kv_chunk_size.fill_(chunk)
    q_before = case.q.clone()
    full = case.run(case.on, "on", soft_cap).clone()
    original = case.run(case.off, "off", soft_cap).clone()
    case.check_order_and_plans()
    torch.testing.assert_close(case.q, q_before, rtol=0, atol=0)
    case.check_refill()
    case.check_numeric(full, original, soft_cap)


@GPU
def test_full_attention_runtime_schedule_chooses_resident_tile_before_miss_tile(full_resident_case):
    case = full_resident_case
    case.configure([TOPK, 145, 65, 211], ["frontier"] * 4, 1)
    case.on.kv_chunk_size.fill_(256)
    case.off.kv_chunk_size.fill_(256)
    full = case.run(case.on, "on").clone()
    original = case.run(case.off, "off").clone()
    case.check_full_attention_schedule()
    # The first canonical tile has no hits; tile 1 is all resident. This
    # runtime record rejects a selected-order loop with only a renamed arm.
    stats = case.on.resident_pipeline_stats[0, :, 0].cpu()
    assert stats[:, 0].eq(1).all().item()
    assert stats[:, 1].eq(32).all().item()
    assert stats[:, 2].eq(8).all().item()
    assert stats[:, 3].gt(0).all().item()
    torch.testing.assert_close(full, original, rtol=0, atol=0)
    case.check_refill()
    usage = case.on.memory_usage()
    assert usage.get("resident_logits_workspace_bytes", 0) == 0
    assert usage.get("resident_split_qk_mean_bytes", 0) == 0
    assert usage["resident_pipeline_stats_bytes"] == case.batch * 4 * 16 * 4 * 4


@GPU
def test_full_attention_graph_rebuilds_priority_and_preserves_fixed_workspace_on_replay(full_resident_case):
    case = full_resident_case
    for _ in range(3):
        case.run(case.on, "on")
    torch.cuda.synchronize()
    case.configure([TOPK] * 4, ["frontier"] * 4, 4)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = case.run(case.on, "on")
    owners = (case.on.resident_order, case.on.resident_order_counts,
              case.on.resident_pipeline_stats, case.on.device_locs,
              case.on.miss_host_locs, output)
    addresses = tuple(owner.data_ptr() for owner in owners)
    phases = [
        ([2048, 257, 65, 145], ["frontier", "hits", "misses", "interleaved"], 4),
        ([145, 65, 257, 129], ["misses", "hits", "reverse", "frontier"], 2),
        ([211, 33, 2048, 145], ["hits"] * 4, 0),
        ([2048, 145, 65, 257], ["frontier", "reverse", "interleaved", "misses"], 4),
        ([2048, 145, 65, 257], ["hits"] * 4, 4),
    ]
    for lengths, patterns, real in phases:
        torch.cuda.synchronize()
        case.host_k.add_(0.03125)
        case.host_v.add_(0.125)
        case.configure(lengths, patterns, real, {0: (7,), 1: (33,)})
        graph.replay()
        actual = output.clone()
        original = case.run(case.off, "off").clone()
        case.check_order_and_plans()
        case.check_refill()
        case.check_numeric(actual, original, flashinfer=False)
        assert addresses == tuple(owner.data_ptr() for owner in owners)
