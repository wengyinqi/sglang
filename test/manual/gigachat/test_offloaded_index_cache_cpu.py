"""Actual cache facade lifecycle with CPU tensors and a recorded native engine."""

import ast
import importlib.util
from pathlib import Path
import sys
from types import MethodType, ModuleType, SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "python/sglang/srt/mem_cache/offloaded_index_key_cache.py"


class RecordedEngine:
    def __init__(self):
        self.calls, self.fail_at = [], None
        self.priority_enabled = False

    def emit(self, name, **fields):
        self.calls.append(dict(name=name, **fields))
        if name == self.fail_at:
            raise RuntimeError("native " + name + " failure")

    def begin_step(self):
        self.emit("begin")

    def wait_writeback(self, stage):
        self.emit("wait_writeback", stage=stage)

    def request_load(self, ordinal, stage, table, lengths, count=None, **kwargs):
        assert ordinal & 1 == stage
        assert table.dtype == lengths.dtype == torch.int32
        self.emit(
            "load",
            ordinal=ordinal,
            stage=stage,
            table=table,
            lengths=lengths,
            count=count,
            **kwargs,
        )

    def wait_load(self, stage):
        self.emit("wait_load", stage=stage)

    def protect(self, enabled, operation, *, stream):
        self.emit("protect", enabled=enabled, operation=operation, stream=stream)

    def commit_pages(self, ordinal, stage, locations, count=None):
        assert locations.dtype == torch.int64
        self.emit(
            "commit", ordinal=ordinal, stage=stage, locations=locations, count=count
        )

    def mark_forward_end(self):
        self.emit("marker")

    def drain(self):
        self.emit("drain")

    def invalidate_pages(self, pages):
        assert pages.dtype == torch.int32 and pages.is_contiguous()
        # The real engine owns the mandatory page-reuse publication/drain.
        self.drain()
        self.emit("invalidate", pages=pages.clone())

    def publication_target(self):
        self.emit("target")
        return 19

    def wait_forward_publication(self, target):
        self.emit("publish_wait", target=target)

    def statistics(self, *, synchronize=True):
        self.emit("statistics", synchronize=synchronize)
        return {"submitted_batches": 7, "gpu_counters_synchronized": synchronize}

    def close(self):
        self.emit("close")


@pytest.fixture
def module(monkeypatch):
    constants = ModuleType("sglang.srt.constants")
    constants.GPU_MEMORY_TYPE_KV_CACHE = "kv_cache"
    base = ModuleType("sglang.srt.mem_cache.index_key_cache")

    class IndexKeyCache:
        def get_buffer(self, layer_id):
            return self.get_local_buffer(layer_id)

        def get_k_and_scale(self, layer_id, *args, **kwargs):
            return self.get_buffer(layer_id), args, kwargs

    base.IndexKeyCache = IndexKeyCache
    ops = ModuleType("sglang.kernels.ops.kvcache")
    writer = SimpleNamespace(calls=[])
    writer.execute = lambda **kwargs: writer.calls.append(kwargs)
    ops.dsa_index_k_cache = SimpleNamespace(SetKAndS=writer)
    for fake in (constants, base, ops):
        monkeypatch.setitem(sys.modules, fake.__name__, fake)
    spec = importlib.util.spec_from_file_location("offloaded_cache_contract", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module._test_writer = writer
    return module


@pytest.fixture
def cache(module, monkeypatch):
    # Constructor allocation belongs to the real CUDA suite. This fixture
    # executes the actual facade methods over packed CPU bytes and a fake CE.
    cache = module.OffloadedIndexKeyCache.__new__(module.OffloadedIndexKeyCache)
    cache.pool = SimpleNamespace(
        start_layer=0, page_size=64, cpu_offloading_chunk_size=128
    )
    cache.layers, cache.pages, cache.page_bytes = 8, 6, 8448
    cache.mode = "lookahead"
    cache.reuse_step_pages = False
    cache.closed, cache.failed, cache._active_ordinal = False, False, None
    cache._priority_operation = None
    cache.model_layer_ids = [None] * 8
    cache.backing = (
        torch.arange(8 * 6 * 8448, dtype=torch.int64)
        .remainder(251)
        .to(torch.uint8)
        .view(8, 6, 8448)
    )
    cache.stages = torch.zeros((2, 6, 8448), dtype=torch.uint8)
    cache.backing_buffers = tuple(cache.backing[i] for i in range(8))
    cache.buffer = cache.backing_buffers
    cache.stage_buffers = tuple(cache.stages[i] for i in range(2))
    cache.engine = RecordedEngine()
    stream = SimpleNamespace(
        wait_stream=lambda alt: cache.engine.emit("alt_join", stream=alt)
    )
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *args: stream)
    return cache


def batch(*, decode=True, count=None):
    return SimpleNamespace(
        out_cache_loc=torch.tensor([2 * 64 + 63, 4 * 64 + 1], dtype=torch.int64),
        num_token_non_padded=count,
        forward_mode=SimpleNamespace(
            is_decode_or_idle=lambda: decode, is_decode=lambda: decode
        ),
    )


def metadata():
    return SimpleNamespace(
        get_logical_page_table=lambda: torch.tensor(
            [[2, 4], [4, 2]], dtype=torch.int32
        ),
        get_seqlens_int32=lambda: torch.tensor([128, 65], dtype=torch.int32),
    )


@pytest.mark.parametrize("decode", [True, False])
def test_step_page_reuse_passed_only_for_decode(cache, decode):
    cache.reuse_step_pages = True
    data, meta = batch(decode=decode), metadata()
    for ordinal in range(cache.layers):
        with cache.layer_scope(ordinal, ordinal, data, meta):
            pass
    loads = [row for row in cache.engine.calls if row["name"] == "load"]
    assert len(loads) == 17
    assert all(row.get("reuse_step_pages", False) is decode for row in loads)
    assert all("write_locs" not in row for row in loads[-2:])


def test_eight_DSA_ordinals_use_both_stages_and_publish_commits_before_next_step_prefetch(
    cache,
):
    data, meta, alt = batch(), metadata(), object()
    for ordinal, model_layer in enumerate(range(3, 32, 4)):
        with cache.layer_scope(ordinal, model_layer, data, meta, alt_stream=alt):
            assert cache._active_ordinal == ordinal
            cache.engine.emit("body", ordinal=ordinal)
        assert cache._active_ordinal is None
    calls = cache.engine.calls
    assert calls[0]["name"] == "begin"
    assert cache.model_layer_ids == [3, 7, 11, 15, 19, 23, 27, 31]
    assert {row["stage"] for row in calls if row["name"] == "commit"} == {0, 1}
    commits = [row for row in calls if row["name"] == "commit"]
    assert [row["ordinal"] for row in commits] == list(range(8))
    for ordinal in range(8):
        body_index = next(
            i
            for i, row in enumerate(calls)
            if row["name"] == "body" and row["ordinal"] == ordinal
        )
        assert calls[body_index - 1] == {"name": "wait_load", "stage": ordinal & 1}
        assert calls[body_index + 1]["name"] == "alt_join"
        assert calls[body_index + 2]["name"] == "commit"
        load = calls[body_index - 2]
        assert load["name"] == "load" and load["ordinal"] == ordinal
        assert torch.equal(load["write_locs"], data.out_cache_loc)
    future = [row for row in calls if row["name"] == "load" and row.get("next_step")]
    assert [(row["ordinal"], row["stage"]) for row in future] == [(0, 0), (1, 1)]
    last_commit = max(i for i, row in enumerate(calls) if row["name"] == "commit")
    assert all(i > last_commit for i, row in enumerate(calls) if row in future)
    assert all("write_locs" not in row for row in future)
    assert calls[-1] == {"name": "marker"}


def test_on_demand_has_no_speculative_loads(cache):
    cache.mode = "on_demand"
    with cache.layer_scope(0, 3, batch(), metadata()):
        pass
    assert [row["name"] for row in cache.engine.calls] == [
        "begin",
        "wait_writeback",
        "load",
        "wait_load",
        "commit",
    ]


def test_priority_scope_uses_same_stream_and_never_wraps_required_dma_waits(
    module, cache
):
    cache.engine.priority_enabled = True
    hybrid = SimpleNamespace(full_kv_pool=SimpleNamespace(index_key_cache=cache))
    for layer in range(2):
        with cache.layer_scope(layer, 3 + layer * 4, batch(), metadata()):
            cache.engine.emit("indexer")
        with module.index_cache_priority_scope(hybrid):
            cache.engine.emit("retrieval")
            cache.engine.emit("attention")
            with pytest.raises(RuntimeError, match="load/writeback"):
                with cache.layer_scope(1, 7, batch(), metadata()):
                    pass
    calls = cache.engine.calls
    entries = [
        i for i, row in enumerate(calls) if row["name"] == "protect" and row["enabled"]
    ]
    assert len(entries) == 2
    for index in entries:
        assert calls[index - 1]["name"] == "load"
        assert [r["name"] for r in calls[index : index + 4]] == [
            "protect",
            "retrieval",
            "attention",
            "protect",
        ]
        assert calls[index + 3] == {**calls[index], "enabled": False}
    assert not cache.failed and cache._priority_operation is None


def test_priority_disabled_or_resident_is_noop(module, cache):
    for pool in (SimpleNamespace(index_key_cache=cache), object()):
        with module.index_cache_priority_scope(pool):
            pass
    assert not cache.engine.calls


def test_priority_rejects_entry_before_index_wait_scope_exits(cache):
    cache.engine.priority_enabled = True
    with cache.layer_scope(0, 3, batch(), metadata()):
        with pytest.raises(RuntimeError, match="active scope"):
            with cache.priority_scope():
                pass
    assert not any(r["name"] == "protect" for r in cache.engine.calls)
    assert not cache.failed


def test_priority_body_failure_releases_gate_before_cache_teardown(cache):
    cache.engine.priority_enabled = True
    with pytest.raises(ValueError, match="model failure"):
        with cache.priority_scope():
            raise ValueError("model failure")
    assert [row["name"] for row in cache.engine.calls] == [
        "protect",
        "protect",
        "close",
    ]
    assert cache.engine.calls[0]["enabled"] and not cache.engine.calls[1]["enabled"]
    assert cache.failed and cache.closed and cache._priority_operation is None


@pytest.mark.parametrize("fused", [False, True])
def test_real_dsa_decode_guards_retrieval_and_attention(module, cache, fused):
    # Execute the real backend methods without importing GPU attention packages.
    path = ROOT / "python/sglang/srt/layers/attention/dsa_backend.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"forward_decode", "_forward_decode_retrieval_and_attention"}
    methods = [
        method
        for node in tree.body
        if isinstance(node, ast.ClassDef)
        for method in node.body
        if getattr(method, "name", None) in names
    ]
    assert {method.name for method in methods} == names
    postponed_annotations = ast.parse("from __future__ import annotations").body
    namespace = {"index_cache_priority_scope": module.index_cache_priority_scope}
    exec(
        compile(
            ast.Module(body=postponed_annotations + methods, type_ignores=[]),
            str(path),
            "exec",
        ),
        namespace,
    )
    cache.engine.priority_enabled = True
    pool = SimpleNamespace(index_key_cache=cache, get_key_buffer=lambda layer: object())
    layer = SimpleNamespace(
        layer_id=3,
        is_cross_attention=False,
        tp_q_head_num=1,
        v_head_dim=4,
        head_dim=6,
        logit_cap=0.0,
        scaling=0.1,
    )
    request = SimpleNamespace(req_pool_indices=object(), seq_lens=object())
    meta = SimpleNamespace(
        dsa_cache_seqlens_int32=torch.tensor([2, 2], dtype=torch.int32),
        dsa_cu_seqlens_q=None,
        dsa_cu_seqlens_k=None,
        dsa_max_seqlen_q=1,
    )
    page_table = torch.zeros((2, 2), dtype=torch.int64)
    output = object()

    def retrieval(*args):
        cache.engine.emit("retrieval")
        return page_table

    def fused_plan(*args):
        return retrieval(), object(), 0

    def attention(*args, **kwargs):
        cache.engine.emit("attention")
        return output

    backend = SimpleNamespace(
        forward_metadata=meta,
        dsa_decode_impl="fa3",
        dsa_index_kpool=1,
        _resolve_kpool_tail_backend=lambda topk, impl: impl,
        _check_kpool_tail_backend=lambda *args: None,
        _pad_topk_indices=lambda topk, size: topk,
        _forward_fa3=attention,
        token_to_kv_pool=pool,
        hisparse_coordinator=SimpleNamespace(
            swap_in_selected_pages=retrieval,
            plan_fused_selected_pages=fused_plan,
            mem_pool_host=SimpleNamespace(kv_buffer=[object()]),
            num_real_reqs=object(),
        ),
        xm_fused_workspace=SimpleNamespace(forward=attention) if fused else None,
    )
    for name in names:
        setattr(backend, name, MethodType(namespace[name], backend))
    assert (
        backend.forward_decode(
            torch.zeros((2, 1, 4)),
            None,
            None,
            layer,
            request,
            q_rope=torch.zeros((2, 1, 2)),
            topk_indices=page_table,
        )
        is output
    )
    assert [row["name"] for row in cache.engine.calls] == [
        "protect",
        "retrieval",
        "attention",
        "protect",
    ]
    assert cache.engine.calls[0]["enabled"] and not cache.engine.calls[-1]["enabled"]


def test_metadata_none_still_closes_publication_epoch_without_transfer(cache):
    for ordinal in (0, 7):
        with cache.layer_scope(ordinal, 3 + ordinal * 4, batch(), None):
            cache.engine.emit("empty_body")
    assert [row["name"] for row in cache.engine.calls] == [
        "begin",
        "empty_body",
        "empty_body",
        "marker",
    ]


def test_nested_layer_scope_rejected_without_losing_outer_prepared_layer(cache):
    with cache.layer_scope(0, 3, batch(), metadata()):
        with pytest.raises(RuntimeError, match="Nested"):
            with cache.layer_scope(1, 7, batch(), metadata()):
                pass
        assert cache._active_ordinal == 0
    assert not cache.failed


def test_prepared_read_store_gate_and_metadata_pointer_inspection(module, cache):
    with pytest.raises(RuntimeError, match="prepared"):
        cache.get_k_and_scale(0)
    values = torch.zeros((2, 128), dtype=torch.uint8)
    scales = torch.ones((2, 1), dtype=torch.float32)
    with pytest.raises(RuntimeError, match="prepared"):
        cache.store_quantized(0, batch().out_cache_loc, values, scales)
    assert cache.get_local_buffer(1).data_ptr() == cache.stage_buffers[1].data_ptr()
    with cache.layer_scope(0, 3, batch(), metadata()):
        result, _, _ = cache.get_k_and_scale(0)
        assert result.data_ptr() == cache.stage_buffers[0].data_ptr()
        cache.store_quantized(0, batch().out_cache_loc, values, scales)
        with pytest.raises(RuntimeError, match="prepared"):
            cache.get_k_and_scale(1)
    assert (
        module._test_writer.calls[0]["buf"].data_ptr()
        == cache.stage_buffers[0].data_ptr()
    )


def test_invalidate_token_pages_are_unique_GPU_ABI_int32_after_drain(cache):
    cache.invalidate_tokens(torch.tensor([129, 132, 257], dtype=torch.int64))
    assert cache.engine.calls[0]["name"] == "drain"
    row = cache.engine.calls[-1]
    assert row["name"] == "invalidate" and row["pages"].dtype == torch.int32
    assert row["pages"].tolist() == [2, 4]
    cache.invalidate_all()
    assert cache.engine.calls[-1]["pages"].tolist() == list(range(cache.pages))
    assert cache.engine.calls[-1]["pages"].dtype == torch.int32


def test_empty_invalidate_and_move_perform_no_native_work(cache):
    empty = torch.empty(0, dtype=torch.int64)
    cache.invalidate_tokens(empty)
    cache.move(empty, empty)
    assert not cache.engine.calls


def test_move_changes_only_selected_K_and_scale_tokens_preserving_page_neighbors(cache):
    original = cache.backing.clone()
    expected = original.clone()
    source = torch.tensor([64, 64 + 5, 128 + 63], dtype=torch.int64)
    target = torch.tensor([128 + 5, 192 + 4, 256], dtype=torch.int64)
    for layer in range(cache.layers):
        for src, dst in zip(source.tolist(), target.tolist()):
            sp, so, tp, to = src // 64, src % 64, dst // 64, dst % 64
            expected[layer, tp, to * 128 : (to + 1) * 128] = original[
                layer, sp, so * 128 : (so + 1) * 128
            ]
            expected[layer, tp, 8192 + to * 4 : 8192 + (to + 1) * 4] = original[
                layer, sp, 8192 + so * 4 : 8192 + (so + 1) * 4
            ]
    cache.move(target, source)
    assert torch.equal(cache.backing, expected)
    assert cache.engine.calls[0]["name"] == "drain"
    invalidation = next(
        row for row in cache.engine.calls if row["name"] == "invalidate"
    )
    assert invalidation["pages"].tolist() == [2, 3, 4]


def full_page_indices(pages):
    return torch.cat(
        [torch.arange(page * 64, (page + 1) * 64, dtype=torch.int64) for page in pages]
    )


def test_cpu_copy_is_complete_layer_chunked_snapshot_and_restore_uses_new_page_ids(
    cache,
):
    original = cache.backing.clone()
    saved = cache.cpu_copy(full_page_indices([4, 2, 5]))
    assert len(saved) == 8 and all(
        [list(chunk.shape) for chunk in layer] == [[2, 8448], [1, 8448]]
        for layer in saved
    )
    cache.backing[:, [4, 2, 5]] = 0
    expected = cache.backing.clone()
    expected[:, [1, 3, 0]] = original[:, [4, 2, 5]]
    cache.load_cpu_copy(saved, full_page_indices([1, 3, 0]))
    assert torch.equal(cache.backing, expected)
    assert torch.equal(torch.cat(saved[0]), original[0, [4, 2, 5]])
    assert any(
        row["name"] == "invalidate" and row["pages"].tolist() == [0, 1, 3]
        for row in cache.engine.calls
    )


def test_restore_rejects_incomplete_layers_or_page_shape(cache):
    saved = cache.cpu_copy(full_page_indices([2]))
    with pytest.raises(ValueError, match="every DSA layer"):
        cache.load_cpu_copy(saved[:-1], full_page_indices([3]))
    saved[0][0] = saved[0][0][:, :-1]
    with pytest.raises(ValueError, match="page shape"):
        cache.load_cpu_copy(saved, full_page_indices([3]))


def test_model_body_failure_remains_primary_when_native_close_also_fails(cache):
    cache.engine.fail_at = "close"
    original = ValueError("model body failed")
    with pytest.raises(ValueError, match="model body failed") as captured:
        with cache.layer_scope(0, 3, batch(), metadata()):
            raise original
    assert captured.value is original
    assert cache.failed and not cache.closed and cache._active_ordinal is None
    assert any("teardown failed" in note for note in original.__notes__)
    assert cache.engine.calls[-1]["name"] == "close"


@pytest.mark.parametrize("failure", ["begin", "wait_writeback", "load", "wait_load"])
def test_native_prepare_failure_marks_cache_failed_and_attempts_close(cache, failure):
    cache.engine.fail_at = failure
    with pytest.raises(RuntimeError, match="native " + failure + " failure"):
        with cache.layer_scope(0, 3, batch(), metadata()):
            pytest.fail("prepare failure must prevent cache writes")
    assert cache.failed and cache.closed and cache._active_ordinal is None
    assert cache.engine.calls[-1]["name"] == "close"


def test_publication_and_statistics_delegate_without_eager_gpu_readback(cache):
    assert cache.publication_target() == 19
    cache.wait_forward_publication(19)
    stats = cache.statistics(synchronize=False)
    assert cache.engine.calls[-1] == {"name": "statistics", "synchronize": False}
    assert stats["gpu_counters_synchronized"] is False
    assert stats["stage_count"] == 2 and stats["dsa_layers"] == 8
    assert stats["backing_bytes"] == cache.backing.nbytes
    assert stats["stage_payload_bytes"] == cache.stages.nbytes


def test_hybrid_absolute_layer_ids_map_to_DSA_ordinals_before_stage_selection(
    module, cache
):
    hybrid = SimpleNamespace(
        full_kv_pool=SimpleNamespace(index_key_cache=cache),
        _transfer_full_attention_id=lambda layer: (layer - 3) // 4,
    )
    for model_layer in range(3, 32, 4):
        resolved, local = module.indexer_cache_layer(hybrid, model_layer)
        assert resolved is cache and local == (model_layer - 3) // 4
    assert (
        module.offloaded_index_cache(SimpleNamespace(index_key_cache=object())) is None
    )


@pytest.mark.parametrize("decode", [False, True])
def test_dynamic_token_count_is_separate_from_prefill_request_rows(cache, decode):
    count = SimpleNamespace(dtype=torch.int32, is_cuda=True, numel=lambda: 1)
    data = batch(decode=decode, count=count)
    cache.mode = "on_demand"
    with cache.layer_scope(0, 3, data, metadata()):
        pass
    load = next(row for row in cache.engine.calls if row["name"] == "load")
    assert load["count"] is (count if decode else None)
    assert load["active_token_count"] is count
    commit = next(row for row in cache.engine.calls if row["name"] == "commit")
    assert commit["count"] is count


def test_GPU_count_contract_rejects_CPU_scalar_without_silent_conversion(module):
    with pytest.raises(ValueError, match="CUDA int32"):
        module.gpu_count(batch(count=torch.tensor([2], dtype=torch.int32)))


def test_K_scale_regions_cover_actual_CPU_backing_and_two_stages_without_layer_aliases(
    cache,
):
    cache.model_layer_ids = list(range(3, 32, 4))
    regions = cache.memory_regions()
    assert len(regions) == 20
    assert (
        sum(row["logical_content_bytes"] for row in regions)
        == cache.backing.nbytes + cache.stages.nbytes
    )
    keys = [row for row in regions if row["content"] == "indexer_k_vectors"]
    scales = [row for row in regions if row["content"] == "indexer_k_scales"]
    assert len(keys) == len(scales) == 10
    for row in keys:
        assert row["geometry"]["region_bytes_per_row"] == 8192
        assert row["geometry"]["row_stride_bytes"] == 8448
    for row in scales:
        assert row["geometry"]["region_bytes_per_row"] == 256
        assert row["geometry"]["region_offset_within_row_bytes"] == 8192
    stage_zero = next(
        row for row in keys if row["owner"] == "stages" and row["stage_index"] == 0
    )
    assert stage_zero["model_layer_ids"] == [3, 11, 19, 27]
