"""Page-preserving trained index-K backing with two reusable CUDA layer stages."""

from __future__ import annotations

from contextlib import contextmanager, nullcontext

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.index_key_cache import IndexKeyCache


def index_dma_config(extra):
    backend = extra.get("index_cache_transfer_backend", "resident")
    if backend == "resident":
        return None
    if backend != "gpu_commands":
        raise ValueError(
            "index_cache_transfer_backend must be resident or gpu_commands"
        )
    mode = extra.get("index_cache_prefetch_mode", "on_demand")
    if mode not in ("on_demand", "lookahead"):
        raise ValueError("index_cache_prefetch_mode must be on_demand or lookahead")
    queue = extra.get("index_cache_queue_depth", 8)
    segment = extra.get("index_cache_segment_bytes", 1 << 20)
    protect = extra.get("index_cache_protect", False)
    reuse_step_pages = extra.get("index_cache_reuse_step_pages", False)
    if type(queue) is not int or not 2 <= queue <= 1024:
        raise ValueError("index_cache_queue_depth must be an integer in [2,1024]")
    if type(segment) is not int or not 0 < segment <= 0x7FFFFFFF:
        raise ValueError("index_cache_segment_bytes must fit a positive int32")
    if type(protect) is not bool:
        raise ValueError("index_cache_protect must be boolean")
    if type(reuse_step_pages) is not bool or (reuse_step_pages and mode != "lookahead"):
        raise ValueError("index_cache_reuse_step_pages requires boolean lookahead mode")
    return dict(
        mode=mode,
        queue_depth=queue,
        segment_bytes=segment,
        protect=protect,
        reuse_step_pages=reuse_step_pages,
    )


def offloaded_index_cache(pool):
    """Resolve the full DSA pool through the known hybrid facade."""
    full = getattr(pool, "full_kv_pool", pool)
    cache = getattr(full, "index_key_cache", None)
    return cache if getattr(cache, "is_offloaded_index_cache", False) else None


def index_cache_priority_scope(pool, operation="attention"):
    """Protect an enqueued GPU phase after all required index-cache waits."""
    cache = offloaded_index_cache(pool)
    if cache is None or not cache.engine.priority_enabled:
        return nullcontext()
    return cache.priority_scope(operation)


def indexer_cache_layer(pool, layer_id):
    cache = offloaded_index_cache(pool)
    if cache is None:
        return None, layer_id
    mapper = getattr(pool, "_transfer_full_attention_id", None)
    return cache, mapper(layer_id) if callable(mapper) else layer_id


def gpu_count(forward_batch):
    value = getattr(forward_batch, "num_token_non_padded", None)
    if value is None:
        return None
    if value.dtype != torch.int32 or value.numel() != 1 or not value.is_cuda:
        raise ValueError("Index DMA non-padded count must be one CUDA int32 element")
    return value


class OffloadedIndexKeyCache(IndexKeyCache):
    is_offloaded_index_cache = True

    def __init__(
        self,
        pool,
        index_buf_size,
        *,
        mode,
        queue_depth,
        segment_bytes,
        protect,
        reuse_step_pages=False,
    ):
        if (pool.index_kpool, pool.index_page_size, pool.page_size) != (1, 64, 64):
            raise ValueError("Trained index DMA requires unpooled 64-token index pages")
        if pool.index_head_dim != 128 or pool.quant_block_size != 128:
            raise ValueError(
                "Trained index DMA requires 128 FP8 keys and one FP32 scale"
            )
        if any(pool.skip_topk_layers):
            raise ValueError(
                "Index DMA stage ordinals require independently written DSA layers"
            )
        if mode not in ("on_demand", "lookahead"):
            raise ValueError("Invalid trained index DMA mode")
        self.pool, self.mode = pool, mode
        self.reuse_step_pages = reuse_step_pages
        self.layers = pool.layer_num
        self.pages = (index_buf_size + pool.page_size + 1) // pool.page_size
        self.page_bytes = 8448
        self.closed, self.failed = False, False
        self._active_ordinal = None
        self._priority_operation = None
        self.model_layer_ids = [None] * self.layers
        self.backing = torch.zeros(
            (self.layers, self.pages, self.page_bytes),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=True,
        )
        with pool.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            with (
                torch.cuda.use_mem_pool(pool.custom_mem_pool)
                if pool.custom_mem_pool
                else nullcontext()
            ):
                self.stages = torch.zeros(
                    (2, self.pages, self.page_bytes),
                    dtype=torch.uint8,
                    device=pool.device,
                )
        # Legacy layer-indexed state exports refer to the actual full CPU cache.
        # GPU consumers use get_local_buffer and never use these CPU planes.
        self.backing_buffers = tuple(self.backing[i] for i in range(self.layers))
        self.buffer = self.backing_buffers
        self.stage_buffers = tuple(self.stages[i] for i in range(2))
        from sglang.kernels.jit.xm_index_pages import HostPageCopyEngine

        self.engine = HostPageCopyEngine(
            self.backing,
            self.stages,
            range_capacity=self.pages,
            queue_depth=queue_depth,
            segment_bytes=segment_bytes,
            protect=protect,
        )

    def _ordinal(self, layer_id):
        ordinal = layer_id - self.pool.start_layer
        if not 0 <= ordinal < self.layers:
            raise ValueError("Index cache layer is outside its DSA pool")
        return ordinal

    def get_local_buffer(self, layer_id):
        if self.closed or self.failed:
            raise RuntimeError("Index DMA cache is closed or failed")
        # Metadata planners may inspect this fixed pointer before the layer scope.
        return self.stage_buffers[self._ordinal(layer_id) & 1]

    def _require_prepared(self, layer_id):
        if self._active_ordinal != self._ordinal(layer_id):
            raise RuntimeError("Index-K values require a prepared indexer layer scope")

    def get_k_and_scale(self, layer_id, *args, **kwargs):
        self._require_prepared(layer_id)
        return super().get_k_and_scale(layer_id, *args, **kwargs)

    def store_quantized(self, layer_id, loc, index_k, index_k_scale):
        self._require_prepared(layer_id)
        from sglang.kernels.ops.kvcache import dsa_index_k_cache

        dsa_index_k_cache.SetKAndS.execute(
            pool=self.pool,
            buf=self.get_local_buffer(layer_id),
            loc=loc,
            index_k=index_k,
            index_k_scale=index_k_scale,
        )

    @contextmanager
    def priority_scope(self, operation="attention"):
        """Pause background index DMA around work on the current CUDA stream.

        This scope must never enclose index load/writeback waits or producer
        calls. Any protected side-stream work must join the entry stream
        before this scope exits, including when recording a CUDA Graph.
        """
        if not self.engine.priority_enabled:
            yield
            return
        if self.closed or self.failed:
            raise RuntimeError("Index DMA cache is closed or failed")
        if self._active_ordinal is not None or self._priority_operation is not None:
            raise RuntimeError("Index DMA priority scope overlaps an active scope")
        stream = torch.cuda.current_stream(self.stages.device)
        self._priority_operation = operation
        try:
            self.engine.protect(True, operation, stream=stream)
            try:
                yield
            except BaseException as model_error:
                try:
                    self.engine.protect(False, operation, stream=stream)
                except Exception as release_error:
                    model_error.add_note(
                        f"Index DMA priority release failed: {release_error}"
                    )
                raise
            else:
                self.engine.protect(False, operation, stream=stream)
        except BaseException as model_error:
            self.failed = True
            try:
                self.close()
            except Exception as cleanup_error:
                model_error.add_note(f"Index DMA teardown failed: {cleanup_error}")
            raise
        finally:
            self._priority_operation = None

    @contextmanager
    def layer_scope(
        self, layer_id, model_layer_id, forward_batch, metadata, *, alt_stream=None
    ):
        ordinal = self._ordinal(layer_id)
        if self._active_ordinal is not None:
            raise RuntimeError("Nested trained index DMA layer scopes are unsupported")
        if self._priority_operation is not None:
            raise RuntimeError(
                "Index DMA load/writeback cannot run under priority protection"
            )
        self.model_layer_ids[ordinal] = model_layer_id
        try:
            if ordinal == 0:
                self.engine.begin_step()
            if metadata is None:
                yield
                if ordinal == self.layers - 1:
                    self.engine.mark_forward_end()
                return
            stage = ordinal & 1
            table = metadata.get_logical_page_table().to(dtype=torch.int32).contiguous()
            lengths = metadata.get_seqlens_int32().to(dtype=torch.int32).contiguous()
            locations = forward_batch.out_cache_loc.to(dtype=torch.int64).contiguous()
            count = gpu_count(forward_batch)
            row_count = (
                count if forward_batch.forward_mode.is_decode_or_idle() else None
            )
            # Decode indexer metadata is assigned before model forward and
            # shared unchanged by all DSA layers. Graph replay starts a new
            # native epoch even when tensor addresses remain the same.
            plan_option = (
                {"reuse_step_pages": True}
                if self.reuse_step_pages and forward_batch.forward_mode.is_decode()
                else {}
            )
            self.engine.wait_writeback(stage)
            self.engine.request_load(
                ordinal,
                stage,
                table,
                lengths,
                row_count,
                write_locs=locations,
                active_token_count=count,
                **plan_option,
            )
            self.engine.wait_load(stage)
            self._active_ordinal = ordinal
            yield
            if alt_stream is not None:
                torch.cuda.current_stream(self.stages.device).wait_stream(alt_stream)
            self.engine.commit_pages(ordinal, stage, locations, count)
            if self.mode == "lookahead" and ordinal + 1 < self.layers:
                next_ordinal = ordinal + 1
                self.engine.request_load(
                    next_ordinal,
                    next_ordinal & 1,
                    table,
                    lengths,
                    row_count,
                    write_locs=locations,
                    active_token_count=count,
                    **plan_option,
                )
            if ordinal == self.layers - 1:
                if self.mode == "lookahead":
                    for future in range(min(2, self.layers)):
                        self.engine.request_load(
                            future,
                            future & 1,
                            table,
                            lengths,
                            row_count,
                            next_step=True,
                            **plan_option,
                        )
                self.engine.mark_forward_end()
        except BaseException as model_error:
            self.failed = True
            # Preserve the model failure even if native teardown also fails.
            try:
                self.close()
            except Exception as cleanup_error:
                model_error.add_note(f"Index DMA teardown failed: {cleanup_error}")
            raise
        finally:
            self._active_ordinal = None

    def publication_target(self):
        return self.engine.publication_target()

    def wait_forward_publication(self, target):
        self.engine.wait_forward_publication(target)

    def statistics(self, *, synchronize=True):
        result = self.engine.statistics(synchronize=synchronize)
        result.update(
            transfer_backend="gpu_commands",
            prefetch_mode=self.mode,
            reuse_step_pages=self.reuse_step_pages,
            index_page_bytes=self.page_bytes,
            stage_count=2,
            dsa_layers=self.layers,
            page_capacity=self.pages,
            layer_id_map=list(self.model_layer_ids),
            backing_bytes=self.backing.nbytes,
            stage_payload_bytes=self.stages.nbytes,
        )
        return result

    def invalidate_tokens(self, indices):
        if indices.numel() == 0:
            return
        pages = torch.unique(indices.to(dtype=torch.int64) // self.pool.page_size).to(
            device=self.stages.device, dtype=torch.int32
        )
        self.engine.invalidate_pages(pages)

    def invalidate_all(self):
        self.engine.invalidate_pages(
            torch.arange(self.pages, device=self.stages.device, dtype=torch.int32)
        )

    def move(self, tgt_loc, src_loc):
        if tgt_loc.numel() == 0:
            return
        self.invalidate_tokens(tgt_loc)
        target = tgt_loc.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        source = src_loc.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        tp, to = target // 64, target % 64
        sp, so = source // 64, source % 64
        for packed in self.backing_buffers:
            keys = packed[:, :8192].view(self.pages, 64, 128)
            scales = packed[:, 8192:].view(self.pages, 64, 4)
            keys[tp, to] = keys[sp, so]
            scales[tp, to] = scales[sp, so]

    def cpu_copy(self, indices):
        self.engine.drain()
        pages = (indices[::64] // 64).detach().to(device="cpu", dtype=torch.int64)
        chunk = max(1, self.pool.cpu_offloading_chunk_size // 64)
        return [
            [plane[pages[i : i + chunk]].clone() for i in range(0, len(pages), chunk)]
            for plane in self.backing_buffers
        ]

    def load_cpu_copy(self, saved, indices):
        self.invalidate_tokens(indices)
        pages = (indices[::64] // 64).detach().to(device="cpu", dtype=torch.int64)
        chunk = max(1, self.pool.cpu_offloading_chunk_size // 64)
        if len(saved) != self.layers:
            raise ValueError("Index-K restore requires every DSA layer")
        for plane, chunks in zip(self.backing_buffers, saved):
            for i in range(0, len(pages), chunk):
                selected = pages[i : i + chunk]
                value = chunks[i // chunk]
                if tuple(value.shape) != (len(selected), self.page_bytes):
                    raise ValueError("Index-K restore page shape differs")
                plane[selected] = value

    def state_buf_infos(self):
        self.engine.drain()
        return (
            [plane.data_ptr() for plane in self.backing_buffers],
            [plane.nbytes for plane in self.backing_buffers],
            [self.page_bytes] * self.layers,
        )

    def gpu_size_bytes(self):
        allocations = {}
        for value in (self.stages, *self.engine.tensor_owners):
            if value.device.type == "cuda":
                storage = value.untyped_storage()
                allocations[
                    (str(value.device), storage.data_ptr(), storage.nbytes())
                ] = storage.nbytes()
        return sum(allocations.values()) + self.engine.allocation_metadata.get(
            "allocated_prefetch_rm_hbm_bytes", 0
        )

    def memory_regions(self):
        regions = []
        for owner, planes in (
            ("stages", self.stage_buffers),
            ("backing", self.backing_buffers),
        ):
            for index, _ in enumerate(planes):
                model_layers = (
                    [self.model_layer_ids[index]]
                    if owner == "backing"
                    else [
                        value
                        for i, value in enumerate(self.model_layer_ids)
                        if (i & 1) == index
                    ]
                )
                for content, offset, size, width in (
                    ("indexer_k_vectors", 0, 8192, 128),
                    ("indexer_k_scales", 8192, 256, 1),
                ):
                    regions.append(
                        dict(
                            owner=owner,
                            index=index,
                            content=content,
                            logical_content_bytes=self.pages * size,
                            logical_shape=[self.pages, 64, width],
                            geometry=dict(
                                layout="page_keys_then_scales",
                                rows=self.pages,
                                row_stride_bytes=8448,
                                region_offset_within_row_bytes=offset,
                                region_bytes_per_row=size,
                            ),
                            pool_local_layer_id=index if owner == "backing" else None,
                            stage_index=index if owner == "stages" else None,
                            layer_id_domain="pool_declared_layer"
                            if owner == "backing"
                            else "reusable_stage",
                            model_layer_ids=[
                                value for value in model_layers if value is not None
                            ]
                            or None,
                            index_page_size=64,
                            index_head_dim=128,
                            index_kpool=1,
                            numeric_key_format="fp8_e4m3fn",
                            numeric_scale_format="float32",
                        )
                    )
        return regions

    def close(self):
        if not self.closed:
            # Native close retains tensor owners on a failed drain.
            self.engine.close()
            self.closed = True

    def clear(self):
        self.close()
