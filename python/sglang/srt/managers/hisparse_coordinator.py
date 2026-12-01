# to be combined with the sparse coordinator class and sparse algorithm family

import logging
import os
from typing import TYPE_CHECKING, List, NamedTuple, Optional

import torch

from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.hisparse_memory_pool import (
    HiSparseMHATokenToKVPool,
    HiSparseNSATokenToKVPool,
    HiSparseTokenToKVPoolAllocator,
)
from sglang.srt.mem_cache.memory_pool_host import (
    MHATokenToKVPoolHost,
    MLATokenToKVPoolHost,
)
from sglang.srt.utils import get_device_module

device_module = get_device_module()

from sglang.jit_kernel.hisparse import (
    load_cache_from_mpu_to_device_buffer_mha,
    load_cache_to_device_buffer_mha,
    load_cache_to_device_buffer_mla,
)
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool

if TYPE_CHECKING:
    from sglang.srt.mem_cache.sparsity.algorithms.quest_algorithm import QuestAlgorithm

# Recognised modes for HiSparseCoordinator.  ``dsa_native`` is the original
# path: top-k token positions come from the model's native DSA indexer.
# ``quest`` swaps in QuestAlgorithm as the index source and adds bounds-update
# hooks at staging admit and eager-backup time.
MODE_DSA_NATIVE = "dsa_native"
MODE_QUEST = "quest"
_VALID_MODES = (MODE_DSA_NATIVE, MODE_QUEST)

logger = logging.getLogger(__name__)


class HiSparseAct(NamedTuple):
    start_event: device_module.Event
    finish_event: device_module.Event
    req: Req


class HiSparseTokenStats(NamedTuple):
    device_tokens: int
    device_token_usage: float
    host_tokens: int
    host_token_usage: float


class HiSparseCoordinator:
    def __init__(
        self,
        req_to_token_pool: ReqToTokenPool,
        token_to_kv_pool_allocator: HiSparseTokenToKVPoolAllocator,
        top_k: int,
        device_buffer_size: int,
        device: str,
        tp_group: torch.distributed.ProcessGroup,
        host_to_device_ratio: int = 2,
        mode: str = MODE_DSA_NATIVE,
        quest_algorithm: Optional["QuestAlgorithm"] = None,
        backing_store: str = "cpu",
        mpu_device_ids: Optional[List[int]] = None,
        mpu_capacity_ratio: float = 2.0,
        mpu_memory_reserve_bytes: int = 1 << 30,
    ):
        if backing_store not in ("cpu", "mpu"):
            raise ValueError("HiSparse backing_store must be 'cpu' or 'mpu'")
        if backing_store == "mpu" and mode != MODE_QUEST:
            raise ValueError("MPU backing currently requires Quest MHA/GQA")
        if mode not in _VALID_MODES:
            raise ValueError(
                f"Unknown HiSparseCoordinator mode {mode!r}; expected one of {_VALID_MODES}"
            )
        if mode == MODE_QUEST:
            if quest_algorithm is None:
                raise ValueError(
                    "HiSparseCoordinator with mode='quest' requires a quest_algorithm"
                )
            if quest_algorithm.page_k_min is None:
                raise RuntimeError(
                    "QuestAlgorithm.init_storage(...) must be called before "
                    "constructing HiSparseCoordinator with mode='quest'"
                )
            if quest_algorithm.top_k != top_k:
                raise ValueError(
                    f"QuestAlgorithm.top_k ({quest_algorithm.top_k}) must match "
                    f"HiSparseCoordinator.top_k ({top_k})"
                )
        elif quest_algorithm is not None:
            raise ValueError(
                "quest_algorithm provided but mode != 'quest'; refusing to ignore "
                "to avoid silent misconfiguration"
            )

        self.mode = mode
        self.backing_store = backing_store
        self.quest_algorithm = quest_algorithm
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = token_to_kv_pool_allocator
        self.top_k = top_k
        self.device_buffer_size = device_buffer_size
        self.device = device

        self.mem_pool_device = self.token_to_kv_pool_allocator.get_kvcache()
        # Pool type must match mode: dsa_native ↔ NSA pool, quest ↔ MHA pool.
        # The mismatch is caught here rather than failing later at swap_in.
        if mode == MODE_DSA_NATIVE:
            if not isinstance(self.mem_pool_device, HiSparseNSATokenToKVPool):
                raise TypeError(
                    f"mode='dsa_native' requires HiSparseNSATokenToKVPool, got "
                    f"{type(self.mem_pool_device).__name__}"
                )
            self.mem_pool_host = MLATokenToKVPoolHost(
                device_pool=self.mem_pool_device,
                host_to_device_ratio=host_to_device_ratio,
                host_size=0,
                # page_size=1 so backup happens one token at a time (matches
                # the per-token swap-in kernel granularity).
                page_size=1,
                layout="layer_first",
                override_kv_cache_dim=self.mem_pool_device.kv_cache_dim,
            )
        else:  # MODE_QUEST
            if not isinstance(self.mem_pool_device, HiSparseMHATokenToKVPool):
                raise TypeError(
                    f"mode='quest' requires HiSparseMHATokenToKVPool, got "
                    f"{type(self.mem_pool_device).__name__}"
                )
            if backing_store == "mpu":
                from sglang.srt.mem_cache.mpu_memory_pool import MPUMHATokenToKVPool

                self.mem_pool_host = MPUMHATokenToKVPool(
                    device_pool=self.mem_pool_device,
                    storage_device_ids=mpu_device_ids or [],
                    host_to_device_ratio=mpu_capacity_ratio,
                    page_size=1,
                    layout="layer_first",
                    memory_reserve_bytes=mpu_memory_reserve_bytes,
                )
            else:
                self.mem_pool_host = MHATokenToKVPoolHost(
                    device_pool=self.mem_pool_device,
                    host_to_device_ratio=host_to_device_ratio,
                    host_size=0,
                    page_size=1,
                    layout="layer_first",
                )

        # Preserve the coordinator's historical host-pool names as the
        # backing-store interface. In MPU mode no host KV pool is created.
        self.mpu_budget = None
        self.backing_budget = None
        self.backing_capacity_ratio = (
            mpu_capacity_ratio if backing_store == "mpu" else host_to_device_ratio
        )
        if mode == MODE_QUEST:
            from sglang.srt.mem_cache.mpu_admission import BackingAdmissionBudget

            # CPU DDR and MPU comparisons must enforce the same full-lifetime
            # KV capacity budget even after logical prefill slots are released.
            self.backing_budget = BackingAdmissionBudget(self.mem_pool_host.size)
            if backing_store == "mpu":
                self.mpu_budget = self.backing_budget

        max_num_reqs = req_to_token_pool.req_to_token.shape[0]
        max_context_len = req_to_token_pool.max_context_len

        # to have an extra page for new tokens
        self.padded_buffer_size = (
            self.device_buffer_size + self.mem_pool_device.page_size
        )

        self.req_to_device_buffer = torch.zeros(
            (max_num_reqs, self.padded_buffer_size), dtype=torch.int64, device=device
        )
        self.req_device_buffer_size = torch.zeros(
            max_num_reqs, dtype=torch.int64, device="cpu"
        )
        self.req_to_host_pool = torch.full(
            (max_num_reqs, max_context_len),
            -1,
            dtype=torch.int64,
            device=device,
        )

        self.write_staging_stream = device_module.Stream()
        self.decode_backup_stream = device_module.Stream()
        # Quest bounds and host backup can run concurrently, but both read
        # the prefill KV slots.  Staging completion must join both readers
        # before alloc_device_buffer releases slots for another request.
        self.quest_bounds_stream = (
            device_module.Stream() if mode == MODE_QUEST else None
        )
        # Per-req bounds event, populated at admit, popped at first decode
        # init.  Empty in non-Quest modes.
        self._pending_bounds_events: dict[int, device_module.Event] = {}
        self.ack_staging_queue: List[HiSparseAct] = []
        self.decode_producer_stream = None
        self._backup_done_event = device_module.Event()
        self._has_pending_backup = False

        self.tp_group = tp_group
        self.tp_world_size = torch.distributed.get_world_size(group=self.tp_group)

        # initialize data structures for swap-in kernel
        layer_num = self.mem_pool_device.layer_num
        self.req_device_buffer_tokens = torch.full(
            (layer_num, max_num_reqs, self.padded_buffer_size),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self.req_device_buffer_token_locs = torch.full(
            (layer_num, max_num_reqs, self.padded_buffer_size),
            -1,
            dtype=torch.int32,
            device=device,
        )
        self._lru_init = torch.arange(
            self.device_buffer_size, dtype=torch.int16, device=device
        )
        self.lru_slots = (
            self._lru_init.view(1, 1, -1)
            .repeat(layer_num, max_num_reqs, 1)
            .contiguous()
        )

        # Pre-allocated output buffer for swap_in_selected_pages (CUDA-graph safe)
        self.top_k_device_locs_buffer = torch.full(
            (max_num_reqs, self.top_k), -1, dtype=torch.int32, device=device
        )
        # Scalar tensor: number of real (non-padded) requests in the batch.
        # Updated before each graph replay so padded blocks early-return.
        self.num_real_reqs = torch.zeros(1, dtype=torch.int32, device=device)

        metrics_mode = os.environ.get("SGLANG_HISPARSE_CACHE_METRICS", "0")
        if metrics_mode not in ("0", "1"):
            raise ValueError("SGLANG_HISPARSE_CACHE_METRICS must be 0 or 1")
        if metrics_mode == "1" and (
            self.mode != MODE_QUEST or self.backing_store != "cpu"
        ):
            raise ValueError(
                "Diagnostic cache metrics currently require CPU-backed Qwen Quest"
            )
        self.cache_metrics = (
            torch.zeros((layer_num, 5), dtype=torch.int64, device=device)
            if metrics_mode == "1"
            else None
        )

        # CPU flag: True means "skip backup on the next decode step" because
        # staging already backed up all prefill tokens.  Cleared after one step.
        self._skip_first_backup = [False] * max_num_reqs

    def set_decode_producer_stream(self, stream) -> None:
        self.decode_producer_stream = stream

    def mpu_request_error(self, req: Req) -> Optional[str]:
        if self.backing_budget is None:
            return None
        if getattr(req, "session", None) is not None:
            return "Quest HiSparse currently requires independent, non-session requests"
        needed = len(req.origin_input_ids) + req.sampling_params.max_new_tokens
        if needed > self.backing_budget.capacity:
            return (
                f"{self.backing_store} KV capacity {self.backing_budget.capacity} cannot hold this "
                f"request's input + max_new_tokens ({needed})"
            )
        return None

    def reserve_mpu_request(self, req: Req) -> bool:
        if self.backing_budget is None:
            return True
        if (
            getattr(req, "to_finish", None) is not None
            or getattr(req, "finished_reason", None) is not None
        ):
            # Validation errors use a dummy prefill to return the error. The
            # original invalid length may leave a negative max_new_tokens;
            # these requests never enter backing storage or need a lease.
            return True
        # Reserve the complete request before its first prefill chunk. Logical
        # slots are early-freed after staging, so they cannot bound full KV.
        return self.backing_budget.reserve(
            req.rid, len(req.origin_input_ids) + req.sampling_params.max_new_tokens
        )

    def release_mpu_request(self, req: Req) -> None:
        if getattr(self, "backing_budget", None) is not None:
            self.backing_budget.release(req.rid)

    def get_stage_capacity_info(self) -> dict:
        pool = self.mem_pool_host
        slots = self.mem_pool_device.size
        info = {
            "backing_store": self.backing_store,
            "physical_compute_slots": slots,
            "backing_slots": pool.size,
            "compute_kv_bytes": slots * pool.size_per_token,
            "backing_kv_bytes": pool.size * pool.size_per_token,
            "storage_device_ids": (
                pool.storage_device_ids if self.backing_store == "mpu" else []
            ),
            "requested_capacity_ratio": self.backing_capacity_ratio,
            "effective_capacity_ratio": pool.size / slots,
            "padding_slots": pool.size - int(slots * self.backing_capacity_ratio),
            "reserved_slots": (
                self.backing_budget.reserved if self.backing_budget else 0
            ),
            "used_slots": pool.size - pool.available_size(),
            "scope": "all Qwen MHA/GQA K and V layers; excludes Quest selector metadata",
            **self._quest_memory_ledger(),
        }
        if getattr(self, "cache_metrics", None) is not None:
            from sglang.srt.observability.hisparse_cache_metrics import (
                summarize_cache_metrics,
            )

            # This provider is published at scheduler idle. The optional counter
            # copy is diagnostic work; the default path allocates no counters.
            info["cache_metrics"] = summarize_cache_metrics(
                self.cache_metrics.detach().cpu().tolist(),
                self.mem_pool_host.token_stride_size,
            )
            info["cache_metrics_allocation_bytes"] = (
                self.cache_metrics.numel() * self.cache_metrics.element_size()
            )
        tier = getattr(getattr(self, "quest_algorithm", None), "bounds_tier", None)
        if tier is not None:
            # This provider runs at scheduler idle. These cumulative counters
            # include warmup/capture; experiments compare before/after snapshots.
            info["xm_quest_summary_offload"] = tier.statistics()
        provider = getattr(self, "xm_fused_memory_provider", None)
        if provider is not None:
            from sglang.srt.observability.mpu_stage_timing import (
                describe_retained_gpu_pools,
            )

            info["xm_fused_backend_memory"] = describe_retained_gpu_pools(provider())
        if tier is not None or provider is not None:
            info["xm_allocator_snapshot"] = {
                "allocated_bytes": torch.cuda.memory_allocated(self.device),
                "reserved_bytes": torch.cuda.memory_reserved(self.device),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(self.device),
                "scope": "idle PyTorch caching allocator; excludes non-Torch graph/driver resources",
            }
        return info

    def _quest_memory_ledger(self):
        if self.mode != MODE_QUEST:
            return {}
        from sglang.srt.observability.quest_memory_ledger import collect_quest_memory

        return collect_quest_memory(self)

    def get_mpu_capacity_info(self) -> Optional[dict]:
        if self.backing_store != "mpu":
            return None
        pool = self.mem_pool_host
        return {
            **pool.capacity_info,
            "backing_store": "mpu",
            "compute_device_id": pool.compute_device.index,
            "physical_compute_slots": self.mem_pool_device.size,
            "usable_mpu_slots": pool.size,
            "allocated_mpu_bytes": pool.capacity_info["allocated_bytes"],
            "compute_kv_bytes": self.mem_pool_device.size * pool.size_per_token,
            "requested_capacity_ratio": pool.capacity.requested_ratio,
            "effective_capacity_ratio": pool.capacity.actual_ratio,
            "reserved_mpu_slots": self.mpu_budget.reserved,
            "used_mpu_slots": pool.size - pool.available_size(),
        }

    def close(self) -> None:
        if self.backing_store == "mpu":
            self.mem_pool_host.close()

    def get_token_stats(self) -> HiSparseTokenStats:
        device_allocator = self.token_to_kv_pool_allocator.hisparse_attn_allocator
        device_capacity = device_allocator.size
        device_tokens = device_capacity - device_allocator.available_size()
        host_capacity = self.mem_pool_host.size
        host_tokens = host_capacity - self.mem_pool_host.available_size()
        return HiSparseTokenStats(
            device_tokens=device_tokens,
            device_token_usage=(
                device_tokens / device_capacity if device_capacity > 0 else 0.0
            ),
            host_tokens=host_tokens,
            host_token_usage=(
                host_tokens / host_capacity if host_capacity > 0 else 0.0
            ),
        )

    def admit_request_into_staging(self, req: Req) -> None:
        req.hisparse_staging = True
        logical_indices = self.req_to_token_pool.req_to_token[
            req.req_pool_idx, : len(req.fill_ids)
        ]
        device_indices = self.mem_pool_device._translate_loc_to_hisparse_device(
            logical_indices
        )

        prefill_len = len(device_indices)
        host_indices = self.mem_pool_host.alloc(prefill_len)
        if host_indices is None:
            logger.error(
                "HiSparse: host mem pool alloc failed for %d tokens (req %s)",
                prefill_len,
                req.rid,
            )
            raise RuntimeError(
                f"HiSparse host mem pool alloc failed for {prefill_len} tokens"
            )
        host_indices = host_indices.to(device=self.device)
        # Graph capture seeds the whole row with pad slot 0. A real request's
        # unbacked tail (including its newest decode token) must instead be -1
        # so completion never frees a pad/another request's backing slot.
        self.req_to_host_pool[req.req_pool_idx, :] = -1
        self.req_to_host_pool[req.req_pool_idx, :prefill_len] = host_indices

        start_event = device_module.Event()
        finish_event = device_module.Event()
        start_event.record()
        with device_module.stream(self.write_staging_stream):
            start_event.wait(self.write_staging_stream)
            self.mem_pool_host.backup_from_device_all_layer(
                self.mem_pool_device, host_indices, device_indices, io_backend="kernel"
            )
            if host_indices.is_cuda:
                host_indices.record_stream(self.write_staging_stream)
            if device_indices.is_cuda:
                device_indices.record_stream(self.write_staging_stream)

        # Compute bounds concurrently with D2H, then join their completion.
        # Waiting only at decode is too late: collect_ready_reqs can already
        # return surplus physical prefill pages to the allocator.
        if self.mode == MODE_QUEST:
            bounds_event = device_module.Event()
            with device_module.stream(self.quest_bounds_stream):
                start_event.wait(self.quest_bounds_stream)
                self._update_quest_prefill_representations(req, device_indices)
                bounds_event.record()
                if device_indices.is_cuda:
                    device_indices.record_stream(self.quest_bounds_stream)
            self._pending_bounds_events[req.req_pool_idx] = bounds_event

        with device_module.stream(self.write_staging_stream):
            if self.mode == MODE_QUEST:
                bounds_event.wait(self.write_staging_stream)
            finish_event.record()

        self.ack_staging_queue.append(HiSparseAct(start_event, finish_event, req))

    def _update_quest_prefill_representations(
        self, req: Req, device_indices: torch.Tensor
    ) -> None:
        """Quest-mode hook: populate page bounds from prefill K (on device).

        Called from inside ``admit_request_into_staging``'s
        ``quest_bounds_stream`` block.  Issues a SINGLE fused Triton kernel
        launch that processes all Quest layers and all pages in this
        request's prefill, replacing the previous num_layers Python loop
        (which dominated p50 TTFT in quest_hisparse mode at long context).
        """
        quest = self.quest_algorithm
        # Fused kernel reads K via per-layer pointers; mem_pool_device exposes
        # them as ``k_data_ptrs`` (uint64 tensor of pointer values).
        quest.update_prefill_representations_fused(
            req_pool_idx=req.req_pool_idx,
            k_data_ptrs=self.mem_pool_device.k_data_ptrs,
            prefill_indices=device_indices,
        )

    def admit_request_direct(self, req: Req) -> None:
        """Direct-to-host path: KV data already resides in host pool via RDMA.

        Skips staging DMA entirely. Only allocates a small device buffer
        (4KB) for decode-time swap-in, then marks the request as ready.
        Host indices were already written to req_to_host_pool.

        Metadata fixups after alloc_device_buffer():
        - alloc_device_buffer() sets device_buffer_tokens = [0, 1, ..., buf_size-1],
          which tells the swap-in kernel that those tokens are cached in the device
          buffer.  In the staging path this is correct (prefill filled the buffer),
          but here the buffer is empty.
        """
        if self.backing_store == "mpu":
            raise RuntimeError(
                "MPU supports NoPD staging only; no direct-host/RDMA path"
            )
        self.alloc_device_buffer(req)

        if req.kv_allocated_len <= self.device_buffer_size:
            # Short sequences (seq_len <= device_buffer_size): the kernel fast path
            # returns device_buffer_locs directly without any host loading, so we
            # must preload all tokens from host pool into the device buffer
            # TODO(hzh0425): Optimize this.
            self._preload_to_device_buffer(req)
        else:
            # Long sequence: reset device_buffer_tokens to -1 so the kernel
            # sees all slots as empty → every top-k lookup is a miss → host load.
            self.req_device_buffer_tokens[
                :, req.req_pool_idx, : self.device_buffer_size
            ] = -1

        req.staging = False
        self._skip_first_backup[req.req_pool_idx] = True
        logger.debug("HiSparse: admitting request %s directly", req.rid)

    def _preload_to_device_buffer(self, req: Req) -> None:
        """Preload all tokens from host pool into the device buffer."""
        n = req.kv_allocated_len
        host_indices = self.req_to_host_pool[req.req_pool_idx, :n]
        device_locs = self.req_to_device_buffer[req.req_pool_idx, :n]

        for layer_id in range(self.mem_pool_device.layer_num):
            self.mem_pool_host.load_to_device_per_layer(
                self.mem_pool_device,
                host_indices,
                device_locs,
                layer_id,
                io_backend="kernel",
            )

    def alloc_device_buffer(self, req: Req) -> None:
        allocated_indices = self.req_to_token_pool.req_to_token[
            req.req_pool_idx, : req.kv_allocated_len
        ]
        page_size = self.mem_pool_device.page_size
        # Allocate only enough for current tokens (page-aligned).
        # When prefill already fills device_buffer_size, include the reserved page.
        alloc_size = min(
            ((req.kv_allocated_len + page_size - 1) // page_size) * page_size,
            self.device_buffer_size,
        )
        if alloc_size == self.device_buffer_size:
            alloc_size = self.padded_buffer_size
        buffer_indices = self.token_to_kv_pool_allocator.alloc_device_buffer(
            allocated_indices,
            alloc_size,
        )
        if buffer_indices is None:
            logger.error(
                "HiSparse: alloc_device_buffer failed for req %s "
                "(kv_allocated_len=%d, alloc_size=%d)",
                req.rid,
                req.kv_allocated_len,
                alloc_size,
            )
            raise RuntimeError("HiSparse alloc_device_buffer returned None")

        self.req_to_device_buffer[req.req_pool_idx, :alloc_size] = buffer_indices
        self.req_device_buffer_size[req.req_pool_idx] = alloc_size

        self.req_device_buffer_tokens[
            :, req.req_pool_idx, : self.device_buffer_size
        ] = torch.arange(self.device_buffer_size, device=self.device)
        self.req_device_buffer_token_locs[:, req.req_pool_idx, :alloc_size] = (
            buffer_indices[:alloc_size]
        )

    def has_ongoing_staging(self) -> bool:
        return len(self.ack_staging_queue) > 0

    def collect_ready_reqs(self) -> List[Req]:
        ready_reqs = []
        if len(self.ack_staging_queue) == 0:
            return ready_reqs

        finish_count = 0
        for _, finish_event, _ in self.ack_staging_queue:
            if not finish_event.query():
                break
            finish_count += 1
        queue_size = torch.tensor(finish_count, dtype=torch.int, device="cpu")
        if self.tp_world_size > 1:
            # synchronize TP workers to make sure the same update to scheduler
            torch.distributed.all_reduce(
                queue_size,
                op=torch.distributed.ReduceOp.MIN,
                group=self.tp_group,
            )
        finish_count = int(queue_size.item())
        while finish_count > 0:
            _, _, req = self.ack_staging_queue.pop(0)
            # prepare device buffer and update req
            self.alloc_device_buffer(req)
            # Free this req's prefill logical pool slots NOW.  Their data has
            # already been backed up to host (gating finish_event) and the
            # decode hot buffer has been carved out of the mapping by
            # alloc_device_buffer; the slots no longer carry authoritative
            # data, and decode reads via req_to_host_pool — never via these
            # logical positions.  Without this early free, slots stay
            # allocated through the entire decode (~28 s for 2K tokens at
            # 14 ms/tok), capping concurrent reqs at
            # ``max_total_tokens / input_len`` ≈ 4 in the long-context bench
            # — the dominant cause of the quest_hisparse TTFT regression.
            self._early_free_prefill_logical_slots(req)
            req.hisparse_staging = False
            self._skip_first_backup[req.req_pool_idx] = True
            finish_count -= 1
            ready_reqs.append(req)
        return ready_reqs

    def _early_free_prefill_logical_slots(self, req: Req) -> None:
        """Release prefill logical pool entries after admit, EXCEPT the
        last page (which alloc_decode reads via ``last_loc =
        req_to_token[req_idx, prefill_len - 1]`` for page-alignment).

        Frees the whole-page prefix in one go and zeros the corresponding
        req_to_token positions so cache_finished_req's free path skips
        them; the kept last page is freed normally at completion.

        The last page is freed in one piece — keeping a partial page
        intact avoids a double-free, because PagedTokenToKVPoolAllocator
        frees at page granularity (``unique(slot // page_size)``), so
        keeping ANY slot in a page prevents the page from being early-
        freed.

        Safe because:
          * decode reads K from req_to_host_pool, not req_to_token's
            prefill range;
          * mapping[prefill_locs] was zeroed by alloc_device_buffer above;
          * new decode tokens get freshly allocated (req_to_token positions
            >= prefill_len) and remain valid.
        """
        prefill_len = req.kv_allocated_len
        if prefill_len <= 0:
            return
        page_size = self.mem_pool_device.page_size
        # Keep slots in [keep_start, prefill_len) — that's the last page
        # (possibly partial if prefill_len isn't page-aligned).
        keep_start = ((prefill_len - 1) // page_size) * page_size
        if keep_start <= 0:
            # Whole prefill fits in one page; can't early-free anything
            # without losing alloc_decode's last_loc reference.
            return
        req_to_token = self.req_to_token_pool.req_to_token
        early_indices = req_to_token[req.req_pool_idx, :keep_start].clone()
        # Filter out any pad-row sentinels that may already be present.
        valid = early_indices > 0
        to_free = early_indices[valid]
        if to_free.numel() > 0:
            self.token_to_kv_pool_allocator.logical_attn_allocator.free(to_free)
        # Mark the freed positions so cache_finished_req's free skips them
        # (HiSparseTokenToKVPoolAllocator.free filters zero entries out of
        # the logical-free path).
        req_to_token[req.req_pool_idx, :keep_start] = 0

    def _grow_device_buffers(
        self,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
    ) -> torch.Tensor:
        """Grow device buffers for requests whose sequence length exceeds current capacity."""
        current_caps = self.req_device_buffer_size[req_pool_indices_cpu]
        short_reqs_cpu = seq_lens_cpu <= self.device_buffer_size
        needs_grow_cpu = short_reqs_cpu & (seq_lens_cpu > current_caps)

        if torch.any(needs_grow_cpu):
            page_size = self.mem_pool_device.page_size
            grow_indices = torch.where(needs_grow_cpu)[0]

            # Compute all grow sizes on CPU, then do a single bulk allocation
            req_idxs = []
            old_caps = []
            new_caps = []
            grow_sizes = []
            total_grow = 0
            for i in grow_indices.tolist():
                req_idx = int(req_pool_indices_cpu[i])
                current_cap = int(current_caps[i])
                seq_len = int(seq_lens_cpu[i])

                new_cap = min(
                    ((seq_len + page_size - 1) // page_size) * page_size,
                    self.device_buffer_size,
                )
                if new_cap == self.device_buffer_size:
                    new_cap = self.padded_buffer_size
                grow_size = new_cap - current_cap
                if grow_size <= 0:
                    continue
                req_idxs.append(req_idx)
                old_caps.append(current_cap)
                new_caps.append(new_cap)
                grow_sizes.append(grow_size)
                total_grow += grow_size

            if total_grow > 0:
                all_new_indices = (
                    self.token_to_kv_pool_allocator.hisparse_attn_allocator.alloc(
                        total_grow
                    )
                )
                if all_new_indices is None:
                    logger.error(
                        "HiSparse: _grow_device_buffers bulk alloc failed "
                        "(total_grow=%d)",
                        total_grow,
                    )
                    raise RuntimeError(
                        f"HiSparse _grow_device_buffers failed (total_grow={total_grow})"
                    )

                offset = 0
                for req_idx, current_cap, new_cap, grow_size in zip(
                    req_idxs, old_caps, new_caps, grow_sizes
                ):
                    chunk = all_new_indices[offset : offset + grow_size]
                    offset += grow_size
                    self.req_to_device_buffer[req_idx, current_cap:new_cap] = chunk
                    self.req_device_buffer_token_locs[
                        :, req_idx, current_cap:new_cap
                    ] = chunk
                    self.req_device_buffer_size[req_idx] = new_cap

        reserved_positions = (seq_lens - 1).clamp(max=self.device_buffer_size)
        return self.req_to_device_buffer[req_pool_indices, reserved_positions]

    def map_last_loc_to_buffer(
        self,
        seq_lens: torch.Tensor,
        out_cache_loc: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
    ) -> None:
        req_pool_indices_cpu = req_pool_indices.cpu()

        self._eager_backup_previous_token(
            seq_lens, req_pool_indices, seq_lens_cpu, req_pool_indices_cpu
        )
        # Grow device buffers if needed and resolve the latest-token slot.
        reserved_buffer_loc = self._grow_device_buffers(
            seq_lens, req_pool_indices, seq_lens_cpu, req_pool_indices_cpu
        )

        self.req_device_buffer_token_locs[
            :, req_pool_indices, self.device_buffer_size
        ] = reserved_buffer_loc.to(torch.int32)

        # todo, clear the prior mapping as well
        self.mem_pool_device.full_to_hisparse_device_index_mapping[out_cache_loc] = (
            reserved_buffer_loc
        )

    def _eager_backup_previous_token(
        self,
        seq_lens: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        req_pool_indices_cpu: torch.Tensor,
    ) -> None:
        """Back up the previous decode token to host memory.

        Every decode step, the token written in the *previous* step must be
        backed up to host so the swap-in kernel can later recover it.

        The only exception is the first decode step right after staging: all
        prefill tokens were already backed up during staging, so there is nothing new to save yet.
        """
        # Build the list of batch positions that need a host backup.
        # Skip the first decode step after staging (prefill already backed up).
        backup_indices = []
        for i in range(len(seq_lens_cpu)):
            req_idx = int(req_pool_indices_cpu[i])
            if self._skip_first_backup[req_idx]:
                self._skip_first_backup[req_idx] = False
                continue
            backup_indices.append(i)

        if not backup_indices:
            return

        backup_indices_gpu = torch.tensor(
            backup_indices, dtype=torch.int64, device=self.device
        )
        # The previous token's position and its device buffer slot:
        #  - short seq: slot = seq_len - 2  (within the regular buffer)
        #  - long seq:  slot = device_buffer_size  (the reserved slot)
        actual_token_pos = seq_lens[backup_indices_gpu] - 2
        buffer_slot = actual_token_pos.clamp(max=self.device_buffer_size)

        backup_req_indices = req_pool_indices[backup_indices_gpu]
        device_locs = self.req_to_device_buffer[backup_req_indices, buffer_slot]

        host_locs = self.mem_pool_host.alloc(len(device_locs))
        if host_locs is None:
            logger.error(
                "HiSparse: host mem pool alloc failed for %d decode backup tokens",
                len(device_locs),
            )
            raise RuntimeError(
                f"HiSparse host mem pool alloc failed for {len(device_locs)} decode backup tokens"
            )
        host_locs = host_locs.to(device=self.device)
        self.req_to_host_pool[backup_req_indices, actual_token_pos] = host_locs

        if self._has_pending_backup:
            self._backup_done_event.wait(device_module.current_stream())
            self._has_pending_backup = False
        schedule_stream = device_module.current_stream()
        with device_module.stream(self.decode_backup_stream):
            self.decode_backup_stream.wait_stream(schedule_stream)
            if self.decode_producer_stream is not None:
                self.decode_backup_stream.wait_stream(self.decode_producer_stream)
            # Quest mode: accumulate the just-decoded token's K into running
            # min/max for every layer, then advance per-request counters.
            # Runs before the host DMA on the same stream; both read from
            # the same device K rows.  The next forward pass waits on
            # _backup_done_event (recorded after the DMA), so retrieve_topk
            # in the next step sees fully-updated bounds.
            if (
                self.mode == MODE_QUEST
                and getattr(self.quest_algorithm, "xm_transfer_backend", "device_graph")
                != "cpu_batch"
            ):
                self._update_quest_decode_representations(
                    backup_req_indices, device_locs
                )
            self.mem_pool_host.backup_from_device_all_layer(
                self.mem_pool_device,
                host_locs,
                device_locs,
                io_backend="kernel",
            )
            self._backup_done_event.record()
            if host_locs.is_cuda:
                host_locs.record_stream(self.decode_backup_stream)
            if backup_req_indices.is_cuda:
                backup_req_indices.record_stream(self.decode_backup_stream)
            if actual_token_pos.is_cuda:
                actual_token_pos.record_stream(self.decode_backup_stream)
            if device_locs.is_cuda:
                device_locs.record_stream(self.decode_backup_stream)
        self._has_pending_backup = True

    def _update_quest_decode_representations(
        self,
        backup_req_indices: torch.Tensor,
        device_locs: torch.Tensor,
    ) -> None:
        """Quest-mode hook: running min/max accumulate + finalize.

        Called from inside ``_eager_backup_previous_token``'s
        ``decode_backup_stream`` block.  Uses the fused all-layer Triton
        kernel (one launch instead of num_layers Python iterations), then a
        single finalize that advances counters and copies completed pages
        (if any) into ``page_k_min/max``.
        """
        quest = self.quest_algorithm
        quest.update_decode_representations_fused(
            k_data_ptrs=self.mem_pool_device.k_data_ptrs,
            req_indices=backup_req_indices,
            device_locs=device_locs,
        )
        quest.maybe_finalize_decode_representations(backup_req_indices)

    def wait_for_pending_backup(self) -> None:
        if not self._has_pending_backup:
            return
        self._backup_done_event.wait(device_module.current_stream())
        self._has_pending_backup = False

    def wait_for_pending_bounds(self, req_pool_indices: torch.Tensor) -> None:
        """Wait on Quest prefill bounds events for any reqs in this batch.

        Quest mode runs prefill bounds on ``quest_bounds_stream`` in parallel
        with the host backup.  Staging completion joins both readers. Decode
        start must wait on those events before retrieve_topk reads
        ``page_k_bounds``.  Called once per decode step from the hisparse
        decode backend's ``init_forward_metadata`` family.

        After waiting, the events are popped from the pending dict; subsequent
        decode steps for the same reqs are no-ops (the dict lookup is cheap).
        Most steps will find an empty dict (no bounds to wait on) and return
        without any device-host sync.
        """
        if self.mode != MODE_QUEST or not self._pending_bounds_events:
            return
        current = device_module.current_stream()
        # Only the first decode step after admit pays the host roundtrip.
        # We could avoid this by tagging events to a device-side mask, but
        # the overhead is one-shot per request and dwarfed by what we save.
        for rpi in req_pool_indices.cpu().tolist():
            evt = self._pending_bounds_events.pop(int(rpi), None)
            if evt is not None:
                evt.wait(current)

    def get_front_topk_tokens(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
    ) -> torch.Tensor:
        top_k_indices = self.req_to_device_buffer[req_pool_indices, : self.top_k].to(
            torch.int32
        )
        topk_col_indices = torch.arange(self.top_k, device=self.device).unsqueeze(0)
        # Mask out positions beyond each request's seq_len
        mask = topk_col_indices >= seq_lens.unsqueeze(1)
        top_k_indices[mask] = -1
        return top_k_indices

    def naive_load_topk(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        top_k_tokens: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Load top-k selected tokens into device memory and return their device indices.

        This is a naive per-request loop implementation for debugging/validation.
        Production code uses swap_in_selected_pages (JIT CUDA kernel) instead.

        Args:
            req_pool_indices: Pool indices for each request.  Shape: (num_reqs,)
            seq_lens: Sequence lengths for each request.  Shape: (num_reqs,)
            top_k_tokens: Selected token positions per request.  Shape: (num_reqs, top_k)
            layer_id: The layer to load KV cache for.

        Returns:
            Device KV cache indices for the selected tokens.  Shape: (num_reqs, top_k)
        """
        num_reqs = req_pool_indices.size(0)
        top_k_indices = torch.full(
            (num_reqs, self.top_k), -1, dtype=torch.int32, device=self.device
        )

        for i in range(num_reqs):
            seq_len = int(seq_lens[i].item())
            top_n = min(seq_len, self.top_k)
            if top_n == 0:
                continue

            req_idx = int(req_pool_indices[i].item())
            selected_tokens = top_k_tokens[i, :top_n].to(dtype=torch.int64)

            assert torch.all(
                selected_tokens >= 0
            ), f"Req {req_idx}: selected tokens contain negative positions"
            assert torch.all(selected_tokens < seq_len), (
                f"Req {req_idx}: selected tokens {selected_tokens.tolist()} "
                f"out of range for seq_len={seq_len}"
            )

            if seq_len <= self.device_buffer_size:
                device_indices = self.req_to_device_buffer[req_idx, selected_tokens]
            else:
                device_indices = torch.empty(
                    top_n, dtype=torch.int64, device=self.device
                )

                is_latest_token = selected_tokens == (seq_len - 1)
                needs_host_load = ~is_latest_token

                device_indices[is_latest_token] = self.req_to_device_buffer[
                    req_idx, self.device_buffer_size
                ]

                num_to_load = int(needs_host_load.sum().item())
                if num_to_load > 0:
                    tokens_to_load = selected_tokens[needs_host_load]
                    host_locs = self.req_to_host_pool[req_idx, tokens_to_load]

                    invalid_mask = host_locs < 0
                    if torch.any(invalid_mask):
                        bad_positions = tokens_to_load[invalid_mask].tolist()
                        raise AssertionError(
                            f"Req {req_idx} (seq_len={seq_len}, layer={layer_id}): "
                            f"missing host backup at token positions {bad_positions}"
                        )

                    buffer_locs = self.req_to_device_buffer[req_idx, :num_to_load]
                    device_indices[needs_host_load] = buffer_locs

                    self.mem_pool_host.load_to_device_per_layer(
                        self.mem_pool_device,
                        host_locs,
                        buffer_locs,
                        layer_id,
                        io_backend="kernel",
                    )

            top_k_indices[i, :top_n] = device_indices.to(torch.int32)

        return top_k_indices

    def abort_staging_request(self, req: Req) -> None:
        """Remove a request from the staging queue and free its host resources.

        Must be called when aborting a request that has been admitted into staging
        but has not yet completed (i.e. req.hisparse_staging is True).
        """
        # Remove from staging queue
        self.ack_staging_queue = [
            act for act in self.ack_staging_queue if act.req is not req
        ]
        # Wait for any in-flight staging DMA to complete before freeing
        self.write_staging_stream.synchronize()
        # Quest: also sync the bounds compute (parallel stream) and drop
        # any pending event so a future admit into this slot starts clean.
        if self.mode == MODE_QUEST:
            pending = self._pending_bounds_events.pop(req.req_pool_idx, None)
            if pending is not None:
                pending.synchronize()
            self.quest_algorithm.invalidate_request(req.req_pool_idx)

        # Free host memory that was allocated during admit_request_into_staging
        host_indices = self.req_to_host_pool[req.req_pool_idx, : req.kv_allocated_len]
        host_indices = host_indices[host_indices >= 0]
        if host_indices.numel() > 0:
            self.mem_pool_host.free(host_indices)
        self.req_to_host_pool[req.req_pool_idx, :] = -1
        self._skip_first_backup[req.req_pool_idx] = False
        req.hisparse_staging = False
        self.release_mpu_request(req)

    def retract_req(self, req: Req) -> None:
        if req.hisparse_staging:
            self.abort_staging_request(req)
        else:
            self.request_finished(req)

    def request_finished(self, req: Req):
        # release resources only after the execution of a potential overlapped batch
        if self.decode_producer_stream is not None:
            device_module.current_stream().wait_stream(self.decode_producer_stream)
        if self._has_pending_backup:
            self._backup_done_event.wait(device_module.current_stream())
            self._has_pending_backup = False

        # Quest mode: clear page_valid bits and reset running buffers for
        # this slot before any other request can be admitted into it.  If a
        # bounds event for this slot was never consumed (e.g. req finished
        # before its first decode step), wait on it so invalidate_request
        # doesn't race the in-flight kernel.
        if self.mode == MODE_QUEST:
            pending = self._pending_bounds_events.pop(req.req_pool_idx, None)
            if pending is not None:
                pending.wait(device_module.current_stream())
            self.quest_algorithm.invalidate_request(req.req_pool_idx)

        # release memory — only free actually-allocated buffer indices
        current_cap = int(self.req_device_buffer_size[req.req_pool_idx])
        buffer_indices = self.req_to_device_buffer[req.req_pool_idx, :current_cap]
        self.token_to_kv_pool_allocator.free_hisparse_indices(buffer_indices)

        allocated_locs = self.req_to_token_pool.req_to_token[
            req.req_pool_idx, : req.kv_allocated_len
        ]
        self.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping[
            allocated_locs
        ] = 0

        host_indices = self.req_to_host_pool[req.req_pool_idx, : req.kv_allocated_len]
        host_indices = host_indices[host_indices >= 0]
        if host_indices.numel() > 0:
            self.mem_pool_host.free(host_indices)
        # clear req info
        self.req_device_buffer_tokens[:, req.req_pool_idx, :] = -1
        self.req_device_buffer_token_locs[:, req.req_pool_idx, :] = -1
        self.req_to_device_buffer[req.req_pool_idx, :] = 0
        self.req_device_buffer_size[req.req_pool_idx] = 0
        self.req_to_host_pool[req.req_pool_idx, :] = -1
        self.lru_slots[:, req.req_pool_idx, :].copy_(self._lru_init)
        self._skip_first_backup[req.req_pool_idx] = False
        self.release_mpu_request(req)

    def swap_in_selected_pages(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        top_k_result: torch.Tensor,
        layer_id: int,
    ) -> torch.Tensor:
        """Swap selected top-k tokens into device memory and return their indices."""
        # The CUDA kernel expects req_pool_indices as int64 and seq_lens as int32 or int64.
        if req_pool_indices.dtype != torch.int64:
            raise ValueError(
                f"req_pool_indices dtype {req_pool_indices.dtype} is not int64 as expected"
            )
        if seq_lens.dtype not in (torch.int32, torch.int64):
            raise ValueError(
                f"seq_lens dtype {seq_lens.dtype} is not int32 or int64 as expected"
            )
        if top_k_result.dtype != torch.int32:
            raise ValueError(
                f"top_k_result dtype {top_k_result.dtype} is not int32 as expected"
            )

        num_reqs = req_pool_indices.size(0)
        top_k_indices = self.top_k_device_locs_buffer[:num_reqs]
        top_k_indices.fill_(-1)
        # todo, adjustable for performance
        block_size = 1024
        common_kwargs = dict(
            top_k_tokens=top_k_result,
            device_buffer_tokens=self.req_device_buffer_tokens[layer_id],
            host_cache_locs=self.req_to_host_pool,
            device_buffer_locs=self.req_device_buffer_token_locs[layer_id],
            top_k_device_locs=top_k_indices,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            lru_slots=self.lru_slots[layer_id],
            item_size_bytes=self.mem_pool_host.token_stride_size,
            num_top_k=self.top_k,
            hot_buffer_size=self.device_buffer_size,
            page_size=1,
            block_size=block_size,
            num_real_reqs=self.num_real_reqs,
        )
        if self.mode == MODE_QUEST:
            if self.backing_store == "mpu":
                common_kwargs["mpu_cache_locs"] = common_kwargs.pop("host_cache_locs")
                load_cache_from_mpu_to_device_buffer_mha(
                    peer_ptrs=self.mem_pool_host.peer_ptrs,
                    shard_rows=self.mem_pool_host.shard_rows,
                    peer_rows=self.mem_pool_host.size,
                    layer_id=layer_id,
                    device_k_buffer=self.mem_pool_device.k_buffer[layer_id],
                    device_v_buffer=self.mem_pool_device.v_buffer[layer_id],
                    **common_kwargs,
                )
            else:
                load_cache_to_device_buffer_mha(
                    host_k_cache=self.mem_pool_host.k_buffer[layer_id],
                    host_v_cache=self.mem_pool_host.v_buffer[layer_id],
                    device_k_buffer=self.mem_pool_device.k_buffer[layer_id],
                    device_v_buffer=self.mem_pool_device.v_buffer[layer_id],
                    cache_metrics=(
                        self.cache_metrics[layer_id]
                        if self.cache_metrics is not None
                        else None
                    ),
                    **common_kwargs,
                )
        else:
            # MLA: combined K/V in a single buffer.
            load_cache_to_device_buffer_mla(
                host_cache=self.mem_pool_host.kv_buffer[layer_id],
                device_buffer=self.mem_pool_device.kv_buffer[layer_id],
                **common_kwargs,
            )
        return top_k_indices
