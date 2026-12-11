"""HiSparse GigaChat4 MLA main-KV backing on peer storage GPUs.

Each MPU shard holds the existing CPU DDR layer-first packed MLA rows. The
compute GPU owns slot mapping and launches every peer-memory load/store; no
kernel or model operation is dispatched on a storage GPU. Index K/scales and
GDN state remain in their original compute-GPU pools.
"""

from __future__ import annotations

import math

import torch

from sglang.kernels.ops.kvcache.mpu import replay_misses, transfer_records
from sglang.srt.mem_cache.mpu_peer import (
    MPUSlotAllocator,
    PeerAllocation,
    validate_mpu_runtime,
)
from sglang.srt.mem_cache.pool_host.hisparse import HiSparseHostPoolMixin


def gigachat4_backing_options(extra, *, tp_size, compute_device):
    """Validate the supported one-compute-rank plus one-to-four storage layout."""
    mode = extra.get("backing_store", "cpu")
    if mode not in ("cpu", "mpu"):
        raise ValueError("GigaChat4 HiSparse backing_store must be cpu or mpu")
    if mode == "cpu":
        if any(key.startswith("mpu_") for key in extra):
            raise ValueError("MPU options require backing_store=mpu")
        return mode, [], None, 0

    ids = extra.get("mpu_device_ids", [1])
    if (
        tp_size != 1
        or type(compute_device) is not int
        or compute_device != 0
        or not isinstance(ids, list)
        or not 1 <= len(ids) <= 4
        or any(type(device) is not int for device in ids)
        or ids != list(range(1, len(ids) + 1))
    ):
        raise ValueError(
            "GigaChat4 MPU requires compute GPU 0 and contiguous storage GPUs 1..N"
        )
    ratio = extra.get("mpu_capacity_ratio", 2.0)
    if (
        isinstance(ratio, bool)
        or type(ratio) not in (int, float)
        or not math.isfinite(ratio)
        or ratio <= 0
    ):
        raise ValueError("mpu_capacity_ratio must be finite and positive")
    reserve = extra.get("mpu_memory_reserve_bytes", 1 << 30)
    if type(reserve) is not int or reserve < 0:
        raise ValueError("mpu_memory_reserve_bytes must be a nonnegative integer")
    known = {"mpu_device_ids", "mpu_capacity_ratio", "mpu_memory_reserve_bytes"}
    if any(key.startswith("mpu_") and key not in known for key in extra):
        raise ValueError("Unknown GigaChat4 MPU option")
    return mode, ids, float(ratio), reserve


def _validate_indices(indices, compute_device):
    if (
        indices.ndim != 1
        or indices.dtype not in (torch.int32, torch.int64)
        or (indices.device.type != "cpu" and indices.device != compute_device)
    ):
        raise ValueError("GigaChat4 MPU indices must be integer vectors on CPU or compute GPU")


class HiSparseGigaChat4MPUPool(HiSparseHostPoolMixin):
    """Paged storage for the packed 576-wide BF16 GigaChat4 MLA KV rows."""

    def __init__(
        self,
        device_pool,
        *,
        storage_device_ids,
        capacity_ratio,
        memory_reserve_bytes=1 << 30,
    ):
        device = torch.device(device_pool.device)
        if device.type != "cuda":
            raise ValueError("GigaChat4 MPU compute pool must use CUDA")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.device = device
        _, ids, ratio, reserve = gigachat4_backing_options(
            {
                "backing_store": "mpu",
                "mpu_device_ids": list(storage_device_ids),
                "mpu_capacity_ratio": capacity_ratio,
                "mpu_memory_reserve_bytes": memory_reserve_bytes,
            },
            tp_size=1,
            compute_device=device.index,
        )
        validate_mpu_runtime(device.index, ids)

        self.page_size = device_pool.page_size
        self.layer_num = device_pool.layer_num
        self.dtype = device_pool.dtype
        self.kv_cache_dim = device_pool.kv_cache_dim
        self.index_kpool = device_pool.index_kpool
        self.start_layer = device_pool.start_layer
        if (
            self.layer_num != 8
            or self.kv_cache_dim != 576
            or self.dtype != torch.bfloat16
            or self.page_size != 64
            or self.index_kpool != 1
            or self.start_layer != 0
        ):
            raise ValueError(
                "GigaChat4 MPU requires 8-layer BF16 [slot,1,576] MLA rows, "
                "64-token pages, and an unpooled index layout"
            )

        # Match MLATokenToKVPoolHost's integer-ratio capacity convention and
        # page_num = size // page_size + 1. Each shard receives whole pages.
        requested_slots = int(device_pool.size * ratio)
        self.size = (requested_slots // self.page_size + 1) * self.page_size
        self.shard_rows = (
            (self.size + len(ids) * self.page_size - 1)
            // (len(ids) * self.page_size)
            * self.page_size
        )
        self.allocated_slots = self.shard_rows * len(ids)
        self.requested_capacity_ratio = ratio
        self.storage_device_ids = list(ids)
        self.configured_storage_device_ids = list(ids)
        self.token_stride_size = self.kv_cache_dim * self.dtype.itemsize
        self.layout = "layer_first"
        self.pin_memory = False
        self.page_num = self.size // self.page_size
        self._closed = False
        self._device_pool = device_pool
        self._slots = MPUSlotAllocator(self.size, self.page_size)

        self.device_kv_buffers = tuple(device_pool.kv_buffer)
        if len(self.device_kv_buffers) != self.layer_num:
            raise ValueError("GigaChat4 MPU requires one local KV buffer per DSA layer")
        self.local_slots = self.device_kv_buffers[0].shape[0]
        for buffer in self.device_kv_buffers:
            if (
                buffer.device != self.device
                or buffer.dtype != self.dtype
                or tuple(buffer.shape) != (self.local_slots, 1, self.kv_cache_dim)
                or not buffer.is_contiguous()
            ):
                raise ValueError(
                    "GigaChat4 MPU requires contiguous per-layer packed MLA rows"
                )

        self.shards = []
        self._peer_allocations = []
        self.peer_data_ptrs = None
        self.local_data_ptrs = None
        try:
            for storage_device in ids:
                allocation = PeerAllocation(
                    self.device.index,
                    storage_device,
                    (self.layer_num, self.shard_rows, 1, self.kv_cache_dim),
                    self.dtype,
                    reserve,
                )
                self._peer_allocations.append(allocation)
                self.shards.append(allocation.tensor)

            # Shards remain physically separate. Each has the same layer-first
            # row layout as the CPU host pool; slot IDs choose shard and row.
            self.kv_buffer = tuple(self.shards)
            self.peer_data_ptrs = torch.tensor(
                [
                    [shard[layer].data_ptr() for layer in range(self.layer_num)]
                    for shard in self.shards
                ],
                dtype=torch.int64,
                device=self.device,
            )
            self.local_data_ptrs = torch.tensor(
                [buffer.data_ptr() for buffer in self.device_kv_buffers],
                dtype=torch.int64,
                device=self.device,
            )
        except BaseException:
            self.destroy()
            raise

    def available_size(self):
        return self._slots.available_size()

    def alloc(self, need_size):
        if self._closed:
            raise RuntimeError("GigaChat4 MPU pool is closed")
        return self._slots.alloc(need_size)

    def free(self, indices):
        _validate_indices(indices, self.device)
        torch.cuda.synchronize(self.device)
        return self._slots.free(indices)

    def _transfer(
        self, device_pool, peer_indices, local_indices, layer_id, to_peer, io_backend
    ):
        if (
            self._closed
            or device_pool is not self._device_pool
            or io_backend != "kernel"
        ):
            raise ValueError("GigaChat4 MPU requires its original compute pool and kernel I/O")
        _validate_indices(peer_indices, self.device)
        _validate_indices(local_indices, self.device)
        transfer_records(
            self.peer_data_ptrs,
            self.local_data_ptrs,
            peer_indices.to(device=self.device, dtype=torch.int64).contiguous(),
            local_indices.to(device=self.device, dtype=torch.int64).contiguous(),
            peer_slots=self.size,
            local_slots=self.local_slots,
            item_bytes=self.token_stride_size,
            layer_id=layer_id,
            to_peer=to_peer,
            shard_rows=self.shard_rows,
        )

    def backup_from_device_all_layer(
        self, device_pool, host_indices, device_indices, io_backend
    ):
        self._transfer(device_pool, host_indices, device_indices, -1, True, io_backend)

    def load_to_device_per_layer(
        self, device_pool, host_indices, device_indices, layer_id, io_backend
    ):
        self._transfer(
            device_pool, host_indices, device_indices, layer_id, False, io_backend
        )

    def replay_misses(self, miss_src, miss_dst, miss_count, num_real_reqs, layer_id):
        if self._closed:
            raise RuntimeError("GigaChat4 MPU pool is closed")
        # The replay grid has one block row per miss_src row. Keep this device
        # assertion graph-capturable and avoid a host synchronization on decode.
        torch._assert_async(
            num_real_reqs[0] <= miss_src.shape[0],
            "GigaChat4 MPU real request count exceeds replay plan rows",
        )
        replay_misses(
            self.peer_data_ptrs,
            self.local_data_ptrs,
            miss_src,
            miss_dst,
            miss_count,
            num_real_reqs,
            peer_slots=self.size,
            local_slots=self.local_slots,
            item_bytes=self.token_stride_size,
            layer_id=layer_id,
            shard_rows=self.shard_rows,
        )

    def destroy(self):
        if self._closed:
            return
        torch.cuda.synchronize(self.device)
        self.kv_buffer = None
        self.shards.clear()
        self.peer_data_ptrs = None
        self.local_data_ptrs = None
        for allocation in self._peer_allocations:
            allocation.close()
        self._peer_allocations.clear()
        self._closed = True
