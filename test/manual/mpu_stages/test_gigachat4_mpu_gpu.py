"""Real peer-memory acceptance for the GigaChat4 1+1 and 1+4 layouts.

Run only with ``SGLANG_TEST_GIGACHAT4_MPU=1`` and all selected GPUs visible.
The 1+4 case exercises every shard boundary, not just the default 1+1 path.
"""

import os
import unittest
from types import SimpleNamespace as NS

import torch


@unittest.skipUnless(
    os.environ.get("SGLANG_TEST_GIGACHAT4_MPU") == "1",
    "Requires explicit GigaChat4 MPU GPU acceptance",
)
class TestGigaChat4PeerGPU(unittest.TestCase):
    def test_shard_boundaries_all_layer_backup_restore_and_replay(self):
        from sglang.srt.mem_cache.mpu_gigachat4 import HiSparseGigaChat4MPUPool

        storage_ids = [
            int(value)
            for value in os.environ.get("SGLANG_MPU_TEST_STORAGE_DEVICES", "1").split(",")
            if value.strip()
        ]
        self.assertGreaterEqual(len(storage_ids), 1)
        self.assertLessEqual(len(storage_ids), 4)
        self.assertGreaterEqual(torch.cuda.device_count(), max(storage_ids) + 1)
        torch.cuda.set_device(0)

        local_slots = 128
        page_size = 64
        kv_dim = 576
        device_pool = NS(
            device=torch.device("cuda:0"),
            size=local_slots,
            page_size=page_size,
            layer_num=8,
            dtype=torch.bfloat16,
            kv_cache_dim=kv_dim,
            index_kpool=1,
            start_layer=0,
            kv_buffer=tuple(
                torch.empty(
                    (local_slots, 1, kv_dim),
                    dtype=torch.bfloat16,
                    device="cuda:0",
                )
                for _ in range(8)
            ),
        )
        pool = HiSparseGigaChat4MPUPool(
            device_pool,
            storage_device_ids=storage_ids,
            capacity_ratio=8 if len(storage_ids) == 4 else 2,
            memory_reserve_bytes=0,
        )
        try:
            # Cover first/last row of every shard plus the final logical slot.
            boundary_slots = sorted(
                {
                    0,
                    pool.size - 1,
                    *(
                        value
                        for shard in range(len(storage_ids))
                        for value in (
                            shard * pool.shard_rows,
                            (shard + 1) * pool.shard_rows - 1,
                        )
                        if value < pool.size
                    ),
                }
            )
            self.assertEqual(
                {slot // pool.shard_rows for slot in boundary_slots},
                set(range(len(storage_ids))),
            )
            peer_slots = torch.tensor(boundary_slots, dtype=torch.int64, device="cuda:0")
            local_slots_t = torch.arange(
                len(boundary_slots), dtype=torch.int64, device="cuda:0"
            )

            expected = []
            for layer_id, local in enumerate(device_pool.kv_buffer):
                values = (
                    torch.arange(len(boundary_slots), device="cuda:0", dtype=torch.int32)
                    + layer_id * 17
                ).to(torch.bfloat16)
                local[local_slots_t] = values[:, None, None]
                expected.append(local[local_slots_t].clone())
            pool.backup_from_device_all_layer(
                device_pool, peer_slots, local_slots_t, io_backend="kernel"
            )
            torch.cuda.synchronize()

            for layer_id, local in enumerate(device_pool.kv_buffer):
                local[local_slots_t].zero_()
                pool.load_to_device_per_layer(
                    device_pool,
                    peer_slots,
                    local_slots_t,
                    layer_id,
                    io_backend="kernel",
                )
            torch.cuda.synchronize()
            for layer_id, local in enumerate(device_pool.kv_buffer):
                self.assertTrue(
                    torch.equal(local[local_slots_t], expected[layer_id])
                )

            # Replay a sparse miss matrix that crosses every available shard.
            replay_src = torch.full((2, 8), -1, dtype=torch.int64, device="cuda:0")
            replay_dst = torch.full((2, 8), -1, dtype=torch.int32, device="cuda:0")
            replay_count = torch.zeros(2, dtype=torch.int32, device="cuda:0")
            replay_values = boundary_slots[: min(8, len(boundary_slots))]
            replay_src[0, : len(replay_values)] = torch.tensor(
                replay_values, dtype=torch.int64, device="cuda:0"
            )
            replay_dst[0, : len(replay_values)] = torch.arange(
                32, 32 + len(replay_values), dtype=torch.int32, device="cuda:0"
            )
            replay_count[0] = len(replay_values)
            num_real_reqs = torch.tensor([1], dtype=torch.int32, device="cuda:0")
            for layer_id, local in enumerate(device_pool.kv_buffer):
                local[32 : 32 + len(replay_values)].zero_()
                pool.replay_misses(
                    replay_src,
                    replay_dst,
                    replay_count,
                    num_real_reqs,
                    layer_id,
                )
            torch.cuda.synchronize()
            for layer_id, local in enumerate(device_pool.kv_buffer):
                self.assertTrue(
                    torch.equal(
                        local[32 : 32 + len(replay_values)],
                        expected[layer_id][: len(replay_values)],
                    )
                )
        finally:
            pool.destroy()


if __name__ == "__main__":
    unittest.main()
