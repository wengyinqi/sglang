"""Metadata-only GigaChat4 HBM pool accounting; no Torch or GPU runtime."""

import importlib.util
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "gigachat_named_hbm_timer",
    ROOT / "python/sglang/srt/observability/mpu_stage_timing.py",
)
TIMER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(TIMER)


class MetadataTensor:
    def __init__(self, pointer, byte_count, shape, stride, dtype, offset=0):
        self.device = SimpleNamespace(type="cuda")
        self.dtype = dtype
        self.shape = shape
        self._pointer, self._bytes = pointer, byte_count
        self._stride, self._offset = stride, offset

    def untyped_storage(self):
        return SimpleNamespace(
            data_ptr=lambda: self._pointer, nbytes=lambda: self._bytes
        )

    def stride(self):
        return self._stride

    def storage_offset(self):
        return self._offset

    def numel(self):
        raise AssertionError("Pool accounting must not evaluate tensor payload")

    def to(self, *args, **kwargs):
        raise AssertionError("Pool accounting must not copy a tensor")


def fixture():
    main = MetadataTensor(10, 2304, (2, 1, 576), (576, 576, 1), "torch.bfloat16")
    alias = MetadataTensor(
        10, 2304, (1, 1, 576), (576, 576, 1), "torch.bfloat16", 576
    )
    dsa = SimpleNamespace(
        kv_buffer=[
            main,
            alias,
            MetadataTensor(20, 2304, (2, 1, 576), (576, 576, 1), "torch.bfloat16"),
        ],
        index_k_with_scale_buffer=[
            MetadataTensor(30, 8448, (1, 8448), (8448, 1), "torch.uint8"),
            MetadataTensor(40, 8448, (1, 8448), (8448, 1), "torch.uint8"),
        ],
    )
    mamba = SimpleNamespace(
        linear_state_is_kda=False,
        mamba_cache=SimpleNamespace(
            conv=[
                MetadataTensor(
                    50,
                    3538944,
                    (24, 3, 8192, 3),
                    (73728, 24576, 3, 1),
                    "torch.bfloat16",
                )
            ],
            temporal=MetadataTensor(
                60,
                150994944,
                (24, 3, 32, 128, 128),
                (1572864, 524288, 16384, 128, 1),
                "torch.float32",
            ),
        ),
        replayssm_write_pos=MetadataTensor(70, 16, (2,), (1,), "torch.int64"),
    )
    pool = SimpleNamespace(
        size=128,
        use_dsa=True,
        full_kv_pool=dsa,
        mamba_pool=mamba,
        get_kv_size_bytes=lambda: 21504,
    )
    allocator = SimpleNamespace(
        size=128, available_size=lambda: 126, get_kvcache=lambda: pool
    )
    return allocator, pool


class NamedHbmPools(unittest.TestCase):
    def test_named_bytes_shapes_and_alias_groups_preserve_hbm_capacity(self):
        allocator, pool = fixture()
        baseline = TIMER.collect_stage_capacity(allocator, None, 0, 1)
        actual = TIMER.collect_stage_capacity(
            allocator, None, 0, 1, model_type="gigachat4"
        )
        self.assertEqual({key: actual[key] for key in baseline}, baseline)
        self.assertEqual(actual["retained_gpu_pool_bytes"], 154555408)
        self.assertEqual(actual["compute_kv_bytes"], 21504)
        self.assertIsNone(actual["backing_kv_bytes"])
        self.assertIsNone(actual["backing_slots"])
        self.assertEqual(actual["backing_store"], "hbm")
        self.assertEqual(actual["used_slots"], 2)
        shapes = actual["retained_gpu_pool_shapes"]
        self.assertEqual(shapes["gdn.state.temporal"]["shape"], [24, 3, 32, 128, 128])
        self.assertEqual(shapes["gdn.state.conv[0]"]["storage_bytes"], 3538944)
        self.assertEqual(shapes["dsa.index_k_with_scale_buffer[0]"]["shape"], [1, 8448])
        self.assertEqual(
            shapes["gdn.slot_metadata.replayssm_write_pos"]["storage_bytes"], 16
        )
        self.assertEqual(
            shapes["dsa.main_kv[0]"]["allocation_group"],
            shapes["dsa.main_kv[1]"]["allocation_group"],
        )
        allocations = {
            d["allocation_group"]: d["storage_bytes"] for d in shapes.values()
        }
        self.assertEqual(sum(allocations.values()), actual["retained_gpu_pool_bytes"])
        self.assertEqual(len(allocations), 7)
        # The report groups owners by their first two dot-separated levels.
        owners = {".".join(name.split("[", 1)[0].split(".")[:2]) for name in shapes}
        self.assertEqual(
            owners,
            {
                "dsa.main_kv",
                "dsa.index_k_with_scale_buffer",
                "gdn.state",
                "gdn.slot_metadata",
            },
        )
        json.dumps(actual, allow_nan=False)

    def test_other_models_preserve_fields_without_visiting_tensors(self):
        allocator, pool = fixture()
        baseline = TIMER.collect_stage_capacity(allocator, None, 0, 1)
        for model_type in (None, "glm5_next", "qwen3_moe", "deepseek_v4"):
            with self.subTest(model_type=model_type), patch.object(
                TIMER,
                "describe_retained_gpu_pools",
                side_effect=AssertionError("Unexpected named probe"),
            ):
                self.assertEqual(
                    TIMER.collect_stage_capacity(
                        allocator, None, 0, 1, model_type=model_type
                    ),
                    baseline,
                )

    def test_cpu_coordinator_result_is_preserved_even_for_gigachat(self):
        allocator, _ = fixture()
        coordinator = SimpleNamespace(
            get_stage_capacity_info=lambda: {"backing_store": "cpu", "used_slots": 0}
        )
        with patch.object(
            TIMER,
            "describe_retained_gpu_pools",
            side_effect=AssertionError("Unexpected HBM probe"),
        ):
            self.assertEqual(
                TIMER.collect_stage_capacity(
                    allocator, coordinator, 0, 1, model_type="gigachat4"
                ),
                {"backing_store": "cpu", "used_slots": 0, "tp_rank": 0, "tp_size": 1},
            )

    def test_gigachat_missing_owners_or_wrong_state_kind_fail_explicitly(self):
        allocator, pool = fixture()
        pool.mamba_pool.linear_state_is_kda = True
        with self.assertRaisesRegex(ValueError, "hybrid DSA/GDN"):
            TIMER.collect_stage_capacity(allocator, None, 0, 1, model_type="gigachat4")
        pool.mamba_pool.linear_state_is_kda = False
        pool.mamba_pool.mamba_cache.temporal = None
        with self.assertRaisesRegex(ValueError, "owners are missing"):
            TIMER.collect_stage_capacity(allocator, None, 0, 1, model_type="gigachat4")


if __name__ == "__main__":
    unittest.main()
