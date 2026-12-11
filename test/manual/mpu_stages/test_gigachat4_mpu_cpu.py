"""CPU-executable configuration and wrapper contracts for GigaChat4 MPU."""

import ast
import importlib.util
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

try:
    import torch
except ImportError:
    torch = None

ROOT = Path(__file__).resolve().parents[3]
ADAPTER = "python/sglang/srt/mem_cache/mpu_gigachat4.py"


def definition(path, name, namespace=None, owner=None):
    tree = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    body = tree.body
    if owner:
        body = next(n for n in body if getattr(n, "name", None) == owner).body
    node = next(n for n in body if getattr(n, "name", None) == name)
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            node,
        ],
        type_ignores=[],
    )
    env = {"torch": torch}
    env.update(namespace or {})
    exec(compile(ast.fix_missing_locations(module), str(ROOT / path), "exec"), env)
    return env[name]


class TestGigaChat4MPUOptions(unittest.TestCase):
    def test_cpu_and_one_or_four_storage_devices(self):
        parse = definition(ADAPTER, "gigachat4_backing_options", {"math": math})
        self.assertEqual(parse({}, tp_size=1, compute_device=None), ("cpu", [], None, 0))
        self.assertEqual(
            parse({"backing_store": "mpu"}, tp_size=1, compute_device=0),
            ("mpu", [1], 2.0, 1 << 30),
        )
        self.assertEqual(
            parse(
                {
                    "backing_store": "mpu",
                    "mpu_device_ids": [1, 2, 3, 4],
                    "mpu_capacity_ratio": 8,
                },
                tp_size=1,
                compute_device=0,
            ),
            ("mpu", [1, 2, 3, 4], 8.0, 1 << 30),
        )

    def test_rejects_unsupported_topologies_and_options(self):
        parse = definition(ADAPTER, "gigachat4_backing_options", {"math": math})
        invalid = [
            ({"backing_store": "mpu"}, 2, 0),
            ({"backing_store": "mpu"}, 1, 1),
            ({"backing_store": "mpu", "mpu_device_ids": [1, 3]}, 1, 0),
            ({"backing_store": "mpu", "mpu_device_ids": [1, 2, 2]}, 1, 0),
            ({"backing_store": "mpu", "mpu_device_ids": [1, 2, 3, 4, 5]}, 1, 0),
            ({"backing_store": "mpu", "mpu_capacity_ratio": True}, 1, 0),
            ({"backing_store": "mpu", "mpu_capacity_ratio": math.inf}, 1, 0),
            ({"backing_store": "mpu", "mpu_capacity_ratio": 0}, 1, 0),
            ({"backing_store": "mpu", "mpu_unknown": 1}, 1, 0),
        ]
        for extra, tp_size, compute_device in invalid:
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                parse(extra, tp_size=tp_size, compute_device=compute_device)

    def test_replay_rejects_real_request_count_larger_than_plan_rows(self):
        if torch is None:
            self.skipTest("Requires PyTorch for the production wrapper assertion")
        called = []
        pool = NS(
            _closed=False,
            peer_data_ptrs=object(),
            local_data_ptrs=object(),
            size=32,
            local_slots=16,
            token_stride_size=1152,
            shard_rows=32,
        )
        # Execute the production method with an injected module-level launch.
        replay_fn = definition(
            ADAPTER,
            "replay_misses",
            {"torch": torch},
            owner="HiSparseGigaChat4MPUPool",
        )
        replay_fn.__globals__["replay_misses"] = lambda *a, **k: called.append((a, k))
        with self.assertRaisesRegex(RuntimeError, "real request count"):
            replay_fn(
                pool,
                torch.empty((2, 4), dtype=torch.int64),
                torch.empty((2, 4), dtype=torch.int32),
                torch.empty(2, dtype=torch.int32),
                torch.tensor([3], dtype=torch.int32),
                0,
            )
        self.assertEqual(called, [])
        replay_fn(
            pool,
            torch.empty((2, 4), dtype=torch.int64),
            torch.empty((2, 4), dtype=torch.int32),
            torch.empty(2, dtype=torch.int32),
            torch.tensor([2], dtype=torch.int32),
            0,
        )
        self.assertEqual(len(called), 1)


class TestGigaChat4Stage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "benchmark/mpu_stages/stage.py"
        spec = importlib.util.spec_from_file_location("gigachat4_stage", path)
        cls.stage_tools = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = cls.stage_tools
        spec.loader.exec_module(cls.stage_tools)

    def test_mpu_stage_freezes_address_budget_and_scans_mpu_capacity(self):
        recipe = ROOT / "benchmark/gigachat4/stage.json"
        stage_template = self.stage_tools.load_stage(recipe)
        storage_ids = stage_template["variants"]["mpu"]["hisparse_config"][
            "mpu_device_ids"
        ]
        stage, args = self.stage_tools.parse_args(
            ["--stage", str(recipe), "--mpu-device-ids"]
            + [str(device) for device in storage_ids]
        )
        self.assertEqual(stage["id"], stage_template["id"])
        self.assertEqual(stage["variant"], "mpu")
        self.assertEqual(args.capacity_ratios, stage_template["defaults"]["capacity_ratios"])
        self.assertEqual(args.cpu_capacity_ratio, stage_template["defaults"]["cpu_capacity_ratio"])
        cpu = self.stage_tools.config_for(stage, args, "cpu", 8)
        mpu = self.stage_tools.config_for(
            stage, args, "mpu", max(args.capacity_ratios)
        )
        self.assertEqual(cpu["backing_store"], "cpu")
        self.assertEqual(cpu["host_to_device_ratio"], args.cpu_capacity_ratio)
        self.assertEqual(mpu["backing_store"], "mpu")
        self.assertEqual(mpu["host_to_device_ratio"], args.cpu_capacity_ratio)
        self.assertEqual(mpu["mpu_capacity_ratio"], max(args.capacity_ratios))
        self.assertEqual(mpu["mpu_device_ids"], storage_ids)
        command = self.stage_tools.server_command(
            stage, args, "mpu", 8192, max(args.capacity_ratios)
        )
        self.assertIn("--dsa-decode-backend", command)
        self.assertIn("fa3", command)

    def test_cli_can_plan_four_peer_devices_for_1plus4_branch(self):
        recipe = ROOT / "benchmark/gigachat4/stage.json"
        stage, args = self.stage_tools.parse_args(
            ["--stage", str(recipe), "--mpu-device-ids", "1", "2", "3", "4"]
        )
        mpu = self.stage_tools.config_for(stage, args, "mpu", 4)
        self.assertEqual(mpu["mpu_device_ids"], [1, 2, 3, 4])

    def test_coordinator_receives_text_config_for_model_family_routing(self):
        tree = ast.parse(
            (ROOT / "python/sglang/srt/model_executor/model_runner.py").read_text(
                encoding="utf-8"
            )
        )
        runner = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "ModelRunner"
        )
        method = next(
            node
            for node in runner.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "maybe_init_hisparse_coordinator"
        )
        call = next(
            node
            for node in ast.walk(method)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "HiSparseCoordinator"
        )
        hf_config = next(keyword.value for keyword in call.keywords if keyword.arg == "hf_config")
        self.assertIsInstance(hf_config, ast.Attribute)
        self.assertEqual(hf_config.attr, "hf_text_config")


class TestCoordinatorShardedAccounting(unittest.TestCase):
    def test_tuple_backing_bytes_sum_all_shards(self):
        if torch is None:
            self.skipTest("Requires PyTorch tensor objects")
        tensor_nbytes = definition(
            "python/sglang/srt/managers/hisparse_coordinator.py",
            "_tensor_nbytes",
            {"torch": torch},
        )
        shards = (torch.empty((2, 3), dtype=torch.uint8), torch.empty((3, 3), dtype=torch.float32))
        self.assertEqual(tensor_nbytes(shards), 6 + 36)
        self.assertEqual(tensor_nbytes(shards[0]), 6)


class TestGigaChat4Scope(unittest.TestCase):
    def test_mpu_scope_checks_actual_model_pool_geometry(self):
        import sys
        from unittest.mock import patch

        validate = definition(
            "python/sglang/srt/arg_groups/hisparse_hook.py",
            "validate_gigachat4_hisparse_scope",
        )
        cfg = NS(
            hisparse_config='{"backing_store":"mpu"}',
            tp_size=1,
            base_gpu_id=0,
            disaggregation_mode="null",
            speculative_algorithm=None,
            pp_size=1,
            dp_size=1,
            attn_cp_size=1,
            attn_dp_size=1,
            dcp_size=1,
            moe_dp_size=1,
            ep_size=1,
            nnodes=1,
            enable_prefill_cp=False,
            enable_pdmux=False,
            enable_two_batch_overlap=False,
            kv_cache_dtype="bfloat16",
            enable_hierarchical_cache=False,
            enable_lmcache=False,
            page_size=64,
        )
        model = NS(
            model_type="gigachat4",
            full_attention_layer_ids=list(range(8)),
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            index_kpool=1,
        )
        fake_module = NS(
            gigachat4_backing_options=lambda *a, **kw: ("mpu", [1], 2.0, 0)
        )
        with patch.dict(
            sys.modules,
            {"sglang.srt.mem_cache.mpu_gigachat4": fake_module},
        ):
            validate(cfg, model)
            model.full_attention_layer_ids = list(range(7))
            with self.assertRaisesRegex(ValueError, "8 DSA layers"):
                validate(cfg, model)
            model.full_attention_layer_ids = list(range(8))
            model.kv_lora_rank = 500
            with self.assertRaisesRegex(ValueError, "576-wide"):
                validate(cfg, model)

    def test_coordinator_selects_gigachat4_pool_without_cpu_backing(self):
        if torch is None:
            self.skipTest("Requires PyTorch CPU tensors")
        from unittest.mock import Mock, patch

        class Hybrid:
            pass

        class Allocator:
            pass

        device_pool = NS(
            page_size=64,
            layer_num=8,
            dtype=torch.bfloat16,
            kv_cache_dim=576,
            index_kpool=1,
            start_layer=0,
            end_layer=8,
            size=128,
            kv_buffer=tuple(
                torch.empty((128, 1, 576), dtype=torch.bfloat16) for _ in range(8)
            ),
        )
        wrapper = Hybrid()
        wrapper.full_kv_pool = device_pool
        wrapper.full_attention_layer_id_mapping = {layer: layer for layer in range(8)}
        allocator = Allocator()
        allocator._kvcache = wrapper
        allocator.hisparse_kvcache = device_pool
        allocator.size_full = 1024
        allocator.compress_ratio = 1
        allocator.get_kvcache = lambda: wrapper
        allocator.configure_spec_scratch = Mock()
        allocator.limit_logical_capacity = Mock()
        peer_pool = NS(
            size=256,
            token_stride_size=1152,
            kv_buffer=(torch.empty((8, 256, 1, 576), dtype=torch.bfloat16),),
            destroy=Mock(),
            available_size=lambda: 256,
        )
        peer_constructor = Mock(return_value=peer_pool)
        options = Mock(return_value=("mpu", [1], 2.0, 0))
        fake_giga = NS(
            gigachat4_backing_options=options,
            HiSparseGigaChat4MPUPool=peer_constructor,
        )
        coordinator = NS(
            enable_prefetch=False,
            _init_shared_index_prefetch=Mock(),
            _allocate_miss_plan=Mock(),
        )
        init = definition(
            "python/sglang/srt/managers/hisparse_coordinator.py",
            "__init__",
            {
                "torch": torch,
                "envs": NS(SGLANG_DEBUG_HISPARSE_SKIP_IO=NS(get=lambda: False)),
                "_is_xpu": False,
                "get_parallel": lambda: NS(tp_size=1),
                "HybridLinearKVPool": Hybrid,
                "DeepSeekV4HiSparseTokenToKVPoolAllocator": type("DSV4", (), {}),
                "MiniMaxSparseKVPool": type("M3", (), {}),
                "HiSparseTokenToKVPoolAllocator": Allocator,
                "MLATokenToKVPoolHost": Mock(),
                "device_module": NS(Stream=Mock, Event=Mock),
                "HiSparseSpecSwapManager": lambda *a, **kw: NS(scratch_capacity=0),
            },
            "HiSparseCoordinator",
        )
        fake_modules = {
            "sglang.srt.mem_cache.mpu_glm": NS(
                glm_backing_options=Mock(),
                resolve_compute_ordinal=lambda *a, **kw: 0,
            ),
            "sglang.srt.mem_cache.mpu_gigachat4": fake_giga,
            "sglang.srt.mem_cache.sparsity": NS(
                parse_hisparse_config=lambda: NS(
                    sparse_extra_config={"backing_store": "mpu"}
                )
            ),
            "sglang.srt.distributed": NS(get_tensor_model_parallel_rank=lambda: 0),
        }
        with patch.dict(sys.modules, fake_modules), patch.object(
            torch.distributed, "get_world_size", return_value=1
        ):
            init(
                coordinator,
                NS(req_to_token=torch.zeros((2, 128)), max_context_len=128),
                allocator,
                64,
                64,
                "cpu",
                object(),
                hf_config=NS(model_type="gigachat4"),
            )
        options.assert_called_once()
        peer_constructor.assert_called_once_with(
            device_pool,
            storage_device_ids=[1],
            capacity_ratio=2.0,
            memory_reserve_bytes=0,
        )
        self.assertTrue(coordinator.is_mpu)
        self.assertEqual(coordinator.backing_store, "mpu")
        allocator.limit_logical_capacity.assert_called_once_with(256)


if __name__ == "__main__":
    unittest.main()
