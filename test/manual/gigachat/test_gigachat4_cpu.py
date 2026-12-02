"""Target adapter contracts and CPU numerical checks.

Run on Linux for configuration/registry imports; the isolated numerical checks
also run on Windows without importing the Linux serving runtime.
"""

import ast
import __future__
import sys
import unittest
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable, Optional

import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "python"))


def production_definitions(relative, names, namespace):
    tree = ast.parse((ROOT / relative).read_text(encoding="utf-8"))
    selected = [node for node in tree.body if getattr(node, "name", None) in names]
    assert len(selected) == len(names)
    exec(
        compile(
            ast.Module(body=selected, type_ignores=[]), relative, "exec",
            flags=__future__.annotations.compiler_flag,
        ),
        namespace,
    )
    return namespace


class TestGatedNormNumerics(unittest.TestCase):
    def test_bf16_fa3_hisparse_guard_is_scoped_to_gigachat4(self):
        state = SimpleNamespace(model_type="gigachat4", is_hip=False)
        ns = production_definitions(
            "python/sglang/srt/arg_groups/hisparse_hook.py",
            {"_hisparse_allowed_backends", "validate_hisparse_dsa_backend"},
            dict(
                get_platform=lambda: state,
                resolved_view=lambda args: args,
                model_config_of=lambda args: SimpleNamespace(hf_config=state),
                HISPARSE_CUDA_DSA_BACKENDS_BY_DTYPE={
                    "bfloat16": {"flashmla_sparse"},
                    "fp8_e4m3": {"flashmla_kv", "flashinfer_sparse_mla"},
                },
                HISPARSE_ROCM_DSA_BACKENDS={"tilelang", "triton", "aiter"},
            ),
        )
        validate = ns["validate_hisparse_dsa_backend"]
        args = SimpleNamespace(kv_cache_dtype="bfloat16", dsa_decode_backend="fa3")
        validate(args, "dsa_decode_backend", "decode")
        state.model_type = "glm5_next"
        with self.assertRaises(ValueError):
            validate(args, "dsa_decode_backend", "decode")
        state.model_type = "gigachat4"
        args.kv_cache_dtype = "fp8_e4m3"
        with self.assertRaises(ValueError):
            validate(args, "dsa_decode_backend", "decode")
        args.kv_cache_dtype = "bfloat16"
        state.is_hip = True
        with self.assertRaises(ValueError):
            validate(args, "dsa_decode_backend", "decode")

    def test_gdn_retained_state_uses_gdn_names_without_copying_storage(self):
        source = ast.parse(
            (ROOT / "python/sglang/srt/managers/hisparse_coordinator.py").read_text(encoding="utf-8")
        )
        coordinator = next(node for node in source.body if getattr(node, "name", None) == "HiSparseCoordinator")
        method = next(node for node in coordinator.body if getattr(node, "name", None) == "get_retained_gpu_pool_tensors")
        class HybridPool:
            pass
        namespace = dict(HybridLinearKVPool=HybridPool)
        exec(
            compile(ast.Module(body=[method], type_ignores=[]), "retained", "exec"),
            namespace,
        )
        tensor = torch.zeros(2, 3)
        wrapper = HybridPool()
        wrapper.full_kv_pool = SimpleNamespace(
            kv_buffer=[tensor], index_k_with_scale_buffer=tensor,
            _compress_tail_k=None, _compress_tail_score=None,
        )
        wrapper.mamba_pool = SimpleNamespace(
            linear_state_is_kda=False,
            mamba_cache=SimpleNamespace(temporal=tensor, conv=[tensor]),
        )
        adapter = SimpleNamespace(
            token_to_kv_pool_allocator=SimpleNamespace(get_kvcache=lambda: wrapper)
        )
        trees = namespace["get_retained_gpu_pool_tensors"](adapter)
        self.assertIn("gdn.state", trees)
        self.assertIn("gdn.slot_metadata", trees)
        self.assertNotIn("kda.state", trees)
        self.assertIs(trees["gdn.state"]["temporal"], tensor)
        wrapper.mamba_pool.linear_state_is_kda = True
        self.assertIn("kda.state", namespace["get_retained_gpu_pool_tensors"](adapter))

    def test_bf16_gate_then_mla_scaling_matches_reference(self):
        ns = production_definitions(
            "python/sglang/srt/models/gigachat35.py",
            {"GigaChat35GatedRMSNorm"},
            dict(torch=torch, F=F, nn=nn, Optional=Optional, _GATED_NORM_LOW_RANK=16),
        )
        torch.manual_seed(192)
        x = torch.randn(3, 32, dtype=torch.bfloat16)
        scale = (2560 / 512) ** 0.5
        norm = ns["GigaChat35GatedRMSNorm"](
            32, eps=1e-6, zero_centered=False, scale=scale
        ).to(torch.bfloat16)
        with torch.no_grad():
            norm.weight.copy_(torch.randn_like(norm.weight))
        base = (x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + 1e-6))
        base = (base * norm.weight.float()).to(x.dtype)
        gate = F.linear(base, norm.gate_up_lowrank.weight)
        gate = F.silu(gate.float()).to(x.dtype)
        gate = F.linear(gate, norm.gate_down_lowrank.weight)
        gate = torch.sigmoid(gate.float()).to(x.dtype)
        expected = (base * 2.0 * gate).to(x.dtype)
        expected = (expected.float() * scale).to(x.dtype)
        torch.testing.assert_close(norm(x), expected, rtol=0, atol=0)
        residual = torch.randn_like(x)
        output, merged = norm(x, residual)
        torch.testing.assert_close(merged, x + residual, rtol=0, atol=0)
        torch.testing.assert_close(output, norm(x + residual), rtol=0, atol=0)

    def test_gate_names_map_weights_and_fp8_exclusions_together(self):
        ns = production_definitions(
            "python/sglang/srt/models/utils.py",
            {"WeightsMapper"},
            dict(
                dataclass=dataclass,
                field=field,
                Optional=Optional,
                Iterable=Iterable,
                torch=torch,
                WeightsMapping=dict,
            ),
        )
        source = ast.parse((ROOT / "python/sglang/srt/models/gigachat35.py").read_text(encoding="utf-8"))
        assignment = next(
            node for node in source.body
            if isinstance(node, ast.Assign)
            and any(getattr(target, "id", None) == "_GIGACHAT_WEIGHT_MAPPER" for target in node.targets)
        )
        exec(compile(ast.Module(body=[assignment], type_ignores=[]), "mapper", "exec"), ns)
        mapper = ns["_GIGACHAT_WEIGHT_MAPPER"]
        checkpoint = [
            "model.layers.3.self_attn.gate_proj.weight",
            "model.layers.3.q_a_layernorm.gate_up_projection.weight",
            "model.layers.3.q_a_layernorm.gate_down_projection.weight",
        ]
        mapped = mapper.apply_list(checkpoint)
        self.assertEqual(mapped[0], "model.layers.3.self_attn.attn_gate.weight")
        self.assertEqual(mapped[1], "model.layers.3.q_a_layernorm.gate_up_lowrank.weight")
        self.assertEqual(mapped[2], "model.layers.3.q_a_layernorm.gate_down_lowrank.weight")
        ignored = mapper.apply_list(["self_attn.gate_proj", "gate_up_projection", "gate_down_projection"])
        for weight, exclusion in zip(mapped, ignored):
            self.assertIn(exclusion, weight)


@unittest.skipIf(sys.platform == "win32", "Serving configuration imports require Linux")
class TestGigaChat4Configuration(unittest.TestCase):
    def config(self, **kwargs):
        from sglang.srt.configs.gigachat4 import GigaChat4Config

        defaults = dict(
            architectures=["GigaChat4ForCausalLM"],
            num_hidden_layers=32,
            full_attention_layers=list(range(3, 32, 4)),
            index_topk=2048,
            index_n_heads=64,
            index_head_dim=128,
            linear_attention_type="GigaChat4GatedDeltaNet",
            linear_num_key_heads=16,
            linear_num_value_heads=32,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_conv_kernel_dim=4,
            final_logit_softcapping=30.0,
        )
        defaults.update(kwargs)
        return GigaChat4Config(**defaults)

    def test_trained_dsa_and_gdn_registry_geometry(self):
        from sglang.srt.configs.model_config import is_deepseek_dsa
        from sglang.srt.configs.linear_attn_model_registry import get_linear_attn_config

        config = self.config()
        self.assertTrue(is_deepseek_dsa(config))
        self.assertEqual(config.full_attention_layer_ids, list(range(3, 32, 4)))
        self.assertEqual(len(config.linear_layer_ids), 24)
        self.assertEqual(config.kv_lora_rank + config.qk_rope_head_dim, 576)
        self.assertEqual(config.index_k_norm_type, "rms")
        self.assertFalse(config.index_apply_hadamard)
        self.assertTrue(config.gdn_round_beta_to_input_dtype)
        self.assertEqual(config.final_logit_softcapping, 30.0)
        spec, resolved = get_linear_attn_config(config)
        self.assertEqual(spec.config_class.__name__, "GigaChat4Config")
        self.assertIs(resolved, config)

    def test_index_share_and_dense_override_fail_early(self):
        for options in (
            dict(index_topk_freq=2),
            dict(dense_attention_layers=[3]),
            dict(indexer_norm_type="LayerNorm"),
        ):
            with self.subTest(options=options), self.assertRaises((ValueError, NotImplementedError)):
                self.config(**options)


if __name__ == "__main__":
    unittest.main()
