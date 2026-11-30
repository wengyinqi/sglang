"""Execute UNMODIFIED frozen source AST functions against a small NumPy Torch shim.

These checks exercise source reset/prefill/shared-score/selection semantics,
not CUDA, Triton, Torch kernels or full SGLang runtime.
"""
import ast
import hashlib
import os
from pathlib import Path
from types import SimpleNamespace as NS
from typing import Tuple
import unittest
import numpy as np
from shadow214 import Recipe, bf16_bits, bf16_float, complete_bounds, independent_page_scores, independent_selection, Rejected, BF16_FINITE_MAX

SOURCE = Path(os.environ.get("XM214_FROZEN_SOURCE", r"D:\skyler\source-xm017-capacity054")) / "python/sglang/srt/mem_cache/sparsity/algorithms/quest_algorithm.py"


class T:
    is_cuda = False
    def __init__(self, a): self.a = np.asarray(a)
    @property
    def shape(self): return self.a.shape
    def dim(self): return self.a.ndim
    def __getitem__(self, key):
        if isinstance(key, tuple): key = tuple(k.a if isinstance(k, T) else k for k in key)
        elif isinstance(key, T): key = key.a
        return T(self.a[key])
    def __setitem__(self, key, value):
        if isinstance(key, tuple): key = tuple(k.a if isinstance(k, T) else k for k in key)
        self.a[key] = value.a if isinstance(value, T) else value
    def fill_(self, value): self.a.fill(value); return self
    def float(self): return T(self.a.astype(np.float32))
    def to(self, dtype):
        return T(bf16_float(bf16_bits(self.a, exact=False))) if dtype == "bfloat16" else T(self.a.astype(dtype))
    def view(self, *shape): return T(self.a.reshape(*shape))
    def reshape(self, *shape): return T(self.a.reshape(*shape))
    def clamp(self, min=None, max=None): return T(np.clip(self.a, min, max))
    def mean(self, dim): return T(self.a.mean(axis=dim))
    def unsqueeze(self, dim): return T(np.expand_dims(self.a, dim))
    def amin(self, dim): return T(self.a.min(axis=dim))
    def amax(self, dim): return T(self.a.max(axis=dim))
    def all(self, dim): return T(self.a.all(axis=dim))
    def sum(self, dim): return T(self.a.sum(axis=dim))
    def masked_fill(self, mask, value): return T(np.where(mask.a, value, self.a))
    def __invert__(self): return T(~self.a)
    def __le__(self, other): return T(self.a <= (other.a if isinstance(other, T) else other))
    def __ge__(self, other): return T(self.a >= (other.a if isinstance(other, T) else other))
    def __mul__(self, other): return T(self.a * (other.a if isinstance(other, T) else other))
    def __add__(self, other): return T(self.a + (other.a if isinstance(other, T) else other))
    def __sub__(self, other): return T(self.a - (other.a if isinstance(other, T) else other))
    def __floordiv__(self, other): return T(self.a // other)


class Torch:
    Tensor, bfloat16, int64, int32 = T, "bfloat16", np.int64, np.int32
    @staticmethod
    def finfo(dtype):
        # IEEE golden is independent from shadow214 constant construction.
        return NS(max=float.fromhex("0x1.fep+127"), min=-float.fromhex("0x1.fep+127"))
    @staticmethod
    def where(condition, yes, no): return T(np.where(condition.a, yes.a if isinstance(yes, T) else yes, no.a if isinstance(no, T) else no))
    @staticmethod
    def topk(scores, k, dim): return NS(indices=T(np.argsort(-scores.a, axis=dim, kind="stable")[:, :k]))
    @staticmethod
    def cat(arrays, dim): return T(np.concatenate([a.a for a in arrays], axis=dim))
    @staticmethod
    def empty(shape, dtype, device=None): return T(np.empty(shape, dtype=dtype))


def load_source_functions():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "QuestAlgorithm")
    names = ("invalidate_request", "update_prefill_representations", "retrieve_topk")
    methods = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
    reference = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "quest_score_reference")
    constants = [n for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id in ("_BF16_POS_INF", "_BF16_NEG_INF") for t in n.targets)]
    module = ast.Module(body=constants + methods + [reference], type_ignores=[])
    env = {"torch": Torch, "Tuple": Tuple, "_USE_TRITON_SCORE": False}
    exec(compile(module, str(SOURCE), "exec"), env)
    return env


def source_state(page_size=2, top_k=4):
    env = load_source_functions()
    bounds = np.empty((1, 1, 8, 1, 1, 2), np.float32)
    bounds[..., 0] = env["_BF16_POS_INF"]; bounds[..., 1] = env["_BF16_NEG_INF"]
    s = NS(bounds_tier=None, page_size=page_size, top_k=top_k, top_k_pages=top_k // page_size, start_layer=0, end_layer=1, kv_heads=1, head_dim=1, page_k_bounds=T(bounds), page_k_min=T(bounds[..., 0]), page_k_max=T(bounds[..., 1]), running_k_min=T(np.zeros((1, 1, 1, 1), np.float32)), running_k_max=T(np.zeros((1, 1, 1, 1), np.float32)), running_token_count=T(np.array([0])), running_page_idx=T(np.array([0])), device="cpu")
    return s, env


class FrozenSourceGoldenTests(unittest.TestCase):
    def test_unmodified_source_reset_uses_finite_extrema(self):
        s, env = source_state(); env["invalidate_request"](s, 0)
        golden = float.fromhex("0x1.fep+127")
        self.assertEqual(env["_BF16_POS_INF"], golden); self.assertEqual(BF16_FINITE_MAX, golden)
        self.assertTrue(np.isfinite(s.page_k_bounds.a).all())
        self.assertTrue((s.page_k_bounds.a[..., 0] == golden).all()); self.assertTrue((s.page_k_bounds.a[..., 1] == -golden).all())
    def test_unmodified_source_prefill_partial_and_full_boundary(self):
        s, env = source_state(); env["invalidate_request"](s, 0)
        data = T(np.array([0, 1, 2, 3], np.float32).reshape(-1, 1, 1))
        env["update_prefill_representations"](s, 0, 0, data, T(np.arange(3)))
        expected = complete_bounds(bf16_bits(data.a[:3]), 2, 3, 8)
        self.assertTrue(np.array_equal(s.page_k_bounds.a[0, 0], expected))
        self.assertEqual(s.running_k_min.a[0, 0, 0, 0], 2); self.assertEqual(int(s.running_token_count.a[0]), 1)
        env["update_prefill_representations"](s, 0, 0, data, T(np.arange(4)))
        self.assertTrue(np.array_equal(s.page_k_bounds.a[0, 0], complete_bounds(bf16_bits(data.a), 2, 4, 8)))
        self.assertEqual(s.running_k_min.a[0, 0, 0, 0], float.fromhex("0x1.fep+127")); self.assertEqual(int(s.running_token_count.a[0]), 0)
    def test_unmodified_source_GQA_sign_cancellation_golden(self):
        s, env = source_state(); env["invalidate_request"](s, 0)
        s.page_k_bounds.a[0, 0, 0, 0, 0] = [0, 8]; s.page_k_bounds.a[0, 0, 1, 0, 0] = [2, 2]
        q = T(np.array([[[1], [-1]]], np.float32))
        actual = env["quest_score_reference"](q, s.page_k_bounds, T(np.array([0])), 0).a[0]
        oracle = independent_page_scores(q.a[0], s.page_k_bounds.a[0, 0], Recipe(layers=(0,), query_heads=2, kv_heads=1, head_dim=1, page_size=2, top_k=4))
        self.assertTrue(np.array_equal(actual, oracle)); self.assertEqual(actual[:2].tolist(), [4., 0.])
    def test_unmodified_source_zero_Q_invalid_page_golden(self):
        s, env = source_state(); env["invalidate_request"](s, 0)
        actual = env["quest_score_reference"](T(np.zeros((1, 2, 1), np.float32)), s.page_k_bounds, T(np.array([0])), 0).a
        self.assertTrue(np.isneginf(actual).all()); self.assertFalse(np.isnan(actual).any())
    def selection(self, values, length):
        s, env = source_state(); env["invalidate_request"](s, 0)
        k = T(np.asarray(values, np.float32).reshape(-1, 1, 1))
        env["update_prefill_representations"](s, 0, 0, k, T(np.arange(length - 1)))
        recent = np.minimum(np.arange(max(length - 2, 0), max(length - 2, 0) + 2), length - 1)[None]
        s._step_recent_positions_buf = T(recent); s._step_short_layout_buf = T(np.minimum(np.arange(4), length - 1)[None]); s._step_is_short_buf = T(np.array([[length < 4]])); s._step_actual_lens_buf = T(np.array([min(length, 4)])); s._page_idx_const = T(np.arange(8)); s._page_offsets_const = T(np.arange(2))
        return env["retrieve_topk"](s, T(np.ones((1, 2, 1))), 0, T(np.array([0])), T(np.array([length])))[0].a[0], bf16_bits(k.a)
    def test_unmodified_source_recent_straddling_selection_golden(self):
        actual, k = self.selection(list(range(7)), 7)
        oracle, _ = independent_selection(np.ones((2, 1)), k, Recipe(layers=(0,), query_heads=2, kv_heads=1, head_dim=1, page_size=2, top_k=4))
        self.assertEqual(actual.tolist(), [2, 3, 5, 6]); self.assertTrue(np.array_equal(actual, oracle))
    def test_unmodified_source_equal_scores_do_not_make_oracle_exact(self):
        actual, k = self.selection([0] * 8, 8)
        self.assertEqual(len(set(actual.tolist())), 4)
        with self.assertRaisesRegex(Rejected, "Indeterminate"):
            independent_selection(np.ones((2, 1)), k, Recipe(layers=(0,), query_heads=2, kv_heads=1, head_dim=1, page_size=2, top_k=4))


if __name__ == "__main__": unittest.main(verbosity=2)
