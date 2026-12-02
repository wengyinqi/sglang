"""CPU-only tests for the qualified GigaChat4 deterministic DSA guard."""
import ast
import logging
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture
def guard(monkeypatch):
    path = ROOT / "python/sglang/srt/arg_groups/overrides.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    names = {"_deterministic_gigachat_dsa_backend_allowed", "_deterministic_attention_backend"}
    selected = [node for node in tree.body if getattr(node, "name", None) in names]
    assert len(selected) == 2
    stub = ModuleType("sglang.srt.server_args")
    stub.DETERMINISTIC_ATTENTION_BACKEND_CHOICES = ["ascend", "fa3", "fa4", "flashinfer", "intel_xpu", "triton"]
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", stub)
    state = SimpleNamespace(architecture="GigaChat4ForCausalLM", model_error=False)
    def model_config(view):
        if state.model_error:
            raise ValueError("No qualified model config")
        return SimpleNamespace(hf_config=SimpleNamespace(architectures=[state.architecture]))
    namespace = dict(Any=object, os=os, model_config_of=model_config,
                     register_post_process=lambda function: function, logger=logging.getLogger(__name__),
                     get_platform=lambda: SimpleNamespace(is_sm100=False, is_sm120=False),
                     _deterministic_is_deepseek_model=lambda view: False)
    exec(compile(ast.Module(body=selected, type_ignores=[]), str(path), "exec"), namespace)
    monkeypatch.setenv("SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC", "1")
    monkeypatch.setenv("SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK", "small")
    view = SimpleNamespace(enable_deterministic_inference=True, attention_backend="dsa",
                           dsa_prefill_backend="fa3", dsa_decode_backend="fa3", dsa_topk_backend="flashinfer",
                           linear_attn_backend="triton", linear_attn_prefill_backend="triton")
    return namespace["_deterministic_attention_backend"], view, state


def test_qualified_gigachat_keeps_dsa_dispatcher(guard):
    function, view, state = guard
    assert function(view) == {}
    assert view.attention_backend == "dsa"


@pytest.mark.parametrize("field,value", [
    ("dsa_prefill_backend", "flashmla_sparse"), ("dsa_decode_backend", "triton_sparse_mla"),
    ("dsa_topk_backend", "sgl-kernel"), ("linear_attn_backend", "cutedsl"),
    ("linear_attn_prefill_backend", "flashinfer"), ("linear_attn_prefill_backend", None),
])
def test_unqualified_kernel_combination_stays_rejected(guard, field, value):
    function, view, state = guard
    setattr(view, field, value)
    with pytest.raises(ValueError, match="deterministic inference"):
        function(view)


@pytest.mark.parametrize("architecture", ["Glm5NextForConditionalGeneration", "GlmMoeDsaForCausalLM",
                                          "DeepseekV32ForCausalLM", "GigaChat35ForCausalLM"])
def test_other_architectures_do_not_gain_dsa_allowance(guard, architecture):
    function, view, state = guard
    state.architecture = architecture
    with pytest.raises(ValueError, match="deterministic inference"):
        function(view)


@pytest.mark.parametrize("environment,value", [
    ("SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC", "0"),
    ("SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC", None),
    ("SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK", "large"),
    ("SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK", None),
])
def test_deterministic_topk_environment_is_required(guard, monkeypatch, environment, value):
    function, view, state = guard
    if value is None:
        monkeypatch.delenv(environment, raising=False)
    else:
        monkeypatch.setenv(environment, value)
    with pytest.raises(ValueError, match="deterministic inference"):
        function(view)


def test_missing_model_identity_fails_closed(guard):
    function, view, state = guard
    state.model_error = True
    with pytest.raises(ValueError, match="deterministic inference"):
        function(view)


def test_existing_fa3_and_disabled_deterministic_paths_are_preserved(guard):
    function, view, state = guard
    view.attention_backend = "fa3"
    state.architecture = "OtherModel"
    assert function(view) == {}
    view.attention_backend = "dsa"
    view.enable_deterministic_inference = False
    assert function(view) == {}


def test_hopper_unspecified_backend_still_resolves_fa3(guard):
    function, view, state = guard
    view.attention_backend = None
    assert function(view) == {"attention_backend": "fa3"}


def test_dsa_fa3_uses_configured_fixed_split_count():
    tree = ast.parse((ROOT / "python/sglang/srt/layers/attention/dsa_backend.py").read_text(encoding="utf-8"))
    backend = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DeepseekSparseAttnBackend")
    init = next(node for node in backend.body if isinstance(node, ast.FunctionDef) and node.name == "__init__")
    assignment = next(node for node in ast.walk(init) if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Attribute) and target.attr == "num_splits" for target in node.targets))
    assert isinstance(assignment.value, ast.IfExp)
    assert assignment.value.body.value == 1 and assignment.value.orelse.value == 0
    forward = next(node for node in backend.body if isinstance(node, ast.FunctionDef) and node.name == "_forward_fa3")
    calls = [node for node in ast.walk(forward) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Name) and node.func.id == "flash_attn_with_kvcache"]
    assert len(calls) == 1
    split = next(keyword.value for keyword in calls[0].keywords if keyword.arg == "num_splits")
    assert isinstance(split, ast.Attribute) and isinstance(split.value, ast.Name)
    assert split.value.id == "self" and split.attr == "num_splits"
