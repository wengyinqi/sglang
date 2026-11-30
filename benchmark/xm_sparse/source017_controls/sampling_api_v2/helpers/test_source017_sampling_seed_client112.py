"""CPU tests of the real017 API and exact native request construction.

SamplingParams itself is loaded and called from unchanged source017; it is not
mocked. HTTP/model execution is outside this suite.
"""

import ast
import copy
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import pressure_native_sampling_entry112 as ENTRY
import pressure_stream_numeric034 as OLD
import pressure_stream_sampling112 as NEW
import source017_sampling_api112 as API


E = Path(__file__).resolve().parent.parent
SOURCE = Path(os.environ.get("XM_SOURCE017", r"D:\skyler\source-xm017-capacity054"))
MODEL_CONFIG = Path(os.environ.get("XM_MODEL_CONFIG", r"D:\skyler\mpu-h800-validation\2026-11-18-real-workload-001\delivery\restored\2026-11-19-real-workload-003\tokenizer-snapshot\config.json"))
INPUT = Path(os.environ.get("XM_INPUT16384", str(E / "frozen-xm-qwen-workload-001/raw/input-16384.json")))
FAILED_BEFORE = Path(os.environ.get("XM_FAILED108_BEFORE", str(E / "pressure108-failure109-custody001/raw/results/source017-R14-cap-pressure-prepare098-001/prepared/repeat0-baseline/numeric/actual-inputs-before-HTTP.json")))
INPUT_SHA = "868559735e958776c93e9d9627148581c39084a694748f2015753d8e031091b5"
FAILED_BEFORE_SHA = "1fc5ff08ab293c49a4d13707b150d44387b6509522bcc90daddd6f9512335521"


@pytest.fixture(scope="module")
def real_sampling_class():
    return API.load_sampling_class(SOURCE)[0]


@pytest.fixture(scope="module")
def actual_prompts():
    assert API.identity(INPUT)["sha256"] == INPUT_SHA
    value = json.loads(INPUT.read_text())
    prompts = [row["input_ids"] for row in value["rows"][:14]]
    assert len(prompts) == 14 and all(len(row) == 16384 for row in prompts)
    return prompts


def native_payload_from_actual_source(prompt, sampling_params):
    """Execute the unchanged native function's exact payload assignment."""
    path = SOURCE / "python/sglang/bench_serving.py"
    assert API.identity(path)["sha256"] == ENTRY.BENCH_SHA
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef) and node.name == "async_request_sglang_generate")
    session = next(node for node in function.body if isinstance(node, ast.AsyncWith))
    statement = session.body[0]
    assert isinstance(statement, ast.Assign) and len(statement.targets) == 1 and statement.targets[0].id == "payload"
    request = SimpleNamespace(output_len=512, lora_name=None, extra_request_body={"sampling_params": sampling_params})
    args = SimpleNamespace(disable_ignore_eos=False, disable_stream=False, return_logprob=True, return_routed_experts=False, logprob_start_len=-1)
    namespace = {"prompt": prompt, "request_func_input": request, "args": args}
    exec(compile(ast.Module(body=[copy.deepcopy(statement)], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["payload"]


def test_actual_source_API_has_sampling_seed_and_rejects_legacy_seed(real_sampling_class):
    _, _, signature = API.load_sampling_class(SOURCE)
    assert "sampling_seed" in signature.parameters and "seed" not in signature.parameters
    original = {"temperature": 0.0, "max_new_tokens": 512, "ignore_eos": True, "seed": 1729}
    with pytest.raises(TypeError, match="unexpected keyword argument 'seed'"):
        real_sampling_class(**original)


def test_actual_API_constructor_normalize_verify_preserves1729_greedy(real_sampling_class):
    result = API.construct_and_verify(real_sampling_class, API.expected_sampling_params(NEW.Contract(14)), API.VOCAB_SIZE)
    assert result == {"sampling_seed": 1729, "max_new_tokens": 512, "ignore_eos": True, "temperature_after_normalization": 1.0, "top_k_after_normalization": 1, "vocab_size_verified": 151936}


def test_actual_API_probe_reopens_exact_source_and_model_config():
    result = API.probe(SOURCE, MODEL_CONFIG, API.expected_sampling_params(NEW.Contract(14)))
    assert result["status"] == "passed_actual_source_constructor_normalize_verify_and_legacy_seed_rejection"
    assert result["sampling_source"]["sha256"] == API.SAMPLING_SHA
    assert result["model_config"]["sha256"] == API.MODEL_CONFIG_SHA
    assert result["seed_scope"] == API.SEED_SCOPE
    assert result["GPU_execution"] is False and result["model_execution"] is False


def test_original_failed108_fourteen_actual_requests_still_reject_seed(real_sampling_class, actual_prompts):
    raw = FAILED_BEFORE.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == FAILED_BEFORE_SHA
    value = json.loads(raw)
    assert value["input_ids"] == actual_prompts
    assert len(value["exact_HTTP_payloads"]) == 14
    for body in value["exact_HTTP_payloads"]:
        assert body["sampling_params"]["seed"] == 1729 and "sampling_seed" not in body["sampling_params"]
        with pytest.raises(TypeError, match="unexpected keyword argument 'seed'"):
            real_sampling_class(**body["sampling_params"])
    assert hashlib.sha256(FAILED_BEFORE.read_bytes()).hexdigest() == FAILED_BEFORE_SHA


def test_new_fourteen_exact_native_payloads_really_construct_and_verify(real_sampling_class, actual_prompts):
    contract = NEW.Contract(14)
    for prompt in actual_prompts:
        new_body = NEW.expected_body(prompt, contract)
        old_body = OLD.expected_body(prompt, contract)
        normalized_old = copy.deepcopy(old_body)
        normalized_old["sampling_params"]["sampling_seed"] = normalized_old["sampling_params"].pop("seed")
        assert new_body == normalized_old
        assert native_payload_from_actual_source(prompt, new_body["sampling_params"]) == new_body
        normalized = API.construct_and_verify(real_sampling_class, new_body["sampling_params"], API.VOCAB_SIZE)
        assert normalized["top_k_after_normalization"] == 1 and normalized["sampling_seed"] == 1729


def test_numeric_stream_SSE_full512_native11_timing_and_failures_are_unchanged():
    old = Path(OLD.__file__).read_bytes()
    new = Path(NEW.__file__).read_bytes()
    assert old.count(b'"seed": contract.seed') == 1
    assert new == old.replace(b'"seed": contract.seed', b'"sampling_seed": contract.seed')
    assert NEW.NATIVE_BINDING.__file__ == OLD.NATIVE_BINDING.__file__
    assert API.identity(NEW.NATIVE_BINDING.__file__)["sha256"] == API.identity(OLD.NATIVE_BINDING.__file__)["sha256"]
    old_ast, new_ast = ast.parse(old), ast.parse(new)
    old_functions = {node.name: ast.dump(node, include_attributes=False) for node in old_ast.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    new_functions = {node.name: ast.dump(node, include_attributes=False) for node in new_ast.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}
    assert set(old_functions) == set(new_functions)
    assert {name for name in old_functions if old_functions[name] != new_functions[name]} == {"expected_body"}


def test_entry_new_sampling_body_reaches_real_native_payload_and_API(tmp_path, real_sampling_class, actual_prompts):
    args = SimpleNamespace(backend="sglang", dataset_name="frozen-ids", dataset_path=str(INPUT), frozen_ids_sha256=INPUT_SHA, num_prompts=14, max_concurrency=14, random_input_len=16384, random_output_len=512, random_range_ratio=1, request_rate=float("inf"), tokenize_prompt=True, disable_stream=False, disable_ignore_eos=False, fake_prefill=False, output_file=str(tmp_path / "new-native.jsonl"), extra_request_body="{}")
    options = SimpleNamespace(xm_input_json=INPUT, xm_input_sha256=INPUT_SHA)
    adapted = ENTRY.validate_native_args(args, options, NEW.Contract(14))
    params = json.loads(adapted.extra_request_body)["sampling_params"]
    assert params == API.expected_sampling_params(NEW.Contract(14))
    assert adapted.seed == 1729 and adapted.warmup_requests == 0 and adapted.return_logprob is True
    assert adapted.output_details is True and adapted.logprob_start_len == -1
    body = native_payload_from_actual_source(actual_prompts[0], params)
    assert body == NEW.expected_body(actual_prompts[0], NEW.Contract(14))
    assert API.construct_and_verify(real_sampling_class, params, API.VOCAB_SIZE)["sampling_seed"] == 1729


@pytest.mark.parametrize("bad", [None, 1728, True, "1729"])
def test_wrong_request_seed_is_rejected_before_API(bad, real_sampling_class):
    params = API.expected_sampling_params(NEW.Contract(14))
    params["sampling_seed"] = bad
    with pytest.raises(ValueError):
        API.construct_and_verify(real_sampling_class, params, API.VOCAB_SIZE)


@pytest.mark.parametrize("bad", [None, 1728, True, "1729"])
def test_actual_server_global_seed_must_remain1729(bad):
    with pytest.raises(ValueError):
        API.check_actual_server_seed({"random_seed": bad})


def test_actual_server_global_seed1729_is_kept():
    assert API.check_actual_server_seed({"random_seed": 1729}) == {"random_seed": 1729, "source": "actual_native_server_info"}


def test_api_source_tampering_is_rejected_without_fake_API(tmp_path):
    (tmp_path / ".mpu-source.json").write_text(json.dumps(API.MARKER))
    target = tmp_path / API.SAMPLING_RELATIVE
    target.parent.mkdir(parents=True)
    target.write_bytes((SOURCE / API.SAMPLING_RELATIVE).read_bytes() + b"\n# modified\n")
    with pytest.raises(ValueError, match="source changed"):
        API.load_sampling_class(tmp_path)


def test_model_config_tampering_is_rejected(tmp_path):
    path = tmp_path / "config.json"
    value = json.loads(MODEL_CONFIG.read_text())
    value["vocab_size"] += 1
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="config changed"):
        API.probe(SOURCE, path, API.expected_sampling_params(NEW.Contract(14)))
