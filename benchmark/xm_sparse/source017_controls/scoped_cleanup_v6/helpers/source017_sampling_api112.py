"""Real source017 SamplingParams API check for the new numeric client.

The original034 helpers are preserved. Only the request API spelling changes
from invalid ``seed`` to the supported ``sampling_seed`` with value1729.
"""

import copy
import hashlib
import importlib.util
import inspect
import json
from pathlib import Path


MARKER = {
    "source_commit": "3ca21f0089b30e13b254491f2b086f073ad11f10",
    "source_archive_sha256": "0398ab41b5220aa08fc083a3668541483bd967638270cea31e06cd45a9368e84",
    "provenance": "git_archive",
}
SAMPLING_RELATIVE = "python/sglang/srt/sampling/sampling_params.py"
SAMPLING_SHA = "25683a5c2832ed67d4cdae26eeb8c10348cc87089a22dfe34b8b300f189603ae"
MODEL_CONFIG_SHA = "a1ee086a68d0cbfc87316da00ba4b8507bd1292978108e2496201a30a450f438"
VOCAB_SIZE = 151936
SEED = 1729
SEED_SCOPE = {
    "input_dataset_selection_seed": 1729,
    "native_benchmark_seed": 1729,
    "server_global_random_seed": 1729,
    "per_request_sampling_seed": 1729,
    "per_request_API_field": "sampling_seed",
    "invalid_legacy_request_field": "seed",
    "greedy_request_temperature": 0.0,
    "greedy_normalized_top_k": 1,
    "input_order_or_rng_values_changed": False,
    "sampling_algorithm_or_tolerance_changed": False,
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def identity(path):
    path = Path(path)
    raw = path.read_bytes()
    return {"path": str(path), "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def expected_sampling_params(contract):
    require(type(contract.seed) is int and contract.seed == SEED, "Numeric seed must remain1729")
    require(type(contract.output_len) is int and contract.output_len == 512, "Full512 output contract changed")
    return {
        "temperature": 0.0,
        "max_new_tokens": contract.output_len,
        "ignore_eos": True,
        "sampling_seed": contract.seed,
    }


def load_sampling_class(source_root):
    root = Path(source_root)
    require(json.loads((root / ".mpu-source.json").read_text()) == MARKER, "Actual source017 marker changed")
    path = root / SAMPLING_RELATIVE
    require(identity(path)["sha256"] == SAMPLING_SHA, "Actual source017 SamplingParams source changed")
    spec = importlib.util.spec_from_file_location("source017_real_sampling_api112", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    signature = inspect.signature(module.SamplingParams)
    require(
        "sampling_seed" in signature.parameters and "seed" not in signature.parameters
        and not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()),
        "Actual SamplingParams API no longer has the reviewed explicit signature",
    )
    return module.SamplingParams, path, signature


def construct_and_verify(sampling_class, sampling_params, vocab_size):
    """Execute the same constructor, normalization and verifier used by017."""
    require(type(vocab_size) is int and vocab_size == VOCAB_SIZE, "Frozen actual model vocabulary changed")
    require(
        type(sampling_params) is dict
        and sampling_params == {"temperature": 0.0, "max_new_tokens": 512, "ignore_eos": True, "sampling_seed": SEED}
        and type(sampling_params["sampling_seed"]) is int,
        "Exact full512 greedy sampling_seed1729 API body required",
    )
    params = sampling_class(**copy.deepcopy(sampling_params))
    params.normalize(None)
    params.verify(vocab_size)
    require(
        params.sampling_seed == SEED and type(params.sampling_seed) is int
        and params.max_new_tokens == 512 and params.ignore_eos is True
        and params.temperature == 1.0 and params.top_k == 1,
        "Actual source constructor/normalize/verify changed the greedy contract",
    )
    return {
        "sampling_seed": params.sampling_seed,
        "max_new_tokens": params.max_new_tokens,
        "ignore_eos": params.ignore_eos,
        "temperature_after_normalization": params.temperature,
        "top_k_after_normalization": params.top_k,
        "vocab_size_verified": vocab_size,
    }


def probe(source_root, model_config_path, sampling_params):
    model_id = identity(model_config_path)
    require(model_id["sha256"] == MODEL_CONFIG_SHA, "Actual frozen Qwen config changed")
    model = json.loads(Path(model_config_path).read_text())
    require(model.get("vocab_size") == VOCAB_SIZE and model.get("model_type") == "qwen3_moe", "Actual Qwen model API shape changed")
    sampling_class, source_path, signature = load_sampling_class(source_root)
    source_before = identity(source_path)
    normalized = construct_and_verify(sampling_class, sampling_params, model["vocab_size"])
    legacy = copy.deepcopy(sampling_params)
    legacy["seed"] = legacy.pop("sampling_seed")
    legacy_error = None
    try:
        sampling_class(**legacy)
    except TypeError as error:
        legacy_error = str(error)
    require(legacy_error is not None and "unexpected keyword argument 'seed'" in legacy_error, "Original invalidseed API must still fail in actual source017")
    require(identity(source_path) == source_before and identity(model_config_path) == model_id, "Actual API/config source changed during probe")
    return {
        "kind": "source017_sampling_seed_actual_API_probe_v1",
        "status": "passed_actual_source_constructor_normalize_verify_and_legacy_seed_rejection",
        "source_marker": MARKER,
        "sampling_source": source_before,
        "model_config": model_id,
        "actual_sampling_signature_parameters": list(signature.parameters),
        "actual_sampling_params": copy.deepcopy(sampling_params),
        "normalized_greedy": normalized,
        "legacy_seed_actual_TypeError": legacy_error,
        "seed_scope": copy.deepcopy(SEED_SCOPE),
        "helper": identity(__file__),
        "GPU_execution": False,
        "model_execution": False,
        "scope": "Actual frozen source017 stdlib SamplingParams constructor/normalize/verify with actual Qwen vocab151936. No tokenizer/model/GPU inference or performance evidence.",
    }


def check_actual_server_seed(info):
    require(type(info) is dict and type(info.get("random_seed")) is int and info["random_seed"] == SEED, "Actual server global random_seed must remain1729")
    return {"random_seed": info["random_seed"], "source": "actual_native_server_info"}
