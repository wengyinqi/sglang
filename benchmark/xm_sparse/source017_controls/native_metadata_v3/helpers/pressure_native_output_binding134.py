"""Explicit native configuration Infinity seam; all original029 details stay strict.

Only the original benchmark's top-level request_rate: Infinity may encode the
explicit --request-rate inf finite burst. Original JSONL bytes are never edited.
NaN, -Infinity, overflow and any nonfinite measurement are rejected.
"""

import hashlib
import json
import math
from pathlib import Path

import pressure_native_output_binding029 as BASE


BENCH_SHA = BASE.BENCH_SHA
BENCH_BYTES = 94056
DETAIL_FIELDS = BASE.DETAIL_FIELDS
TIMING_CONTRACT = BASE.TIMING_CONTRACT
MAX_OUTPUT_BYTES = BASE.MAX_OUTPUT_BYTES
KIND = "source017_native_pressure_output_details_config_infinity_binding_v2"
STATUS = "passed_unmodified_native_output_details_and_exact_config_infinity_binding"
CONFIG_KINDS = {
    "explicit_source017_sampling_seed_numeric_pressure_instrumentation_v1",
    "explicit_source017_sampling_seed_native_config_rate_infinity_instrumentation_v2",
}
SPECIAL = {
    "json_pointer": "/request_rate", "raw_constant": "Infinity",
    "role": "configuration_only", "native_argv_option": "--request-rate",
    "native_argv_value": "inf",
    "meaning": "Unlimited arrival rate for the explicit finite immediate request burst",
}
MARKER = {
    "source_commit": "3ca21f0089b30e13b254491f2b086f073ad11f10",
    "source_archive_sha256": "0398ab41b5220aa08fc083a3668541483bd967638270cea31e06cd45a9368e84",
    "provenance": "git_archive",
}
require = BASE.require
typed_digest = BASE.typed_digest
identity_bytes = BASE.identity_bytes


class Constant:
    def __init__(self, token):
        self.token = token


def finite_float(token):
    value = float(token)
    require(math.isfinite(value), "Nonfinite JSON numeric overflow")
    return value


def single_flag(argv, flag):
    require(isinstance(argv, list) and argv and all(isinstance(v, str) for v in argv), "Invalid explicit native argv")
    positions = [i for i, v in enumerate(argv) if v == flag]
    require(len(positions) == 1 and positions[0] + 1 < len(argv), "Missing or duplicate explicit native flag: " + flag)
    require(not any(v.startswith(flag + "=") for v in argv), "Mixed explicit native flag spellings")
    return argv[positions[0] + 1]


def strict_configuration(path, *, restored_native_benchmark_path=None):
    path = Path(path)
    raw = path.read_bytes()
    require(0 < len(raw) <= 2 << 20, "Missing or excessive native configuration")
    result = json.loads(raw.decode("utf-8"), parse_constant=BASE._reject_constant,
                        parse_float=finite_float, object_pairs_hook=BASE._unique_object)
    require(isinstance(result, dict) and result.get("kind") in CONFIG_KINDS and result.get("source_marker") == MARKER, "Unreviewed native producer configuration")
    if result["kind"] == "explicit_source017_sampling_seed_native_config_rate_infinity_instrumentation_v2":
        expected_tool = result.get("native_output_binding_tool", {})
        tool_raw = Path(__file__).read_bytes()
        require(result.get("native_config_special_value_contract") == SPECIAL and expected_tool.get("bytes") == len(tool_raw) and expected_tool.get("sha256") == hashlib.sha256(tool_raw).hexdigest(), "New native configuration does not bind exact134 metadata contract/tool")
    argv = result.get("native_argv")
    require(single_flag(argv, "--request-rate") == "inf", "Only explicit original --request-rate inf has this metadata representation")
    output_path = single_flag(argv, "--output-file")
    require(output_path and single_flag(argv, "--backend") in ("sglang", "sglang-native") and single_flag(argv, "--dataset-name") == "frozen-ids", "Native producer mode/output differs")
    benchmark = result.get("benchmark")
    require(isinstance(benchmark, dict) and benchmark.get("bytes") == BENCH_BYTES and benchmark.get("sha256") == BENCH_SHA and isinstance(benchmark.get("path"), str), "Original frozen native benchmark identity differs")
    benchmark_path = Path(restored_native_benchmark_path or benchmark["path"])
    bench_raw = benchmark_path.read_bytes()
    require(len(bench_raw) == BENCH_BYTES and hashlib.sha256(bench_raw).hexdigest() == BENCH_SHA, "Original native benchmark bytes changed")
    require(path.read_bytes() == raw and benchmark_path.read_bytes() == bench_raw, "Native configuration/benchmark changed during reading")
    return result, identity_bytes(path, raw)


def parse_native_text(text, argv):
    require(single_flag(argv, "--request-rate") == "inf", "Infinity configuration requires exact explicit original argv")
    result = json.loads(text, parse_constant=Constant, parse_float=finite_float,
                        object_pairs_hook=BASE._unique_object)
    require(isinstance(result, dict), "Native result is not an object")
    specials = []
    def visit(value, pointer):
        if isinstance(value, Constant):
            require(pointer == "/request_rate" and value.token == "Infinity", "Forbidden nonfinite native JSON at " + pointer + ": " + value.token)
            specials.append(dict(SPECIAL))
            return math.inf
        if isinstance(value, dict):
            return {key: visit(item, pointer + "/" + key.replace("~", "~0").replace("/", "~1")) for key, item in value.items()}
        if isinstance(value, list):
            return [visit(item, pointer + "/" + str(i)) for i, item in enumerate(value)]
        if type(value) is float:
            require(math.isfinite(value), "Nonfinite native numeric value at " + pointer)
        return value
    result = visit(result, "")
    require(specials == [SPECIAL], "Only one exact top-level request_rate Infinity is covered")
    return result, specials


def _read_native(path, *, native_argv):
    path = Path(path)
    require(path.is_file() and 0 < path.stat().st_size <= MAX_OUTPUT_BYTES, "Missing or excessive native output JSONL")
    raw = path.read_bytes()
    require(len(raw) <= MAX_OUTPUT_BYTES, "Excessive native output JSONL")
    lines = [line for line in raw.decode("utf-8").splitlines() if line.strip()]
    require(len(lines) == 1, "Native output must contain exactly one result JSONL row")
    output, special = parse_native_text(lines[0], native_argv)
    require(path.read_bytes() == raw, "Native output changed during binding")
    return output, identity_bytes(path, raw), special


def read_native_result(path, *, native_configuration_path,
                       native_output_origin_path=None, restored_native_benchmark_path=None):
    """Read unchanged result for an independent restored-raw reviewer."""
    config, _ = strict_configuration(native_configuration_path, restored_native_benchmark_path=restored_native_benchmark_path)
    require(single_flag(config["native_argv"], "--output-file") == (native_output_origin_path or str(Path(path).resolve())), "Native reader output origin differs from original argv")
    output, result_identity, _ = _read_native(path, native_argv=config["native_argv"])
    return output, result_identity


def bind_native_output(path, requests, *, native_configuration_path,
                       native_output_origin_path=None, restored_native_benchmark_path=None):
    require(isinstance(requests, list) and requests, "Missing captured native request set")
    config, config_id = strict_configuration(native_configuration_path, restored_native_benchmark_path=restored_native_benchmark_path)
    origin = native_output_origin_path or str(Path(path).resolve())
    require(single_flag(config["native_argv"], "--output-file") == origin, "Original native argv output path does not match the explicit raw origin")
    output, native_id, special = _read_native(path, native_argv=config["native_argv"])
    count = len(requests)
    require(single_flag(config["native_argv"], "--num-prompts") == single_flag(config["native_argv"], "--max-concurrency") == str(count), "Original native argv N=C=R differs")
    require(config.get("contract", {}).get("request_slots_R") == count, "Original native configuration request layout differs")
    BASE._check_output(output, count)
    hashes, rids = [], []
    for i, request in enumerate(requests):
        captured, original = BASE._captured_details(request, i), BASE._native_details(output, i)
        require(typed_digest(captured) == typed_digest(original), "Captured native details differ from original JSONL at row " + str(i))
        rids.append(request["request_id"])
        hashes.append(typed_digest(original))
    require(rids == output["request_ids"], "Original native request order differs")
    require(strict_configuration(native_configuration_path, restored_native_benchmark_path=restored_native_benchmark_path)[1] == config_id, "Native producer configuration changed during binding")
    return {
        "schema_version": 2, "kind": KIND, "status": STATUS,
        "native_output": native_id, "native_output_origin_path": origin,
        "native_configuration": config_id,
        "native_argv_typed_sha256": typed_digest(config["native_argv"]),
        "native_benchmark": config["benchmark"],
        "native_benchmark_sha256_expected": BENCH_SHA,
        "config_metadata_special_values": special,
        "request_slots_R": count, "request_ids": list(output["request_ids"]),
        "matched_detail_fields": list(DETAIL_FIELDS),
        "per_request_details_typed_sha256": hashes,
        "scope": "Unmodified native JSONL bytes and original029 typed 11-array details; the sole Infinity token is configuration /request_rate for the exact source-pinned native --request-rate inf argv. All measurements remain finite. Producer/GPU/Graph/owned/numerical/performance acceptance is separate.",
    }


def _binding_output(binding, restored_path=None, *, restored_native_configuration_path=None,
                    restored_native_benchmark_path=None):
    require(isinstance(binding, dict) and type(binding.get("schema_version")) is int and binding.get("schema_version") == 2 and binding.get("kind") == KIND and binding.get("status") == STATUS, "Missing successful explicit native configuration binding")
    require(binding.get("native_benchmark_sha256_expected") == BENCH_SHA and binding.get("matched_detail_fields") == list(DETAIL_FIELDS) and binding.get("config_metadata_special_values") == [SPECIAL], "Native configuration binding schema differs")
    expected = binding.get("native_output")
    expected_config = binding.get("native_configuration")
    for value in (expected, expected_config):
        require(isinstance(value, dict) and type(value.get("bytes")) is int and value["bytes"] > 0 and isinstance(value.get("path"), str) and value["path"] and isinstance(value.get("sha256"), str) and len(value["sha256"]) == 64 and all(c in "0123456789abcdef" for c in value["sha256"]), "Missing original raw/config identity")
    config, config_id = strict_configuration(restored_native_configuration_path or expected_config["path"], restored_native_benchmark_path=restored_native_benchmark_path)
    require(all(config_id[k] == expected_config[k] for k in ("bytes", "sha256")), "Original native producer configuration bytes changed")
    require(typed_digest(config["native_argv"]) == binding.get("native_argv_typed_sha256") and config["benchmark"] == binding.get("native_benchmark") and single_flag(config["native_argv"], "--output-file") == binding.get("native_output_origin_path"), "Original native argv/benchmark/output-origin binding changed")
    output, actual, special = _read_native(restored_path or expected["path"], native_argv=config["native_argv"])
    require(all(actual[k] == expected[k] for k in ("bytes", "sha256")) and special == binding["config_metadata_special_values"], "Original native raw bytes or special-value scope changed")
    count = binding.get("request_slots_R")
    require(single_flag(config["native_argv"], "--num-prompts") == single_flag(config["native_argv"], "--max-concurrency") == str(count) and config.get("contract", {}).get("request_slots_R") == count, "Reopened native N=C=R differs")
    BASE._check_output(output, count)
    require(binding.get("request_ids") == output["request_ids"] and binding.get("per_request_details_typed_sha256") == [typed_digest(BASE._native_details(output, i)) for i in range(count)], "Original native request/RID/detail hashes changed")
    return output, actual


def validate_native_output_binding(capture_result, restored_path=None, *,
                                  restored_native_configuration_path=None,
                                  restored_native_benchmark_path=None):
    require(isinstance(capture_result, dict) and capture_result.get("status") == "passed_complete_capture", "Cannot validate a failed original capture as successful")
    binding = capture_result.get("native_output_binding")
    output, actual = _binding_output(binding, restored_path, restored_native_configuration_path=restored_native_configuration_path, restored_native_benchmark_path=restored_native_benchmark_path)
    requests = capture_result.get("requests")
    require(isinstance(requests, list) and len(requests) == binding["request_slots_R"], "Complete captured native request count differs")
    for i, request in enumerate(requests):
        require(typed_digest(BASE._captured_details(request, i)) == typed_digest(BASE._native_details(output, i)), "Reloaded captured native details differ from original JSONL at row " + str(i))
    return {"status": STATUS, "native_output": actual, "native_configuration": binding["native_configuration"], "request_slots_R": len(requests), "matched_detail_fields": list(DETAIL_FIELDS), "config_metadata_special_values": [dict(SPECIAL)]}


def validate_native_request_binding(captured, binding, restored_path=None, *,
                                   restored_native_configuration_path=None,
                                   restored_native_benchmark_path=None):
    output, actual = _binding_output(binding, restored_path, restored_native_configuration_path=restored_native_configuration_path, restored_native_benchmark_path=restored_native_benchmark_path)
    i = captured.get("input_row_index") if isinstance(captured, dict) else None
    require(type(i) is int and 0 <= i < binding["request_slots_R"], "Invalid captured timing request index")
    require(typed_digest(BASE._captured_details(captured, i)) == typed_digest(BASE._native_details(output, i)), "Captured timing details differ from original native JSONL")
    return {"status": STATUS, "native_output": actual, "input_row_index": i, "request_id": captured["request_id"], "config_metadata_special_values": [dict(SPECIAL)]}
