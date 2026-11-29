"""Bind captured metrics to the unchanged native benchmark's output JSONL.

This checks byte custody and typed per-request details after native completion.
It does not launch a server or establish the file's producer provenance; the
entrypoint separately pins the frozen native benchmark and its arguments.
"""

import hashlib
import json
import math
from pathlib import Path

BENCH_SHA = "bc9516dae79482b897bf9c0477a14034e9dc7952106d5514f223d0c009f16140"
KIND = "source017_native_pressure_output_details_binding"
STATUS = "passed_unmodified_native_output_details_binding"
MAX_OUTPUT_BYTES = 512 << 20
DETAIL_FIELDS = {
    "input_lens": "prompt_len",
    "output_lens": "output_len",
    "ttfts": "ttft",
    "itls": "itl",
    "generated_texts": "generated_text",
    "errors": "error",
    "request_ids": "request_id",
    "request_latencies": "latency",
    "request_start_monotonic_ns": "start_monotonic_ns",
    "request_completion_monotonic_ns": "completion_monotonic_ns",
    "stream_frames": "stream_frames",
}
TIMING_CONTRACT = {
    "clock": "time.monotonic_ns on benchmark client host",
    "units": "nanoseconds; latency and TTFT arrays are seconds",
    "scope": "HTTP frame receipt with server-reported cumulative token counts",
    "itl_note": "Native ITL divides multi-token frame gaps; it is not strict per-token timing.",
}


def require(value, message):
    if not value:
        raise ValueError(message)


def typed_digest(value):
    """JSON types are significant: true, 1 and 1.0 have different digests."""
    try:
        raw = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    except (TypeError, ValueError) as error:
        raise ValueError("Invalid nonfinite or non-JSON native details") from error
    return hashlib.sha256(raw).hexdigest()


def identity_bytes(path, raw):
    return {
        "path": str(Path(path).resolve()),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _reject_constant(value):
    raise ValueError("Nonfinite native output JSON: " + value)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate native output JSON key")
        result[key] = value
    return result


def _read_native(path):
    path = Path(path)
    require(
        path.is_file() and 0 < path.stat().st_size <= MAX_OUTPUT_BYTES,
        "Missing or excessive native output JSONL",
    )
    raw = path.read_bytes()
    require(len(raw) <= MAX_OUTPUT_BYTES, "Excessive native output JSONL")
    lines = [line for line in raw.decode("utf-8").splitlines() if line.strip()]
    require(len(lines) == 1, "Native output must contain exactly one result JSONL row")
    output = json.loads(
        lines[0], parse_constant=_reject_constant, object_pairs_hook=_unique_object
    )
    require(isinstance(output, dict), "Native result is not an object")
    require(path.read_bytes() == raw, "Native output changed during binding")
    return output, identity_bytes(path, raw)


def _check_output(output, count):
    require(
        type(count) is int and count > 0, "Invalid request count for native binding"
    )
    require(
        type(output.get("completed")) is int and output["completed"] == count,
        "Original native successful request count differs",
    )
    require(
        typed_digest(output.get("stream_timing_contract"))
        == typed_digest(TIMING_CONTRACT),
        "Original native timing contract differs",
    )
    for field in DETAIL_FIELDS:
        values = output.get(field)
        require(
            isinstance(values, list) and len(values) == count,
            "Original native details length differs: " + field,
        )
    rids = output["request_ids"]
    require(
        all(isinstance(rid, str) and rid for rid in rids) and len(set(rids)) == count,
        "Original native RIDs are missing or repeated",
    )
    require(
        all(value == "" and isinstance(value, str) for value in output["errors"]),
        "Original native request contains an error",
    )


def _native_details(output, index):
    return {field: output[field][index] for field in DETAIL_FIELDS}


def _captured_details(record, index):
    require(isinstance(record, dict), "Missing captured native request")
    require(
        type(record.get("input_row_index")) is int
        and record["input_row_index"] == index,
        "Captured native request index/order differs",
    )
    require(
        record.get("eof_seen") is True
        and record.get("capture_error") is None
        and record.get("rejected_frames") == [],
        "Captured request is incomplete or rejected",
    )
    native = record.get("native_request_metrics")
    require(
        isinstance(native, dict)
        and native.get("success") is True
        and native.get("error") == "",
        "Captured original native request failed",
    )
    require(
        isinstance(record.get("request_id"), str)
        and record["request_id"]
        and native.get("request_id") == record["request_id"],
        "Captured native RID binding differs",
    )
    for field in (
        "prompt_len",
        "output_len",
        "start_monotonic_ns",
        "completion_monotonic_ns",
    ):
        value = native.get(field)
        require(
            type(value) is int and value > 0,
            "Invalid positive integer original native field: " + field,
        )
    require(
        native["completion_monotonic_ns"] >= native["start_monotonic_ns"],
        "Original native completion precedes its start",
    )
    for field in ("ttft", "latency"):
        value = native.get(field)
        require(
            type(value) in (int, float) and math.isfinite(value) and value >= 0,
            "Invalid original native latency field",
        )
    require(
        native["latency"] >= native["ttft"], "Original native latency precedes TTFT"
    )
    require(
        isinstance(native.get("itl"), list)
        and all(
            type(value) in (int, float) and math.isfinite(value) and value >= 0
            for value in native["itl"]
        ),
        "Invalid original native ITL array",
    )
    require(
        isinstance(native.get("stream_frames"), list),
        "Missing original native stream frames",
    )
    require(
        isinstance(native.get("generated_text"), str), "Invalid original generated text"
    )
    require(
        all(field in native for field in DETAIL_FIELDS.values()),
        "Incomplete captured original native details",
    )
    return {
        field: native[native_field] for field, native_field in DETAIL_FIELDS.items()
    }


def bind_native_output(path, requests):
    """Create a successful immutable-file witness for exact original details."""
    require(
        isinstance(requests, list) and requests, "Missing captured native request set"
    )
    output, native_identity = _read_native(path)
    count = len(requests)
    _check_output(output, count)
    captured_rids, hashes = [], []
    for index, request in enumerate(requests):
        captured = _captured_details(request, index)
        original = _native_details(output, index)
        require(
            typed_digest(captured) == typed_digest(original),
            "Captured native details differ from original JSONL at row " + str(index),
        )
        captured_rids.append(request["request_id"])
        hashes.append(typed_digest(original))
    require(
        captured_rids == output["request_ids"], "Original native request order differs"
    )
    return {
        "schema_version": 1,
        "kind": KIND,
        "status": STATUS,
        "native_output": native_identity,
        "native_benchmark_sha256_expected": BENCH_SHA,
        "request_slots_R": count,
        "request_ids": list(output["request_ids"]),
        "matched_detail_fields": list(DETAIL_FIELDS),
        "per_request_details_typed_sha256": hashes,
        "scope": "Exactly one hash-bound original native result JSONL row; successful completed/RID/order and 11 per-request details arrays match captured native outputs with JSON types preserved. EOF/capture success are separately required. Source/argument/producer provenance and GPU correctness remain external gates.",
    }


def _binding_output(binding, restored_path=None):
    require(
        isinstance(binding, dict)
        and type(binding.get("schema_version")) is int
        and binding.get("schema_version") == 1
        and binding.get("kind") == KIND
        and binding.get("status") == STATUS,
        "Missing successful original native output binding",
    )
    require(
        binding.get("native_benchmark_sha256_expected") == BENCH_SHA
        and binding.get("matched_detail_fields") == list(DETAIL_FIELDS),
        "Native output binding schema/producer contract differs",
    )
    expected = binding.get("native_output")
    require(
        isinstance(expected, dict)
        and type(expected.get("bytes")) is int
        and expected["bytes"] > 0
        and isinstance(expected.get("path"), str)
        and bool(expected["path"])
        and isinstance(expected.get("sha256"), str)
        and len(expected["sha256"]) == 64
        and all(char in "0123456789abcdef" for char in expected["sha256"]),
        "Missing original native output identity",
    )
    output, actual = _read_native(restored_path or expected["path"])
    require(
        all(actual[key] == expected[key] for key in ("bytes", "sha256")),
        "Original native output bytes/SHA changed",
    )
    count = binding.get("request_slots_R")
    _check_output(output, count)
    require(
        binding.get("request_ids") == output["request_ids"],
        "Original native output RID order changed",
    )
    hashes = [typed_digest(_native_details(output, index)) for index in range(count)]
    require(
        binding.get("per_request_details_typed_sha256") == hashes,
        "Original native per-request binding hashes changed",
    )
    return output, actual


def validate_native_output_binding(capture_result, restored_path=None):
    """Replay the full request/file binding, including a D-disk restored path."""
    require(
        isinstance(capture_result, dict)
        and capture_result.get("status") == "passed_complete_capture",
        "Cannot validate a failed native capture as successful",
    )
    binding = capture_result.get("native_output_binding")
    output, actual = _binding_output(binding, restored_path)
    requests = capture_result.get("requests")
    require(
        isinstance(requests, list) and len(requests) == binding["request_slots_R"],
        "Complete captured native request count differs",
    )
    for index, request in enumerate(requests):
        require(
            typed_digest(_captured_details(request, index))
            == typed_digest(_native_details(output, index)),
            "Reloaded captured native details differ from original JSONL at row "
            + str(index),
        )
    return {
        "status": STATUS,
        "native_output": actual,
        "request_slots_R": len(requests),
        "matched_detail_fields": list(DETAIL_FIELDS),
    }


def validate_native_request_binding(captured, binding, restored_path=None):
    """Require the original file witness before deriving one request's timing."""
    output, actual = _binding_output(binding, restored_path)
    index = captured.get("input_row_index") if isinstance(captured, dict) else None
    require(
        type(index) is int and 0 <= index < binding["request_slots_R"],
        "Invalid captured timing request index",
    )
    require(
        typed_digest(_captured_details(captured, index))
        == typed_digest(_native_details(output, index)),
        "Captured timing details differ from original native JSONL",
    )
    return {
        "status": STATUS,
        "native_output": actual,
        "input_row_index": index,
        "request_id": captured["request_id"],
    }
