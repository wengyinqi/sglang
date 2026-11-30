"""Independent CPU-only review of restored capacity raw evidence, schema v2.

Producer pass labels are prerequisites, never substituted for re-reading raw
inputs, every SSE record, original native output, control/reference rounds,
forward/Graph sidecars and every observed owner inventory. No GPU is launched.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
from collections import Counter
from pathlib import Path, PurePosixPath

import source017_capacity_report_append043 as REPORT

MARKER = {
    "source_commit": REPORT.COMMIT,
    "source_archive_sha256": REPORT.ARCHIVE,
    "provenance": "git_archive",
}
CORE = {"files": 1973, "sha256": REPORT.CORE}
BENCHMARK_CORE = {
    "files": 174,
    "sha256": "3564e58dcd85ffbf8d787f7531442a42559cea5ff87a3c9f1d29d1c6295508d2",
}
INPUT_SHA = "868559735e958776c93e9d9627148581c39084a694748f2015753d8e031091b5"
TOOLS = {
    "pressure_runner_tool": "cf5268fed34aac1613876c836c456cfc9f1fb201db893b50d8d8958bf02f81d3",
    "numeric_capture_tool": "1925a74fcdee8e1beeb2924acbfa04f98788c88ca6191e96151b2837fab5951a",
    "numeric_entrypoint_tool": "27ff62891614c0da0321854c4374dc8f7ecdd950bc49d8f3570de49b1c7d686e",
    "native_binding_tool": "2a0b583257b0b7518e629180b218b3b19dba73f98cace6af95d9ad75afb717f3",
    "Graph_observer_tool": "39242b18e373a3efee7bf19d68ad78df17e08932a95df607e2137ff636b28956",
    "owned_teardown_tool": "a78b85a9a5abdf40a1570c7be3269df706c99fe4b228adcc50810cb89c2916fc",
    "original_control_tool": "aba39e3e61f561c3f4d178c86f07411d9c6c463dca451b3124ffcc431c9c108d",
    "original_native_control_tool": "e481f89f00b2deabec27b99da811099365ee4de72abef770c2eae5a4259358bd",
    "original_QKV_control_tool": "5380992c0ae3ddcfb807bbdb3948a661779303b028d79e1862caa1d8e4f6f4fc",
    "QKV_capture_tool": "da05ab3ff7d372a067706de8ec391e0b90f6251f5251a8d4a1eb9dc7db9631bf",
    "QKV_bootstrap_tool": "d50aeffad66eb71e52a597882827631d1f74b5f242e0e7eb8283cc7816a05bee",
}
PRESSURE_RAM_MINIMUM = 77315702784 + 14 * 266 * 98304 + (12 << 30)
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
REQUIRED_NAMES = {
    *TOOLS,
    "review_tool",
    "input_dataset",
    "Graph_observer_identity",
    "original_control",
    "QKV_suite",
    "QKV_capture_config",
    "QKV_capture_ledger",
    "QKV_bootstrap_identity",
    "raw_point",
    "plan",
    "root_authorization",
    "execution_terminal",
    "calibration",
    "reference",
    "stage",
    "server_info",
    "client_terminal",
    "numeric_capture",
    "before_HTTP",
    "native_output",
    "native_trace",
    "Graph_sidecar",
    "numeric_external_config",
    "actual_stream_mode",
    "owned_startproof",
    "owned_teardown",
    "owned_teardown_observations",
    "pressure_runner_freeze",
    "pressure_runner_Linux_CPU_custody",
    "numeric_freeze",
    "numeric_Linux_CPU_custody",
}
ARMS = {
    "baseline": (False, False, "none"),
    "fused": (True, False, "none"),
    "combined": (True, True, "lookahead"),
}
BUDGET = 8 * 2**30
UNKNOWN_MEMORY = {
    key: None
    for key in (
        "active_prefill_peak",
        "stable_decode_peak",
        "weights",
        "private_Graph_pools",
        "temporary_workspace_peak",
        "NVML_peak",
    )
}
DTYPE_BYTES = {
    "torch.bool": 1,
    "torch.uint8": 1,
    "torch.uint16": 2,
    "torch.uint32": 4,
    "torch.uint64": 8,
    "torch.int8": 1,
    "torch.int16": 2,
    "torch.bfloat16": 2,
    "torch.float16": 2,
    "torch.int32": 4,
    "torch.float32": 4,
    "torch.int64": 8,
    "torch.float64": 8,
}


def require(value, message):
    if not value:
        raise ValueError(message)


def validate_request_shape(request, *, cpu_fixture=False):
    require(
        isinstance(request, dict)
        and request.get("kind") == "source017_capacity_raw_review_request_v2",
        "Use v2 raw review request",
    )
    require(
        cpu_fixture or request.get("synthetic_CPU_fixture") is not True,
        "Synthetic request cannot become measured results",
    )
    require(
        cpu_fixture or request.get("GPU_model_measurement") is True,
        "Formal request must identify restored real model measurement scope",
    )
    require(
        set(request)
        <= {
            "kind",
            "GPU_model_measurement",
            "synthetic_CPU_fixture",
            "request_slots_R",
            "source_tree",
            "artifact_bindings",
            "control_groups",
            "reference_raw_round",
        }
        and isinstance(request.get("source_tree"), str)
        and re.match(r"^[dD]:[\\/]", request["source_tree"])
        and (
            "synthetic_CPU_fixture" not in request
            or type(request["synthetic_CPU_fixture"]) is bool
        ),
        "Request fields or explicit D source path differ from formal schema",
    )
    require(
        type(request.get("request_slots_R")) is int
        and request["request_slots_R"] == 14,
        "Current frozen pressure protocol requires exact R14",
    )
    bindings = request.get("artifact_bindings")
    require(
        isinstance(bindings, list)
        and all(
            isinstance(row, dict) and isinstance(row.get("name"), str)
            for row in bindings
        ),
        "Missing explicit raw bindings",
    )
    names = [row["name"] for row in bindings]
    require(
        len(names) == len(set(names)) and REQUIRED_NAMES <= set(names),
        "Incomplete/duplicate required raw logical names",
    )
    for row in bindings:
        require(
            set(row)
            <= {
                "name",
                "role",
                "path",
                "bytes",
                "sha256",
                "origin_path",
                "origin_aliases",
            }
            and isinstance(row.get("name"), str)
            and row["name"]
            and row.get("role") in REPORT.ROLES
            and isinstance(row.get("path"), str)
            and re.match(r"^[dD]:[\\/]", row["path"])
            and type(row.get("bytes")) is int
            and row["bytes"] >= 1
            and isinstance(row.get("sha256"), str)
            and re.fullmatch(r"[0-9a-f]{64}", row["sha256"])
            and isinstance(row.get("origin_path"), str)
            and row["origin_path"]
            and isinstance(row.get("origin_aliases", []), list)
            and all(
                isinstance(alias, str) and alias
                for alias in row.get("origin_aliases", [])
            )
            and len(set(row.get("origin_aliases", [])))
            == len(row.get("origin_aliases", [])),
            "Raw artifact binding fields differ from formal schema",
        )
    groups = request.get("control_groups")
    require(
        isinstance(groups, list)
        and len(groups) == 6
        and all(
            isinstance(group, dict)
            and type(group.get("eager")) is bool
            and group.get("arm") in ARMS
            for group in groups
        )
        and {(group["arm"], group["eager"]) for group in groups}
        == {(arm, eager) for arm in ARMS for eager in (True, False)},
        "Original six arm/eager-Graph groups required",
    )
    for group in groups:
        require(
            set(group)
            == {
                "arm",
                "eager",
                "group_id",
                "native_manifest",
                "server_info",
                "native_trace",
                "Graph_sidecar",
                "lifecycle_baseline",
                "lifecycle_artifacts",
                "rounds",
            }
            and isinstance(group.get("group_id"), str)
            and group["group_id"],
            "Control group ID missing",
        )
        for key in (
            "native_manifest",
            "server_info",
            "native_trace",
            "Graph_sidecar",
            "lifecycle_baseline",
        ):
            require(
                isinstance(group.get(key), str) and group[key] in names,
                "Control group raw identity missing: " + key,
            )
        artifacts = group.get("lifecycle_artifacts")
        require(
            isinstance(artifacts, list)
            and len(artifacts) >= 3
            and len(artifacts) == len(set(artifacts))
            and all(isinstance(name, str) and name in names for name in artifacts),
            "Missing original lifecycle raw artifact bindings",
        )
        rounds = group.get("rounds")
        require(
            isinstance(rounds, list)
            and len(rounds) == 3
            and all(
                isinstance(round_item, dict)
                and set(round_item) == {"raw_round", "before_HTTP", "response_binding"}
                and all(
                    isinstance(value, str) and value in names
                    for value in round_item.values()
                )
                for round_item in rounds
            ),
            "All three actual long/short/reuse raw rounds and beforeHTTP bindings required",
        )
    require(
        isinstance(request.get("reference_raw_round"), str)
        and request["reference_raw_round"] in names,
        "Original baseline Graph round0 logical identity required",
    )


def integer(value, label, minimum=0):
    require(type(value) is int and value >= minimum, "Invalid integer " + label)
    return value


def number(value, label, minimum=0):
    require(
        type(value) in (int, float) and math.isfinite(value) and value >= minimum,
        "Invalid finite number " + label,
    )
    return value


def typed_digest(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def input_digest(value):
    return hashlib.sha256(
        json.dumps(
            value, separators=(",", ":"), ensure_ascii=False, allow_nan=False
        ).encode()
    ).hexdigest()


def identity(path):
    path = Path(path).resolve(strict=True)
    raw = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def _no_constant(value):
    raise ValueError("Nonfinite raw JSON constant " + value)


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, "Duplicate raw JSON key")
        result[key] = value
    return result


def decode_json(raw):
    return json.loads(
        raw, parse_constant=_no_constant, object_pairs_hook=_unique_object
    )


class RawReader:
    """Resolve explicit origin-to-D mappings without editing any raw JSON."""

    def __init__(self, request, *, cpu_fixture=False):
        self.records, self.aliases, self.raw = {}, {}, {}
        self.cpu_fixture = cpu_fixture
        bindings = request.get("artifact_bindings")
        require(
            isinstance(bindings, list) and bindings,
            "Missing restored raw artifact bindings",
        )
        for row in bindings:
            require(
                isinstance(row, dict)
                and isinstance(row.get("name"), str)
                and row["name"] not in self.records,
                "Invalid/duplicate artifact logical name",
            )
            path = Path(row.get("path", ""))
            require(
                path.is_absolute() and (cpu_fixture or path.drive.lower() == "d:"),
                "Real restored evidence must stay on D:",
            )
            actual = identity(path)
            require(
                type(row.get("bytes")) is int
                and all(
                    actual[key] == row.get(key) for key in ("path", "bytes", "sha256")
                ),
                "Restored artifact bytes/SHA changed: " + row["name"],
            )
            require(row.get("role") in REPORT.ROLES, "Unknown report artifact role")
            self.records[row["name"]] = {**actual, "role": row["role"]}
            self.raw[row["name"]] = path.read_bytes()
            for alias in (row["name"], row.get("origin_path"), str(path)):
                if alias is None:
                    continue
                require(isinstance(alias, str) and alias, "Invalid raw origin alias")
                previous = self.aliases.get(alias)
                require(
                    previous is None
                    or self.records[previous]["sha256"] == actual["sha256"],
                    "Ambiguous origin-to-restored mapping",
                )
                self.aliases[alias] = row["name"]
            for alias in row.get("origin_aliases", []):
                require(
                    isinstance(alias, str) and alias, "Invalid additional origin alias"
                )
                previous = self.aliases.get(alias)
                require(
                    previous is None
                    or self.records[previous]["sha256"] == actual["sha256"],
                    "Ambiguous additional origin mapping",
                )
                self.aliases[alias] = row["name"]

    def name(self, value):
        key = value.get("path") if isinstance(value, dict) else value
        require(
            isinstance(key, str) and key in self.aliases,
            "Missing explicit restored binding for " + str(key),
        )
        name = self.aliases[key]
        if isinstance(value, dict):
            require(
                type(value.get("bytes")) is int
                and all(
                    self.records[name][field] == value.get(field)
                    for field in ("bytes", "sha256")
                ),
                "Embedded raw identity differs from restored bytes",
            )
        return name

    def path(self, value):
        return Path(self.records[self.name(value)]["path"])

    def record(self, value):
        return self.records[self.name(value)]

    def json(self, value):
        data = decode_json(self.raw[self.name(value)].decode("utf-8"))
        require(isinstance(data, dict), "Raw JSON document must be an object")
        require(
            self.cpu_fixture or data.get("synthetic_CPU_fixture") is not True,
            "Synthetic fixture cannot become measured raw evidence",
        )
        return data

    def rows(self, value):
        rows = [
            decode_json(line)
            for line in self.raw[self.name(value)].decode("utf-8").splitlines()
            if line.strip()
        ]
        require(
            rows and all(isinstance(row, dict) for row in rows),
            "Missing raw JSONL objects",
        )
        require(
            self.cpu_fixture
            or all(row.get("synthetic_CPU_fixture") is not True for row in rows),
            "Synthetic trace cannot become measured evidence",
        )
        return rows

    def unchanged(self):
        require(
            all(
                identity(row["path"])
                == {key: row[key] for key in ("path", "bytes", "sha256")}
                for row in self.records.values()
            ),
            "Raw evidence changed while independently reviewing",
        )


def validate_inputs(prompts, R, *, lengths=None, require_unique=True):
    require(
        isinstance(prompts, list) and len(prompts) == R,
        "Incomplete first-R actual inputs",
    )
    lengths = [16384] * R if lengths is None else lengths
    require(
        isinstance(lengths, list)
        and len(lengths) == R
        and all(type(n) is int and n > 0 for n in lengths),
        "Invalid expected input length map",
    )
    require(
        all(
            isinstance(prompt, list)
            and len(prompt) == expected
            and all(type(token) is int and token >= 0 for token in prompt)
            for prompt, expected in zip(prompts, lengths)
        ),
        "Invalid complete expected input IDs",
    )
    require(
        not require_unique or len({input_digest(prompt) for prompt in prompts}) == R,
        "Repeated first-R input rows",
    )


def expected_HTTP_payload(prompt):
    return {
        "input_ids": prompt,
        "sampling_params": {
            "temperature": 0.0,
            "max_new_tokens": 512,
            "ignore_eos": True,
            "seed": 1729,
        },
        "stream": True,
        "lora_path": None,
        "return_logprob": True,
        "return_routed_experts": False,
        "logprob_start_len": -1,
    }


def raw_numeric(output, *, count=512, prompt_len=16384, final=True):
    require(
        isinstance(output, dict) and "error" not in output, "Failed raw model response"
    )
    meta = output.get("meta_info")
    require(isinstance(meta, dict), "Missing raw numeric metadata")
    rid = meta.get("id")
    require(isinstance(rid, str) and rid, "Missing raw model request ID")
    require(
        type(meta.get("prompt_tokens")) is int and meta["prompt_tokens"] == prompt_len,
        "Raw prompt accounting differs",
    )
    require(
        type(meta.get("completion_tokens")) is int
        and meta["completion_tokens"] == count,
        "Raw completion accounting differs",
    )
    ids, pairs = output.get("output_ids"), meta.get("output_token_logprobs")
    require(
        isinstance(ids, list)
        and isinstance(pairs, list)
        and len(ids) == len(pairs) == count,
        "Missing full cumulative IDs/logprobs",
    )
    values = []
    for token, pair in zip(ids, pairs):
        require(
            type(token) is int
            and token >= 0
            and isinstance(pair, (list, tuple))
            and len(pair) >= 2
            and type(pair[1]) is int
            and pair[1] == token,
            "Raw ID/LP token binding differs",
        )
        value = pair[0]
        require(
            type(value) in (int, float) and math.isfinite(value) and value <= 0,
            "Invalid finite selected-token LP",
        )
        values.append(float(value))
    reason = meta.get("finish_reason")
    if final:
        require(
            isinstance(reason, dict)
            and reason.get("type") == "length"
            and type(reason.get("length")) is int
            and reason["length"] == count == 512,
            "Missing full512 length finish",
        )
    elif reason is not None:
        require(
            isinstance(reason, dict)
            and reason.get("type") == "length"
            and type(reason.get("length")) is int
            and reason["length"] == count == 512,
            "Invalid intermediate finish",
        )
    return rid, list(ids), values


def review_SSE_record(record, expected_prompt, index, R):
    """Independent full raw-string replay; no producer-normalized row trusted."""
    require(
        isinstance(record, dict)
        and type(record.get("input_row_index")) is int
        and record["input_row_index"] == index,
        "Wrong request input ordinal",
    )
    require(
        record.get("input_ids_sha256") == input_digest(expected_prompt),
        "Actual input hash differs",
    )
    require(
        record.get("capture_error") is None
        and record.get("rejected_frames") == []
        and record.get("eof_seen") is True,
        "Incomplete/rejected raw HTTP capture",
    )
    response = record.get("HTTP_response")
    require(
        isinstance(response, dict)
        and type(response.get("status")) is int
        and response["status"] == 200
        and record.get("HTTP_error_body") is None,
        "Raw HTTP request was not a successful200 stream",
    )
    frames = record.get("frames")
    require(isinstance(frames, list) and frames, "No raw SSE frames")
    rid, ids, lp, done, finish, previous = None, [], [], False, None, None
    positive, normalized = [], []
    for frame in frames:
        when = integer(frame.get("received_monotonic_ns"), "raw frame clock", 1)
        require(previous is None or when >= previous, "Raw SSE clock reordered")
        previous = when
        raw = frame.get("raw_sse_utf8")
        require(
            isinstance(raw, str) and not done, "Missing raw SSE or frame after DONE"
        )
        if raw == "[DONE]":
            done = True
            expected = {
                "type": "done",
                "received_monotonic_ns": when,
                "raw_sse_utf8": raw,
            }
        else:
            data = decode_json(raw)
            meta = data.get("meta_info", {}) if isinstance(data, dict) else {}
            count = integer(meta.get("completion_tokens"), "raw completion count")
            require(
                len(ids) <= count <= 512,
                "Raw cumulative completion decreased/exceeded O512",
            )
            current_rid, current_ids, current_lp = raw_numeric(
                data, count=count, final=False
            )
            require(
                rid in (None, current_rid)
                and current_ids[: len(ids)] == ids
                and current_lp[: len(lp)] == lp,
                "Raw RID or cumulative numeric prefix changed",
            )
            new = count - len(ids)
            reason = meta.get("finish_reason")
            if reason is not None:
                require(finish in (None, reason), "Raw finish changed")
                finish = reason
            expected = {
                "type": "numeric_sse",
                "received_monotonic_ns": when,
                "request_id": current_rid,
                "cumulative_completion_tokens": count,
                "new_tokens": new,
                "cumulative_output_ids": current_ids,
                "cumulative_output_logprobs": current_lp,
                "finish_reason": reason,
                "raw_sse_utf8": raw,
            }
            if new:
                positive.append((new, when))
            rid, ids, lp = current_rid, current_ids, current_lp
        require(
            typed_digest(frame) == typed_digest(expected),
            "Producer-normalized SSE differs from original raw string",
        )
        normalized.append(expected)
    require(
        len(ids) == len(lp) == 512 and finish is not None,
        "Raw stream did not complete full512 numeric output",
    )
    require(
        record.get("done_seen") is done
        and record.get("request_id") == rid
        and typed_digest(record.get("output_ids")) == typed_digest(ids)
        and typed_digest(record.get("output_logprobs")) == typed_digest(lp)
        and typed_digest(record.get("finish_reason")) == typed_digest(finish),
        "Persisted final output differs from complete raw replay",
    )
    native = record.get("native_request_metrics")
    require(
        isinstance(native, dict)
        and native.get("success") is True
        and native.get("request_id") == rid,
        "Native result did not succeed for raw RID",
    )
    require(
        type(native.get("prompt_len")) is int
        and native["prompt_len"] == 16384
        and type(native.get("output_len")) is int
        and native["output_len"] == 512
        and native.get("error") == "",
        "Original native full input/output/error accounting differs",
    )
    number(native.get("ttft"), "original native TTFT")
    number(native.get("latency"), "original native latency")
    require(
        native["latency"] >= native["ttft"], "Original native latency precedes TTFT"
    )
    start = integer(native.get("start_monotonic_ns"), "native start", 1)
    end = integer(native.get("completion_monotonic_ns"), "native end", 1)
    post = integer(record.get("post_started_monotonic_ns"), "POST start", 1)
    closed = integer(record.get("HTTP_closed_monotonic_ns"), "HTTP close", 1)
    require(
        start
        <= post
        <= frames[0]["received_monotonic_ns"]
        <= frames[-1]["received_monotonic_ns"]
        <= end
        <= closed,
        "Raw/native/client clock domain binding failed",
    )
    data_frames = [frame for frame in normalized if frame["type"] == "numeric_sse"]
    native_frames = native.get("stream_frames")
    require(
        isinstance(native_frames, list) and len(native_frames) == len(data_frames),
        "Native/raw SSE frame counts differ",
    )
    previous_native = None
    for original, raw in zip(native_frames, data_frames):
        require(
            type(original.get("cumulative_completion_tokens")) is int
            and type(original.get("new_tokens")) is int
            and original["cumulative_completion_tokens"]
            == raw["cumulative_completion_tokens"]
            and original["new_tokens"] == raw["new_tokens"]
            and typed_digest(original.get("finish_reason"))
            == typed_digest(raw["finish_reason"]),
            "Original native/raw frame token counts or finish differ",
        )
        when = integer(original.get("received_monotonic_ns"), "native frame arrival", 1)
        require(
            raw["received_monotonic_ns"] <= when <= end
            and (previous_native is None or when >= previous_native),
            "Original native/raw frame clocks differ",
        )
        previous_native = when
    itls = native.get("itl")
    require(
        isinstance(itls, list)
        and len(itls) == 511
        and all(
            type(value) in (int, float) and math.isfinite(value) and value >= 0
            for value in itls
        ),
        "Original native ITL is incomplete/nonfinite",
    )
    require(
        len(positive) == 512 and all(count == 1 for count, _ in positive),
        "Full strict singleton HTTP TBT unavailable; coalesced point cannot enter this report contract",
    )
    gaps = [(b[1] - a[1]) / 1e6 for a, b in zip(positive, positive[1:])]
    require(
        len(gaps) == 511 and all(value >= 0 for value in gaps),
        "Incomplete strict HTTP token gaps",
    )
    return {
        "request_id": rid,
        "ids": ids,
        "logprobs": lp,
        "strict_HTTP_TBT_ms": gaps,
        "first_token_monotonic_ns": positive[0][1],
        "last_token_monotonic_ns": positive[-1][1],
        "native_start_monotonic_ns": start,
        "HTTP_closed_monotonic_ns": closed,
        "HTTP_started_monotonic_ns": post,
        "HTTP_TTFT_ms": (positive[0][1] - post) / 1e6,
        "HTTP_completion_TPOT_ms": (closed - positive[0][1]) / 1e6 / 511,
    }


def review_trace(
    rows,
    request_ids,
    *,
    cohort=False,
    rounds=None,
    prompt_lengths=None,
    extra_request_ids=None,
):
    require(
        rows
        and rows[0].get("type") == "session"
        and rows[-1].get("type") == "idle_flush",
        "Missing native session/final idle",
    )
    require(
        sum(row.get("type") == "session" for row in rows) == 1
        and all(
            row.get("type") in ("session", "forward", "capacity", "idle_flush")
            for row in rows
        ),
        "Repeated session or unknown native row",
    )
    session = rows[0]
    require(
        all(
            type(session.get(key)) is int and session[key] == 1
            for key in ("tp_size", "dp_size", "pp_size")
        )
        and session.get("disaggregation_mode") == "null",
        "Require one compute NoPD session",
    )
    require(
        session.get("disable_radix_cache") is True
        and session.get("disable_overlap_schedule") is True
        and session.get("speculative_algorithm") is None
        and session.get("enable_mixed_chunk") is False
        and session.get("enable_two_batch_overlap") is False,
        "Unknown scheduling/cache/speculative path",
    )
    R = len(request_ids)
    require(R and len(set(request_ids)) == R, "Incomplete unique request membership")
    prompt_lengths = (
        dict.fromkeys(request_ids, 16384) if prompt_lengths is None else prompt_lengths
    )
    require(
        set(prompt_lengths) == set(request_ids)
        and all(type(n) is int and n > 0 for n in prompt_lengths.values()),
        "Incomplete actual prompt length map",
    )
    extra_request_ids = [] if extra_request_ids is None else extra_request_ids
    require(
        isinstance(extra_request_ids, list)
        and len(extra_request_ids) == len(set(extra_request_ids))
        and all(isinstance(rid, str) and rid for rid in extra_request_ids)
        and not set(extra_request_ids).intersection(request_ids),
        "Unbound/repeated auxiliary RID",
    )
    all_ids = set(request_ids) | set(extra_request_ids)
    forwards = [row for row in rows if row["type"] == "forward"]
    require(
        forwards
        and all(type(row.get("sequence")) is int for row in forwards)
        and [row["sequence"] for row in forwards] == list(range(len(forwards))),
        "Native forward sequence incomplete/reordered",
    )
    require(
        type(rows[-1].get("last_sequence")) is int
        and rows[-1]["last_sequence"] == len(forwards) - 1,
        "Missing final native sequence boundary",
    )
    prefill, decode = dict.fromkeys(request_ids, 0), dict.fromkeys(request_ids, 0)
    histogram, decode_sequences = Counter(), []
    prefill_seconds, decode_seconds = 0.0, 0.0
    memberships = (
        [set(group) for group in rounds] if rounds is not None else [set(request_ids)]
    )
    previous_launch = None
    for row in forwards:
        ids = row.get("request_ids")
        require(
            isinstance(ids, list)
            and ids
            and len(ids) == len(set(ids))
            and set(ids) <= all_ids
            and row.get("success") is True,
            "Foreign/repeated/failed actual forward",
        )
        launch = integer(row.get("launch_monotonic_ns"), "actual forward launch", 1)
        require(
            previous_launch is None or launch >= previous_launch,
            "Native launch clocks reordered",
        )
        previous_launch = launch
        seconds = number(row.get("cuda_seconds"), "actual forward CUDA seconds")
        mode = row.get("forward_mode")
        require(mode in ("extend", "decode"), "Unknown global native forward mode")
        selected = set(ids).intersection(request_ids)
        require(
            not selected or set(ids) <= set(request_ids),
            "Mixed measured/auxiliary forward membership",
        )
        if not selected:
            # Every auxiliary forward still joins the complete sequence/Graph ledger.
            # Its warmup/lifecycle fixture is separately bound by the control caller.
            continue
        if mode == "extend":
            chunks = row.get("extend_lens")
            require(
                len(ids) == 1
                and isinstance(chunks, list)
                and len(chunks) == 1
                and type(chunks[0]) is int
                and 0 < chunks[0] <= 4096,
                "Prefill must be actual one-request <=4096 chunk",
            )
            for rid, count in zip(ids, chunks):
                require(decode[rid] == 0, "Prefill resumed after decode")
                prefill[rid] += count
                require(
                    prefill[rid] <= prompt_lengths[rid],
                    "Actual request prefill exceeded its saved input",
                )
            prefill_seconds += seconds
        elif mode == "decode":
            require(
                row.get("extend_lens") is None
                and all(prefill[rid] == prompt_lengths[rid] for rid in ids),
                "Decode before complete prefill or unexpected extend counts",
            )
            if cohort:
                matched = [group for group in memberships if set(ids) == group]
                require(
                    len(matched) == 1
                    and all(prefill[rid] == prompt_lengths[rid] for rid in matched[0])
                    and len({decode[rid] for rid in ids}) == 1,
                    "Original control is not a full ordinal-aligned cohort",
                )
            for rid in ids:
                decode[rid] += 1
                require(decode[rid] <= 511, "Extra decode request ordinal")
            histogram[str(len(ids))] += 1
            decode_sequences.append(row["sequence"])
            decode_seconds += seconds
        else:
            raise ValueError("Unknown native forward mode")
    require(
        prefill == prompt_lengths and decode == dict.fromkeys(request_ids, 511),
        "Incomplete per-RID saved-input prefill/O512 decode ordinals",
    )
    return {
        "decode_forward_count": len(decode_sequences),
        "decode_request_occurrences": sum(decode.values()),
        "actual_batch_histogram": dict(
            sorted(histogram.items(), key=lambda item: int(item[0]))
        ),
        "decode_sequences": decode_sequences,
        "prefill_cuda_seconds": prefill_seconds,
        "decode_cuda_seconds": decode_seconds,
        "auxiliary_request_ids": extra_request_ids,
        "actual_prompt_lengths": prompt_lengths,
    }


def review_Graph(
    native, graph, observer_identity, *, R, requested_Graph, decode_sequences
):
    require(
        graph
        and graph[0].get("type") == "graph_observer_session"
        and graph[-1].get("type") == "graph_observer_idle_flush",
        "Missing actual Graph observer session/final idle",
    )
    require(
        typed_digest(graph[0].get("observer")) == typed_digest(observer_identity),
        "Actual Graph observer/source bytes identity differs",
    )
    require(
        sum(row.get("type") == "graph_observer_session" for row in graph) == 1
        and all(
            row.get("type")
            in (
                "graph_observer_session",
                "forward_graph_outcome",
                "graph_observer_idle_flush",
            )
            for row in graph
        ),
        "Repeated/unknown actual Graph rows",
    )
    forwards = [row for row in native if row.get("type") == "forward"]
    outcomes = [row for row in graph if row.get("type") == "forward_graph_outcome"]
    require(
        len(outcomes) == len(forwards)
        and all(type(row.get("sequence")) is int for row in outcomes)
        and [row["sequence"] for row in outcomes] == list(range(len(forwards))),
        "Actual Graph/native sequence coverage differs",
    )
    require(
        type(graph[-1].get("last_sequence")) is int
        and graph[-1]["last_sequence"] == len(forwards) - 1,
        "Actual Graph final idle boundary differs",
    )
    grouped = Counter()
    for n, g in zip(forwards, outcomes):
        require(
            n["request_ids"] == g.get("request_ids")
            and n["forward_mode"] == g.get("forward_mode")
            and g.get("success") is True,
            "Actual Graph RID/mode/success join failed",
        )
        B = len(n["request_ids"])
        require(
            type(g.get("actual_batch_size")) is int and g["actual_batch_size"] == B,
            "Actual Graph row B differs",
        )
        calls = g.get("model_runner_calls")
        require(
            isinstance(calls, list) and len(calls) == 1,
            "Require one actual ModelRunner forward per native sequence",
        )
        call = calls[0]
        flag, shape = call.get("can_run_graph"), call.get("cuda_graph_batch")
        require(
            type(call.get("actual_batch_size")) is int
            and call["actual_batch_size"] == B
            and call.get("forward_mode") == n["forward_mode"]
            and type(flag) is bool,
            "Actual returned Graph outcome/B/mode differs",
        )
        require(
            (type(shape) is int and B <= shape <= R) if flag else shape is None,
            "Actual replay shape invalid",
        )
        if n["sequence"] in set(decode_sequences):
            require(
                flag is requested_Graph,
                "Actual measured decode did not run its requested eager/Graph mode",
            )
            grouped[(B, flag, shape)] += 1
    return [
        {
            "actual_B": B,
            "can_run_graph": flag,
            "cuda_graph_batch": shape,
            "forwards": count,
        }
        for (B, flag, shape), count in sorted(
            grouped.items(),
            key=lambda item: (
                item[0][0],
                item[0][1],
                -1 if item[0][2] is None else item[0][2],
            ),
        )
    ]


def owner_inventory(shapes, reported_bytes, category):
    require(isinstance(shapes, dict) and shapes, "Missing actual named owner inventory")
    groups = {}
    for name, tensor in shapes.items():
        require(
            isinstance(name, str) and name and isinstance(tensor, dict),
            "Malformed actual owner",
        )
        group = integer(tensor.get("allocation_group"), "owner allocation group")
        size = integer(tensor.get("storage_bytes"), "actual storage bytes")
        shape, strides, dtype = (
            tensor.get("shape"),
            tensor.get("stride"),
            tensor.get("dtype"),
        )
        require(
            isinstance(shape, list)
            and isinstance(strides, list)
            and len(shape) == len(strides)
            and all(type(v) is int and v >= 0 for v in shape + strides)
            and dtype in DTYPE_BYTES,
            "Malformed actual tensor shape/stride/dtype",
        )
        offset = integer(tensor.get("storage_offset"), "owner storage offset")
        if all(shape):
            maximum = offset + sum(
                (dim - 1) * stride for dim, stride in zip(shape, strides)
            )
            require(
                (maximum + 1) * DTYPE_BYTES[dtype] <= size,
                "Owner view extends beyond its actual storage",
            )
        owner = groups.setdefault(
            group,
            {
                "allocation_group": category + ":" + str(group),
                "category": category,
                "bytes": size,
                "alias_names": [],
            },
        )
        require(owner["bytes"] == size, "Alias allocation storage bytes disagree")
        owner["alias_names"].append(name)
    require(
        integer(reported_bytes, "reported unique inventory bytes")
        == sum(row["bytes"] for row in groups.values()),
        "Reported named total differs from independently deduplicated owners",
    )
    return [row for _, row in sorted(groups.items()) if row["bytes"] > 0]


def review_inventory(capacity, *, arm, R):
    require(
        isinstance(capacity, dict)
        and capacity.get("backing_store") == "cpu"
        and type(capacity.get("requested_capacity_ratio")) in (int, float)
        and capacity["requested_capacity_ratio"] == 8
        and capacity.get("storage_device_ids") == [],
        "Inventory is not CPU-DDR ratio8",
    )
    slots = integer(
        capacity.get("physical_compute_slots"), "actual physical KV slots", 1
    )
    require(
        integer(capacity.get("compute_kv_bytes"), "actual logical compute KV bytes")
        == slots * 98304,
        "Actual Qwen all-layer KV physical shape differs",
    )
    ledger = capacity.get("gpu_memory_ledger")
    require(
        isinstance(ledger, dict) and ledger.get("contract") == "qwen_quest_v1",
        "Missing actual Qwen named-cache inventory",
    )
    shapes = ledger.get("named_compute_shapes")
    cache = owner_inventory(shapes, ledger.get("named_compute_bytes"), "cache")
    expected_kv_names = {
        f"kv.{kind}[{layer}]" for kind in ("k", "v") for layer in range(48)
    }
    require(
        {name for name in shapes if name.startswith(("kv.k[", "kv.v["))}
        == expected_kv_names
        and all(
            shapes[name].get("shape") == [slots + 64, 4, 128]
            and shapes[name].get("dtype") == "torch.bfloat16"
            for name in expected_kv_names
        ),
        "Actual full K/V layers/head/BF16/page padding owners differ",
    )
    kv_groups = {shapes[name]["allocation_group"] for name in expected_kv_names}
    require(
        len(kv_groups) == 96
        and sum(
            owner["bytes"]
            for owner in cache
            if int(owner["allocation_group"].split(":")[1]) in kv_groups
        )
        == integer(
            capacity.get("allocated_compute_kv_bytes"),
            "actual padded allocated compute KV bytes",
        )
        == (slots + 64) * 98304,
        "Actual padded allocated KV inventory bytes differ",
    )
    require(
        shapes.get("fixed.quest.running_k_min", {}).get("shape") == [48, R, 4, 128]
        and shapes.get("fixed.quest.running_k_max", {}).get("shape") == [48, R, 4, 128],
        "Actual Quest rows/layers/head shape differs",
    )
    require(
        all(
            tensor.get("dtype") == "torch.bfloat16"
            for name, tensor in shapes.items()
            if name
            in (
                "fixed.quest.running_k_min",
                "fixed.quest.running_k_max",
                "fixed.quest.page_k_bounds",
                "fixed.quest.bounds_tier.stage_bounds",
            )
        ),
        "Quest adaptation summary storage is not actual BF16",
    )
    if arm == "combined":
        require(
            shapes.get("fixed.quest.bounds_tier.stage_bounds", {}).get("shape")
            == [2, R, 265, 4, 128, 2],
            "Actual two-window offloaded summary shape differs",
        )
        require(
            "fixed.quest.page_k_bounds" not in shapes,
            "Offloaded full summaries unexpectedly resident in named HBM",
        )
    else:
        require(
            shapes.get("fixed.quest.page_k_bounds", {}).get("shape")
            == [48, R, 265, 4, 128, 2],
            "Actual resident full Quest page shape differs",
        )
    backend = capacity.get(
        "xm_fused_backend_memory", capacity.get("xm_attention_backend_memory")
    )
    require(
        isinstance(backend, dict), "Actual retained backend owners were not observed"
    )
    backend_shapes = backend.get("retained_gpu_pool_shapes")
    backend_groups = owner_inventory(
        backend_shapes, backend.get("retained_gpu_pool_bytes"), "backend"
    )
    unique_backend, excluded = [], []
    for owner in backend_groups:
        names = owner["alias_names"]
        plan = [name for name in names if name.startswith("plan.")]
        if not plan:
            unique_backend.append(owner)
            continue
        require(
            len(plan) == len(names),
            "A backend group aliases plan and nonplan ownership",
        )
        for name in plan:
            registered = "fixed.coordinator.xm_fused_plan." + name.split(".", 1)[1]
            require(
                registered in shapes
                and all(
                    shapes[registered].get(key) == backend_shapes[name].get(key)
                    for key in (
                        "shape",
                        "dtype",
                        "stride",
                        "storage_offset",
                        "storage_bytes",
                    )
                ),
                "Backend plan alias is not exactly registered in named cache",
            )
        excluded.append(owner)
    groups = cache + unique_backend
    cache_bytes, backend_bytes = sum(row["bytes"] for row in cache), sum(
        row["bytes"] for row in unique_backend
    )
    return {
        "allocation_groups": groups,
        "measured_cache_bytes": cache_bytes,
        "measured_unique_backend_bytes": backend_bytes,
        "measured_total_bytes": cache_bytes + backend_bytes,
        "observed_headroom_bytes": BUDGET - cache_bytes - backend_bytes,
        "fused_plan_counted_once": arm == "baseline"
        or any(name.startswith("fixed.coordinator.xm_fused_plan.") for name in shapes),
        "registered_plan_aliases_excluded_from_second_backend_count": excluded,
        "physical_KV_slots": slots,
        "observed_allocator_snapshot": copy.deepcopy(
            capacity.get("xm_allocator_snapshot")
        ),
        "scope": "Idle/control-plane named persistent CUDA owners only; each observation separately deduplicated. No active-phase peak, weights, private Graph pools or total HBM proof.",
    }


def review_observations(rows, *, arm, R, configured, calibrated):
    observations = []
    last = -2
    latest_forward = -1
    for ordinal, row in enumerate(rows):
        if row.get("type") == "forward":
            latest_forward = integer(row.get("sequence"), "observed latest forward")
        if row.get("type") != "capacity":
            continue
        after = integer(row.get("after_sequence"), "actual capacity after_sequence", -1)
        require(
            after >= last and after == latest_forward,
            "Capacity boundary differs from latest actual forward",
        )
        require(
            ordinal + 1 < len(rows)
            and rows[ordinal + 1].get("type") == "idle_flush"
            and type(rows[ordinal + 1].get("last_sequence")) is int
            and rows[ordinal + 1]["last_sequence"] == after,
            "Capacity inventory lacks its exact immediately following idle boundary",
        )
        last = after
        item = review_inventory(row.get("capacity"), arm=arm, R=R)
        if configured is not None:
            require(
                item["measured_cache_bytes"] <= configured,
                "Observed named cache exceeded configured budget",
            )
            require(
                item["measured_unique_backend_bytes"] <= calibrated,
                "Pressure backend exceeded original calibration; retain failure and request new calibration",
            )
            require(
                item["measured_total_bytes"] <= BUDGET,
                "Actual same-observation cache+backend exceeded8GiB",
            )
        observations.append(
            {
                "observation_index": len(observations),
                "trace_row_ordinal": ordinal,
                "after_sequence": after,
                **item,
            }
        )
    require(observations, "No actual capacity inventory observations")
    require(
        len({item["physical_KV_slots"] for item in observations}) == 1,
        "Actual physical KV allocation changed within point",
    )
    return observations


def source_fingerprint(source):
    source = Path(source).resolve(strict=True)
    files = [
        path
        for path in (source / "python/sglang").rglob("*")
        if path.is_file()
        and path.suffix in (".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc")
    ]
    digest = hashlib.sha256()
    for path in sorted(files, key=lambda item: item.relative_to(source).as_posix()):
        digest.update(path.relative_to(source).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"files": len(files), "sha256": digest.hexdigest()}


def benchmark_fingerprint(source):
    source = Path(source)
    files = sorted(
        [
            path
            for path in (source / "benchmark").rglob("*")
            if path.is_file() and path.suffix in (".py", ".json")
        ],
        key=lambda path: path.relative_to(source).as_posix(),
    )
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(source).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"files": len(files), "sha256": digest.hexdigest()}


def single_flag(command, flag):
    require(
        isinstance(command, list)
        and all(isinstance(value, str) for value in command)
        and command.count(flag) == 1
        and command.index(flag) + 1 < len(command),
        "Missing/duplicate argv " + flag,
    )
    return command[command.index(flag) + 1]


def config_object(value):
    value = decode_json(value) if isinstance(value, str) else value
    require(isinstance(value, dict), "Missing observed hisparse config")
    return value


def review_server_configuration(info, command, *, arm, R, configured, cohort, eager):
    require(arm in ARMS, "Unknown current capacity arm")
    config = config_object(single_flag(command, "--hisparse-config"))
    require(
        config.get("algorithm") == "quest"
        and config.get("backing_store") == "cpu"
        and type(config.get("host_to_device_ratio")) in (int, float)
        and config["host_to_device_ratio"] == 8,
        "Actual server argv is not Quest CPU-DDR ratio8",
    )
    expected_fused, expected_offload, expected_prefetch = ARMS[arm]
    require(
        config.get("xm_fused_retrieval_attention") is expected_fused
        and config.get("xm_quest_bounds_offload") is expected_offload
        and config.get("xm_quest_prefetch_mode") == expected_prefetch
        and config.get("xm_prefetch_protect") is False,
        "Actual server arm mechanism differs",
    )
    require(
        type(config.get("top_k")) is int
        and config["top_k"] == 2048
        and type(config.get("device_buffer_size")) is int
        and config["device_buffer_size"] == 4096
        and config.get("quest_page_size") == 64,
        "Frozen hot/topK/page parameters changed",
    )
    if configured is None:
        require(
            "xm_cache_hbm_budget_bytes" not in config,
            "Original reference was budget-limited",
        )
    else:
        require(
            type(config.get("xm_cache_hbm_budget_bytes")) is int
            and config["xm_cache_hbm_budget_bytes"] == configured,
            "Argv cache budget differs from original measured calibration",
        )
    require(
        single_flag(command, "--max-running-requests") == str(R)
        and single_flag(command, "--context-length") == "16898"
        and single_flag(command, "--max-total-tokens") == "98304",
        "Configured R/context/physical upper bound changed",
    )
    require(
        single_flag(command, "--chunked-prefill-size") == "4096"
        and single_flag(command, "--prefill-max-requests") == "1",
        "Prefill scheduling control changed",
    )
    require(
        command.count("--xm-correctness-cohort-barrier") == int(cohort)
        and command.count("--disable-cuda-graph") == int(eager),
        "Requested cohort/eager flags differ",
    )
    require(
        command.count("--cuda-graph-bs") == 1, "Missing exact Graph capture shape list"
    )
    values = []
    for value in command[command.index("--cuda-graph-bs") + 1 :]:
        if value.startswith("--"):
            break
        values.append(value)
    require(
        values == list(map(str, range(1, R + 1))), "Captured Graph shapes must be1..R"
    )
    require(
        isinstance(info, dict)
        and type(info.get("max_running_requests")) is int
        and info["max_running_requests"] == R
        and info.get("context_length") == 16898
        and info.get("xm_correctness_cohort_barrier") is cohort
        and info.get("disable_cuda_graph") is eager,
        "Actual top-level R/context/cohort/Graph configuration differs",
    )
    require(
        info.get("incremental_streaming_output") is False,
        "Only actual cumulative stream mode is supported",
    )
    require(
        typed_digest(config_object(info.get("hisparse_config")))
        == typed_digest(config),
        "Actual top-level server config differs from exact argv",
    )
    internal = info.get("internal_states")
    require(
        isinstance(internal, list)
        and len(internal) == 1
        and isinstance(internal[0], dict),
        "One compute internal state required",
    )
    state = internal[0]
    for observed in (info, state):
        require(
            observed.get("skip_server_warmup") is False
            and "warmups" in observed
            and observed["warmups"] is None
            and observed.get("skip_tokenizer_init") is False
            and observed.get("enable_hierarchical_cache") is False
            and observed.get("disable_radix_cache") is True
            and observed.get("disable_overlap_schedule") is True,
            "Actual default source startup/HiCache/prefix/overlap settings differ",
        )
    require(
        not any(
            flag in command
            for flag in (
                "--skip-server-warmup",
                "--warmups",
                "--skip-tokenizer-init",
                "--enable-hierarchical-cache",
            )
        ),
        "Pressure/control argv changed the original source startup or HiCache policy",
    )
    require(
        type(state.get("max_running_requests")) is int
        and state["max_running_requests"] == R
        and state.get("context_length") == 16898
        and typed_digest(config_object(state.get("hisparse_config")))
        == typed_digest(config),
        "Actual internal R/context/config differs",
    )
    effective = state.get("effective_max_running_requests_per_dp")
    if effective is not None:
        require(
            type(effective) is int and 1 <= effective <= R,
            "Actual effective admission limit exceeds configured rows",
        )
    return {
        "configured_cache_budget_bytes": configured,
        "actual_server_config_matches_command_and_calibration": True,
        "effective_admission_limit_if_exposed": effective,
        "other_control_plane_memory_metadata": copy.deepcopy(state.get("memory_usage")),
        "scope": "Configured R and cache budget are observed server config, not an unexposed runtime allocator byte field. Effective admission and actual B are independent; rounded server memory metadata is outside the named8GiB inventory.",
    }


def review_original_round(payload, before, binding, *, R, lengths):
    prompts, responses = payload.get("input_ids"), payload.get("responses")
    validate_inputs(
        prompts,
        R,
        lengths=lengths,
        require_unique=all(length == 16384 for length in lengths),
    )
    require(
        isinstance(responses, list) and len(responses) == R,
        "Missing complete original baseline reference responses",
    )
    require(
        before.get("kind") == "full_actual_payload_saved_before_original_HTTP"
        and before.get("transport_changed") is False,
        "Original reference lacks before-HTTP witness",
    )
    sent = before.get("original_payload")
    require(
        isinstance(sent, dict)
        and typed_digest(sent.get("input_ids")) == typed_digest(prompts)
        and sent.get("return_logprob") is True,
        "Original baseline input/LP flags differ from preHTTP bytes",
    )
    sampling = sent.get("sampling_params", {})
    require(
        type(sampling.get("max_new_tokens")) is int
        and sampling["max_new_tokens"] == 512
        and sampling.get("temperature") == 0
        and sampling.get("ignore_eos") is True,
        "Original reference is not full512 greedy ignoreEOS",
    )
    values = [
        raw_numeric(response, prompt_len=length)
        for response, length in zip(responses, lengths)
    ]
    rids = [value[0] for value in values]
    require(
        len(set(rids)) == R
        and binding.get("native_response_ids_in_original_order") == rids
        and binding.get("transport_return_modified") is False,
        "Original response/preHTTP RID order binding failed",
    )
    return {
        "input_ids": prompts,
        "request_ids": rids,
        "ids": [value[1] for value in values],
        "logprobs": [value[2] for value in values],
        "actual_input_lengths": lengths,
    }


def compare_complete(left, right):
    require(
        typed_digest(left["input_ids"]) == typed_digest(right["input_ids"])
        and typed_digest(left["ids"]) == typed_digest(right["ids"]),
        "Original/full-pressure greedy tokens or actual inputs differ",
    )
    errors = [
        abs(a - b)
        for x, y in zip(left["logprobs"], right["logprobs"])
        for a, b in zip(x, y)
    ]
    require(
        len(errors) == len(left["ids"]) * 512
        and all(math.isfinite(value) for value in errors),
        "Missing complete512 selected-token comparison",
    )
    maximum = max(errors)
    require(maximum <= 0.02, "Original/full-pressure selected-token LP exceeded .02")
    return maximum


def review_startup_auxiliary(trace, known_rids):
    known = set(known_rids)
    measured_rows = [
        row
        for row in trace
        if row.get("type") == "forward"
        and known.intersection(row.get("request_ids", []))
    ]
    require(measured_rows, "No actual measured forward follows source startup")
    first_measured_sequence = min(row["sequence"] for row in measured_rows)
    all_ids = {
        rid
        for row in trace
        if row.get("type") == "forward"
        for rid in row.get("request_ids", [])
    }
    extras = all_ids - set(known_rids)
    health = sorted(rid for rid in extras if rid.startswith("HEALTH_CHECK_"))
    for rid in health:
        require(
            re.fullmatch(r"HEALTH_CHECK_\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", rid)
            is not None,
            "Malformed source health RID timestamp",
        )
        number(
            float(rid.removeprefix("HEALTH_CHECK_")),
            "source health RID timestamp",
            1e-15,
        )
        rows = [
            row
            for row in trace
            if row.get("type") == "forward" and rid in row.get("request_ids", [])
        ]
        require(
            len(rows) == 1
            and rows[0]["request_ids"] == [rid]
            and rows[0].get("forward_mode") == "extend"
            and rows[0].get("extend_lens") == [1]
            and rows[0].get("success") is True,
            "Source health request must be one I1/O1 extend, separately excluded",
        )
        require(
            rows[0]["sequence"] < first_measured_sequence,
            "Source health auxiliary must finish before first measured pressure/control forward",
        )
    warmup_ids = sorted(extras - set(health))
    require(len(warmup_ids) == 1, "Unexpected unbound auxiliary RID")
    warmup = [
        row
        for row in trace
        if row.get("type") == "forward" and warmup_ids[0] in row.get("request_ids", [])
    ]
    require(
        [row["sequence"] for row in warmup] == list(range(8))
        and all(row.get("success") is True for row in warmup)
        and all(row["sequence"] < first_measured_sequence for row in warmup)
        and all(row["request_ids"] == warmup_ids for row in warmup)
        and warmup[0]["forward_mode"] == "extend"
        and warmup[0].get("extend_lens") == [6]
        and all(
            row["forward_mode"] == "decode" and row.get("extend_lens") is None
            for row in warmup[1:]
        ),
        "Frozen Qwen readiness I6/O8 trace differs",
    )
    return {
        "extra_request_ids": sorted(extras),
        "warmup_request_ids": warmup_ids,
        "health_request_ids": health,
        "all_startup_before_first_measured_forward": True,
    }


def review_control_auxiliary(group, descriptor, trace, measured_rids, reader):
    """Bind lifecycle fixtures and keep source warmup outside full512 samples."""
    baseline = reader.json(descriptor["lifecycle_baseline"])
    base_rid, base_ids, base_lp = raw_numeric(baseline)
    full_rids = [base_rid]
    fault_rids = []
    lifecycle = group.get("lifecycle_results")
    artifacts = descriptor.get("lifecycle_artifacts")
    require(
        isinstance(lifecycle, list)
        and lifecycle
        and isinstance(artifacts, list)
        and len(artifacts) == len(lifecycle),
        "Missing complete separately bound lifecycle fixtures",
    )
    passed = set()
    for item, raw_name in zip(lifecycle, artifacts):
        original = reader.json(raw_name)
        require(
            typed_digest({key: value for key, value in item.items() if key != "error"})
            == typed_digest(
                {key: value for key, value in original.items() if key != "error"}
            ),
            "Raw lifecycle fixture differs from original native manifest",
        )
        rid = item.get("request_id")
        require(
            isinstance(rid, str) and rid and rid not in fault_rids,
            "Invalid repeated lifecycle fault RID",
        )
        fault_rids.append(rid)
        selected = [
            row
            for row in trace
            if row.get("type") == "forward" and rid in row.get("request_ids", [])
        ]
        require(
            all(
                row["request_ids"] == [rid] and row.get("success") is True
                for row in selected
            ),
            "Mixed/failed lifecycle request forward",
        )
        facts = (
            []
            if not selected
            else [
                {
                    "rank": 0,
                    "prefill_tokens": sum(
                        row["extend_lens"][0]
                        for row in selected
                        if row["forward_mode"] == "extend"
                    ),
                    "decode_forwards": sum(
                        row["forward_mode"] == "decode" for row in selected
                    ),
                    "modes": [row["forward_mode"] for row in selected],
                }
            ]
        )
        require(
            typed_digest(item.get("forward_facts")) == typed_digest(facts),
            "Lifecycle prefill/recompute/decode facts differ from complete actual trace",
        )
        response = item.get("response", {})
        meta = response.get("meta_info", {})
        require(meta.get("id") == rid, "Lifecycle response RID differs")
        case, status = item.get("case"), item.get("status")
        if status == "window_missed":
            require(case == "abort_prefill", "Unexpected lifecycle nonpass")
        else:
            require(
                status == "passed" and facts,
                "Missing successful actual lifecycle fault",
            )
            if case == "abort_prefill":
                require(
                    meta.get("finish_reason", {}).get("type") == "abort"
                    and 0 < facts[0]["prefill_tokens"] < 16384
                    and facts[0]["decode_forwards"] == 0,
                    "Abort did not occur inside chunked prefill",
                )
            elif case == "abort_decode":
                require(
                    meta.get("finish_reason", {}).get("type") == "abort"
                    and facts[0]["decode_forwards"] >= 1
                    and type(meta.get("completion_tokens")) is int
                    and 2 <= meta["completion_tokens"] < 512,
                    "Decode abort not observed before completion",
                )
            elif case == "retract_decode":
                counts = [
                    meta[key]
                    for key in ("total_retractions", "num_retractions")
                    if key in meta
                ]
                require(
                    counts
                    and all(
                        type(count) is int and count >= 1 and count == counts[0]
                        for count in counts
                    )
                    and facts[0]["decode_forwards"] >= 1
                    and facts[0]["prefill_tokens"] > 16384,
                    "Actual retract and prefill recomputation not observed",
                )
                _, ids, lp = raw_numeric(response)
                require(
                    ids == base_ids
                    and max(abs(a - b) for a, b in zip(lp, base_lp)) <= 0.02,
                    "Retracted full512 output differs from lifecycle baseline",
                )
            else:
                raise ValueError("Unknown lifecycle case")
            passed.add(case)
        recovered_rid, ids, lp = raw_numeric(item.get("recovery_response"))
        require(
            ids == base_ids and max(abs(a - b) for a, b in zip(lp, base_lp)) <= 0.02,
            "Full512 post-fault recovery differs from lifecycle baseline",
        )
        full_rids.append(recovered_rid)
    require(
        passed == {"abort_prefill", "abort_decode", "retract_decode"},
        "Incomplete actual lifecycle fault coverage",
    )
    all_trace_ids = {
        rid
        for row in trace
        if row.get("type") == "forward"
        for rid in row.get("request_ids", [])
    }
    known = set(measured_rids) | set(full_rids) | set(fault_rids)
    startup = review_startup_auxiliary(trace, known)
    require(
        not set(full_rids).intersection(measured_rids)
        and len(set(full_rids + fault_rids)) == len(full_rids + fault_rids),
        "Unexpected unbound warmup/lifecycle RID",
    )
    review_trace(
        trace, full_rids, extra_request_ids=sorted(all_trace_ids - set(full_rids))
    )
    return {
        "extra_request_ids": sorted(
            set(full_rids + fault_rids + startup["extra_request_ids"])
        ),
        "warmup_request_ids": startup["warmup_request_ids"],
        "health_request_ids": startup["health_request_ids"],
        "lifecycle_cases_passed": sorted(passed),
        "scope": "Source readiness warmup I6/O8 and native synthetic lifecycle fixtures are separately attributed auxiliary trajectories; neither is a full16K pressure/performance sample. Their actual idle owner inventories remain valid calibration observations.",
    }


def review_control_artifact_links(group, descriptor, checked, reader):
    """Join original producer manifest identities to the independently replayed files."""
    evidence = group.get("large_batch_trace_equivalence")
    require(
        isinstance(evidence, dict) and evidence.get("status") == "passed",
        "Original group lacks completed native trace/source witnesses",
    )
    same_artifact(reader, evidence.get("trace"), descriptor["native_trace"])
    same_artifact(
        reader, evidence.get("actual_graph_sidecar"), descriptor["Graph_sidecar"]
    )
    trace_origin = evidence["trace"]["path"]
    require(
        str(PurePosixPath(trace_origin).parent) == group.get("trace_dir"),
        "Original manifest trace is outside its declared group directory",
    )
    expected_info = str(
        PurePosixPath(group["trace_dir"]).parent / (group["id"] + "-server-info.json")
    )
    same_artifact(reader, expected_info, descriptor["server_info"])
    declared_rounds = evidence.get("rounds")
    witnesses = evidence.get("before_HTTP_witness", {})
    require(
        isinstance(declared_rounds, list)
        and len(declared_rounds) == 3
        and witnesses.get("status") == "passed"
        and isinstance(witnesses.get("full_round_payloads_before_HTTP"), list)
        and len(witnesses["full_round_payloads_before_HTTP"]) == 3,
        "Original native manifest lacks three full raw round/input bindings",
    )
    for ordinal, (declared, witness, actual, descriptor_round) in enumerate(
        zip(
            declared_rounds,
            witnesses["full_round_payloads_before_HTTP"],
            checked,
            descriptor["rounds"],
        )
    ):
        require(
            type(declared.get("round")) is int
            and declared["round"] == ordinal
            and declared.get("request_ids") == actual["request_ids"]
            and witness.get("native_response_ids_in_original_order")
            == actual["request_ids"]
            and witness.get("transport_return_modified") is False,
            "Original manifest round/RID/input witness order differs",
        )
        same_artifact(reader, declared.get("response"), descriptor_round["raw_round"])
        same_artifact(
            reader, witness.get("before_HTTP"), descriptor_round["before_HTTP"]
        )
        same_artifact(
            reader, witness.get("binding"), descriptor_round["response_binding"]
        )
    return declared_rounds


def review_original_control(request, reader, observer):
    """Re-read all six original control trajectories and all18 raw rounds."""
    manifest = reader.json("original_control")
    require(
        manifest.get("status") == "success"
        and manifest.get("source_marker") == MARKER
        and manifest.get("source_fingerprint") == CORE
        and manifest.get("request_slots_R") == request["request_slots_R"]
        and manifest.get("numeric_output_tokens_verified") == 512,
        "Original same-R source-pinned full512 control is not complete",
    )
    same_artifact(reader, manifest.get("external_tool"), "original_control_tool")
    same_artifact(
        reader, manifest.get("frozen_native_tool"), "original_native_control_tool"
    )
    cases = manifest.get("cases")
    require(
        isinstance(cases, list)
        and len(cases) == 3
        and {case.get("arm") for case in cases} == set(ARMS)
        and all(case.get("status") == "success" for case in cases),
        "Original three-arm control missing",
    )
    case_paths = {
        case["arm"]: reader.name(case.get("native_manifest")) for case in cases
    }
    descriptors = request.get("control_groups")
    require(
        isinstance(descriptors, list)
        and len(descriptors) == 6
        and {(item.get("arm"), item.get("eager")) for item in descriptors}
        == {(arm, eager) for arm in ARMS for eager in (True, False)},
        "Original calibration must cover all six actual eager/Graph groups",
    )
    normalized, inventories, trace_hashes = (
        {},
        {arm: [] for arm in ARMS},
        {arm: [] for arm in ARMS},
    )
    baseline_reference_round = None
    for descriptor in descriptors:
        arm, eager, group_id = (
            descriptor["arm"],
            descriptor["eager"],
            descriptor.get("group_id"),
        )
        require(
            type(eager) is bool
            and reader.name(descriptor["native_manifest"]) == case_paths[arm],
            "Calibration arm native-manifest identity differs",
        )
        native_manifest = reader.json(descriptor["native_manifest"])
        require(
            native_manifest.get("status") == "success"
            and native_manifest.get("stage", {}).get("xm_adaptation", {}).get("arm")
            == arm,
            "Original native manifest did not complete this arm",
        )
        groups = [
            group
            for group in native_manifest.get("groups", [])
            if group.get("id") == group_id and group.get("eager") is eager
        ]
        require(
            len(groups) == 1 and groups[0].get("status") == "success",
            "Original calibration group not unique and complete",
        )
        group = groups[0]
        review_server_configuration(
            reader.json(descriptor["server_info"]),
            group["server_command"],
            arm=arm,
            R=request["request_slots_R"],
            configured=None,
            cohort=True,
            eager=eager,
        )
        rounds = descriptor.get("rounds")
        require(
            isinstance(rounds, list) and len(rounds) == 3,
            "Original control requires all three complete raw rounds",
        )
        checked = []
        expected_lengths = [
            [16384] * request["request_slots_R"],
            ([65, 4097] * request["request_slots_R"])[: request["request_slots_R"]],
            [16384] * request["request_slots_R"],
        ]
        require(
            typed_digest(group.get("rounds")) == typed_digest(expected_lengths),
            "Frozen original long/short/reuse round contract differs",
        )
        for ordinal, round_item in enumerate(rounds):
            binding = reader.json(round_item["response_binding"])
            require(
                reader.name(binding["before_HTTP"])
                == reader.name(round_item["before_HTTP"]),
                "Original response binding refers to another beforeHTTP file",
            )
            checked.append(
                review_original_round(
                    reader.json(round_item["raw_round"]),
                    reader.json(round_item["before_HTTP"]),
                    binding,
                    R=request["request_slots_R"],
                    lengths=expected_lengths[ordinal],
                )
            )
            if ordinal in (0, 2):
                require(
                    typed_digest(checked[-1]["input_ids"])
                    == typed_digest(request["first_R_input_ids"]),
                    "Original long/reuse is not the frozen first-R real16K documents",
                )
        all_rids = [rid for item in checked for rid in item["request_ids"]]
        require(
            len(set(all_rids)) == len(all_rids),
            "Original control repeats RID across rounds",
        )
        declared_rounds = review_control_artifact_links(
            group, descriptor, checked, reader
        )
        trace = reader.rows(descriptor["native_trace"])
        auxiliary = review_control_auxiliary(group, descriptor, trace, all_rids, reader)
        lengths_by_rid = {
            rid: length
            for item in checked
            for rid, length in zip(item["request_ids"], item["actual_input_lengths"])
        }
        proof = review_trace(
            trace,
            all_rids,
            cohort=True,
            rounds=[item["request_ids"] for item in checked],
            prompt_lengths=lengths_by_rid,
            extra_request_ids=auxiliary["extra_request_ids"],
        )
        for declared, actual in zip(declared_rounds, checked):
            sequences = [
                row["sequence"]
                for row in trace
                if row.get("type") == "forward"
                and row.get("forward_mode") == "decode"
                and row.get("request_ids") == actual["request_ids"]
            ]
            require(
                declared.get("sequences") == sequences
                and type(declared.get("actual_batch_size")) is int
                and declared["actual_batch_size"] == request["request_slots_R"]
                and type(declared.get("full_batch_decode_forwards")) is int
                and declared["full_batch_decode_forwards"] == len(sequences) == 511,
                "Original manifest declared decode sequence/B differs from actual trace",
            )
        outcomes = review_Graph(
            trace,
            reader.rows(descriptor["Graph_sidecar"]),
            observer,
            R=request["request_slots_R"],
            requested_Graph=not eager,
            decode_sequences=proof["decode_sequences"],
        )
        require(
            all(item["can_run_graph"] is (not eager) for item in outcomes),
            "Original requested eager/Graph control did not run that actual mode",
        )
        original_inventory = review_observations(
            trace,
            arm=arm,
            R=request["request_slots_R"],
            configured=None,
            calibrated=None,
        )
        require(
            all(item["physical_KV_slots"] == 98304 for item in original_inventory),
            "Original reference physical pool is not the fixed98304 control",
        )
        inventories[arm] += original_inventory
        trace_hashes[arm].append(reader.record(descriptor["native_trace"])["sha256"])
        normalized[(arm, eager)] = checked
        if arm == "baseline" and not eager:
            baseline_reference_round = checked[0]
            require(
                reader.name(request["reference_raw_round"])
                == reader.name(rounds[0]["raw_round"]),
                "Selected reference is not original baseline Graph round0",
            )
    for arm in ("fused", "combined"):
        for eager in (True, False):
            for baseline, adapted in zip(
                normalized[("baseline", eager)], normalized[(arm, eager)]
            ):
                compare_complete(baseline, adapted)
    qkv = review_original_QKV(reader, manifest, descriptors)
    calibrated = {
        arm: max(item["measured_unique_backend_bytes"] for item in inventories[arm])
        for arm in ARMS
    }
    for value in calibrated.values():
        require(0 <= value < BUDGET, "Original measured backend exhausts8GiB")
    return {
        "reference": baseline_reference_round,
        "calibrated_backend_max_bytes": calibrated,
        "calibration_trace_sha256s": trace_hashes,
        "all18_original_raw_rounds_replayed": True,
        "original_QKV_metadata_raw_review": qkv,
    }


def review_original_QKV(reader, control, descriptors):
    suite = reader.json("QKV_suite")
    require(
        suite.get("status") == "passed_original033_and_eager_baseline_QKV_capture"
        and suite.get("frozen033_unchanged") is True,
        "Original complete036/QKV suite missing",
    )
    same_artifact(reader, suite.get("original_control_manifest"), "original_control")
    same_artifact(reader, suite.get("capture_config"), "QKV_capture_config")
    same_artifact(reader, suite.get("capture_package"), "QKV_bootstrap_identity")
    same_artifact(reader, suite.get("frozen033"), "original_control_tool")
    same_artifact(reader, control.get("external_tool"), "original_control_tool")
    config = reader.json("QKV_capture_config")
    require(
        config.get("kind") == "source017_baseline_eager_localQKV_capture034"
        and config.get("source_marker") == MARKER
        and config.get("request_slots_R") == config.get("actual_batch_B") == 14
        and config.get("input_len") == 16384
        and config.get("output_len") == 512
        and config.get("context_len") == 16898
        and config.get("summary_pages") == 265
        and config.get("layers") == [0, 23, 38, 47]
        and config.get("decode_ordinals") == [1, 65]
        and config.get("baseline_eager_only") is True
        and config.get("performance_result") is False,
        "Original QKV capture shape/scope changed",
    )
    require(
        config.get("capture_module_sha256") == TOOLS["QKV_capture_tool"]
        and config.get("capture_bootstrap_sha256") == TOOLS["QKV_bootstrap_tool"]
        and config.get("backend_module_sha256")
        == "f2aa9b445f2a30e9a2d13ece691929d827667955051a6fbd16ed5d31d57f60bf",
        "Frozen037 QKV/source backend bytes changed",
    )
    same_artifact(
        reader, config.get("capture_package_identity"), "QKV_bootstrap_identity"
    )
    require(
        reader.record("QKV_bootstrap_identity")["sha256"]
        == "190601a269342553033ce5f6a924323fa2340b0c282076220e1baae177943586",
        "Original037 bootstrap identity changed",
    )
    rows = reader.rows("QKV_capture_ledger")
    require(
        len(rows) == 8
        and {(row.get("layer"), row.get("decode_ordinal")) for row in rows}
        == {(layer, ordinal) for layer in (0, 23, 38, 47) for ordinal in (1, 65)},
        "Original eight layer/ordinal QKV snapshots incomplete",
    )
    descriptor = next(
        item
        for item in descriptors
        if item["arm"] == "baseline" and item["eager"] is True
    )
    same_artifact(
        reader, suite.get("native_baseline_eager_trace"), descriptor["native_trace"]
    )
    trace = reader.rows(descriptor["native_trace"])
    forwards = [row for row in trace if row.get("type") == "forward"]
    by_sequence = {row["sequence"]: row for row in forwards}
    raw_round = reader.json(descriptor["rounds"][0]["raw_round"])
    rids = [response["meta_info"]["id"] for response in raw_round["responses"]]
    snapshots = suite.get("snapshots")
    require(
        isinstance(snapshots, list) and len(snapshots) == 8,
        "Original036 snapshot custody missing",
    )
    snapshot_names = []
    for row in rows:
        require(
            row.get("source_marker") == MARKER
            and row.get("forward_mode") == "decode"
            and row.get("request_ids") == rids
            and row.get("actual_batch_B") == row.get("request_slots_R") == 14
            and row.get("actual_lens") == [2048] * 14
            and row.get("seq_lens") == [16384 + row["decode_ordinal"]] * 14,
            "Original QKV request/ordinal/selection shape binding differs",
        )
        require(
            row.get("selected_payload_exact") is True
            and row.get("reference_returned") is True
            and row.get("raw_output_modified") is False
            and row.get("performance_result") is False
            and type(row.get("resolver_calls")) is int
            and row["resolver_calls"] == 1
            and number(row.get("max_abs_output_error"), "original QKV output error")
            == 0
            and number(row.get("scaling"), "original QKV scaling") == 1 / math.sqrt(128)
            and number(row.get("logits_soft_cap"), "original QKV logits cap") == 0,
            "QKV capture did not retain unmodified original FI/reference/selected payload scope",
        )
        sequence = integer(row.get("sequence"), "QKV actual sequence")
        require(
            sequence in by_sequence
            and by_sequence[sequence]["request_ids"] == rids
            and by_sequence[sequence]["forward_mode"] == "decode",
            "QKV sequence/RID missing from actual native trace",
        )
        for rid in rids:
            previous = [
                forward
                for forward in forwards
                if forward["sequence"] <= sequence and rid in forward["request_ids"]
            ]
            pref = sum(
                forward["extend_lens"][forward["request_ids"].index(rid)]
                for forward in previous
                if forward["forward_mode"] == "extend"
            )
            dec = sum(forward["forward_mode"] == "decode" for forward in previous)
            require(
                pref == 16384 and dec == row["decode_ordinal"],
                "QKV capture is not the claimed full-prefill per-RID decode ordinal",
            )
        name = reader.name(row.get("snapshot"))
        require(
            name in [reader.name(item) for item in snapshots]
            and name not in snapshot_names,
            "QKV snapshot bytes/order/custody mismatch",
        )
        snapshot_names.append(name)
    require(
        suite.get("capture_gate", {}).get("status")
        == "passed_eager_baseline_sameQKV_capture_metadata"
        and suite.get("native_binding", {}).get("status")
        == "passed_complete_native_QKV_sequence_RID_ordinal_binding",
        "Original036 producer gates not complete",
    )
    return {
        "status": "passed_independent_original_QKV_metadata_bytes_native_binding",
        "snapshots": 8,
        "snapshot_artifact_sha256s": [
            reader.records[name]["sha256"] for name in snapshot_names
        ],
        "tensor_arithmetic_replay_executed": False,
        "scope": "Eight snapshot bytes, source/config/capture identity and actual full-prefill RID/decode-ordinal binding only. No tensor arithmetic replay or full-model HBM proof is inferred.",
    }


def same_artifact(reader, left, right):
    require(
        all(
            reader.record(left)[key] == reader.record(right)[key]
            for key in ("path", "bytes", "sha256")
        ),
        "Raw artifact identity points to a different restored file",
    )


def review_native_result(capture, native_rows, reader, path):
    """Independent11-field comparison plus frozen029 cross-check, no formula substitution."""
    require(
        len(native_rows) == 1, "Original native JSONL must contain exactly one result"
    )
    native = native_rows[0]
    requests = capture.get("requests")
    require(
        type(native.get("completed")) is int and native["completed"] == len(requests),
        "Native successful completed count differs",
    )
    for field, capture_field in DETAIL_FIELDS.items():
        values = native.get(field)
        require(
            isinstance(values, list)
            and len(values) == len(requests)
            and typed_digest(values)
            == typed_digest(
                [item["native_request_metrics"][capture_field] for item in requests]
            ),
            "Original native11-field bytes/order comparison failed: " + field,
        )
    binding = capture.get("native_output_binding")
    require(isinstance(binding, dict), "Missing native output binding")
    same_artifact(reader, binding.get("native_output"), path)
    spec = importlib.util.spec_from_file_location(
        "capacity042_frozen_native029", reader.path("native_binding_tool")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    proof = module.validate_native_output_binding(
        capture, restored_path=reader.path(path)
    )
    return {
        "native_binding_crosscheck": proof,
        "independent11_details_exact": True,
        "native_perfcounter_values_rederived_from_monotonic": False,
        "scope": "Native perf_counter TTFT/latency/ITL are preserved as exact byte-bound original fields; no unavailable perf_counter sample timestamps are invented. Report HTTP fields are independently reconstructed from raw monotonic frame clocks.",
    }


def owned_raw_text(member, field):
    try:
        data = bytes.fromhex(member[field + "_hex"])
        text = data.decode("utf-8")
    except (KeyError, TypeError, ValueError, UnicodeDecodeError) as error:
        raise ValueError("Missing/malformed saved owned raw " + field) from error
    require(
        hashlib.sha256(data).hexdigest() == member.get(field + "_sha256"),
        "Saved owned raw bytes/SHA differ: " + field,
    )
    return text


def review_owned_member(member, pid, session, starttime):
    raw = member.get("raw_stat")
    require(isinstance(raw, str), "Owned member lacks original /proc stat")
    match = re.fullmatch(r"(\d+) \((.*)\) (.+)\n?", raw.strip())
    require(match is not None, "Malformed original /proc stat")
    fields = match.group(3).split()
    require(len(fields) >= 20, "Incomplete original /proc stat")
    require(
        int(match.group(1)) == member.get("pid")
        and fields[0] == member.get("state")
        and int(fields[1]) == member.get("ppid")
        and int(fields[2]) == member.get("pgid") == pid
        and int(fields[3]) == member.get("session_id") == session
        and int(fields[19]) == member.get("starttime_clock_ticks")
        and int(fields[19]) >= starttime,
        "Original owned /proc stat differs from derived PID/PGID/session/starttime",
    )
    status = owned_raw_text(member, "raw_status")
    allowed = re.findall(r"^Mems_allowed_list:\s*(\S+)\s*$", status, re.MULTILINE)
    require(
        allowed == ["0"], "Owned server member does not have original NUMA0 placement"
    )
    return owned_raw_text(member, "raw_cmdline")


def review_NUMA_capacity_values(capacity, minimum):
    """Recompute the frozen conservative node/cgroup estimate from saved fields."""
    nodes = capacity.get("raw_nodes", capacity.get("nodes"))
    cgroup = capacity.get("raw_cgroup", capacity.get("cgroup"))
    require(
        isinstance(nodes, list)
        and len(nodes) == 1
        and nodes[0].get("node") == 0
        and isinstance(cgroup, dict),
        "NUMA gate lacks exact allowed-node/cgroup observations",
    )
    values = {}
    for key in ("MemTotal", "MemFree", "Inactive(file)", "Dirty", "Writeback"):
        values[key] = integer(nodes[0].get(key), "Observed node " + key)
    require(
        isinstance(nodes[0].get("raw_sha256"), str)
        and re.fullmatch(r"[0-9a-f]{64}", nodes[0]["raw_sha256"]),
        "Original node observation lacks raw meminfo identity",
    )
    available = min(
        values["MemTotal"],
        values["MemFree"]
        + max(0, values["Inactive(file)"] - values["Dirty"] - values["Writeback"]),
    )
    require(
        cgroup.get("cpuset.mems.effective") == "0",
        "Observed cgroup NUMA placement differs",
    )
    maximum = cgroup.get("memory.max")
    current = cgroup.get("memory.current")
    require(
        isinstance(maximum, str)
        and isinstance(current, str)
        and re.fullmatch(r"\d+", current)
        and (maximum == "max" or re.fullmatch(r"\d+", maximum)),
        "Observed cgroup memory limit/current missing or malformed",
    )
    effective = (
        available
        if maximum == "max"
        else min(available, max(0, int(maximum) - int(current)))
    )
    expected = {
        "allowed_node_total_bytes": values["MemTotal"],
        "allowed_node_free_bytes": values["MemFree"],
        "allowed_node_inactive_file_bytes": values["Inactive(file)"],
        "allowed_node_dirty_writeback_bytes": values["Dirty"] + values["Writeback"],
        "estimated_allowed_node_available_bytes": available,
        "effective_available_after_cgroup_bytes": effective,
        "minimum_required_bytes": minimum,
    }
    require(
        all(
            type(capacity.get(key)) is int and capacity[key] == value
            for key, value in expected.items()
        ),
        "Original NUMA gate values differ from independent node/cgroup arithmetic",
    )
    passed = minimum <= values["MemTotal"] and minimum <= effective
    require(
        capacity.get("status")
        == ("passed_preflight" if passed else "failed_preflight"),
        "Original NUMA gate status disagrees with observed conservative availability",
    )
    return passed


def review_owned_teardown(raw, reader, point, trace):
    for key in ("owned_startproof", "owned_teardown", "owned_teardown_observations"):
        same_artifact(reader, raw.get(key), key)
    proof = reader.json(raw["owned_startproof"])
    teardown = reader.json(raw["owned_teardown"])
    polls = reader.rows(raw["owned_teardown_observations"])
    same_artifact(reader, teardown.get("poll_log"), raw["owned_teardown_observations"])
    require(
        proof.get("kind") == "start_time_live_owned_Popen_PGID_identity043"
        and proof.get("identity_sha256")
        == hashlib.sha256(
            json.dumps(
                {k: v for k, v in proof.items() if k != "identity_sha256"},
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            ).encode()
        ).hexdigest(),
        "Owned start proof was changed",
    )
    require(
        teardown.get("kind") == "bounded_owned_PGID_after_unchanged_native_stop043"
        and teardown.get("status") == "passed_owned_teardown"
        and typed_digest(teardown.get("start_time_ownership_proof"))
        == typed_digest(proof),
        "Owned teardown is not a pass of its exact saved start proof",
    )
    pid = integer(proof.get("owned_pid"), "owned start PID", 2)
    require(
        teardown.get("owned_pid")
        == teardown.get("owned_pgid")
        == proof.get("owned_pgid")
        == pid
        and type(proof.get("python_process_object_id")) is int
        and proof["python_process_object_id"] > 0
        and type(proof.get("owned_leader_starttime_clock_ticks")) is int
        and proof["owned_leader_starttime_clock_ticks"] > 0
        and proof.get("owned_session_id") == pid,
        "Owned PID/PGID/session/starttime identity differs",
    )
    start_group = proof.get("owned_group_at_start")
    require(
        isinstance(start_group, dict)
        and start_group.get("pgid") == pid
        and start_group.get("proc_census_complete") is True
        and start_group.get("proc_read_errors") == []
        and isinstance(start_group.get("members"), list),
        "Saved start-time owned process census is incomplete",
    )
    leaders = [member for member in start_group["members"] if member.get("pid") == pid]
    require(len(leaders) == 1, "Saved start proof lacks unique owned leader")
    require(
        leaders[0].get("starttime_clock_ticks")
        == proof["owned_leader_starttime_clock_ticks"],
        "Saved owned leader starttime differs from start proof",
    )
    command = review_owned_member(
        leaders[0], pid, pid, proof["owned_leader_starttime_clock_ticks"]
    )
    require(
        command.endswith("\0")
        and command[:-1].split("\0") == point.get("server_command"),
        "Saved owned leader command differs from this pressure point server",
    )
    require(
        len({member.get("pid") for member in start_group["members"]})
        == len(start_group["members"]),
        "Saved start proof repeats owned member PID",
    )
    for member in start_group["members"]:
        review_owned_member(
            member, pid, pid, proof["owned_leader_starttime_clock_ticks"]
        )
    require(
        teardown.get("original_stop_called") is True
        and all(
            teardown.get(key) is False
            for key in (
                "new_kill_signals_sent_by_helper",
                "nonowned_processes_signalled_by_helper",
                "drop_cache_called",
                "budget_changed",
            )
        ),
        "Teardown changed native stop/ownership/budget policy",
    )
    contract = teardown.get("frozen_capacity_contract")
    require(
        isinstance(contract, dict)
        and contract.get("minimum_required_bytes") == PRESSURE_RAM_MINIMUM
        and contract.get("effective_allowed_nodes") == [0]
        and contract.get("planned_backing_and_summary_bytes")
        == 77315702784 + 14 * 266 * 98304
        and contract.get("host_reserve_bytes") == (12 << 30)
        and teardown.get("capacity_contract_sha256")
        == hashlib.sha256(
            json.dumps(
                contract, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest(),
        "Original pressure NUMA0 RAM contract changed",
    )
    require(
        number(teardown.get("timeout_seconds"), "teardown timeout", 1e-15) <= 60
        and number(teardown.get("teardown_wait_seconds"), "teardown observed wait")
        <= teardown["timeout_seconds"],
        "Late teardown success cannot be accepted",
    )
    require(
        type(teardown.get("observations")) is int
        and teardown["observations"] == len(polls)
        and polls[0].get("phase") == "before_unchanged_original_stop"
        and all(
            row.get("phase")
            in ("before_unchanged_original_stop", "after_unchanged_original_stop")
            for row in polls
        ),
        "Missing/reordered/full failed teardown observation ledger",
    )
    known = {
        row["pid"]: row["starttime_clock_ticks"]
        for row in proof["owned_group_at_start"]["members"]
    }
    previous = None
    for item in polls:
        when = number(item.get("observed_monotonic_seconds"), "teardown actual clock")
        require(
            previous is None or when >= previous,
            "Teardown observation clocks reordered",
        )
        previous = when
        require(
            item.get("capacity_contract_sha256") == teardown["capacity_contract_sha256"]
            and "observation_error" not in item,
            "Teardown observed error or changed contract",
        )
        group = item.get("owned_group")
        require(
            isinstance(group, dict)
            and group.get("pgid") == pid
            and group.get("proc_census_complete") is True
            and group.get("proc_read_errors") == [],
            "Teardown /proc census incomplete",
        )
        members = group.get("members")
        require(
            isinstance(members, list)
            and all(
                type(row.get("pid")) is int
                and row.get("pgid") == pid
                and row.get("session_id") == proof["owned_session_id"]
                and type(row.get("starttime_clock_ticks")) is int
                and row["starttime_clock_ticks"]
                >= proof["owned_leader_starttime_clock_ticks"]
                and (
                    row["pid"] not in known
                    or row["starttime_clock_ticks"] == known[row["pid"]]
                )
                for row in members
            ),
            "Teardown member reused/mismatched start identity",
        )
        for member in members:
            review_owned_member(
                member, pid, pid, proof["owned_leader_starttime_clock_ticks"]
            )
        independent_leader = item.get("independent_leader_PID_identity")
        if independent_leader is not None:
            require(
                isinstance(independent_leader, dict)
                and independent_leader.get("pid") == pid
                and independent_leader.get("starttime_clock_ticks")
                == proof["owned_leader_starttime_clock_ticks"],
                "Independent leader PID/starttime differs from owned proof",
            )
            review_owned_member(
                independent_leader,
                pid,
                pid,
                proof["owned_leader_starttime_clock_ticks"],
            )
        known.update({row["pid"]: row["starttime_clock_ticks"] for row in members})
        require(
            item.get("non_zombie_owned_pids")
            == [row["pid"] for row in members if row.get("state") != "Z"],
            "Teardown non-zombie listing differs",
        )
        capacity = item.get("NUMA_capacity")
        require(
            isinstance(capacity, dict)
            and capacity.get("minimum_required_bytes") == PRESSURE_RAM_MINIMUM
            and capacity.get("effective_allowed_nodes") == [0],
            "Teardown NUMA observation changed original minimum or placement",
        )
        review_NUMA_capacity_values(capacity, PRESSURE_RAM_MINIMUM)
        gpu = item.get("GPU")
        require(
            isinstance(gpu, dict)
            and gpu.get("kind") == "actual_readonly_GPU_compute_process_query"
            and gpu.get("returncode") == 0
            and gpu.get("argv")
            == [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name",
                "--format=csv,noheader",
            ]
            and isinstance(gpu.get("processes"), list),
            "A mocked/failed GPU query cannot become a real teardown gate",
        )
    trace_info = reader.record(raw["native_trace"])
    trace_name = Path(trace_info["path"]).name
    worker = re.search(r"-pid(\d+)\.jsonl$", trace_name)
    require(worker is not None, "Native pressure trace lacks exact worker PID")
    before_members = polls[0]["owned_group"]["members"]
    require(
        any(member["pid"] == int(worker.group(1)) for member in before_members),
        "Native pressure trace worker is not in this saved owned server group before stop",
    )
    terminal = teardown.get("terminal_observation")
    require(
        typed_digest(terminal) == typed_digest(polls[-1])
        and terminal.get("phase") == "after_unchanged_original_stop"
        and terminal.get("non_zombie_owned_pids") == []
        and terminal["GPU"].get("processes") == []
        and not terminal["GPU"].get("stdout", "").strip()
        and terminal["NUMA_capacity"].get("status") == "passed_preflight",
        "Owned teardown terminal raw bytes do not prove exit/GPUempty/original RAM gate",
    )
    return {
        "status": "passed_independent_owned_teardown_raw_review",
        "owned_pid": pid,
        "observations": len(polls),
        "actual_GPU_query": True,
        "same_saved_start_proof": True,
    }


def percentile(values, quantile):
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    low = math.floor(position)
    high = math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def complete_HTTP_metrics(requests, trace):
    gaps = [value for item in requests for value in item["strict_HTTP_TBT_ms"]]
    start = min(item["HTTP_started_monotonic_ns"] for item in requests)
    closed = max(item["HTTP_closed_monotonic_ns"] for item in requests)
    duration = (closed - start) / 1e9
    require(
        duration > 0 and len(gaps) == len(requests) * 511,
        "Missing complete HTTP time/count",
    )
    subtraction = duration - trace["prefill_cuda_seconds"]
    return {
        "scope": "complete_NoPD_cohortOFF_requests_including_prefill_admission_completion",
        "strict_singleton_intervals": len(gaps),
        "output_tokens_completed": len(requests) * 512,
        "mean_TBT_ms": sum(gaps) / len(gaps),
        "request_TPOT_ms": sum(item["HTTP_completion_TPOT_ms"] for item in requests)
        / len(requests),
        "request_TPOT_label": "HTTP-close TPOT",
        "clock_scope": "raw_HTTP_POST_start_frame_receipt_HTTP_close_monotonic_ns",
        "mean_TTFT_ms": sum(item["HTTP_TTFT_ms"] for item in requests) / len(requests),
        "complete_output_tokens_per_second": len(requests) * 512 / duration,
        "case_p99_TBT_ms": percentile(gaps, 0.99),
        "p99_scope": "one_case_all_C_singleton_intervals",
        "complete_duration_seconds": duration,
        "metric_definitions": {
            "mean_TBT_ms": "Raw monotonic receipt gaps for all C*511 singleton token intervals",
            "request_TPOT_ms": "Mean per-request (HTTP close minus first-token receipt)/511; includes HTTP completion tail, differs from preserved native perf_counter TPOT",
            "mean_TTFT_ms": "Mean raw first-token receipt minus post_started_monotonic_ns",
            "complete_output_tokens_per_second": "All C*512 output tokens divided by earliest HTTP POST start to latest HTTP close",
        },
        "prefill_subtraction_proxy": {
            "observed_pressure_prefill_cuda_seconds": trace["prefill_cuda_seconds"],
            "wall_minus_prefill_cuda_seconds": subtraction if subtraction > 0 else None,
            "decode_request_occurrences_per_second": (
                len(requests) * 511 / subtraction if subtraction > 0 else None
            ),
            "true_decode_only_measurement": False,
            "removes_admission_or_queue_difference": False,
            "scope": "Only this point's measured pressure-RID prefill CUDA forward time is subtracted; server warmup, lifecycle, staging, admission, queue and client overhead are not removed.",
        },
    }


def review_pressure_dependency_links(raw, plan, reader, descriptors):
    same_artifact(reader, plan.get("runner"), "pressure_runner_tool")
    same_artifact(reader, plan.get("calibration_identity"), "calibration")
    same_artifact(
        reader, plan.get("reference_identities", {}).get("Graph"), "reference"
    )
    same_artifact(reader, plan.get("owned_teardown_dependency"), "owned_teardown_tool")
    numeric = plan.get("numeric_dependencies")
    require(
        isinstance(numeric, dict)
        and typed_digest(raw.get("numeric_dependencies")) == typed_digest(numeric),
        "Pressure point numeric dependency chain differs from its frozen plan",
    )
    same_artifact(reader, numeric.get("freeze"), "numeric_freeze")
    same_artifact(reader, numeric.get("Linux_CPU"), "numeric_Linux_CPU_custody")
    names = {
        "pressure_native_bench_entry034.py": "numeric_entrypoint_tool",
        "pressure_stream_numeric034.py": "numeric_capture_tool",
        "pressure_native_output_binding029.py": "native_binding_tool",
    }
    require(
        isinstance(numeric.get("tools"), dict) and set(numeric["tools"]) == set(names),
        "Complete frozen numeric dependency identities missing from pressure plan",
    )
    for filename, name in names.items():
        same_artifact(reader, numeric["tools"][filename], name)
    original = plan.get("original_control")
    require(
        isinstance(original, dict)
        and typed_digest(raw.get("original_control")) == typed_digest(original),
        "Pressure point original control chain differs from its frozen plan",
    )
    same_artifact(reader, original.get("control"), "original_control")
    same_artifact(reader, original.get("QKV_suite"), "QKV_suite")
    manifests = original.get("native_manifests")
    require(
        isinstance(manifests, list)
        and len(manifests) == 3
        and {reader.name(item) for item in manifests}
        == {reader.name(descriptor["native_manifest"]) for descriptor in descriptors},
        "Pressure plan original native manifests differ from independently reviewed groups",
    )


def review(request, *, cpu_fixture=False):
    validate_request_shape(request, cpu_fixture=cpu_fixture)
    source = Path(request.get("source_tree", "")).resolve(strict=True)
    require(
        cpu_fixture or source.drive.lower() == "d:",
        "Exact restored source must stay on D:",
    )
    require(
        source_fingerprint(source) == CORE
        and benchmark_fingerprint(source) == BENCHMARK_CORE
        and decode_json((source / ".mpu-source.json").read_text()) == MARKER,
        "Restored exact source017/core1973/benchmark174 identity differs",
    )
    reader = RawReader(request, cpu_fixture=cpu_fixture)
    for name, sha in TOOLS.items():
        require(
            reader.record(name)["sha256"] == sha,
            "Frozen runner/numeric/observer/teardown tool changed: " + name,
        )
    require(
        identity(source / "benchmark/xm_sparse/summary_batch_correctness.py")["sha256"]
        == reader.record("original_native_control_tool")["sha256"],
        "Original control native summary is outside the exact restored source",
    )
    require(
        reader.record("pressure_runner_freeze")["sha256"]
        == "54e9e6bdbb4f938de2643a1b096081259a8f3aa6d271599f51b7d71ccd1a4db2"
        and reader.record("numeric_freeze")["sha256"]
        == "c22768658d3e98ed9712636f7ef1d7693d721261a0a85eef0465c8d981181598"
        and reader.record("numeric_Linux_CPU_custody")["sha256"]
        == "8cc1a10fbf5cf952cb13f8160c830c9034456da22dce167203579f7d7bf4aa33",
        "Current060/numeric034 frozen CPU dependencies differ; old041/052 pass cannot substitute",
    )
    require(
        reader.record("pressure_runner_Linux_CPU_custody")["sha256"]
        == "3d809a74502d382b9fa1a34a6b5d16b1029017081cf985ff279914cea6f9772a",
        "Exact final060 actual LinuxCPU45 custody062 identity changed",
    )
    runner_CPU = reader.json("pressure_runner_Linux_CPU_custody")
    require(
        runner_CPU.get("status") == "passed_CPU_only"
        and runner_CPU.get("test_methods") == 45
        and runner_CPU.get("container_exitcode") == 0
        and runner_CPU.get("GPU_execution") is False
        and runner_CPU.get("model_execution") is False
        and runner_CPU.get("dependencies_before_after_unchanged", {})
        .get("source017_named8g_pressure060.py", {})
        .get("sha256")
        == TOOLS["pressure_runner_tool"],
        "New060 actual LinuxCPU45 gate does not bind the exact current runner bytes",
    )
    require(
        reader.record("review_tool")["sha256"] == identity(__file__)["sha256"],
        "Request does not bind this independent reviewer bytes",
    )
    require(
        reader.record("input_dataset")["sha256"] == INPUT_SHA,
        "Frozen input dataset differs",
    )
    dataset = reader.json("input_dataset")
    R = integer(request.get("request_slots_R"), "review request R", 14)
    require(
        R == 14
        and dataset.get("kind") == "mpu_frozen_token_ids"
        and dataset.get("input_len") == 16384,
        "Current frozen041 campaign covers R14 real16K only",
    )
    prompts = [row["input_ids"] for row in dataset["rows"][:R]]
    validate_inputs(prompts, R)
    local_request = {**request, "first_R_input_ids": prompts}
    observer = reader.json("Graph_observer_identity")
    require(
        reader.record("Graph_observer_identity")["sha256"]
        == "87e5ee5c28ee6e97aa21b5c906c6326cd8dfb9fe4fedc2fd1fb8a0e16a5d3bb3"
        and observer.get("observer_sha256") == TOOLS["Graph_observer_tool"]
        and observer.get("source_marker") == MARKER,
        "Graph observer identity lacks its exact031 code hash",
    )
    control = review_original_control(local_request, reader, observer)
    raw, plan, auth, terminal = [
        reader.json(name)
        for name in ("raw_point", "plan", "root_authorization", "execution_terminal")
    ]
    require(
        raw.get("kind") == "source017_named8GiB_direct_pressure_raw_point041"
        and raw.get("status") == "passed_direct_numeric_trace_observed_budget"
        and raw.get("source_marker") == MARKER
        and raw.get("R") == raw.get("client_C") == R
        and raw.get("capacity_result") is False,
        "Only completed raw041 points are eligible for independent review",
    )
    arm, repeat = raw.get("arm"), integer(raw.get("repeat"), "paired repeat")
    require(
        arm in ARMS
        and repeat < 3
        and raw.get("case_id") == f"R14-Graph-repeat{repeat}-{arm}",
        "Pressure point arm/repeat/ID differs",
    )
    require(
        plan.get("kind") == "source017_named8GiB_R14_direct_pressure_plan041"
        and plan.get("status") == "ready_pending_explicit_root_authorization"
        and plan.get("source_marker") == MARKER
        and plan.get("source_core") == CORE
        and plan.get("R") == plan.get("client_C") == R
        and plan.get("named_total_ceiling_bytes") == BUDGET,
        "Pressure plan scope or source differs",
    )
    review_pressure_dependency_links(raw, plan, reader, request["control_groups"])
    same_artifact(reader, raw.get("plan_identity"), "plan")
    same_artifact(reader, raw.get("calibration_identity"), "calibration")
    same_artifact(reader, raw.get("reference_identity"), "reference")
    same_artifact(reader, raw.get("stage_identity"), "stage")
    require(
        auth.get("authorized_by") == "/root"
        and auth.get("gpu_execution_allowed") is True
        and auth.get("only_R14_named8GiB_pressure") is True
        and auth.get("larger_R_authorized") is False,
        "Exact root R14 pressure authorization missing",
    )
    same_artifact(reader, auth.get("plan"), "plan")
    same_artifact(reader, auth.get("runner"), "pressure_runner_tool")
    require(
        terminal.get("kind") == "source017_named8GiB_R14_pressure_execution041"
        and terminal.get("status")
        in ("completed_pending_independent_raw_review", "failed")
        and terminal.get("source_core_after") == CORE
        and terminal.get("source_benchmark_after") == BENCHMARK_CORE,
        "Pressure execution terminal/source identities differ",
    )
    same_artifact(reader, terminal.get("plan"), "plan")
    same_artifact(reader, terminal.get("root_authorization"), "root_authorization")
    require(
        reader.name("raw_point")
        in [reader.name(item) for item in terminal.get("points", [])],
        "Execution terminal does not contain this raw point",
    )
    point = raw.get("plan_point")
    planned = [
        item
        for item in plan.get("points", [])
        if item.get("repeat") == repeat and item.get("arm") == arm
    ]
    require(
        len(planned) == 1
        and typed_digest(planned[0]) == typed_digest(point)
        and point.get("R") == point.get("client_C") == R
        and point.get("mode") == "Graph"
        and point.get("actual_B") is None,
        "Raw point differs from exact reviewed plan member",
    )
    calibrated = control["calibrated_backend_max_bytes"][arm]
    configured = BUDGET - calibrated
    calibration = reader.json("calibration")
    require(
        calibration.get(arm, {}).get("max_backend_unique_bytes")
        == point.get("calibrated_backend_bytes")
        == calibrated
        and calibration[arm].get("cache_budget_bytes")
        == point.get("cache_budget_bytes")
        == configured,
        "Original all-observation backend calibration differs from actual planned budget",
    )
    info = reader.json("server_info")
    same_artifact(reader, raw.get("actual_server_info"), "server_info")
    config = review_server_configuration(
        info,
        point["server_command"],
        arm=arm,
        R=R,
        configured=configured,
        cohort=False,
        eager=False,
    )
    client = reader.json("client_terminal")
    same_artifact(reader, raw.get("client_terminal"), "client_terminal")
    require(
        type(client.get("returncode")) is int
        and client["returncode"] == 0
        and client.get("exact_argv") == point.get("numeric_client_command"),
        "Original numeric client terminal/argv differs",
    )
    external = reader.json("numeric_external_config")
    require(
        external.get("kind") == "explicit_source017_numeric_pressure_instrumentation"
        and external.get("source_marker") == MARKER,
        "Numeric entrypoint instrumentation source/config differs",
    )
    same_artifact(reader, external.get("adapter"), "numeric_capture_tool")
    same_artifact(reader, external.get("entrypoint"), "numeric_entrypoint_tool")
    same_artifact(reader, external.get("input_source"), "input_dataset")
    same_artifact(reader, external.get("actual_stream_mode"), "actual_stream_mode")
    require(
        external.get("benchmark", {}).get("sha256")
        == "bc9516dae79482b897bf9c0477a14034e9dc7952106d5514f223d0c009f16140"
        and identity(source / "python/sglang/bench_serving.py")["sha256"]
        == external["benchmark"]["sha256"],
        "Numeric capture used another native benchmark source",
    )
    native_argv = point["numeric_client_command"][
        point["numeric_client_command"].index("--") + 1 :
    ]
    require(
        external.get("native_argv") == native_argv
        and typed_digest(external.get("contract"))
        == typed_digest(
            {"request_slots_R": R, "input_len": 16384, "output_len": 512, "seed": 1729}
        )
        and typed_digest(external.get("external_changes"))
        == typed_digest(
            {
                "seed": 1729,
                "return_logprob": True,
                "logprob_start_len": -1,
                "output_details": True,
                "warmup_requests": 0,
            }
        ),
        "Exact native CLI/seed/output details/warmup provenance differs",
    )
    actual_mode = reader.json("actual_stream_mode")
    require(
        actual_mode.get("status") == "passed_actual_cumulative_stream_mode"
        and actual_mode.get("incremental_streaming_output") is False
        and type(actual_mode.get("queried_monotonic_ns")) is int
        and actual_mode["queried_monotonic_ns"] > 0,
        "Missing actual cumulative native stream mode observation",
    )
    capture = reader.json("numeric_capture")
    same_artifact(reader, raw.get("numeric_capture"), "numeric_capture")
    same_artifact(reader, capture.get("before_HTTP"), "before_HTTP")
    same_artifact(reader, raw.get("numeric_before_HTTP"), "before_HTTP")
    contract = {
        "request_slots_R": R,
        "input_len": 16384,
        "output_len": 512,
        "seed": 1729,
    }
    require(
        capture.get("kind") == "source017_native_pressure_full_output_numeric_capture"
        and capture.get("status") == "passed_complete_capture"
        and capture.get("failure") is None
        and capture.get("source_marker") == MARKER
        and typed_digest(capture.get("contract")) == typed_digest(contract),
        "Full numeric capture contract/source/status differs",
    )
    before = reader.json("before_HTTP")
    bodies = [expected_HTTP_payload(prompt) for prompt in prompts]
    require(
        before.get("kind") == "first_R_fixed_numeric_pressure_before_HTTP"
        and before.get("source_marker") == MARKER
        and typed_digest(before.get("contract")) == typed_digest(contract)
        and typed_digest(before.get("input_ids")) == typed_digest(prompts)
        and typed_digest(before.get("exact_HTTP_payloads")) == typed_digest(bodies)
        and before.get("payloads_canonical_sha256") == input_digest(bodies),
        "Original beforeHTTP full inputs/seed/LP/payload bytes differ",
    )
    requests = capture.get("requests")
    require(
        isinstance(requests, list) and len(requests) == R,
        "Incomplete full first-R captured requests",
    )
    checked = [
        review_SSE_record(item, prompt, index, R)
        for index, (item, prompt) in enumerate(zip(requests, prompts))
    ]
    rids = [item["request_id"] for item in checked]
    require(len(set(rids)) == R, "Repeated pressure RID")
    native_proof = review_native_result(
        capture, reader.rows("native_output"), reader, "native_output"
    )
    same_artifact(reader, raw.get("original_native_output"), "native_output")
    trace = reader.rows("native_trace")
    same_artifact(reader, raw.get("native_trace"), "native_trace")
    idle = capture.get("native_idle")
    require(
        isinstance(idle, dict)
        and idle.get("status") == "passed_native_idle"
        and idle.get("request_ids") == rids,
        "Full native capture idle/RID order differs",
    )
    same_artifact(reader, idle.get("native_trace"), "native_trace")
    startup = review_startup_auxiliary(trace, rids)
    trajectory = review_trace(
        trace, rids, extra_request_ids=startup["extra_request_ids"]
    )
    require(
        idle.get("last_sequence") == trace[-1].get("last_sequence"),
        "Capture native idle boundary differs from complete raw trace",
    )
    same_artifact(reader, raw.get("Graph_sidecar"), "Graph_sidecar")
    graph = review_Graph(
        trace,
        reader.rows("Graph_sidecar"),
        observer,
        R=R,
        requested_Graph=True,
        decode_sequences=trajectory["decode_sequences"],
    )
    observations = review_observations(
        trace, arm=arm, R=R, configured=configured, calibrated=calibrated
    )
    reference = reader.json("reference")
    reference_group = next(
        item
        for item in request["control_groups"]
        if item["arm"] == "baseline" and item["eager"] is False
    )
    same_artifact(
        reader,
        reference.get("original_control_manifest"),
        reference_group["native_manifest"],
    )
    same_artifact(
        reader,
        reference.get("original_raw_round"),
        reference_group["rounds"][0]["raw_round"],
    )
    same_artifact(
        reader, reference.get("original_native_trace"), reference_group["native_trace"]
    )
    same_artifact(
        reader,
        reference.get("original_Graph_sidecar"),
        reference_group["Graph_sidecar"],
    )
    before_binding = reference.get("original_before_HTTP_binding")
    require(
        isinstance(before_binding, dict),
        "Normalized reference lacks original beforeHTTP binding",
    )
    same_artifact(
        reader,
        before_binding.get("before_HTTP"),
        reference_group["rounds"][0]["before_HTTP"],
    )
    same_artifact(
        reader,
        before_binding.get("binding"),
        reference_group["rounds"][0]["response_binding"],
    )
    reference_raw = reader.json(reference_group["rounds"][0]["raw_round"])
    require(
        reference.get("mode") == "Graph"
        and typed_digest(reference.get("responses"))
        == typed_digest(reference_raw.get("responses"))
        and before_binding.get("native_response_ids_in_original_order")
        == [response["meta_info"]["id"] for response in reference_raw["responses"]],
        "Normalized reference raw responses/RID binding differ from original baseline Graph round0",
    )
    require(
        reference.get("source_marker") == MARKER
        and reference.get("arm") == "baseline"
        and reference.get("request_slots_R") == R
        and typed_digest(reference.get("input_ids"))
        == typed_digest(control["reference"]["input_ids"]),
        "Pressure normalized reference source/R/input differs",
    )
    values = [raw_numeric(response) for response in reference.get("responses", [])]
    normalized_reference = {
        "input_ids": reference.get("input_ids"),
        "ids": [value[1] for value in values],
        "logprobs": [value[2] for value in values],
    }
    compare_complete(control["reference"], normalized_reference)
    pressure_normalized = {
        "input_ids": prompts,
        "ids": [item["ids"] for item in checked],
        "logprobs": [item["logprobs"] for item in checked],
    }
    error = compare_complete(control["reference"], pressure_normalized)
    owned = review_owned_teardown(raw, reader, point, trace)
    selected = max(observations, key=lambda row: row["measured_total_bytes"])
    budget = {
        **selected,
        "status": "passed",
        "scope": "calibrated_configured_cache_and_per_observation_unique_named_backend",
        "target_bytes": BUDGET,
        "aliases_deduplicated": True,
        "calibrated_backend_max_bytes": calibrated,
        "configured_cache_budget_bytes": configured,
        "allocator_budget_observation": {
            "status": "not_exposed_in_frozen_source",
            "bytes": None,
            "runtime_resolved_budget_proven": False,
            "actual_server_config_matches_command_and_calibration": config[
                "actual_server_config_matches_command_and_calibration"
            ],
        },
        "original_control_calibration_independently_recomputed": True,
        "calibration_trace_sha256s": control["calibration_trace_sha256s"][arm],
        "selected_observation_index": selected["observation_index"],
        "selected_observation_total_bytes": selected["measured_total_bytes"],
        "selected_observation_headroom_bytes": selected["observed_headroom_bytes"],
        "observations": observations,
        "unobserved_memory": UNKNOWN_MEMORY,
    }
    reader.unchanged()
    require(
        source_fingerprint(source) == CORE
        and benchmark_fingerprint(source) == BENCHMARK_CORE,
        "Source tree changed during independent review",
    )
    return {
        "kind": (
            "source017_capacity_CPU_fixture_raw_review_v2"
            if cpu_fixture
            else "source017_capacity_strict_raw_review_v2"
        ),
        "status": "passed",
        "all_required_gates_passed": True,
        "GPU_model_measurement": not cpu_fixture,
        "raw_modified": False,
        "reviewer": "independent CPU raw replay042",
        "source": {
            "commit": REPORT.COMMIT,
            "archive_sha256": REPORT.ARCHIVE,
            "core_files": 1973,
            "core_sha256": REPORT.CORE,
        },
        "gates": dict.fromkeys(REPORT.GATES, True),
        "artifact_identities": list(reader.records.values()),
        "point": {
            "arm": arm,
            "repeat": repeat,
            "case_id": raw["case_id"],
            "request_slots_R": R,
            "quest_rows_R": R,
            "client_concurrency_C": R,
            "requests_submitted": R,
            "requests_completed": R,
            "load_protocol": "finite_single_burst_first_R_16K_O512",
            "input_tokens": 16384,
            "output_tokens": 512,
            "context_tokens": 16898,
            "metadata_context_tokens": 16902,
            "summary_pages_P": 265,
            "NoPD": True,
            "cohort_barrier": False,
            "backing": "cpu_pinned_DDR",
            "backing_ratio": 8,
            "hot_tokens": 4096,
            "topK_tokens": 2048,
            "seed": 1729,
            "requested_Graph": True,
            "physical_KV_slots": selected["physical_KV_slots"],
            "configured_cache_budget_bytes": configured,
            "workload_input_sha256": INPUT_SHA,
        },
        "numeric_reference": {
            "status": "passed",
            "reference_arm": "original_FlashInfer_baseline",
            "reference_source_commit": REPORT.COMMIT,
            "reference_request_slots_R": R,
            "same_R_layout": True,
            "full_output_tokens_verified": 512,
            "full_actual_inputs_equal": True,
            "exact_greedy_token_match": True,
            "logprob_atol": 0.02,
            "max_abs_logprob_error": error,
            "validated_pressure_trajectory": True,
            "per_B_control_required": False,
            "full_large_HBM_model_proof": False,
            "reference_artifact_sha256": reader.record("reference")["sha256"],
        },
        "trajectory": {**trajectory, "actual_Graph_outcomes": graph},
        "budget_ledger": budget,
        "complete_HTTP": complete_HTTP_metrics(checked, trajectory),
        "native_result_binding": native_proof,
        "native_original_metrics": {
            "source_artifact": reader.record("native_output"),
            "mean_TTFT_ms": sum(
                item["native_request_metrics"]["ttft"] for item in requests
            )
            / R
            * 1000,
            "mean_request_TPOT_ms": sum(
                (
                    item["native_request_metrics"]["latency"]
                    - item["native_request_metrics"]["ttft"]
                )
                / 511
                for item in requests
            )
            / R
            * 1000,
            "mean_ITL_ms": sum(
                value
                for item in requests
                for value in item["native_request_metrics"]["itl"]
            )
            / (R * 511)
            * 1000,
            "rederived_from_monotonic_frame_clocks": False,
            "scope": "Aggregated unchanged native JSONL perf_counter fields after independent byte/RID/order/11-field binding. Native completion timing and HTTP-close timing differ; no equality or missing perf_counter timestamp reconstruction is claimed.",
        },
        "owned_teardown": owned,
        "control_scope": "Original rounds0/2 frozen first-R real16K; round1 original65/4097 synthetic; readiness I6/O8 and lifecycle fixtures separately bound. Calibration reuses every actual idle observation; performance uses only complete pressure RIDs.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(
        args.output.is_absolute() and args.output.drive.lower() == "d:",
        "Independent receipt must stay on D:",
    )
    request = decode_json(args.request.read_text(encoding="utf-8"))
    result = review(request)
    result["review_request"] = identity(args.request)
    REPORT.write_new(args.output, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "receipt": identity(args.output),
                "new_GPU_execution": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
