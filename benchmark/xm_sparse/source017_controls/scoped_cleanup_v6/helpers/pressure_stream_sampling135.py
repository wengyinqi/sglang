"""External numeric SSE capture around the unchanged native benchmark client.

Only the selected benchmark module's request function and session factory are
wrapped. JSON parsing is local to the response facade. All request bodies are
fsynced before HTTP; response records stay in CPU memory until native idle.
"""

import contextvars
import copy
import hashlib
import json
import math
import os
import time
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
import pressure_native_output_binding134 as NATIVE_BINDING

ACTIVE = contextvars.ContextVar("pressure_numeric034_request", default=None)
MAX_FRAME_BYTES = 2 << 20
MAX_TOTAL_FRAME_BYTES = 512 << 20
FROZEN_SOURCE_MARKER = {
    "source_commit": "3ca21f0089b30e13b254491f2b086f073ad11f10",
    "source_archive_sha256": "0398ab41b5220aa08fc083a3668541483bd967638270cea31e06cd45a9368e84",
    "provenance": "git_archive",
}


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def identity(path):
    path = Path(path)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def write_fsync_new(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


@dataclass(frozen=True)
class Contract:
    request_slots_R: int
    input_len: int = 16384
    output_len: int = 512
    seed: int = 1729

    def __post_init__(self):
        for name in ("request_slots_R", "input_len", "output_len", "seed"):
            value = getattr(self, name)
            require(type(value) is int and value > 0, f"Invalid {name}")


def expected_body(prompt, contract):
    require(isinstance(prompt, list) and len(prompt) == contract.input_len, "Invalid full frozen input shape")
    require(all(type(token) is int and token >= 0 for token in prompt), "Invalid frozen token ID")
    return {
        "input_ids": list(prompt),
        "sampling_params": {"temperature": 0.0, "max_new_tokens": contract.output_len, "ignore_eos": True, "sampling_seed": contract.seed},
        "stream": True, "lora_path": None, "return_logprob": True,
        "return_routed_experts": False, "logprob_start_len": -1,
    }


def numeric_arrays(data, expected_count):
    ids = data.get("output_ids")
    meta = data.get("meta_info")
    require(isinstance(meta, dict), "Missing native meta_info")
    pairs = meta.get("output_token_logprobs")
    require(isinstance(ids, list) and len(ids) == expected_count, "Missing complete cumulative output IDs; incremental streaming is unsupported")
    require(isinstance(pairs, list) and len(pairs) == expected_count, "Missing complete cumulative output logprobs")
    logprobs = []
    for token, pair in zip(ids, pairs):
        require(type(token) is int and token >= 0, "Invalid generated token ID")
        require(isinstance(pair, (list, tuple)) and len(pair) >= 2 and type(pair[1]) is int and pair[1] == token, "Output ID/logprob token binding differs")
        value = pair[0]
        require(type(value) in (int, float) and math.isfinite(value) and value <= 0, "Invalid output logprob")
        logprobs.append(float(value))
    return list(ids), logprobs


class RequestCapture:
    def __init__(self, collector, index):
        self.collector, self.index = collector, index
        self.frames = []
        self.rejected_frames = []
        self.request_id = None
        self.ids, self.logprobs = [], []
        self.finish_reason = None
        self.done_seen = False
        self.eof_seen = False
        self.post_started_ns = None
        self.closed_ns = None
        self.native_output = None
        self.capture_error = None
        self.http_response = None
        self.http_error_body = None

    def before_post(self, url, body):
        require(self.post_started_ns is None, "Repeated native HTTP POST")
        require(url.endswith("/generate"), "Numeric facade only supports native /generate")
        require(digest(body) == digest(self.collector.payloads[self.index]), "Actual HTTP body differs from fsynced first-R payload")
        self.post_started_ns = time.monotonic_ns()

    def on_chunk(self, chunk, received_ns=None):
        require(isinstance(chunk, bytes) and len(chunk) <= MAX_FRAME_BYTES, "Invalid or excessive SSE frame")
        stripped = chunk.strip()
        if not stripped:
            return
        require(not self.done_seen, "Frame after DONE")
        require(stripped.startswith(b"data: "), "Unexpected native SSE framing")
        raw = stripped[6:].decode("utf-8")
        now = time.monotonic_ns() if received_ns is None else received_ns
        require(type(now) is int and now > 0 and (not self.frames or now >= self.frames[-1]["received_monotonic_ns"]), "Nonmonotonic SSE arrival")
        if raw == "[DONE]":
            self.done_seen = True
            self.frames.append({"type": "done", "received_monotonic_ns": now, "raw_sse_utf8": raw})
            return
        require(len(self.frames) < self.collector.contract.output_len + 16, "SSE frame buffer limit exceeded")
        self.collector.total_bytes += len(chunk)
        require(self.collector.total_bytes <= MAX_TOTAL_FRAME_BYTES, "Total numeric SSE buffer limit exceeded")
        data = json.loads(raw)
        require(isinstance(data, dict) and "error" not in data, "Native SSE reported error")
        meta = data.get("meta_info")
        require(isinstance(meta, dict), "Missing native SSE metadata")
        rid = meta.get("id")
        require(isinstance(rid, str) and rid, "Missing native request ID")
        require(self.request_id in (None, rid), "Native request ID changed")
        self.request_id = rid
        count = meta.get("completion_tokens")
        require(type(count) is int and len(self.ids) <= count <= self.collector.contract.output_len, "Nonmonotonic or excessive completion tokens")
        require(meta.get("prompt_tokens") == self.collector.contract.input_len, "Actual prompt length differs from frozen input")
        ids, lp = numeric_arrays(data, count)
        require(ids[:len(self.ids)] == self.ids and lp[:len(self.logprobs)] == self.logprobs, "Cumulative numeric prefix changed")
        reason = meta.get("finish_reason")
        if reason is not None:
            require(isinstance(reason, dict) and reason.get("type") == "length" and type(reason.get("length")) is int and reason["length"] == count == self.collector.contract.output_len, "Abort or incomplete native finish")
            require(self.finish_reason in (None, reason), "Native finish reason changed")
            self.finish_reason = copy.deepcopy(reason)
        self.frames.append({
            "type": "numeric_sse", "received_monotonic_ns": now, "request_id": rid,
            "cumulative_completion_tokens": count, "new_tokens": count - len(self.ids),
            "cumulative_output_ids": ids, "cumulative_output_logprobs": lp,
            "finish_reason": copy.deepcopy(reason), "raw_sse_utf8": raw,
        })
        self.ids, self.logprobs = ids, lp

    def complete(self, output):
        self.native_output = asdict(output) if hasattr(output, "__dataclass_fields__") else dict(vars(output))
        self.closed_ns = time.monotonic_ns()

    def validate(self):
        require(self.capture_error is None, f"Numeric capture failed: {self.capture_error}")
        require(self.native_output and self.native_output.get("success") is True, "Native benchmark request failed")
        require(self.eof_seen and self.finish_reason is not None, "Incomplete numeric HTTP stream")
        require(len(self.ids) == len(self.logprobs) == self.collector.contract.output_len, "Missing full output numeric evidence")
        require(self.native_output.get("request_id") == self.request_id and self.native_output.get("output_len") == len(self.ids), "Native output/numeric binding differs")
        start = self.native_output.get("start_monotonic_ns")
        end = self.native_output.get("completion_monotonic_ns")
        require(type(start) is int and start > 0 and type(end) is int and end > 0 and type(self.post_started_ns) is int and self.post_started_ns > 0 and type(self.closed_ns) is int and self.closed_ns > 0 and start <= self.post_started_ns <= self.frames[0]["received_monotonic_ns"] <= self.frames[-1]["received_monotonic_ns"] <= end <= self.closed_ns, "Native/client clock binding differs")

    def record(self):
        return {
            "input_row_index": self.index, "input_ids_sha256": digest(self.collector.prompts[self.index]),
            "request_id": self.request_id, "post_started_monotonic_ns": self.post_started_ns,
            "HTTP_closed_monotonic_ns": self.closed_ns, "eof_seen": self.eof_seen, "done_seen": self.done_seen,
            "capture_error": self.capture_error, "frames": self.frames, "rejected_frames": self.rejected_frames,
            "output_ids": self.ids, "output_logprobs": self.logprobs, "finish_reason": self.finish_reason,
            "native_request_metrics": self.native_output,
            "HTTP_response": self.http_response, "HTTP_error_body": self.http_error_body,
        }


class ContentFacade:
    def __init__(self, original, capture):
        self.iterator, self.capture = original.__aiter__(), capture

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            chunk = await self.iterator.__anext__()
        except StopAsyncIteration:
            self.capture.eof_seen = True
            raise
        received_ns = time.monotonic_ns()
        try:
            self.capture.on_chunk(chunk, received_ns)
        except Exception as error:
            self.capture.capture_error = str(error)
            self.capture.rejected_frames.append({
                "received_monotonic_ns": received_ns, "bytes": len(chunk),
                "raw_bytes_sha256": hashlib.sha256(chunk).hexdigest(),
                "raw_bytes_hex": chunk.hex() if len(chunk) <= MAX_FRAME_BYTES else None,
                "oversized_frame_full_bytes_retained": len(chunk) <= MAX_FRAME_BYTES,
                "error": str(error),
            })
            raise
        return chunk


class ResponseFacade:
    def __init__(self, response, capture):
        self.response, self.capture = response, capture
        self.content = ContentFacade(response.content, capture)

    def __getattr__(self, name):
        return getattr(self.response, name)

    async def text(self):
        body = await self.response.text()
        raw = body.encode('utf-8')
        self.capture.http_error_body = {"text": body if len(raw) <= MAX_FRAME_BYTES else None, "bytes": len(raw), "utf8_sha256": hashlib.sha256(raw).hexdigest(), "full_text_retained": len(raw) <= MAX_FRAME_BYTES}
        return body


class PostFacade:
    def __init__(self, original, capture):
        self.original, self.capture = original, capture

    async def __aenter__(self):
        response = await self.original.__aenter__()
        self.capture.http_response = {"status": response.status, "reason": str(response.reason)}
        return ResponseFacade(response, self.capture)

    async def __aexit__(self, *args):
        return await self.original.__aexit__(*args)


class SessionFacade:
    def __init__(self, original, capture):
        self.original, self.capture = original, capture

    async def __aenter__(self):
        await self.original.__aenter__()
        return self

    async def __aexit__(self, *args):
        return await self.original.__aexit__(*args)

    def post(self, *, url, json, **kwargs):
        self.capture.before_post(url, json)
        return PostFacade(self.original.post(url=url, json=json, **kwargs), self.capture)


class Collector:
    def __init__(self, prompts, contract, output_dir, source_marker):
        require(len(prompts) == contract.request_slots_R, "first-R input count differs from request layout")
        require(len({digest(p) for p in prompts}) == len(prompts), "Repeated frozen input rows")
        self.prompts, self.contract = copy.deepcopy(prompts), contract
        self.payloads = [expected_body(p, contract) for p in prompts]
        self.output_dir, self.source_marker = Path(output_dir), source_marker
        self.requests, self.total_bytes = [], 0
        self.request_set_error = None
        self.prepared_identity = None
        self.native_configuration_path = None
        self.native_configuration_identity = None

    def set_native_configuration(self, path):
        require(self.native_configuration_path is None and not self.requests, "Repeated or late native configuration binding")
        NATIVE_BINDING.strict_configuration(path)
        self.native_configuration_path = Path(path)
        self.native_configuration_identity = identity(path)

    def prepare_before_HTTP(self):
        require(self.prepared_identity is None and not self.requests, "Repeated or late before-HTTP prepare")
        self.output_dir.mkdir(parents=True, exist_ok=False)
        target = self.output_dir / "actual-inputs-before-HTTP.json"
        write_fsync_new(target, {"schema_version": 1, "kind": "first_R_fixed_numeric_pressure_before_HTTP", "contract": asdict(self.contract), "source_marker": self.source_marker, "input_ids": self.prompts, "exact_HTTP_payloads": self.payloads, "payloads_canonical_sha256": digest(self.payloads)})
        self.prepared_identity = identity(target)

    @contextmanager
    def install(self, bench):
        require(self.prepared_identity is not None and not self.requests, "Numeric inputs must be fsynced before installation")
        require(not getattr(bench, "_pressure_numeric034_installed", False), "Duplicate numeric benchmark adapter")
        original_factory = bench._create_bench_client_session
        original_request = bench.async_request_sglang_generate
        original_mapping = dict(bench.ASYNC_REQUEST_FUNCS)
        original_benchmark = getattr(bench, "benchmark", None)

        async def benchmark(*args, **kwargs):
            rows = kwargs.get("input_requests")
            require(isinstance(rows, list) and len(rows) == self.contract.request_slots_R, "Original benchmark must bind complete first-R dataset before any request")
            require([row.prompt for row in rows] == self.prompts and all(row.prompt_len == self.contract.input_len and row.output_len == self.contract.output_len for row in rows), "Original benchmark first-R dataset values/order/shape differ")
            return await original_benchmark(*args, **kwargs)

        def session_factory():
            capture = ACTIVE.get()
            require(capture is not None, "Untracked native client session")
            return SessionFacade(original_factory(), capture)

        async def request(request_func_input, pbar=None):
            index = len(self.requests)
            try:
                require(self.request_set_error is None, f"Pressure request set was rejected: {self.request_set_error}")
                require(index < self.contract.request_slots_R, "Extra native benchmark request; warmup must be external")
                require(request_func_input.prompt == self.prompts[index] and request_func_input.prompt_len == self.contract.input_len and request_func_input.output_len == self.contract.output_len, "Native benchmark changed first-R input order or shape")
            except ValueError as error:
                self.request_set_error = str(error)
                raise
            capture = RequestCapture(self, index)
            self.requests.append(capture)
            token = ACTIVE.set(capture)
            try:
                output = await original_request(request_func_input=request_func_input, pbar=pbar)
                capture.complete(output)
                return output
            finally:
                ACTIVE.reset(token)

        bench._create_bench_client_session = session_factory
        bench.async_request_sglang_generate = request
        bench._pressure_numeric034_installed = True
        if original_benchmark is not None:
            bench.benchmark = benchmark
        for backend in ("sglang", "sglang-native"):
            if backend in bench.ASYNC_REQUEST_FUNCS:
                bench.ASYNC_REQUEST_FUNCS[backend] = request
        try:
            yield
        finally:
            bench._create_bench_client_session = original_factory
            bench.async_request_sglang_generate = original_request
            bench._pressure_numeric034_installed = False
            if original_benchmark is not None:
                bench.benchmark = original_benchmark
            bench.ASYNC_REQUEST_FUNCS.clear()
            bench.ASYNC_REQUEST_FUNCS.update(original_mapping)

    def validate_complete(self):
        require(self.request_set_error is None, f"Pressure request set was rejected: {self.request_set_error}")
        require(len(self.requests) == self.contract.request_slots_R, "Incomplete native pressure request set")
        for capture in self.requests:
            capture.validate()
        require(len({c.request_id for c in self.requests}) == len(self.requests), "Repeated server request ID")

    def flush_after_native_idle(self, idle_receipt, *, native_output_path=None):
        require(idle_receipt.get("status") == "passed_native_idle" and idle_receipt.get("request_ids") == [c.request_id for c in self.requests], "Missing current request-bound native idle proof")
        require(identity(self.prepared_identity["path"]) == self.prepared_identity, "Before-HTTP payload changed")
        failure = None
        try:
            self.validate_complete()
        except ValueError as error:
            failure = str(error)
        requests = [c.record() for c in self.requests]
        binding = None
        if failure is None:
            require(native_output_path is not None, "Successful capture requires original native output JSONL binding")
            require(self.native_configuration_path is not None and identity(self.native_configuration_path) == self.native_configuration_identity, "Native configuration not explicitly frozen before requests")
            binding = NATIVE_BINDING.bind_native_output(native_output_path, requests, native_configuration_path=self.native_configuration_path)
        result = {"schema_version": 1, "kind": "source017_native_pressure_full_output_numeric_capture", "status": "passed_complete_capture" if failure is None else "failed_complete_capture", "source_marker": self.source_marker, "contract": asdict(self.contract), "before_HTTP": self.prepared_identity, "native_idle": idle_receipt, "native_output_binding": binding, "failure": failure, "requests": requests, "capture_scope": "Fixed first-R inputs; originalnativeJSONL bytesSHA and11typed details arrays match captured native metrics; actual cumulative SSE IDs/logprobs/RIDs/arrival times retained. No standalone GPU or performance gate", "strict_numeric_correctness_proven": False}
        target = self.output_dir / "numeric-stream-capture.json"
        write_fsync_new(target, result)
        return result, identity(target)

    def save_failed_capture_after_native_attempt(self, *, native_attempt_closed, failure, idle_failure, native_output_path=None):
        """Persist terminal diagnostics without weakening complete/idle gates."""
        require(native_attempt_closed is True and isinstance(failure, str) and failure, "Only a closed failed native attempt may emit failure diagnostics")
        require(self.prepared_identity is not None and identity(self.prepared_identity["path"]) == self.prepared_identity, "Failure before-HTTP witness changed")
        def diagnostic(value):
            if type(value) is float and not math.isfinite(value):
                return {"nonfinite_python_value": repr(value)}
            if isinstance(value, dict):
                return {key: diagnostic(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [diagnostic(item) for item in value]
            return value
        result = {"schema_version": 1, "kind": "source017_failed_native_pressure_terminal_diagnostic", "status": "failed_terminal_capture", "source_marker": self.source_marker, "contract": asdict(self.contract), "before_HTTP": self.prepared_identity, "failure": failure, "native_attempt_returned_or_raised": True, "native_idle_proven": False, "native_idle_failure": str(idle_failure) if idle_failure is not None else None, "native_result_if_written": identity(native_output_path) if native_output_path is not None and Path(native_output_path).is_file() else None, "requests": diagnostic([capture.record() for capture in self.requests]), "strict_numeric_correctness_proven": False, "performance_result": False, "complete_success_capture": False, "scope": "Terminal failedattempt raw HTTP/rejectedSSE/partialIDs/LP/native metrics retained after nativeclient returns or raises. No request-boundidle or numeric/timing/performance gate is inferred."}
        target = self.output_dir / "failed-terminal-numeric-capture.json"
        write_fsync_new(target, result)
        return result, identity(target)


def native_idle_receipt(trace_path, request_ids):
    rows = [json.loads(line) for line in Path(trace_path).read_text().splitlines() if line.strip()]
    require(rows and rows[0].get("type") == "session" and rows[-1].get("type") == "idle_flush", "Native trace is not idle")
    forwards = [row for row in rows if row.get("type") == "forward"]
    require(forwards and [r.get("sequence") for r in forwards] == list(range(len(forwards))), "Incomplete native idle sequence")
    require(rows[-1].get("last_sequence") == len(forwards) - 1, "Incomplete final idle boundary")
    require(request_ids and all(isinstance(rid, str) and rid for rid in request_ids) and len(set(request_ids)) == len(request_ids), "Missing exact pressure request IDs")
    seen = {rid for row in forwards for rid in row.get("request_ids", [])}
    require(set(request_ids) <= seen, "Idle trace does not contain current pressure requests")
    return {"status": "passed_native_idle", "request_ids": request_ids, "native_trace": identity(trace_path), "last_sequence": len(forwards) - 1, "scope": "Current request membership present in complete native forward sequence followed by scheduler idle_flush"}


def validate_record(captured, contract, *, expected_prompt=None):
    """Replay every persisted raw SSE frame before accepting reloaded numerics."""
    require(isinstance(captured, dict) and captured.get("capture_error") is None and captured.get("rejected_frames") == [], "Rejected/incomplete stored numeric capture")
    require(type(captured.get("input_row_index")) is int and 0 <= captured["input_row_index"] < contract.request_slots_R, "Invalid stored input row index")
    if expected_prompt is not None:
        expected_body(expected_prompt, contract)
        require(captured.get("input_ids_sha256") == digest(expected_prompt), "Captured input token SHA differs")
    ids, lp = captured.get("output_ids"), captured.get("output_logprobs")
    require(isinstance(ids, list) and isinstance(lp, list) and len(ids) == len(lp) == contract.output_len, "Stored numeric output length differs")
    numeric_arrays({"output_ids": ids, "meta_info": {"output_token_logprobs": [[value, token] for token, value in zip(ids, lp)]}}, contract.output_len)
    frames = captured.get("frames")
    require(isinstance(frames, list) and frames, "Missing raw SSE frames")
    dummy = type("CPUReplayCollector", (), {"contract": contract, "total_bytes": 0})()
    replay = RequestCapture(dummy, captured["input_row_index"])
    for frame in frames:
        require(isinstance(frame, dict) and isinstance(frame.get("raw_sse_utf8"), str), "Missing raw SSE bytes")
        replay.on_chunk(("data: " + frame["raw_sse_utf8"] + "\n\n").encode(), frame.get("received_monotonic_ns"))
    require(digest(replay.frames) == digest(frames), "Stored normalized SSE rows differ from original raw frames")
    require(replay.ids == ids and replay.logprobs == lp and replay.request_id == captured.get("request_id") and replay.finish_reason == captured.get("finish_reason") and replay.done_seen is captured.get("done_seen"), "Stored final numeric arrays/RID/finish differ from raw SSE")
    native = captured.get("native_request_metrics")
    require(isinstance(native, dict), "Missing original native request metrics")
    require(type(native.get("prompt_len")) is int and native["prompt_len"] == contract.input_len and type(native.get("output_len")) is int and native["output_len"] == contract.output_len, "Original native input/output accounting differs")
    for field in ("ttft", "latency"):
        value = native.get(field)
        require(type(value) in (int, float) and math.isfinite(value) and value >= 0, "Invalid original native latency metric")
    require(native["latency"] >= native["ttft"], "Native TPOT has negative duration")
    native_frames = native.get("stream_frames")
    data_frames = [f for f in frames if f["type"] == "numeric_sse"]
    require(isinstance(native_frames, list) and len(native_frames) == len(data_frames), "Original native frame accounting differs")
    previous_native_when = None
    for observed, source in zip(native_frames, data_frames):
        require(type(observed.get("cumulative_completion_tokens")) is int and type(observed.get("new_tokens")) is int, "Original native token counts are not integers")
        require(observed.get("cumulative_completion_tokens") == source["cumulative_completion_tokens"] and observed.get("new_tokens") == source["new_tokens"] and observed.get("finish_reason") == source["finish_reason"], "Original native frame counts/finish differ")
        when = observed.get("received_monotonic_ns")
        require(type(when) is int and (previous_native_when is None or when >= previous_native_when) and source["received_monotonic_ns"] <= when <= native.get("completion_monotonic_ns", -1), "Original native frame clock differs")
        previous_native_when = when
    positive = [f for f in data_frames if f["new_tokens"] > 0]
    itls = native.get("itl")
    require(positive and isinstance(itls, list) and len(itls) == contract.output_len - positive[0]["new_tokens"] and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in itls), "Original native ITL accounting differs")
    replay.native_output = native
    replay.eof_seen = captured.get("eof_seen")
    replay.post_started_ns = captured.get("post_started_monotonic_ns")
    replay.closed_ns = captured.get("HTTP_closed_monotonic_ns")
    require(replay.eof_seen is True and type(replay.closed_ns) is int, "Stored HTTP stream did not close")
    replay.validate()
    return {"status": "passed_raw_SSE_numeric_and_native_accounting_replay", "output_len": contract.output_len, "numeric_frames": len(data_frames)}


def validate_capture_membership(capture_result, settings, reference_inputs, *, restored_native_trace_path=None):
    """Revalidate complete persisted request membership, including native idle."""
    require(isinstance(reference_inputs, list) and len(reference_inputs) == settings.request_slots_R and len({digest(p) for p in reference_inputs}) == settings.request_slots_R, "Repeated or incomplete first-R input rows")
    requests = capture_result.get("requests")
    require(isinstance(requests, list) and len(requests) == settings.request_slots_R, "Incomplete stored pressure request set")
    require(all(isinstance(r, dict) and type(r.get("input_row_index")) is int for r in requests) and [r["input_row_index"] for r in requests] == list(range(settings.request_slots_R)), "Stored first-R indices/order differ")
    rids = [r.get("request_id") for r in requests]
    require(all(isinstance(rid, str) and rid for rid in rids) and len(set(rids)) == len(rids), "Repeated stored server request ID")
    idle = capture_result.get("native_idle")
    require(isinstance(idle, dict) and idle.get("status") == "passed_native_idle" and idle.get("request_ids") == rids, "Stored native idle request order differs")
    trace_identity = idle.get("native_trace")
    require(isinstance(trace_identity, dict), "Missing stored native trace identity")
    trace_path = Path(restored_native_trace_path or trace_identity["path"])
    actual = identity(trace_path)
    require(all(actual[key] == trace_identity[key] for key in ("bytes", "sha256")), "Stored native idle trace bytes changed")
    observed = native_idle_receipt(trace_path, rids)
    require(observed["last_sequence"] == idle.get("last_sequence"), "Stored native idle final accounting differs")
    return {"status": "passed_complete_first_R_unique_RID_native_idle_membership", "request_slots_R": settings.request_slots_R, "last_sequence": observed["last_sequence"]}


def compare_reference(capture_result, reference_inputs, raw_responses, logprob_atol=0.02, *, restored_before_HTTP_path=None, restored_native_trace_path=None, restored_native_output_path=None, restored_native_configuration_path=None, restored_native_benchmark_path=None):
    require(type(logprob_atol) in (int, float) and logprob_atol == 0.02, "The frozen logprob tolerance is exactly0.02")
    require(capture_result.get("status") == "passed_complete_capture", "Numeric pressure capture failed")
    contract = capture_result["contract"]
    before_path = Path(restored_before_HTTP_path or capture_result["before_HTTP"]["path"])
    actual_before = identity(before_path)
    require(all(actual_before[key] == capture_result["before_HTTP"][key] for key in ("bytes", "sha256")), "Reference comparison before-HTTP identity changed")
    before = json.loads(before_path.read_text())
    require(before.get("schema_version") == 1 and before.get("kind") == "first_R_fixed_numeric_pressure_before_HTTP", "Wrong before-HTTP witness")
    require(capture_result.get("source_marker") == before.get("source_marker") == FROZEN_SOURCE_MARKER, "Before-HTTP/source017 identity differs")
    require(digest(before.get("contract")) == digest(contract), "Before-HTTP/output contract differs")
    require(reference_inputs == before["input_ids"], "Reference first-R input values/order differ")
    settings = Contract(**contract)
    require(len(reference_inputs) == settings.request_slots_R, "Before-HTTP first-R count differs")
    expected_payloads = [expected_body(prompt, settings) for prompt in reference_inputs]
    require(digest(before.get("exact_HTTP_payloads")) == digest(expected_payloads) == before.get("payloads_canonical_sha256"), "Before-HTTP exact payload contract differs")
    membership = validate_capture_membership(capture_result, settings, reference_inputs, restored_native_trace_path=restored_native_trace_path)
    native_binding = NATIVE_BINDING.validate_native_output_binding(capture_result, restored_path=restored_native_output_path, restored_native_configuration_path=restored_native_configuration_path, restored_native_benchmark_path=restored_native_benchmark_path)
    requests = capture_result["requests"]
    require(len(raw_responses) == len(requests) == contract["request_slots_R"], "Reference request count differs")
    max_error = 0.0
    for index, (captured, reference) in enumerate(zip(requests, raw_responses)):
        validate_record(captured, settings, expected_prompt=reference_inputs[index])
        ids, lp = numeric_arrays(reference, contract["output_len"])
        require(captured["input_row_index"] == index and captured["output_ids"] == ids, f"Greedy token IDs differ at input row{index}")
        errors = [abs(a - b) for a, b in zip(captured["output_logprobs"], lp)]
        require(len(errors) == contract["output_len"], "Incomplete reference logprob coverage")
        max_error = max(max_error, max(errors))
        if max(errors) > logprob_atol:
            position = errors.index(max(errors))
            raise ValueError(f"Output logprob limit exceeded: row{index},zero_based_token{position},error{errors[position]},reference{lp[position]},actual{captured['output_logprobs'][position]}")
    return {"status": "passed_full_output_numeric_reference", "request_slots_R": len(requests), "output_tokens_per_request": contract["output_len"], "all_greedy_token_ids_exact": True, "max_output_logprob_abs_error": max_error, "logprob_atol": logprob_atol, "complete_request_membership": membership, "original_native_output_binding": native_binding, "scope": "Same first-R input values/order and full requested output; reference provenance and actual mixed-B Graph scope must be validated separately"}


def frame_timing(captured, contract, *, expected_prompt=None, native_output_binding=None, restored_native_output_path=None, restored_native_configuration_path=None, restored_native_benchmark_path=None):
    validate_record(captured, contract, expected_prompt=expected_prompt)
    original_binding = NATIVE_BINDING.validate_native_request_binding(captured, native_output_binding, restored_path=restored_native_output_path, restored_native_configuration_path=restored_native_configuration_path, restored_native_benchmark_path=restored_native_benchmark_path)
    native = captured["native_request_metrics"]
    positive = [f for f in captured["frames"] if f["type"] == "numeric_sse" and f["new_tokens"] > 0]
    require(positive and native.get("success") is True, "No successful token-arrival timing")
    total = len(captured["output_ids"])
    first, last = positive[0]["received_monotonic_ns"], positive[-1]["received_monotonic_ns"]
    start = native["start_monotonic_ns"]
    require(total > 1 and first >= start and last >= first, "Invalid token-arrival clock scope")
    singleton_all = all(f["new_tokens"] == 1 for f in positive) and len(positive) == total
    singleton_gaps = [(b["received_monotonic_ns"] - a["received_monotonic_ns"]) / 1e6 for a, b in zip(positive, positive[1:]) if a["new_tokens"] == b["new_tokens"] == 1]
    return {
        "HTTP_TTFT_ms": (first - start) / 1e6,
        "native_HTTP_TTFT_ms": native["ttft"] * 1000,
        "native_HTTP_TPOT_ms": (native["latency"] - native["ttft"]) * 1000 / (total - 1),
        "token_arrival_TPOT_ms": (last - first) / 1e6 / (total - 1),
        "strict_all_token_HTTP_TBT_available": singleton_all,
        "strict_all_token_HTTP_TBT_ms": singleton_gaps if singleton_all else None,
        "singleton_pair_HTTP_TBT_ms": singleton_gaps,
        "positive_frames": len(positive), "multi_token_frames": sum(f["new_tokens"] > 1 for f in positive),
        "original_native_output_binding": original_binding,
        "scope": "Client HTTP receipt timing of revalidated raw cumulative SSE; incremental output is unsupported and rejected. Multi-token gaps are not divided into invented singleton TBT. Native benchmark throughput/TTFT/TPOT definitions remain in its unmodified output JSON; extra CPU capture overhead is present on every pressure arm.",
    }
