"""CPU-only numeric/transport guards using the actual frozen native client body."""
import ast
import asyncio
import copy
import dataclasses
import hashlib
import json
import os
import sys
import tempfile
import time
import traceback
import types
import typing
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import pressure_stream_numeric034 as N
import pressure_native_bench_entry034 as E
import pressure_native_output_binding029 as B

ROOT = Path(__file__).resolve().parent


def frame(count, *, rid="r10", prompt_len=4, total=3):
    ids = list(range(50, 50 + count))
    return {"output_ids": ids, "text": "" if count == 1 else "CPU fixture", "meta_info": {"id": rid, "prompt_tokens": prompt_len, "completion_tokens": count, "output_token_logprobs": [[-(i + 1) / 10, token, None] for i, token in enumerate(ids)], "finish_reason": {"type": "length", "length": total} if count == total else None}}


def wire(data):
    return ("data: " + json.dumps(data) + "\n\n").encode()


class AsyncLines:
    def __init__(self, rows):
        self.rows = iter(rows)
    def __aiter__(self):
        return self
    async def __anext__(self):
        await asyncio.sleep(0)
        try:
            return next(self.rows)
        except StopIteration:
            raise StopAsyncIteration


class Response:
    status, reason = 200, "OK"
    def __init__(self, rows):
        self.content = AsyncLines(rows)
    async def text(self):
        return "CPU fixture"


class CM:
    def __init__(self, value):
        self.value = value
    async def __aenter__(self):
        return self.value
    async def __aexit__(self, *args):
        return False


class NativeFixture:
    def __init__(self, testcase, make_rows=None):
        path = Path(os.environ.get("XM_PRESSURE_NATIVE_BENCH_SOURCE", str(ROOT.parent / "nsp017-prefetch001/raw/source-017/python/sglang/bench_serving.py")))
        raw = path.read_bytes()
        testcase.assertEqual(hashlib.sha256(raw).hexdigest(), E.BENCH_SHA)
        tree = ast.parse(raw.decode())
        nodes = [node for node in tree.body if isinstance(node, ast.ClassDef) and node.name in ("RequestFuncInput", "RequestFuncOutput") or isinstance(node, ast.AsyncFunctionDef) and node.name == "async_request_sglang_generate"]
        testcase.assertEqual(len(nodes), 3)
        self.module = types.ModuleType("CPU_frozen_native_client034")
        sys.modules[self.module.__name__] = self.module
        testcase.addCleanup(lambda: sys.modules.pop(self.module.__name__, None))
        self.posts = []
        outer = self
        class Session:
            async def __aenter__(self):
                return self
            async def __aexit__(self, *args):
                return False
            def post(self, *, url, json, headers):
                outer.posts.append(copy.deepcopy(json))
                rid = "r" + str(json["input_ids"][0])
                rows = make_rows(rid) if make_rows else [wire(frame(i, rid=rid)) for i in (0, 1, 2, 3)] + [b"data: [DONE]\n\n"]
                return CM(Response(rows))
        namespace = self.module.__dict__
        namespace.update(dataclass=dataclasses.dataclass, field=dataclasses.field, Optional=typing.Optional, Union=typing.Union, List=typing.List, Dict=typing.Dict, Any=typing.Any, tqdm=object, json=json, time=time, sys=sys, traceback=traceback, get_request_headers=lambda: {}, remove_prefix=lambda value, prefix: value[len(prefix):] if value.startswith(prefix) else value, _create_bench_client_session=Session)
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
        self.module.args = NS(disable_ignore_eos=False, disable_stream=False, return_logprob=True, return_routed_experts=False, logprob_start_len=-1, top_logprobs_num=0, token_ids_logprob=None, output_details=True)
        self.module.ASYNC_REQUEST_FUNCS = {"sglang": self.module.async_request_sglang_generate, "sglang-native": self.module.async_request_sglang_generate}

    async def request_all(self, prompts, contract):
        async def one(prompt):
            request = self.module.RequestFuncInput(prompt=prompt, api_url="http://CPU-fixture/generate", prompt_len=contract.input_len, output_len=contract.output_len, model="CPU_fixture_not_GPU_model", lora_name=None, image_data=None, extra_request_body={"sampling_params": N.expected_body(prompt, contract)["sampling_params"]})
            return await self.module.ASYNC_REQUEST_FUNCS["sglang"](request)
        return await asyncio.gather(*(one(prompt) for prompt in prompts))


class NumericTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.contract = N.Contract(2, input_len=4, output_len=3)
        self.prompts = [[10, 11, 12, 13], [20, 21, 22, 23]]
        self.collector = N.Collector(self.prompts, self.contract, self.root / "capture", dict(N.FROZEN_SOURCE_MARKER))

    def native(self, make_rows=None):
        native = NativeFixture(self, make_rows)
        self.collector.prepare_before_HTTP()
        before = self.collector.prepared_identity
        with self.collector.install(native.module):
            outputs = asyncio.run(native.request_all(self.prompts, self.contract))
        self.assertEqual(N.identity(before["path"]), before)
        return native, outputs

    def idle(self, missing=False):
        rids = [capture.request_id for capture in self.collector.requests]
        path = self.root / "forward.jsonl"
        rows = [{"type": "session"}] + [{"type": "forward", "sequence": index, "request_ids": [rid], "success": True, "forward_mode": "decode"} for index, rid in enumerate(rids[:1] if missing else rids)]
        rows.append({"type": "idle_flush", "last_sequence": len(rows) - 2})
        path.write_text("\n".join(map(json.dumps, rows)) + "\n")
        return N.native_idle_receipt(path, rids)

    def complete(self):
        self.native()
        result, record = self.collector.flush_after_native_idle(self.idle(), native_output_path=self.native_output_fixture())
        self.assertEqual(result["status"], "passed_complete_capture")
        return result

    def native_output_fixture(self):
        requests = [c.record() for c in self.collector.requests]
        result = {"completed":len(requests),"stream_timing_contract":dict(B.TIMING_CONTRACT)}
        result.update({field:[r["native_request_metrics"][native] for r in requests] for field,native in B.DETAIL_FIELDS.items()})
        path = self.root/'synthetic-native-output.jsonl'
        path.write_text(json.dumps(result)+'\n')
        return path

    def test_frozen_native_function_preserved_numeric_and_metric_outputs(self):
        native, outputs = self.native()
        self.assertTrue(all(output.success for output in outputs))
        self.assertEqual(len(native.posts), 2)
        self.assertEqual(native.posts, self.collector.payloads)
        self.collector.validate_complete()
        for capture, output in zip(self.collector.requests, outputs):
            self.assertEqual(capture.ids, [50, 51, 52])
            self.assertEqual(capture.logprobs, [-0.1, -0.2, -0.3])
            self.assertEqual(capture.native_output["ttft"], output.ttft)
            self.assertEqual(len(capture.frames), 5)
            self.assertEqual(output.stream_frames[1]["new_tokens"], 1)
            self.assertGreater(output.ttft, 0)

    def test_empty_text_token_and_metadata_frame_are_retained(self):
        self.native()
        first = self.collector.requests[0]
        self.assertEqual(first.frames[0]["new_tokens"], 0)
        self.assertEqual(json.loads(first.frames[1]["raw_sse_utf8"])["text"], "")
        self.assertEqual(first.frames[1]["new_tokens"], 1)
        self.assertEqual(len(first.ids), 3)

    def test_beforeHTTP_required_and_firstR_order_exact(self):
        native = NativeFixture(self)
        with self.assertRaises(ValueError):
            with self.collector.install(native.module):
                pass
        self.collector.prepare_before_HTTP()
        with self.collector.install(native.module), self.assertRaises(ValueError):
            asyncio.run(native.request_all(list(reversed(self.prompts)), self.contract))
        self.assertEqual(native.posts, [])

    def test_body_mismatch_is_rejected_before_transport(self):
        self.collector.prepare_before_HTTP()
        capture = N.RequestCapture(self.collector, 0)
        for key, value in (("return_logprob", False), ("return_logprob", 1), ("stream", False), ("logprob_start_len", 0)):
            body = copy.deepcopy(self.collector.payloads[0])
            body[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                capture.before_post("http://CPU/generate", body)

    def test_no_response_disk_write_until_native_idle_and_singleton_TBT(self):
        self.native()
        self.assertFalse((self.collector.output_dir / "numeric-stream-capture.json").exists())
        result, record = self.collector.flush_after_native_idle(self.idle(), native_output_path=self.native_output_fixture())
        self.assertTrue(Path(record["path"]).is_file())
        timing = N.frame_timing(result["requests"][0], self.contract, expected_prompt=self.prompts[0], native_output_binding=result["native_output_binding"])
        self.assertTrue(timing["strict_all_token_HTTP_TBT_available"])
        self.assertEqual(len(timing["strict_all_token_HTTP_TBT_ms"]), 2)
        self.assertGreaterEqual(timing["HTTP_TTFT_ms"], 0)

    def test_multipletoken_frames_do_not_fabricate_singleton_TBT(self):
        self.native(lambda rid: [wire(frame(2, rid=rid)), wire(frame(3, rid=rid)), b"data: [DONE]\n"])
        result, _ = self.collector.flush_after_native_idle(self.idle(), native_output_path=self.native_output_fixture())
        timing = N.frame_timing(result["requests"][0], self.contract, expected_prompt=self.prompts[0], native_output_binding=result["native_output_binding"])
        self.assertFalse(timing["strict_all_token_HTTP_TBT_available"])
        self.assertIsNone(timing["strict_all_token_HTTP_TBT_ms"])
        self.assertEqual(timing["singleton_pair_HTTP_TBT_ms"], [])

    def test_local_module_restoration_and_no_global_json_patch(self):
        native = NativeFixture(self)
        factory, request, mapping, loads = native.module._create_bench_client_session, native.module.async_request_sglang_generate, dict(native.module.ASYNC_REQUEST_FUNCS), json.loads
        self.collector.prepare_before_HTTP()
        with self.collector.install(native.module):
            asyncio.run(native.request_all(self.prompts, self.contract))
        self.assertIs(native.module._create_bench_client_session, factory)
        self.assertIs(native.module.async_request_sglang_generate, request)
        self.assertEqual(native.module.ASYNC_REQUEST_FUNCS, mapping)
        self.assertIs(json.loads, loads)

    def test_numeric_rejection_matrix(self):
        changes = [
            lambda d: d.pop("output_ids"),
            lambda d: d["output_ids"].pop(),
            lambda d: d["meta_info"].pop("output_token_logprobs"),
            lambda d: d["meta_info"]["output_token_logprobs"].pop(),
            lambda d: d["meta_info"].update(completion_tokens=True),
            lambda d: d["meta_info"].update(prompt_tokens=5),
            lambda d: d["meta_info"].update(id="changed"),
            lambda d: d["meta_info"]["output_token_logprobs"][0].__setitem__(0, -0.11),
            lambda d: d["meta_info"]["output_token_logprobs"][1].__setitem__(0, float("nan")),
            lambda d: d["meta_info"]["output_token_logprobs"][1].__setitem__(0, True),
            lambda d: d["meta_info"]["output_token_logprobs"][1].__setitem__(1, 999),
            lambda d: d["meta_info"].update(finish_reason={"type": "abort"}),
        ]
        for index, change in enumerate(changes):
            capture = N.RequestCapture(self.collector, 0)
            capture.on_chunk(wire(frame(1)), 100)
            bad = frame(2)
            change(bad)
            with self.subTest(index=index), self.assertRaises(ValueError):
                capture.on_chunk(wire(bad), 101)

    def test_rejected_numeric_SSE_raw_is_retained_and_failure_not_promoted(self):
        def rows(rid):
            bad = frame(2, rid=rid)
            bad["meta_info"]["output_token_logprobs"][0][0] = -0.11
            return [wire(frame(1, rid=rid)), wire(bad)]
        _, outputs = self.native(rows)
        self.assertTrue(all(not output.success for output in outputs))
        result, _ = self.collector.flush_after_native_idle(self.idle(), native_output_path=self.native_output_fixture())
        self.assertEqual(result["status"], "failed_complete_capture")
        rejected = result["requests"][0]["rejected_frames"][0]
        self.assertIsNotNone(rejected["raw_bytes_hex"])
        self.assertIn("Cumulative numeric prefix", rejected["error"])

    def test_eof_full_finish_is_complete_but_partial_and_DONE_alone_fail(self):
        self.native(lambda rid: [wire(frame(i, rid=rid)) for i in (1, 2, 3)])
        self.collector.validate_complete()
        self.assertFalse(self.collector.requests[0].done_seen)
        for index, rows in enumerate(([wire(frame(1))], [b"data: [DONE]\n"])):
            collector = N.Collector([[1, 2, 3, 4]], N.Contract(1, 4, 3), self.root / str(index), {})
            collector.prepare_before_HTTP()
            capture = N.RequestCapture(collector, 0)
            for row in rows:
                capture.on_chunk(row)
            capture.eof_seen = True
            capture.native_output = {"success": True}
            with self.assertRaises(ValueError):
                capture.validate()

    def test_native_idle_rejects_stale_membership_and_bad_boundary(self):
        self.native()
        with self.assertRaises(ValueError):
            self.idle(missing=True)
        path = self.root / "forward.jsonl"
        path.write_text(json.dumps({"type": "session"}) + "\n" + json.dumps({"type": "forward", "sequence": 0, "request_ids": ["r10", "r20"]}) + "\n" + json.dumps({"type": "idle_flush", "last_sequence": 2}) + "\n")
        with self.assertRaises(ValueError):
            N.native_idle_receipt(path, ["r10", "r20"])

    def test_reference_exact_ID_and_full_LP_tolerance_002(self):
        capture = self.complete()
        raw = [frame(3, rid="reference0"), frame(3, rid="reference1")]
        proof = N.compare_reference(capture, self.prompts, raw)
        self.assertEqual(proof["max_output_logprob_abs_error"], 0)
        for change in (lambda r: r[0]["output_ids"].__setitem__(0, 999), lambda r: r[0]["meta_info"]["output_token_logprobs"][1].__setitem__(0, -0.231)):
            altered = copy.deepcopy(raw)
            change(altered)
            with self.assertRaises(ValueError):
                N.compare_reference(capture, self.prompts, altered)
        with self.assertRaises(ValueError):
            N.compare_reference(capture, list(reversed(self.prompts)), raw)
        for atol in (0.03, True, 0.001):
            with self.assertRaises(ValueError):
                N.compare_reference(capture, self.prompts, raw, atol)

    def test_restored_beforeHTTP_replay_hash_bound_and_changed_raw_rejected(self):
        capture = self.complete()
        raw = [frame(3), frame(3)]
        restored = self.root / "restored-before-HTTP.json"
        restored.write_bytes(Path(capture["before_HTTP"]["path"]).read_bytes())
        self.assertEqual(N.compare_reference(capture, self.prompts, raw, restored_before_HTTP_path=restored)["status"], "passed_full_output_numeric_reference")
        restored.write_text("{}")
        with self.assertRaises(ValueError):
            N.compare_reference(capture, self.prompts, raw, restored_before_HTTP_path=restored)

    def test_complete_dataset_is_checked_before_any_native_request(self):
        native = NativeFixture(self)
        calls = []
        async def original_benchmark(*args, **kwargs):
            calls.append(kwargs)
        native.module.benchmark = original_benchmark
        self.collector.prepare_before_HTTP()
        rows = [NS(prompt=p, prompt_len=4, output_len=3) for p in reversed(self.prompts)]
        with self.collector.install(native.module), self.assertRaises(ValueError):
            asyncio.run(native.module.benchmark(input_requests=rows))
        self.assertEqual(calls, [])
        self.assertEqual(native.posts, [])
        self.assertIs(native.module.benchmark, original_benchmark)

    def test_duplicate_install_and_frame_clock_limits_rejected(self):
        native = NativeFixture(self)
        self.collector.prepare_before_HTTP()
        with self.collector.install(native.module), self.assertRaises(ValueError):
            with self.collector.install(native.module):
                pass
        capture = N.RequestCapture(self.collector, 0)
        capture.on_chunk(wire(frame(1)), 100)
        with self.assertRaises(ValueError):
            capture.on_chunk(wire(frame(2)), 99)
        with self.assertRaises(ValueError):
            capture.on_chunk(b"x" * (N.MAX_FRAME_BYTES + 1), 101)
        self.collector.total_bytes = N.MAX_TOTAL_FRAME_BYTES
        with self.assertRaises(ValueError):
            capture.on_chunk(wire(frame(2)), 101)

    def test_native_entry_guard_matrix_and_explicit_uniform_instrumentation(self):
        contract = N.Contract(14)
        input_path = self.root / "frozen.json"
        options = NS(xm_input_json=input_path, xm_input_sha256="frozen_fixture_sha")
        base = NS(backend="sglang", dataset_name="frozen-ids", dataset_path=str(input_path), frozen_ids_sha256="frozen_fixture_sha", num_prompts=14, max_concurrency=14, random_input_len=16384, random_output_len=512, random_range_ratio=1, request_rate=float("inf"), tokenize_prompt=True, disable_stream=False, disable_ignore_eos=False, fake_prefill=False, output_file=str(self.root / "native.json"), extra_request_body=None, seed=999, warmup_requests=1, return_logprob=False)
        valid = E.validate_native_args(copy.deepcopy(base), options, contract)
        self.assertEqual(valid.seed, 1729)
        self.assertTrue(valid.return_logprob and valid.output_details)
        self.assertEqual(valid.warmup_requests, 0)
        for key, value in (("backend", "other"), ("max_concurrency", 13), ("num_prompts", 15), ("random_output_len", 128), ("disable_stream", True), ("disable_ignore_eos", True), ("fake_prefill", True), ("request_rate", 1), ("extra_request_body", '{"other":1}')):
            altered = copy.deepcopy(base)
            setattr(altered, key, value)
            with self.subTest(key=key), self.assertRaises(ValueError):
                E.validate_native_args(altered, options, contract)

    def test_stored_capture_NaN_extra_LP_ID_and_clock_mutations_rejected(self):
        capture = self.complete()
        raw = [frame(3), frame(3)]
        changes = [
            lambda r: r["output_logprobs"].__setitem__(0, float("nan")),
            lambda r: r["output_logprobs"].__setitem__(0, True),
            lambda r: r["output_logprobs"].append(-0.3),
            lambda r: r["output_logprobs"].pop(),
            lambda r: r["output_ids"].__setitem__(0, True),
            lambda r: r["output_ids"].__setitem__(0, -1),
            lambda r: r["frames"][-1].__setitem__("received_monotonic_ns", r["native_request_metrics"]["completion_monotonic_ns"] + 1),
            lambda r: r["native_request_metrics"].__setitem__("latency", float("inf")),
            lambda r: r["native_request_metrics"]["stream_frames"].pop(),
            lambda r: r["native_request_metrics"]["stream_frames"][1].__setitem__("cumulative_completion_tokens", True),
            lambda r: r["native_request_metrics"]["stream_frames"][1].__setitem__("new_tokens", True),
            lambda r: r["native_request_metrics"]["stream_frames"][0].__setitem__("received_monotonic_ns", r["native_request_metrics"]["completion_monotonic_ns"] + 1),
            lambda r: r["native_request_metrics"]["itl"].append(0),
            lambda r: r["native_request_metrics"]["itl"].__setitem__(0, float("nan")),
            lambda r: r["frames"][1]["cumulative_output_ids"].__setitem__(0, 999),
            lambda r: r.__setitem__("input_ids_sha256", "0" * 64),
            lambda r: r.__setitem__("done_seen", False),
            lambda r: r["native_request_metrics"].__setitem__("start_monotonic_ns", -1),
            lambda r: r.__setitem__("post_started_monotonic_ns", 0),
            lambda r: r.__setitem__("HTTP_closed_monotonic_ns", True),
        ]
        for index, change in enumerate(changes):
            altered = copy.deepcopy(capture)
            change(altered["requests"][0])
            with self.subTest(index=index), self.assertRaises(ValueError):
                N.compare_reference(altered, self.prompts, raw)
            with self.subTest(timing_index=index), self.assertRaises(ValueError):
                N.frame_timing(altered["requests"][0], self.contract, expected_prompt=self.prompts[0], native_output_binding=altered["native_output_binding"])

    def test_native_nonmonotonic_clock_is_rejected_with_explicit_distinct_times(self):
        capture = self.complete()["requests"][0]
        native = capture["native_request_metrics"]
        native["start_monotonic_ns"] = 10000
        capture["post_started_monotonic_ns"] = 10001
        for index, row in enumerate(capture["frames"]):
            row["received_monotonic_ns"] = 10002 + index
        for index, row in enumerate(native["stream_frames"]):
            row["received_monotonic_ns"] = 10012 + index
        native["completion_monotonic_ns"] = 10030
        capture["HTTP_closed_monotonic_ns"] = 10040
        N.validate_record(capture, self.contract, expected_prompt=self.prompts[0])
        native["stream_frames"][0]["received_monotonic_ns"] = 10025
        with self.assertRaisesRegex(ValueError, "native frame clock"):
            N.validate_record(capture, self.contract, expected_prompt=self.prompts[0])

    def test_reloaded_full_capture_duplicate_RID_and_idle_mutations_rejected(self):
        capture = self.complete()
        raw = [frame(3), frame(3)]
        duplicate = copy.deepcopy(capture)
        duplicate["requests"][1] = copy.deepcopy(duplicate["requests"][0])
        duplicate["requests"][1]["input_row_index"] = 1
        duplicate["requests"][1]["input_ids_sha256"] = N.digest(self.prompts[1])
        N.validate_record(duplicate["requests"][1], self.contract, expected_prompt=self.prompts[1])
        with self.assertRaisesRegex(ValueError, "Repeated stored server request ID"):
            N.compare_reference(duplicate, self.prompts, raw)
        for mutate in (
            lambda d: d["requests"][1].__setitem__("input_row_index", 0),
            lambda d: d["native_idle"].__setitem__("request_ids", ["stale", "r20"]),
            lambda d: d["native_idle"].__setitem__("last_sequence", 99),
            lambda d: d["native_idle"]["native_trace"].__setitem__("sha256", "0" * 64),
        ):
            altered = copy.deepcopy(capture)
            mutate(altered)
            with self.assertRaises(ValueError):
                N.compare_reference(altered, self.prompts, raw)

    def test_reloaded_first_R_inputs_must_be_unique(self):
        capture = self.complete()
        before = json.loads(Path(capture["before_HTTP"]["path"]).read_text())
        repeated = [self.prompts[0], self.prompts[0]]
        before["input_ids"] = repeated
        before["exact_HTTP_payloads"] = [N.expected_body(p, self.contract) for p in repeated]
        before["payloads_canonical_sha256"] = N.digest(before["exact_HTTP_payloads"])
        altered_path = self.root / "duplicate-first-R.json"
        N.write_fsync_new(altered_path, before)
        capture["before_HTTP"] = N.identity(altered_path)
        with self.assertRaisesRegex(ValueError, "Repeated or incomplete first-R"):
            N.compare_reference(capture, repeated, [frame(3), frame(3)])

    def test_beforeHTTP_source_contract_and_flag_mutations_rejected(self):
        capture = self.complete()
        raw = [frame(3), frame(3)]
        for change in (lambda x: x.__setitem__("source_marker", {}), lambda x: x["contract"].__setitem__("output_len", 2)):
            altered = copy.deepcopy(capture)
            change(altered)
            with self.assertRaises(ValueError):
                N.compare_reference(altered, self.prompts, raw)
        before_path = Path(capture["before_HTTP"]["path"])
        before = json.loads(before_path.read_text())
        before["exact_HTTP_payloads"][0]["return_logprob"] = False
        mutated_path = self.root / "flag-OFF-before.json"
        N.write_fsync_new(mutated_path, before)
        altered = copy.deepcopy(capture)
        altered["before_HTTP"] = N.identity(mutated_path)
        with self.assertRaises(ValueError):
            N.compare_reference(altered, self.prompts, raw)

    def test_incremental_stream_output_is_explicitly_rejected(self):
        capture = N.RequestCapture(self.collector, 0)
        capture.on_chunk(wire(frame(1)), 100)
        incremental = frame(2)
        incremental["output_ids"] = incremental["output_ids"][-1:]
        incremental["meta_info"]["output_token_logprobs"] = incremental["meta_info"]["output_token_logprobs"][-1:]
        with self.assertRaisesRegex(ValueError, "incremental streaming is unsupported"):
            capture.on_chunk(wire(incremental), 101)

    def test_actual_server_cumulative_mode_must_be_explicit_false(self):
        self.assertEqual(E.probe_server_stream_mode({"incremental_streaming_output": False})["status"], "passed_actual_cumulative_stream_mode")
        for info in ({}, {"incremental_streaming_output": True}, {"incremental_streaming_output": 0}, {"incremental_streaming_output": "false"}, None):
            with self.subTest(info=info), self.assertRaises(ValueError):
                E.probe_server_stream_mode(info)

    def test_contradictory_finish_length_is_not_accepted(self):
        for value in (2, True, None):
            capture = N.RequestCapture(self.collector, 0)
            data = frame(3)
            data["meta_info"]["finish_reason"]["length"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                capture.on_chunk(wire(data))

    def test_missing_first_SSE_RID_emits_raw_failed_terminal_artifact(self):
        def malformed(rid):
            data = frame(0, rid=rid)
            del data["meta_info"]["id"]
            return [wire(data)]
        native = NativeFixture(self, malformed)
        self.collector.prepare_before_HTTP()
        async def requests():
            return await native.request_all(self.prompts, self.contract)
        def run(args):
            return asyncio.run(requests())
        with self.assertRaises(ValueError):
            E.run_and_capture_terminal(self.collector, native.module, NS(output_file=None), run, self.root/'no-idle-trace')
        failed = json.loads((self.root/'capture/failed-terminal-numeric-capture.json').read_text())
        self.assertEqual(failed["status"], "failed_terminal_capture")
        self.assertFalse(failed["native_idle_proven"] or failed["performance_result"] or failed["complete_success_capture"])
        self.assertIsNone(failed["requests"][0]["request_id"])
        raw = bytes.fromhex(failed["requests"][0]["rejected_frames"][0]["raw_bytes_hex"])
        self.assertEqual(json.loads(raw.decode().strip()[6:])["meta_info"]["completion_tokens"], 0)
        self.assertFalse((self.root/'capture/numeric-stream-capture.json').exists())

    def test_HTTP400_body_and_native_raise_are_retained_only_as_failure(self):
        capture = N.RequestCapture(self.collector, 0)
        response = Response([])
        response.status, response.reason = 400, "Bad Request"
        capture.http_response = {"status":400,"reason":"Bad Request"}
        facade = N.ResponseFacade(response, capture)
        self.assertEqual(asyncio.run(facade.text()), "CPU fixture")
        self.assertEqual(capture.http_error_body["text"], "CPU fixture")
        self.collector.prepare_before_HTTP()
        self.collector.requests.append(capture)
        result, record = self.collector.save_failed_capture_after_native_attempt(native_attempt_closed=True, failure="HTTP400", idle_failure="NoRID")
        self.assertEqual(result["requests"][0]["HTTP_response"]["status"], 400)
        self.assertEqual(result["requests"][0]["HTTP_error_body"]["utf8_sha256"], hashlib.sha256(b'CPU fixture').hexdigest())
        self.assertEqual(result["status"], "failed_terminal_capture")
        with self.assertRaises(ValueError):
            N.compare_reference(result, self.prompts, [frame(3),frame(3)])

    def test_entry_success_requires_native_output_binding_and_preserves_return(self):
        native = NativeFixture(self)
        self.collector.prepare_before_HTTP()
        native_result = {"CPU_fixture_native_result":True}
        output_path = self.root/'synthetic-native-output.jsonl'
        def run(args):
            asyncio.run(native.request_all(self.prompts,self.contract))
            self.native_output_fixture()
            return native_result
        with patch.object(E,'wait_idle',side_effect=lambda *args:self.idle()):
            result,capture,record = E.run_and_capture_terminal(self.collector,native.module,NS(output_file=output_path),run,self.root/'trace')
        self.assertIs(result,native_result)
        self.assertEqual(capture['native_output_binding']['status'],B.STATUS)
        self.assertEqual(N.compare_reference(capture,self.prompts,[frame(3),frame(3)])['original_native_output_binding']['status'],B.STATUS)
        with self.assertRaises(ValueError):
            N.frame_timing(capture['requests'][0],self.contract,expected_prompt=self.prompts[0])

    def test_missing_original_native_output_emits_failed_terminal_and_no_success(self):
        native = NativeFixture(self)
        self.collector.prepare_before_HTTP()
        def run(args):return asyncio.run(native.request_all(self.prompts,self.contract))
        with patch.object(E,'wait_idle',side_effect=lambda *args:self.idle()),self.assertRaises(ValueError):
            E.run_and_capture_terminal(self.collector,native.module,NS(output_file=self.root/'not-written.jsonl'),run,self.root/'trace')
        self.assertTrue((self.root/'capture/failed-terminal-numeric-capture.json').is_file())
        self.assertFalse((self.root/'capture/numeric-stream-capture.json').exists())

    def test_finite_native_metrics_replacements_require_original_file(self):
        capture=self.complete()
        for field,value in (('ttft',0.0),('latency',10.0),('itl',[1.0,1.0])):
            altered=copy.deepcopy(capture)
            altered['requests'][0]['native_request_metrics'][field]=value
            with self.subTest(field=field),self.assertRaises(ValueError):
                N.compare_reference(altered,self.prompts,[frame(3),frame(3)])
            with self.subTest(timingfield=field),self.assertRaises(ValueError):
                N.frame_timing(altered['requests'][0],self.contract,expected_prompt=self.prompts[0],native_output_binding=altered['native_output_binding'])


if __name__ == "__main__":
    unittest.main(verbosity=2)
