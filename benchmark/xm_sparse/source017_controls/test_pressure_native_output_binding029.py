"""Independent CPU guards using actual frozen client function and mock SSE."""

import asyncio
import copy
import json
import tempfile
import unittest
from pathlib import Path

import pressure_native_output_binding029 as B
import pressure_stream_numeric034 as N
from test_pressure_stream_numeric034 import NativeFixture


def write_fixture_native_output(path, requests):
    """Synthetic native result_details fixture; not a producer provenance proof."""
    result = {
        "completed": len(requests),
        "stream_timing_contract": dict(B.TIMING_CONTRACT),
    }
    for field, native_field in B.DETAIL_FIELDS.items():
        result[field] = [
            row["native_request_metrics"][native_field] for row in requests
        ]
    Path(path).write_text(json.dumps(result) + "\n")
    return result


class NativeOutputBindingCPU(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.contract = N.Contract(2, 4, 3)
        self.prompts = [[10, 11, 12, 13], [20, 21, 22, 23]]
        collector = N.Collector(
            self.prompts,
            self.contract,
            self.root / "capture",
            dict(N.FROZEN_SOURCE_MARKER),
        )
        native = NativeFixture(self)
        collector.prepare_before_HTTP()
        with collector.install(native.module):
            outputs = asyncio.run(native.request_all(self.prompts, self.contract))
        self.assertTrue(all(output.success for output in outputs))
        self.requests = [request.record() for request in collector.requests]
        self.path = self.root / "unchanged-native-fixture.jsonl"
        self.result = write_fixture_native_output(self.path, self.requests)
        self.binding = B.bind_native_output(self.path, self.requests)
        self.capture = {
            "status": "passed_complete_capture",
            "requests": self.requests,
            "native_output_binding": self.binding,
        }

    def test_full_request_and_single_timing_bindings_match_original_details(self):
        full = B.validate_native_output_binding(self.capture)
        self.assertEqual(full["request_slots_R"], 2)
        self.assertEqual(len(full["matched_detail_fields"]), 11)
        for request in self.requests:
            proof = B.validate_native_request_binding(request, self.binding)
            self.assertEqual(proof["request_id"], request["request_id"])

    def test_finite_ttft_latency_and_itl_replacements_are_rejected(self):
        changes = [
            lambda native: native.__setitem__("ttft", native["ttft"] / 2),
            lambda native: native.__setitem__("latency", native["latency"] * 2),
            lambda native: native["itl"].__setitem__(0, 100.0),
        ]
        for index, change in enumerate(changes):
            altered = copy.deepcopy(self.capture)
            change(altered["requests"][0]["native_request_metrics"])
            with self.subTest(index=index), self.assertRaisesRegex(
                ValueError, "details differ"
            ):
                B.validate_native_output_binding(altered)
            with self.subTest(timing_index=index), self.assertRaisesRegex(
                ValueError, "details differ"
            ):
                B.validate_native_request_binding(altered["requests"][0], self.binding)

    def test_negative_start_and_boolean_integer_metadata_are_rejected(self):
        for field, value in (
            ("start_monotonic_ns", -1),
            ("start_monotonic_ns", True),
            ("prompt_len", True),
            ("output_len", True),
            ("completion_monotonic_ns", 0),
        ):
            altered = copy.deepcopy(self.capture)
            altered["requests"][0]["native_request_metrics"][field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                B.validate_native_output_binding(altered)

    def test_nested_frame_boolean_count_differs_from_original_integer(self):
        altered = copy.deepcopy(self.capture)
        altered["requests"][0]["native_request_metrics"]["stream_frames"][1][
            "new_tokens"
        ] = True
        with self.assertRaisesRegex(ValueError, "details differ"):
            B.validate_native_output_binding(altered)
        self.assertNotEqual(B.typed_digest(True), B.typed_digest(1))
        self.assertNotEqual(B.typed_digest(1), B.typed_digest(1.0))

    def test_restored_native_output_path_is_supported_and_hash_bound(self):
        restored = self.root / "D-restored-native-fixture.jsonl"
        restored.write_bytes(self.path.read_bytes())
        B.validate_native_output_binding(self.capture, restored_path=restored)
        B.validate_native_request_binding(
            self.requests[1], self.binding, restored_path=restored
        )
        restored.write_text(restored.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "bytes/SHA changed"):
            B.validate_native_output_binding(self.capture, restored_path=restored)

    def test_extra_result_row_duplicate_key_or_NaN_is_rejected(self):
        for index, raw in enumerate(
            (
                json.dumps(self.result) + "\n" + json.dumps(self.result),
                '{"completed":2,"completed":2}',
                '{"completed":NaN}',
            )
        ):
            path = self.root / (str(index) + ".jsonl")
            path.write_text(raw)
            with self.subTest(index=index), self.assertRaises(ValueError):
                B.bind_native_output(path, self.requests)

    def test_missing_short_or_extra_original_details_are_rejected(self):
        for index, mutate in enumerate(
            (
                lambda data: data.pop("ttfts"),
                lambda data: data["itls"].pop(),
                lambda data: data["request_ids"].append("extra"),
                lambda data: data.__setitem__("completed", True),
                lambda data: data["errors"].__setitem__(0, "HTTP400"),
            )
        ):
            data = copy.deepcopy(self.result)
            mutate(data)
            path = self.root / ("bad-" + str(index) + ".jsonl")
            path.write_text(json.dumps(data) + "\n")
            with self.subTest(index=index), self.assertRaises(ValueError):
                B.bind_native_output(path, self.requests)

    def test_failure_incomplete_EOF_or_request_order_cannot_be_bound_as_success(self):
        for index, mutate in enumerate(
            (
                lambda row: row.__setitem__("eof_seen", False),
                lambda row: row.__setitem__("capture_error", "rejected"),
                lambda row: row.__setitem__("rejected_frames", [{"raw": "failure"}]),
                lambda row: row["native_request_metrics"].__setitem__("success", False),
                lambda row: row.__setitem__("input_row_index", True),
            )
        ):
            rows = copy.deepcopy(self.requests)
            mutate(rows[0])
            with self.subTest(index=index), self.assertRaises(ValueError):
                B.bind_native_output(self.path, rows)
        with self.assertRaises(ValueError):
            B.bind_native_output(self.path, list(reversed(self.requests)))

    def test_binding_header_hashes_and_request_count_are_revalidated(self):
        for index, mutate in enumerate(
            (
                lambda proof: proof["native_output"].__setitem__("sha256", "0" * 64),
                lambda proof: proof["native_output"].__setitem__("bytes", True),
                lambda proof: proof.__setitem__("request_slots_R", True),
                lambda proof: proof["request_ids"].reverse(),
                lambda proof: proof["per_request_details_typed_sha256"].__setitem__(
                    0, "0" * 64
                ),
                lambda proof: proof.__setitem__("matched_detail_fields", []),
            )
        ):
            altered = copy.deepcopy(self.capture)
            mutate(altered["native_output_binding"])
            with self.subTest(index=index), self.assertRaises(ValueError):
                B.validate_native_output_binding(altered)

    def test_failed_capture_is_never_validated_as_success(self):
        altered = copy.deepcopy(self.capture)
        altered["status"] = "failed_terminal_capture"
        with self.assertRaisesRegex(ValueError, "failed native capture"):
            B.validate_native_output_binding(altered)


if __name__ == "__main__":
    unittest.main(verbosity=2)
