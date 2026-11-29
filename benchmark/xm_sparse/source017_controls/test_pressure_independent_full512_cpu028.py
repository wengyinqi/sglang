"""Independent synthetic full-O512 CPU guards; no server or model evidence."""

import asyncio
import json
import tempfile
import unittest
from pathlib import Path

import pressure_stream_numeric034 as N
from test_pressure_native_output_binding029 import write_fixture_native_output
from test_pressure_stream_numeric034 import NativeFixture, frame, wire


class IndependentFull512CPU(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.contract = N.Contract(2, input_len=16384, output_len=512)
        self.prompts = [list(range(10, 16394)), list(range(20, 16404))]

    def complete(self, counts=None):
        counts = list(range(513)) if counts is None else counts
        collector = N.Collector(
            self.prompts,
            self.contract,
            self.root / "capture",
            dict(N.FROZEN_SOURCE_MARKER),
        )
        native = NativeFixture(
            self,
            lambda rid: [
                wire(frame(count, rid=rid, prompt_len=16384, total=512))
                for count in counts
            ]
            + [b"data: [DONE]\n\n"],
        )
        collector.prepare_before_HTTP()
        with collector.install(native.module):
            outputs = asyncio.run(native.request_all(self.prompts, self.contract))
        self.assertTrue(all(output.success for output in outputs))
        trace = self.root / "forward.jsonl"
        rows = [
            {"type": "session"},
            {
                "type": "forward",
                "sequence": 0,
                "request_ids": [c.request_id for c in collector.requests],
            },
            {"type": "idle_flush", "last_sequence": 0},
        ]
        trace.write_text("\n".join(map(json.dumps, rows)) + "\n")
        native_output = self.root / "synthetic-native-result-details.jsonl"
        write_fixture_native_output(
            native_output, [c.record() for c in collector.requests]
        )
        capture, _ = collector.flush_after_native_idle(
            N.native_idle_receipt(trace, [c.request_id for c in collector.requests]),
            native_output_path=native_output,
        )
        self.assertEqual(capture["status"], "passed_complete_capture")
        references = [
            frame(512, rid="reference" + str(i), prompt_len=16384, total=512)
            for i in range(2)
        ]
        return capture, references

    def test_full512_native_body_numeric_reference_and_singleton_511_TBT(self):
        capture, references = self.complete()
        proof = N.compare_reference(capture, self.prompts, references)
        self.assertEqual(proof["output_tokens_per_request"], 512)
        self.assertEqual(proof["max_output_logprob_abs_error"], 0)
        for index, record in enumerate(capture["requests"]):
            timing = N.frame_timing(
                record,
                self.contract,
                expected_prompt=self.prompts[index],
                native_output_binding=capture["native_output_binding"],
            )
            self.assertTrue(timing["strict_all_token_HTTP_TBT_available"])
            self.assertEqual(len(timing["strict_all_token_HTTP_TBT_ms"]), 511)
            self.assertEqual(len(record["output_ids"]), 512)
            self.assertEqual(len(record["output_logprobs"]), 512)

    def test_tail_token511_numeric_mutation_rejected_after_complete_raw_replay(self):
        capture, references = self.complete(counts=[0, 128, 256, 512])
        record = capture["requests"][1]
        changed_value = (
            references[1]["meta_info"]["output_token_logprobs"][511][0] - 0.021
        )
        record["output_logprobs"][511] = changed_value
        final = next(
            row for row in reversed(record["frames"]) if row["type"] == "numeric_sse"
        )
        final["cumulative_output_logprobs"][511] = changed_value
        raw = json.loads(final["raw_sse_utf8"])
        raw["meta_info"]["output_token_logprobs"][511][0] = changed_value
        final["raw_sse_utf8"] = json.dumps(raw)
        N.validate_record(record, self.contract, expected_prompt=self.prompts[1])
        with self.assertRaisesRegex(ValueError, "zero_based_token511"):
            N.compare_reference(capture, self.prompts, references)

    def test_full512_multitoken_gaps_do_not_become_singleton_TBT(self):
        capture, references = self.complete(counts=[0, 128, 256, 512])
        N.compare_reference(capture, self.prompts, references)
        for index, record in enumerate(capture["requests"]):
            timing = N.frame_timing(
                record,
                self.contract,
                expected_prompt=self.prompts[index],
                native_output_binding=capture["native_output_binding"],
            )
            self.assertFalse(timing["strict_all_token_HTTP_TBT_available"])
            self.assertIsNone(timing["strict_all_token_HTTP_TBT_ms"])
            self.assertEqual(timing["singleton_pair_HTTP_TBT_ms"], [])
            self.assertEqual(timing["multi_token_frames"], 3)

    def test_full512_restored_beforeHTTP_and_trace_are_both_hash_bound(self):
        capture, references = self.complete(counts=[0, 512])
        before = self.root / "restored-before.json"
        before.write_bytes(Path(capture["before_HTTP"]["path"]).read_bytes())
        trace = self.root / "restored-native-forward.jsonl"
        trace.write_bytes(
            Path(capture["native_idle"]["native_trace"]["path"]).read_bytes()
        )
        native_output = self.root / "restored-native-result-details.jsonl"
        native_output.write_bytes(
            Path(capture["native_output_binding"]["native_output"]["path"]).read_bytes()
        )
        N.compare_reference(
            capture,
            self.prompts,
            references,
            restored_before_HTTP_path=before,
            restored_native_trace_path=trace,
            restored_native_output_path=native_output,
        )
        trace.write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "trace bytes changed"):
            N.compare_reference(
                capture,
                self.prompts,
                references,
                restored_before_HTTP_path=before,
                restored_native_trace_path=trace,
                restored_native_output_path=native_output,
            )
        trace.write_bytes(
            Path(capture["native_idle"]["native_trace"]["path"]).read_bytes()
        )
        native_output.write_text(native_output.read_text() + " ")
        with self.assertRaisesRegex(ValueError, "native output bytes/SHA changed"):
            N.compare_reference(
                capture,
                self.prompts,
                references,
                restored_before_HTTP_path=before,
                restored_native_trace_path=trace,
                restored_native_output_path=native_output,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
