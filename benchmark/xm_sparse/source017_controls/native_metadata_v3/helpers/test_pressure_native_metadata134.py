"""CPU admission tests for the narrowly scoped native configuration seam."""

import ast
import copy
import json
import math
import os
from pathlib import Path
import tempfile
import unittest

import pressure_native_output_binding029 as OLD
import pressure_native_output_binding134 as B
import pressure_stream_sampling135 as N


E = Path(__file__).resolve().parent.parent
RAW = Path(os.environ.get("XM_FAILED126_ROOT", str(E / "sampling-pressure115-failure130-custody001/raw")))
P = RAW / "results/sampling-pressure115-R14-prepare121-001/prepared/repeat0-baseline"


class NativeMetadata134Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.native = P / "native.jsonl"
        cls.config = P / "numeric/external-native-configuration.json"
        cls.benchmark = RAW / "source-017/python/sglang/bench_serving.py"
        cls.original = json.loads((P / "numeric/failed-terminal-numeric-capture.json").read_text(encoding="utf-8"))
        cls.cfg = json.loads(cls.config.read_text(encoding="utf-8"))
        cls.origin = B.single_flag(cls.cfg["native_argv"], "--output-file")
        cls.binding = B.bind_native_output(cls.native, cls.original["requests"], native_configuration_path=cls.config, native_output_origin_path=cls.origin, restored_native_benchmark_path=cls.benchmark)
        cls.reference = json.loads((P.parent / "references/Graph-baseline-full512.json").read_text(encoding="utf-8"))
        cls.trace = next((P / "trace").glob("forward-*.jsonl"))
        cls.replay = {**cls.original, "status": "passed_complete_capture", "native_output_binding": cls.binding,
                      "native_idle": N.native_idle_receipt(cls.trace, [r["request_id"] for r in cls.original["requests"]])}

    def parse(self, text, argv=None):
        return B.parse_native_text(text, argv or ["--request-rate", "inf"])

    def validate(self, capture=None):
        return B.validate_native_output_binding(capture or self.replay, restored_path=self.native, restored_native_configuration_path=self.config, restored_native_benchmark_path=self.benchmark)

    def test_exact_config_Infinity_is_preserved_as_configuration(self):
        value, special = self.parse('{"request_rate":Infinity,"duration":1.25}')
        self.assertTrue(math.isinf(value["request_rate"]))
        self.assertEqual(special, [B.SPECIAL])
        self.assertEqual(value["duration"], 1.25)

    def test_NaN_rejected_even_at_configuration_path(self):
        with self.assertRaises(ValueError): self.parse('{"request_rate":NaN}')

    def test_negative_Infinity_rejected_even_at_configuration_path(self):
        with self.assertRaises(ValueError): self.parse('{"request_rate":-Infinity}')

    def test_nested_request_rate_Infinity_rejected(self):
        with self.assertRaises(ValueError): self.parse('{"request_rate":Infinity,"nested":{"request_rate":Infinity}}')

    def test_other_metadata_Infinity_rejected(self):
        with self.assertRaises(ValueError): self.parse('{"request_rate":Infinity,"server_info":{"unknown":Infinity}}')

    def test_all_11_detail_arrays_reject_nonfinite_values(self):
        for field in OLD.DETAIL_FIELDS:
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.parse('{"request_rate":Infinity,"' + field + '":[Infinity]}')

    def test_all_three_nonfinite_tokens_rejected_in_measurements(self):
        for token in ("Infinity", "-Infinity", "NaN"):
            with self.subTest(token=token), self.assertRaises(ValueError):
                self.parse('{"request_rate":Infinity,"duration":' + token + '}')

    def test_numeric_overflow_rejected_at_config_or_measurement(self):
        for text in ('{"request_rate":1e999}', '{"request_rate":Infinity,"duration":1e999}'):
            with self.subTest(text=text), self.assertRaises(ValueError): self.parse(text)

    def test_finite_missing_or_string_request_rate_not_reinterpreted(self):
        for text in ('{}', '{"request_rate":1.0}', '{"request_rate":"Infinity"}', '{"request_rate":true}'):
            with self.subTest(text=text), self.assertRaises(ValueError): self.parse(text)

    def test_duplicate_keys_rejected_at_every_depth(self):
        for text in ('{"request_rate":Infinity,"request_rate":Infinity}', '{"request_rate":Infinity,"nested":{"x":1,"x":2}}'):
            with self.subTest(text=text), self.assertRaises(ValueError): self.parse(text)

    def test_missing_duplicate_or_ambiguous_argv_rejected(self):
        for argv in (["--seed", "1729"], ["--request-rate", "inf", "--request-rate", "inf"], ["--request-rate", "inf", "--request-rate=inf"], ["--request-rate"]):
            with self.subTest(argv=argv), self.assertRaises(ValueError): self.parse('{"request_rate":Infinity}', argv)

    def test_finite_or_negative_rate_argv_rejected(self):
        for token in ("1", "-inf", "Infinity", "nan"):
            with self.subTest(token=token), self.assertRaises(ValueError): self.parse('{"request_rate":Infinity}', ["--request-rate", token])

    def test_original029_strict_rejection_unchanged(self):
        with self.assertRaisesRegex(ValueError, "Nonfinite native output JSON"):
            OLD._read_native(self.native)

    def test_original_jsonl_and_all14_native11_details_bind_without_edit(self):
        original = self.native.read_bytes()
        result = self.validate()
        self.assertEqual(result["request_slots_R"], 14)
        self.assertEqual(result["matched_detail_fields"], list(OLD.DETAIL_FIELDS))
        self.assertEqual(original, self.native.read_bytes())

    def test_failed_original_capture_cannot_be_accepted(self):
        with self.assertRaises(ValueError): self.validate(self.original)
        self.assertEqual(self.original["status"], "failed_terminal_capture")
        self.assertIs(self.original["strict_numeric_correctness_proven"], False)

    def test_changed_native_detail_binding_hash_rejected(self):
        capture = {**self.replay, "native_output_binding": copy.deepcopy(self.binding)}
        capture["native_output_binding"]["per_request_details_typed_sha256"][0] = "0" * 64
        with self.assertRaises(ValueError): self.validate(capture)

    def test_changed_native_request_identity_rejected(self):
        capture = {**self.replay, "requests": list(self.replay["requests"])}
        capture["requests"][0] = {**capture["requests"][0], "request_id": "changed"}
        with self.assertRaises(ValueError): self.validate(capture)

    def test_changed_raw_SHA_rejected(self):
        capture = {**self.replay, "native_output_binding": copy.deepcopy(self.binding)}
        capture["native_output_binding"]["native_output"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError): self.validate(capture)

    def test_changed_config_SHA_rejected(self):
        capture = {**self.replay, "native_output_binding": copy.deepcopy(self.binding)}
        capture["native_output_binding"]["native_configuration"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError): self.validate(capture)

    def test_changed_special_path_or_argv_digest_rejected(self):
        for field in ("config_metadata_special_values", "native_argv_typed_sha256"):
            capture = {**self.replay, "native_output_binding": copy.deepcopy(self.binding)}
            capture["native_output_binding"][field] = [] if field.endswith("values") else "0" * 64
            with self.subTest(field=field), self.assertRaises(ValueError): self.validate(capture)

    def test_wrong_benchmark_bytes_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "benchmark.py"
            bad.write_bytes(self.benchmark.read_bytes() + b"\n")
            with self.assertRaises(ValueError): B.strict_configuration(self.config, restored_native_benchmark_path=bad)

    def test_argv_output_origin_cannot_point_to_different_file(self):
        with self.assertRaises(ValueError):
            B.bind_native_output(self.native, self.original["requests"], native_configuration_path=self.config, native_output_origin_path="/different/native.jsonl", restored_native_benchmark_path=self.benchmark)

    def test_multirow_JSONL_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            bad = Path(directory) / "native.jsonl"
            bad.write_text('{"request_rate":Infinity}\n{"request_rate":Infinity}\n', encoding="utf-8")
            with self.assertRaises(ValueError): B._read_native(bad, native_argv=self.cfg["native_argv"])

    def test_new136_config_must_bind_actual134_tool(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            value = {**self.cfg, "kind": "explicit_source017_sampling_seed_native_config_rate_infinity_instrumentation_v2", "native_output_binding_tool": {"bytes": 1, "sha256": "0" * 64}, "native_config_special_value_contract": B.SPECIAL}
            path.write_text(json.dumps(value, allow_nan=False), encoding="utf-8")
            with self.assertRaises(ValueError): B.strict_configuration(path, restored_native_benchmark_path=self.benchmark)

    def test_all14_complete512_SSE_and_original_clock_gates(self):
        for i, request in enumerate(self.original["requests"]):
            result = N.frame_timing(request, N.Contract(**self.original["contract"]), expected_prompt=self.reference["input_ids"][i], native_output_binding=self.binding, restored_native_output_path=self.native, restored_native_configuration_path=self.config, restored_native_benchmark_path=self.benchmark)
            self.assertEqual(result["positive_frames"], 512)
            self.assertEqual(result["multi_token_frames"], 0)
            self.assertTrue(result["strict_all_token_HTTP_TBT_available"])

    def test_real_original_fixedB_reference_mismatch_remains_rejected(self):
        with self.assertRaisesRegex(ValueError, "Greedy token IDs differ at input row0"):
            N.compare_reference(self.replay, self.reference["input_ids"], self.reference["responses"], restored_before_HTTP_path=P / "numeric/actual-inputs-before-HTTP.json", restored_native_trace_path=self.trace, restored_native_output_path=self.native, restored_native_configuration_path=self.config, restored_native_benchmark_path=self.benchmark)

    def test_original_logprob_tolerance_stays_exactly002(self):
        for tolerance in (0.021, 0.2):
            with self.subTest(tolerance=tolerance), self.assertRaises(ValueError): N.compare_reference(self.replay, [], [], logprob_atol=tolerance)

    def test_original112_SSE_capture_classes_and_native_argument_gates_AST_exact(self):
        def nodes(name):
            return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse((E / "helpers" / name).read_text(encoding="utf-8")).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
        old, new = nodes("pressure_stream_sampling112.py"), nodes("pressure_stream_sampling135.py")
        for name in ("RequestCapture", "ContentFacade", "ResponseFacade", "PostFacade", "SessionFacade", "Contract", "expected_body", "numeric_arrays", "validate_record", "validate_capture_membership", "native_idle_receipt"):
            with self.subTest(node=name): self.assertEqual(old[name], new[name])
        oldentry, newentry = nodes("pressure_native_sampling_entry112.py"), nodes("pressure_native_sampling_entry136.py")
        for name in ("fixed_inputs", "wait_idle", "load_bench", "validate_native_args", "probe_server_stream_mode", "run_and_capture_terminal"):
            with self.subTest(node=name): self.assertEqual(oldentry[name], newentry[name])


if __name__ == "__main__":
    unittest.main()
