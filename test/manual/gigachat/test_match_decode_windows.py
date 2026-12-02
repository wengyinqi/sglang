"""Offline accounting fixtures; these do not represent model or GPU results."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("gigachat_match_test", ROOT / "benchmark/gigachat4/match_decode_windows.py")
MATCH = importlib.util.module_from_spec(spec)
spec.loader.exec_module(MATCH)


def frozen_rows(length=4):
    rows = []
    for ordinal in range(2):
        tokens = [ordinal + 1] * length
        rows.append({"source_id": f"document-{ordinal}", "input_ids": tokens,
                     "input_sha256": hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode("ascii")).hexdigest()})
    return rows


def raw(ids=("a", "b"), length=4):
    return {"request_ids": list(ids), "input_lens": [length] * len(ids), "generated_texts": ["answer-0", "answer-1"]}


def records(ids=("a", "b"), steps=40, prefix_steps=0, gap_ms=10, cuda_ms=5):
    rows = []
    for sequence in range(steps + prefix_steps):
        rows.append({"sequence": sequence, "forward_mode": "decode", "request_ids": list(ids),
                     "launch_monotonic_ns": 1_000_000_000 + int(sequence * gap_ms * 1e6), "cuda_seconds": cuda_ms / 1000})
    return rows


def window(first=4, right=35):
    return {"first_sequence": first, "right_boundary_sequence": right, "forward_records": right - first + 1}


def sample(ids=("a", "b"), length=4, first=4, right=35, prefix_steps=0, gap_ms=10, text_change=False):
    native = raw(ids, length)
    if text_change:
        native["generated_texts"][1] = "another answer"
    mapping = MATCH.request_mapping(native, frozen_rows(length), length)
    trace = records(ids, prefix_steps=prefix_steps, gap_ms=gap_ms)
    return {"key": (length, 2, 0), "mapping": mapping,
            "intervals": MATCH.interval_index(trace, mapping, [window(first, right)]), "evidence": {"fixture": "parser_only"}}


class MatchTests(unittest.TestCase):
    def test_native_ids_map_by_input_order_even_when_batch_order_is_reversed(self):
        cpu = sample()
        hbm = sample(ids=("right-b", "right-a"), gap_ms=5)
        self.assertEqual(hbm["mapping"]["right-b"]["source_id"], "document-0")
        trace = records(("right-a", "right-b"), gap_ms=5)
        hbm["intervals"] = MATCH.interval_index(trace, hbm["mapping"], [window()])
        pair = MATCH.compare_pair(cpu, hbm)
        self.assertEqual(pair["status"], "matched")
        self.assertEqual(pair["windows"][0]["cpu"]["measured_launch_intervals"], 31)
        self.assertEqual(pair["windows"][0]["left_decode_ordinals"], {"0": 5, "1": 5})
        self.assertAlmostEqual(pair["windows"][0]["hbm"]["scheduler_tokens_per_second"], 400)

    def test_decode_ordinals_are_counted_before_window_trim_and_align_progress(self):
        cpu = sample(first=4, right=35)
        hbm = sample(ids=("x", "y"), first=14, right=45, prefix_steps=10)
        pair = MATCH.compare_pair(cpu, hbm)
        self.assertEqual(pair["common_candidate_intervals"], 21)
        self.assertEqual(pair["windows"][0]["left_decode_ordinals"], {"0": 15, "1": 15})
        self.assertEqual(pair["windows"][0]["right_decode_ordinals"], {"0": 36, "1": 36})

    def test_two_short_common_fragments_are_not_joined_across_a_gap(self):
        cpu, hbm = sample(), sample(ids=("x", "y"))
        keys = sorted(hbm["intervals"], key=lambda key: hbm["intervals"][key]["first_sequence"])
        for key in keys[12:19]:
            del hbm["intervals"][key]
        pair = MATCH.compare_pair(cpu, hbm)
        self.assertEqual(pair["common_candidate_intervals"], 24)
        self.assertEqual(pair["status"], "no_common_windows")
        self.assertEqual(pair["windows"], [])

    def test_members_joining_at_different_progress_cannot_match_by_batch_alone(self):
        variants = []
        for ids, early_steps in ((["a", "b"], 5), (["x", "y"], 10)):
            mapping = MATCH.request_mapping(raw(ids), frozen_rows(), 4)
            trace = records(ids, steps=40, prefix_steps=early_steps)
            for record in trace[:early_steps]:
                record["request_ids"] = ids[:1]
            variants.append({"key": (4, 2, 0), "mapping": mapping, "evidence": {"fixture": "parser_only"},
                             "intervals": MATCH.interval_index(trace, mapping, [window(early_steps + 4, early_steps + 35)])})
        pair = MATCH.compare_pair(*variants)
        self.assertEqual(pair["status"], "no_common_windows")
        self.assertEqual(pair["common_candidate_intervals"], 0)

    def test_interval_rejects_prefill_or_original_sequence_gaps(self):
        mapping = MATCH.request_mapping(raw(), frozen_rows(), 4)
        for mutate in (lambda r: r[20].update(forward_mode="extend"), lambda r: r[20].update(sequence=100)):
            trace = records()
            mutate(trace)
            with self.assertRaises(ValueError):
                MATCH.interval_index(trace, mapping, [window()])

    def test_length_buckets_are_isolated_even_with_same_source_id_and_progress(self):
        with self.assertRaisesRegex(ValueError, "length"):
            MATCH.compare_pair(sample(length=4), sample(ids=("x", "y"), length=8))
        rows = frozen_rows()
        rows[0]["input_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA256"):
            MATCH.request_mapping(raw(), rows, 4)

    def test_text_consistency_is_recorded_per_request_and_per_window(self):
        pair = MATCH.compare_pair(sample(), sample(ids=("x", "y"), text_change=True))
        self.assertFalse(pair["all_generated_texts_equal"])
        self.assertTrue(pair["requests"][0]["generated_texts_equal"])
        self.assertFalse(pair["requests"][1]["generated_texts_equal"])
        self.assertFalse(pair["windows"][0]["request_texts_equal"])
        self.assertNotEqual(pair["requests"][1]["cpu_text_sha256"], pair["requests"][1]["hbm_text_sha256"])

    def test_dummy_metadata_and_changed_frozen_command_are_rejected(self):
        native = raw()
        native["dummy"] = True
        with self.assertRaisesRegex(ValueError, "dummy"):
            MATCH.request_mapping(native, frozen_rows(), 4)
        item = {"sha256": "a" * 64, "path": "input-4.json"}
        command = ["python", "--dataset-name", "frozen-ids", "--frozen-ids-sha256", item["sha256"],
                   "--num-prompts", "2", "--random-input-len", "4", "--request-rate", "inf",
                   "--max-concurrency", "2", "--random-output-len", "128", "--tokenize-prompt",
                   "--output-details", "--dataset-path", "/results/workload/input-4.json"]
        MATCH.validate_command(command, item, 2, 4, 2, 128)
        with self.assertRaisesRegex(ValueError, "max-concurrency"):
            MATCH.validate_command(command, item, 2, 4, 1, 128)
        command[command.index("--dataset-name") + 1] = "random-ids"
        with self.assertRaisesRegex(ValueError, "dataset-name"):
            MATCH.validate_command(command, item, 2, 4, 2, 128)

    def test_workload_file_sha_is_checked_before_mapping(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bucket = root / "input-4.json"
            bucket.write_text(json.dumps({"rows": frozen_rows()}), encoding="utf-8")
            manifest = {"schema_version": 1, "kind": "mpu_real_document_workload", "files": {
                "4": {"input_len": 4, "num_requests": 2, "path": bucket.name, "sha256": MATCH.sha(bucket)}}}
            path = root / "workload.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            MATCH.SUM.shared("workload").load_manifest(path)
            bucket.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "hash changed"):
                MATCH.SUM.shared("workload").load_manifest(path)


if __name__ == "__main__":
    unittest.main()
