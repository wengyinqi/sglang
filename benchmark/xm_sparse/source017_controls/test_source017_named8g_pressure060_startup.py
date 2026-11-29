"""CPU-only bootstrap attribution cases; actual039 prefix is byte-bound."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("pressure060_startup_originalfixtures", Path(__file__).with_name("test_source017_named8g_pressure060.py"))
F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F)
M = F.M


def full_trace(include_health=True):
    path = ROOT / "source017-pressure052-readiness-negative060.json"
    assert M.identity(path)["sha256"] == "e6a0d069b58f8bed5d621f0643858b749571a501adb57fcc643e1041320b3b55"
    original = M.read(path)
    prefix = copy.deepcopy(original["actual_initial9_rows"][:9 if include_health else 8])
    native, rids = F.trace()
    for row in native[1:]:
        if row.get("type") == "forward": row["sequence"] += len(prefix)
        if row.get("type") == "idle_flush": row["last_sequence"] += len(prefix)
    return [native[0], *prefix, *native[1:]], rids


def renumber(native):
    forwards = [row for row in native if row.get("type") == "forward"]
    for sequence, row in enumerate(forwards): row["sequence"] = sequence
    native[-1]["last_sequence"] = len(forwards) - 1


class BootstrapAttributionCPUFixtures(unittest.TestCase):
    def test_actual039_prefix_plus_full_pressure_passes_without_mutating_or_counting_bootstrap(self):
        native, rids = full_trace(); before = copy.deepcopy(native)
        proof = M.validate_pressure_trace(native, rids, require_startup=True)
        self.assertEqual(native, before)
        self.assertEqual(proof["actual_decode_B_histogram"], {"7": 2, "14": 510})
        self.assertEqual(len(proof["required_decode_sequences"]), 512)
        self.assertTrue(all(sequence > 8 for sequence in proof["required_decode_sequences"]))
        self.assertEqual(proof["source_startup_auxiliary060"]["auxiliary_sequences"], list(range(9)))
        self.assertEqual(proof["source_startup_auxiliary060"]["all_before_first_pressure_sequence"], 9)

    def test_missing_default_warmup_or_health_cannot_pass_production(self):
        for variant in ("none", "no_health", "no_warmup"):
            with self.subTest(variant=variant):
                native, rids = full_trace(include_health=variant != "no_health")
                if variant == "none": native, rids = F.trace()
                if variant == "no_warmup": native = [native[0], *native[9:]]; renumber(native)
                with self.assertRaises(ValueError): M.validate_pressure_trace(native, rids, require_startup=True)

    def test_wrong_warmup_input_output_success_or_mixed_RID_rejected(self):
        for variant in ("I5", "output7", "extra_decode", "failed", "mixed", "new_RID"):
            with self.subTest(variant=variant):
                native, rids = full_trace()
                if variant == "I5": native[1]["extend_lens"] = [5]
                if variant == "output7": native.pop(8); renumber(native)
                if variant == "extra_decode": native.insert(9, copy.deepcopy(native[8])); renumber(native)
                if variant == "failed": native[3]["success"] = False
                if variant == "mixed": native[3]["request_ids"].append(rids[0])
                if variant == "new_RID": native[4]["request_ids"] = ["extra_foreign"]
                with self.assertRaises(ValueError): M.validate_pressure_trace(native, rids, require_startup=True)

    def test_health_invalid_timestamp_input_decode_success_or_multiple_RID_rejected(self):
        for variant in ("nan", "inf", "zero", "negative", "invalid", "I2", "decode", "failed", "mixed", "duplicate_health"):
            with self.subTest(variant=variant):
                native, rids = full_trace(); health = native[9]
                if variant in ("nan", "inf", "zero", "negative", "invalid"):
                    health["request_ids"] = ["HEALTH_CHECK_" + {"nan": "nan", "inf": "inf", "zero": "0", "negative": "-1", "invalid": "abc"}[variant]]
                if variant == "I2": health["extend_lens"] = [2]
                if variant == "decode": health["forward_mode"] = "decode"; health["extend_lens"] = None
                if variant == "failed": health["success"] = False
                if variant == "mixed": health["request_ids"].append(rids[0])
                if variant == "duplicate_health":
                    other = copy.deepcopy(health); other["request_ids"] = ["HEALTH_CHECK_1"]
                    native.insert(10, other); renumber(native)
                with self.assertRaises(ValueError): M.validate_pressure_trace(native, rids, require_startup=True)

    def test_late_health_or_readiness_after_first_pressure_forward_rejected(self):
        for variant in ("health", "warmup"):
            with self.subTest(variant=variant):
                native, rids = full_trace()
                if variant == "health": item = native.pop(9); native.insert(11, item)
                else: item = native.pop(8); native.insert(11, item)
                renumber(native)
                with self.assertRaises(ValueError): M.validate_pressure_trace(native, rids, require_startup=True)

    def test_foreign_single_extend_that_is_not_bound_bootstrap_is_rejected(self):
        native, rids = full_trace()
        extra = copy.deepcopy(native[9]); extra["request_ids"] = ["FOREIGN_REQUEST"]
        native.insert(10, extra); renumber(native)
        with self.assertRaises(ValueError): M.validate_pressure_trace(native, rids, require_startup=True)

    def test_pressure_missing_decode_or_prefill_still_rejected_with_valid_bootstrap(self):
        for variant in ("decode", "prefill"):
            with self.subTest(variant=variant):
                native, rids = full_trace()
                if variant == "decode": native.pop(-2); renumber(native)
                else: native[10]["extend_lens"] = [4095]
                with self.assertRaises(ValueError): M.validate_pressure_trace(native, rids, require_startup=True)

    def test_original_global_sequence_gap_duplicate_or_idle_boundary_rejected(self):
        for variant in ("gap", "duplicate", "idle"):
            with self.subTest(variant=variant):
                native, rids = full_trace()
                if variant == "gap": native[12]["sequence"] += 1
                if variant == "duplicate": native[12]["sequence"] -= 1
                if variant == "idle": native[-1]["last_sequence"] -= 1
                with self.assertRaises(ValueError): M.validate_pressure_trace(native, rids, require_startup=True)

    def test_default_cmd_and_both_actual_info_policy_states_are_required(self):
        state = {"skip_server_warmup": False, "skip_tokenizer_init": False, "warmups": None}
        info = {**state, "internal_states": [dict(state)]}
        self.assertFalse(M.validate_source_startup_policy060(info, ["frozen", "native"])["skip_server_warmup"])
        for variant in ("command_skip", "command_warmups", "command_tokenizer", "top_skip", "inner_skip", "top_tokenizer", "inner_warmups", "missing"):
            with self.subTest(variant=variant):
                actual = copy.deepcopy(info); command = ["frozen", "native"]
                if variant.startswith("command_"): command.append({"command_skip": "--skip-server-warmup", "command_warmups": "--warmups", "command_tokenizer": "--skip-tokenizer-init"}[variant])
                if variant == "top_skip": actual["skip_server_warmup"] = True
                if variant == "inner_skip": actual["internal_states"][0]["skip_server_warmup"] = True
                if variant == "top_tokenizer": actual["skip_tokenizer_init"] = True
                if variant == "inner_warmups": actual["internal_states"][0]["warmups"] = ["different"]
                if variant == "missing": actual.pop("skip_server_warmup")
                with self.assertRaises(ValueError): M.validate_source_startup_policy060(actual, command)


if __name__ == "__main__": unittest.main()
