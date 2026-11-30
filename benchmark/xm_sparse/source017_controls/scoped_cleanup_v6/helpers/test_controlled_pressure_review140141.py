"""CPU arithmetic/schema/custody tests; no actual controlled positive receipt."""
import copy
import math
import os
from pathlib import Path
import tempfile
import unittest

import source017_native_metadata_pressure_review140 as R
import source017_native_metadata_pressure_request_builder141 as B

FIXTURE = Path(__file__).parent / "controlled140141-fixtures/prepared190-plan-only.json"


def timings():
    return [{"request_id": "rid" + str(i), "strict_HTTP_TBT_ms": [1000.0 + i] + [1.0 + i] * 510} for i in range(14)]


class StableHTTP(unittest.TestCase):
    def test_original_7140_arithmetic(self):
        value = R.stable_decode_HTTP(timings())
        self.assertEqual(value["strict_singleton_intervals"], 7140)
        self.assertEqual(value["intervals_per_request"], 510)
        self.assertEqual(value["mean_TBT_ms"], 7.5)
        self.assertEqual(value["case_p99_TBT_ms"], 14.0)
        self.assertEqual(value["first_boundary_mean_ms"], 1006.5)
        self.assertEqual(value["first_boundary_max_ms"], 1013.0)
        self.assertIs(value["pure_kernel_latency"], False)
        self.assertIs(value["true_decode_only_measurement"], False)

    def test_only_first_boundary_excluded(self):
        rows = timings()
        for row in rows:
            row["strict_HTTP_TBT_ms"][1] = 2000.0
        self.assertGreater(R.stable_decode_HTTP(rows)["mean_TBT_ms"], 7.5)

    def test_no_input_mutation(self):
        rows = timings(); before = copy.deepcopy(rows)
        R.stable_decode_HTTP(rows)
        self.assertEqual(rows, before)

    def test_missing_interval_rejected(self):
        rows = timings(); rows[3]["strict_HTTP_TBT_ms"].pop()
        with self.assertRaises(ValueError): R.stable_decode_HTTP(rows)

    def test_extra_interval_rejected(self):
        rows = timings(); rows[3]["strict_HTTP_TBT_ms"].append(1)
        with self.assertRaises(ValueError): R.stable_decode_HTTP(rows)

    def test_missing_request_rejected(self):
        with self.assertRaises(ValueError): R.stable_decode_HTTP(timings()[:-1])

    def test_duplicate_RID_rejected(self):
        rows = timings(); rows[3]["request_id"] = rows[0]["request_id"]
        with self.assertRaises(ValueError): R.stable_decode_HTTP(rows)

    def test_missing_RID_rejected(self):
        rows = timings(); del rows[3]["request_id"]
        with self.assertRaises(ValueError): R.stable_decode_HTTP(rows)

    def test_boolean_interval_rejected(self):
        for slot in (0, 1, 510):
            rows = timings(); rows[3]["strict_HTTP_TBT_ms"][slot] = True
            with self.assertRaises(ValueError): R.stable_decode_HTTP(rows)

    def test_nonfinite_interval_rejected(self):
        for bad in (math.nan, math.inf, -math.inf, -1.0, "1", None):
            rows = timings(); rows[3]["strict_HTTP_TBT_ms"][7] = bad
            with self.assertRaises(ValueError): R.stable_decode_HTTP(rows)

    def test_zero_interval_not_invented_or_dropped(self):
        rows = timings(); rows[0]["strict_HTTP_TBT_ms"][1] = 0
        self.assertEqual(R.stable_decode_HTTP(rows)["strict_singleton_intervals"], 7140)


class ControlledSchema(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan = R.RAW.decode_json(FIXTURE.read_text(encoding="utf-8"))

    def test_real_prepared_plan_shape_only(self):
        self.assertEqual(R.PRODUCER.validate_plan(self.plan)["kind"], R.PLAN_KIND)
        for point in self.plan["points"]:
            R.validate_controlled_point(point)

    def test_samecap_change_rejected(self):
        point = copy.deepcopy(self.plan["points"][0]); point["max_total_tokens_cap"] = 98304
        with self.assertRaises(ValueError): R.validate_controlled_point(point)

    def test_float_cap_rejected(self):
        point = copy.deepcopy(self.plan["points"][0]); point["max_total_tokens_cap"] = 79104.0
        with self.assertRaises(ValueError): R.validate_controlled_point(point)

    def test_wrong_timeout_rejected(self):
        point = copy.deepcopy(self.plan["points"][0]); point["cohort_timeout_seconds"] = 300.0
        with self.assertRaises(ValueError): R.validate_controlled_point(point)

    def test_timeout_integer_rejected(self):
        point = copy.deepcopy(self.plan["points"][0]); point["cohort_timeout_seconds"] = 30
        with self.assertRaises(ValueError): R.validate_controlled_point(point)

    def test_barrierOFF_rejected(self):
        point = copy.deepcopy(self.plan["points"][0]); point["cohort_barrier"] = False
        with self.assertRaises(ValueError): R.validate_controlled_point(point)

    def test_GraphOFF_rejected(self):
        point = copy.deepcopy(self.plan["points"][0]); point["requested_Graph"] = False
        with self.assertRaises(ValueError): R.validate_controlled_point(point)

    def test_backend_budget_change_rejected(self):
        point = copy.deepcopy(self.plan["points"][0]); point["cache_budget_bytes"] += 64
        with self.assertRaises(ValueError): R.validate_controlled_point(point)

    def test_client_batch_change_rejected(self):
        point = copy.deepcopy(self.plan["points"][0]); point["client_C"] = 13
        with self.assertRaises(ValueError): R.validate_controlled_point(point)

    def test_arm_option_change_rejected(self):
        point = copy.deepcopy(self.plan["points"][0]); point["arm"] = "combined"
        with self.assertRaises(ValueError): R.validate_controlled_point(point)

    def test_malformed_repeat_rejected(self):
        point = copy.deepcopy(self.plan["points"][0]); point["repeat"] = False
        with self.assertRaises(ValueError): R.validate_controlled_point(point)

    def test_original152_plan_cannot_be_controlled(self):
        plan = copy.deepcopy(self.plan); plan["kind"] = "source017_barrier_samecap_R14_diagnostic_plan152"
        with self.assertRaises(ValueError): R.PRODUCER.validate_plan(plan)

    def test_old_dynamic_plan_cannot_be_controlled(self):
        plan = copy.deepcopy(self.plan); plan["kind"] = "source017_sampling_seed_pressure_plan_v1"
        with self.assertRaises(ValueError): R.PRODUCER.validate_plan(plan)

    def test_shuffled_repeat_order_rejected(self):
        plan = copy.deepcopy(self.plan); plan["points"][0], plan["points"][1] = plan["points"][1], plan["points"][0]
        with self.assertRaises(ValueError): R.PRODUCER.validate_plan(plan)

    def test_capacity_promote_rejected(self):
        plan = copy.deepcopy(self.plan); plan["capacity_result"] = True
        with self.assertRaises(ValueError): R.PRODUCER.validate_plan(plan)

    def test_missing_explicit_request_bindings(self):
        request = {"kind": R.REQUEST_KIND, "GPU_model_measurement": True, "synthetic_CPU_fixture": False, "R": 14, "source_tree": str(FIXTURE.parent), "artifact_bindings": []}
        with self.assertRaises(ValueError): R.validate_request(request)

    def test_synthetic_request_never_accepted(self):
        request = {"kind": R.REQUEST_KIND, "GPU_model_measurement": False, "synthetic_CPU_fixture": True, "R": 14, "source_tree": str(FIXTURE.parent), "artifact_bindings": []}
        with self.assertRaises(ValueError): R.validate_request(request)

    def test_partial_manifest_never_accepted(self):
        with self.assertRaises(ValueError): R.validate_manifest({"kind": R.MANIFEST_KIND, "status": "passed_complete_ninepoint_independent_replay", "experiment_scope": R.EXPERIMENT_SCOPE, "accepted_dynamic_NoPD_points": 0, "capacity_result": False, "accepted_points": []})


class ExplicitCatalog(unittest.TestCase):
    def setUp(self):
        base = Path(os.environ.get("XM_CPU_TMPDIR", Path(__file__).parent.parent / "controlled140141-CPU-tmp"))
        base.mkdir(parents=True, exist_ok=True)
        self.directory = tempfile.TemporaryDirectory(dir=base)
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "actual.json"
        self.path.write_text('{"kind":"CPU_custody_arithmetic_fixture","synthetic_CPU_fixture":true}', encoding="utf-8")
        self.row = {**R.RAW.identity(self.path), "origin_path": "/original/actual.json", "origin_aliases": ["D:\\explicit-original\\actual.json"]}
        self.value = {"kind": "source017_restored_origin_catalog_v1", "artifacts": [self.row]}

    def test_catalog_byte_custody_not_a_pass(self):
        catalog = B.Catalog(self.value)
        self.assertEqual(catalog.row("/original/actual.json")["sha256"], self.row["sha256"])

    def test_explicit_D_origin_alias_preserved(self):
        catalog = B.Catalog(self.value); builder = B.Builder(catalog)
        builder.bind("native", "/original/actual.json")
        self.assertIn("D:\\explicit-original\\actual.json", builder.bindings[0]["origin_aliases"])

    def test_synthetic_json_rejected_as_actual(self):
        with self.assertRaises(ValueError): B.Catalog(self.value).json("/original/actual.json")

    def test_missing_origin_no_guessing(self):
        with self.assertRaises(ValueError): B.Catalog(self.value).row("/another/actual.json")

    def test_catalog_digest_change_rejected(self):
        value = copy.deepcopy(self.value); value["artifacts"][0]["sha256"] = "0" * 64
        with self.assertRaises(ValueError): B.Catalog(value)

    def test_embedded_identity_change_rejected(self):
        wrong = {"path": "/original/actual.json", "bytes": self.row["bytes"], "sha256": "0" * 64}
        with self.assertRaises(ValueError): B.Catalog(self.value).row(wrong)

    def test_duplicate_binding_rejected(self):
        builder = B.Builder(B.Catalog(self.value)); builder.bind("native", "/original/actual.json")
        with self.assertRaises(ValueError): builder.bind("native", "/original/actual.json")

    def test_add_identity_alias_requires_exact_bytes(self):
        builder = B.Builder(B.Catalog(self.value)); builder.bind("native", "/original/actual.json")
        with self.assertRaises(ValueError): builder.identity_alias("native", {"path": "D:\\184\\raw.json", "bytes": 1, "sha256": self.row["sha256"]})


class DecodeHistory(unittest.TestCase):
    def fixture(self):
        checked = [{"request_id": str(i), "ids": [i * 1000 + n for n in range(512)]} for i in range(14)]
        trace = [{"type": "forward", "forward_mode": "decode", "request_ids": [str(i) for i in range(14)], "cuda_seconds": .01} for _ in range(511)]
        return checked, trace

    def test_logical_membership_previous_ID_history(self):
        checked, trace = self.fixture(); result = R.decode_row_history(trace, checked)
        self.assertEqual(len(result), 511)
        self.assertEqual(result[0]["decode_ordinal"], 1)
        self.assertEqual(result[0]["implied_previous_greedy_output_ids"], [i * 1000 for i in range(14)])
        self.assertEqual(result[-1]["implied_previous_greedy_output_ids"], [i * 1000 + 510 for i in range(14)])

    def test_changed_order_changes_history(self):
        checked, trace = self.fixture(); original = R.decode_row_history(trace, checked)
        trace[0]["request_ids"] = list(reversed(trace[0]["request_ids"]))
        self.assertNotEqual(R.RAW.typed_digest(original), R.RAW.typed_digest(R.decode_row_history(trace, checked)))

    def test_incomplete_history_rejected(self):
        checked, trace = self.fixture()
        with self.assertRaises(ValueError): R.decode_row_history(trace[:-1], checked)

    def test_mixed_batch_history_rejected(self):
        checked, trace = self.fixture(); trace[1]["request_ids"].pop()
        with self.assertRaises(ValueError): R.decode_row_history(trace, checked)

    def test_duplicate_RID_history_rejected(self):
        checked, trace = self.fixture(); trace[1]["request_ids"][1] = trace[1]["request_ids"][0]
        with self.assertRaises(ValueError): R.decode_row_history(trace, checked)

    def test_phase_CUDA_full_ledger(self):
        checked, trace = self.fixture()
        trace += [{"type": "forward", "forward_mode": "extend", "request_ids": [str(i)], "cuda_seconds": .1} for i in range(14) for _ in range(4)]
        result = R.phase_CUDA_metrics(trace, [row["request_id"] for row in checked])
        self.assertEqual(result["decode"]["forward_count"], 511)
        self.assertAlmostEqual(result["decode"]["mean_ms"], 10)
        self.assertEqual(result["prefill"]["forward_count"], 56)

    def test_phase_CUDA_missing_prefill_rejected(self):
        checked, trace = self.fixture()
        with self.assertRaises(ValueError): R.phase_CUDA_metrics(trace, [row["request_id"] for row in checked])


if __name__ == "__main__":
    unittest.main()
