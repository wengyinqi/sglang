"""CPU-only246 gate checks; no fixture PDF, model, GPU or active raw replay."""
import copy
from pathlib import Path
import tempfile
import unittest
import append_scoped_cleanup_and_dynamic_diagnostics246 as A


class Supplement246GateTests(unittest.TestCase):
    def actual_header_shape(self):
        return {"kind": "source017_controlled_samecap_report_generated_pending_visual_QA_v1", "status": "pending_visual_QA", "source_commit": A.R195.SOURCE, "base_pages_preserved": 97, "controlled_points": 9, "original_raw_replayed_by_manifest_validator": True, "dynamic_NoPD_accepted_points": 0, "capacity_result": False, "MPU_P2P_proof": False}

    def test_missing_generation_rejected(self):
        with self.assertRaises(ValueError): A.strict_generation_header({})

    def test_seven_or_eight_points_cannot_be_rendered_as_complete(self):
        for count in (7, 8):
            value = self.actual_header_shape(); value["controlled_points"] = count
            with self.subTest(count=count), self.assertRaises(ValueError): A.strict_generation_header(value)

    def test_fixture_and_unreplayed_manifest_rejected(self):
        for key, value in (("synthetic_CPU_fixture", True), ("original_raw_replayed_by_manifest_validator", False)):
            header = self.actual_header_shape(); header[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): A.strict_generation_header(header)

    def test_source_base_or_capacity_promotion_rejected(self):
        for key, value in (("source_commit", "0" * 40), ("base_pages_preserved", 96), ("dynamic_NoPD_accepted_points", 1), ("capacity_result", True), ("MPU_P2P_proof", True)):
            header = self.actual_header_shape(); header[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): A.strict_generation_header(header)

    def test_actual_frozen244245_identities_match_without_importing_reviewer(self):
        reviewer = A.identity(A.E / "helpers" / A.REVIEWER_NAME)
        builder = A.identity(A.E / "helpers" / A.REQUEST_BUILDER_NAME)
        self.assertEqual(A.validate_reviewer_binding(reviewer, A.REVIEWER_SHA), reviewer)
        self.assertEqual(A.validate_request_builder_record(builder), builder)

    def test_old218_and_other_names_rejected_even_with_new244_sha(self):
        for name in ("source017_scoped_cleanup_controlled_review218.py", "source017_native_metadata_pressure_review140.py", "review244.py", ""):
            row = {"path": str(Path("D:/fresh") / name), "bytes": 47313, "sha256": A.REVIEWER_SHA}
            with self.subTest(name=name), self.assertRaises(ValueError): A.validate_reviewer_binding(row, A.REVIEWER_SHA)

    def test_explicit244_sha_is_not_any_arbitrary64_digit_input(self):
        row = {"path": str(Path("D:/fresh") / A.REVIEWER_NAME), "bytes": 47313, "sha256": A.REVIEWER_SHA}
        old_sha = A.identity(A.E / "helpers/source017_scoped_cleanup_controlled_review218.py")["sha256"]
        for explicit in (old_sha, "0" * 64, A.REVIEWER_SHA[:-1], A.REVIEWER_SHA.upper(), ""):
            with self.subTest(explicit=explicit), self.assertRaises(ValueError): A.validate_reviewer_binding(row, explicit)
        for sha in (old_sha, "0" * 64):
            changed = {**row, "sha256": sha}
            with self.subTest(record_sha=sha), self.assertRaises(ValueError): A.validate_reviewer_binding(changed, A.REVIEWER_SHA)

    def test_old219_or_changed245_identity_rejected(self):
        row = {"path": str(Path("D:/fresh") / A.REQUEST_BUILDER_NAME), "bytes": 8683, "sha256": A.REQUEST_BUILDER_SHA}
        old_sha = A.identity(A.E / "helpers/source017_scoped_cleanup_request_builder219.py")["sha256"]
        for changed in ({**row, "path": "D:/fresh/source017_scoped_cleanup_request_builder219.py"}, {**row, "sha256": old_sha}, {**row, "sha256": "0" * 64}):
            with self.subTest(changed=changed), self.assertRaises(ValueError): A.validate_request_builder_record(changed)

    def test_renamed_old218_bytes_cannot_spoof_frozen244_record(self):
        old = A.E / "helpers/source017_scoped_cleanup_controlled_review218.py"
        with tempfile.TemporaryDirectory(prefix="supplement246-cpu-gate-", dir=A.E) as directory:
            renamed = Path(directory) / A.REVIEWER_NAME
            renamed.write_bytes(old.read_bytes())
            spoofed = {"path": str(renamed), "bytes": 47313, "sha256": A.REVIEWER_SHA}
            with self.assertRaises(ValueError): A.checked(spoofed)
            with self.assertRaises(ValueError): A.validate_reviewer_binding(A.identity(renamed), A.REVIEWER_SHA)

    def test_real_frozen_supplementary_evidence_only(self):
        values, refs = A.load_evidence()
        self.assertEqual(values["failed190_summary004"]["accepted_controlled_campaign_points"], 0)
        self.assertTrue(values["cleanup_only_D226"]["original190_failed_unchanged"])
        self.assertFalse(values["dynamic214_resource"]["GPU_execution"])
        self.assertEqual(len(refs), 6)
        self.assertEqual(refs["dynamic214_independent"]["sha256"], "60200deb30d466e492a19da5fb9bb645e277ce59ae9186972578009b74d5a942")

    def test_independent214_cannot_promote_cpu_synthetic_scope(self):
        values, refs = A.load_evidence()
        original = values["dynamic214_independent"]
        for key in ("GPU_execution", "model_execution", "real_model_numerical_proof", "full_model_greedy_proof", "performance_result", "capacity_result", "MPU_P2P_proof"):
            changed = copy.deepcopy(original); changed[key] = True
            with self.subTest(key=key), self.assertRaises(ValueError): A.validate_independent214(changed, refs, values["dynamic214_resource"])
        for key, value in (("actual_original_trajectory_bound", True), ("actual_trajectory", {"pretend": True}), ("actual_prefetch_score_buffer_direct_equality", True), ("GPU_flags_used_as_proof", True), ("full_model_greedy_proof", True), ("performance_result", True), ("capacity_result", True), ("MPU_P2P_proof", True), ("actual_request_layer_steps", 48 * 511)):
            changed = copy.deepcopy(original); changed["synthetic_single_layer_raw_replay"][key] = value
            with self.subTest(synthetic_key=key), self.assertRaises(ValueError): A.validate_independent214(changed, refs, values["dynamic214_resource"])

    def test_independent214_exact_original_bindings_and_resource_scope_required(self):
        values, refs = A.load_evidence()
        original = values["dynamic214_independent"]
        for key, value in (("source_files_verified_live", 5250), ("helper_files_verified_live", 13), ("Windows_original_test_methods", 83), ("Linux_original_test_methods", 83), ("Linux_actual_owned_CPU_exit0_removed", False), ("Linux_R4_semantics_exact_after_explicit_origin_aliases_only", False), ("raw_payload_R4_bytes", 11468924927), ("offline_history_R4_bytes", 6643384319), ("offline_required_NUMA1_bytes", 0), ("recommended_server_and_D_peak_bytes", 0)):
            changed = copy.deepcopy(original); changed[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError): A.validate_independent214(changed, refs, values["dynamic214_resource"])
        changed = copy.deepcopy(original); changed["originals"]["Windows_CPU"]["sha256"] = "0" * 64
        with self.assertRaises(ValueError): A.validate_independent214(changed, refs, values["dynamic214_resource"])


if __name__ == "__main__": unittest.main(verbosity=2)
