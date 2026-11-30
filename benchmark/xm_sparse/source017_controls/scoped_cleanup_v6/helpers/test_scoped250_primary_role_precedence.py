"""Actual245/244 CPU integration plus wrong-file alias negative controls."""
import copy
from pathlib import Path
import unittest
import review_scoped249_ninepoint_driver250 as D


class PrimaryRoleIntegration(unittest.TestCase):
    def setUp(self):
        self.path = D.E / "review250-002/R14-Graph-controlled-samecap79104-repeat0-baseline-request245.json"
        self.request = D.read(self.path)

    def test_actual_fresh239_original_request_all_owned244_gates(self):
        projected, proof = D.primary_role_precedence(self.request)
        self.assertEqual(proof["before_sorted_complete_rows_sha256"], proof["after_sorted_complete_rows_sha256"])
        self.assertEqual({row["name"]: row for row in self.request["artifact_bindings"]}, {row["name"]: row for row in projected["artifact_bindings"]})
        reader = D.R.ORIGINAL.RawReader(projected)
        raw = reader.json("raw_point")
        result = D.R.review_owned215(raw, reader, raw["plan_point"], R=14)
        self.assertEqual(result["status"], "passed_independent_scoped_model215_owned_raw_v1")
        self.assertEqual(reader.name(reader.json("owned_teardown")["scoped_advice"]["exact_argv"][1]), "cleanup_worker214")

    def wrong_duplicate(self, field, value):
        request = copy.deepcopy(self.request)
        duplicate = next(row for row in request["artifact_bindings"] if row["name"] == "cleanup-original-CPU-input-0")
        duplicate[field] = value
        with self.assertRaisesRegex(ValueError, "overlaps a different actual file identity"):
            D.primary_role_precedence(request)

    def test_reject_same_alias_different_D_path(self):
        self.wrong_duplicate("path", str(D.E / "not-the-original-worker.py"))

    def test_reject_same_alias_different_byte_count(self):
        self.wrong_duplicate("bytes", 10830)

    def test_reject_same_alias_different_content_SHA(self):
        self.wrong_duplicate("sha256", "0" * 64)


if __name__ == "__main__":
    unittest.main(verbosity=2)
