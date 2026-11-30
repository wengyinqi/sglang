"""CPU-only arithmetic and scope rejection checks; no model evidence."""

import copy
import unittest
from render_source017_controlled_append195 import aggregate, METRICS


def fixture():
    result = []
    for arm, scale, saved in (("baseline", 1, 0), ("fused", .5, 400), ("combined", .25, 700)):
        for repeat in range(3):
            http = {name: 10 * scale for name in METRICS}
            http["complete_output_tokens_per_second"] = 100 / scale
            http["stable_decode_HTTP"] = {"strict_singleton_intervals": 14 * 510, "mean_TBT_ms": 10 * scale,
                                          "case_p99_TBT_ms": 10 * scale, "first_boundary_mean_ms": 100}
            result.append({"point": {"arm": arm, "repeat": repeat, "request_slots_R": 14, "physical_KV_slots": 79104},
                           "trajectory": {"actual_batch_histogram": {"14": 511}, "prefill_cuda_seconds": 20,
                                          "decode_cuda_seconds": 10 * scale}, "complete_HTTP": http,
                           "numeric_reference": {"max_abs_logprob_error": 0},
                           "budget_ledger": {"measured_total_bytes": (8 << 30) - saved,
                                             "measured_cache_bytes": (8 << 30) - saved - 1000,
                                             "measured_unique_backend_bytes": 1000,
                                             "observed_headroom_bytes": saved}})
    return result


class ReportMath(unittest.TestCase):
    def test_paired_percent_denominator_and_direction(self):
        summary, effects = aggregate(fixture())
        self.assertEqual(summary["baseline"]["mean_TBT_ms"]["sample_std"], 0)
        self.assertEqual(effects[0]["mean_TBT_reduction_percent"]["mean"], 50)
        self.assertEqual(effects[0]["stable_TBT_reduction_percent"]["mean"], 50)
        self.assertEqual(effects[0]["complete_throughput_gain_percent"]["mean"], 100)
        self.assertEqual(effects[1]["complete_throughput_gain_percent"]["mean"], 100)
        self.assertEqual(effects[2]["decode_CUDA_reduction_percent"]["mean"], 75)

    def test_missing_or_duplicate_repeat_rejected(self):
        data = fixture()
        with self.assertRaises(ValueError):
            aggregate(data[:-1])
        data[-1] = copy.deepcopy(data[-2])
        with self.assertRaises(ValueError):
            aggregate(data)

    def test_dynamic_batch_and_changed_cap_rejected(self):
        data = fixture()
        data[0]["trajectory"]["actual_batch_histogram"] = {"14": 507, "10": 1}
        with self.assertRaises(ValueError):
            aggregate(data)
        data = fixture()
        data[0]["point"]["physical_KV_slots"] = 83136
        with self.assertRaises(ValueError):
            aggregate(data)

    def test_overbudget_and_nonfinite_rejected(self):
        data = fixture()
        data[0]["budget_ledger"] = {"measured_total_bytes": (8 << 30) + 1, "observed_headroom_bytes": -1}
        with self.assertRaises(ValueError):
            aggregate(data)

    def test_stable_window_cannot_include_first_boundary(self):
        data = fixture()
        data[0]["complete_HTTP"]["stable_decode_HTTP"]["strict_singleton_intervals"] = 14 * 511
        with self.assertRaises(ValueError):
            aggregate(data)
        data = fixture()
        data[0]["complete_HTTP"]["mean_TBT_ms"] = float("inf")
        with self.assertRaises(ValueError):
            aggregate(data)


if __name__ == "__main__":
    unittest.main()
