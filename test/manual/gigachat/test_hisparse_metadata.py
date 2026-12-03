import json
import importlib.util
from pathlib import Path
import tempfile
import unittest

_SOURCE = Path(__file__).resolve().parents[3] / "benchmark/gigachat4/hisparse_metadata.py"
_SPEC = importlib.util.spec_from_file_location("gigachat_hisparse_metadata", _SOURCE)
accounting = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(accounting)


class MetadataAccountingTests(unittest.TestCase):
    def setUp(self):
        self.config = dict(max_running_requests=2, context_length=32802,
                           physical_slots=131072, backing_ratio=2)

    def test_frozen_real32k_values(self):
        result = accounting.calculate(self.config)
        self.assertEqual(result["dimensions"]["C"], 32806)
        self.assertEqual(result["dimensions"]["R"], 3)
        self.assertEqual(result["group_logical_bytes"]["hot_lru"], 1103360)
        self.assertEqual(result["group_logical_bytes"]["other_coordinator"], 854420)
        self.assertEqual(result["group_logical_bytes"]["full_to_hot_mapping"], 2097672)
        self.assertEqual(result["hisparse_fixed_metadata_logical_bytes"], 4055452)
        self.assertEqual(result["group_logical_bytes"]["shared_request_mapping"], 393684)
        self.assertEqual(result["group_logical_bytes"]["initial_free_pages"], 49152)

    def test_context_only_changes_host_and_shared_mappings(self):
        left = accounting.calculate(self.config)
        right = accounting.calculate(dict(self.config, context_length=32803))
        self.assertEqual(right["hisparse_fixed_metadata_logical_bytes"] - left["hisparse_fixed_metadata_logical_bytes"], 24)
        self.assertEqual(right["group_logical_bytes"]["shared_request_mapping"] - left["group_logical_bytes"]["shared_request_mapping"], 12)
        self.assertEqual(left["group_logical_bytes"]["hot_lru"], right["group_logical_bytes"]["hot_lru"])

    def test_backing_capacity_only_changes_full_mapping_and_initial_free_list(self):
        left = accounting.calculate(self.config)
        right = accounting.calculate(dict(self.config, backing_ratio=4))
        self.assertEqual(right["hisparse_fixed_metadata_logical_bytes"] - left["hisparse_fixed_metadata_logical_bytes"], 2097152)
        self.assertEqual(left["group_logical_bytes"]["hot_lru"], right["group_logical_bytes"]["hot_lru"])
        self.assertEqual(left["group_logical_bytes"]["other_coordinator"], right["group_logical_bytes"]["other_coordinator"])

    def test_real_request_capacity_changes_all_request_owned_shapes(self):
        result = accounting.calculate(dict(self.config, max_running_requests=1))
        self.assertEqual(result["dimensions"]["R"], 2)
        by_name = {tensor["name"]: tensor for tensor in result["tensors"]}
        self.assertEqual(by_name["req_device_buffer_tokens"]["shape"], [8, 2, 4160])
        self.assertEqual(result["group_logical_bytes"]["hot_lru"], 738304)

    def test_invalid_dimensions_fail(self):
        for name, value in [("max_running_requests", True), ("context_length", 0),
                            ("physical_slots", 131073), ("backing_ratio", 2.0),
                            ("backing_ratio", -1)]:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                accounting.calculate(dict(self.config, **{name: value}))

    def server_info(self):
        info = dict(enable_hisparse=True, page_size=64, tp_size=1, dp_size=1, pp_size=1,
                    max_running_requests=2, context_length=32802, max_total_tokens=131072,
                    disaggregation_mode="null", speculative_algorithm=None, speculative_num_draft_tokens=None,
                    enable_pd_role_switch=False,
                    enable_linear_replayssm=False, enable_linear_replayssm_spec=False,
                    json_model_override_args="{}",
                    hisparse_config=json.dumps(dict(top_k=2048, device_buffer_size=4096,
                                                    host_to_device_ratio=2, backing_store="cpu")))
        worker = dict(info, effective_max_running_requests_per_dp=2, memory_usage=dict(token_capacity=131072))
        info["internal_states"] = [worker]
        return info

    def read_info(self, info):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as directory:
            path = Path(directory) / "server-info.json"
            path.write_text(json.dumps(info), encoding="utf-8")
            return accounting.config_from_server_info(path)

    def test_reads_observed_server_configuration(self):
        self.assertEqual(self.read_info(self.server_info()), self.config)

    def test_rejects_wrong_runtime_profile_and_capacity(self):
        for change in ({"tp_size": 4}, {"speculative_algorithm": "EAGLE"},
                       {"enable_linear_replayssm": True}, {"max_total_tokens": 65536}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read_info(dict(self.server_info(), **change))
        info = self.server_info()
        info["internal_states"][0]["context_length"] = 999
        with self.assertRaises(ValueError):
            self.read_info(info)
        for field, value in [("disaggregation_mode", "decode"), ("enable_pd_role_switch", True),
                             ("enable_linear_replayssm", True), ("speculative_algorithm", "EAGLE"),
                             ("tp_size", 4), ("speculative_num_draft_tokens", 4),
                             ("max_speculative_num_draft_tokens", 4), ("_max_speculative_num_draft_tokens", 4)]:
            info = self.server_info()
            info["internal_states"][0][field] = value
            with self.subTest(worker_field=field), self.assertRaises(ValueError):
                self.read_info(info)


if __name__ == "__main__":
    unittest.main()
