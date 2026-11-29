"""Synthetic CPU fixtures only; no server, GPU, model or performance evidence."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import tarfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("pressure041_tests", Path(__file__).with_name("source017_named8g_pressure041.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


def tensor(group, size):
    return {"allocation_group": group, "storage_bytes": size, "shape": [size], "dtype": "CPU-fixture-only", "stride": [1], "storage_offset": 0}


def capacity(cache=1000, backend=100):
    return {"gpu_memory_ledger": {"contract": "qwen_quest_v1", "named_compute_bytes": cache,
        "named_compute_shapes": {"kv.k": tensor(0, cache), "alias.k": tensor(0, cache)}},
        "xm_fused_backend_memory": {"retained_gpu_pool_bytes": backend, "retained_gpu_pool_shapes": {"flashinfer_workspace": tensor(0, backend)}}}


def trace():
    ids = [f"synthetic-rid-{i}" for i in range(M.R)]
    records = [{"type": "session", "tp_size": 1, "dp_size": 1, "pp_size": 1, "disaggregation_mode": "null",
        "disable_radix_cache": True, "disable_overlap_schedule": True, "speculative_algorithm": None, "enable_mixed_chunk": False}]
    sequence = 0
    for rid in ids:
        for _ in range(4):
            records.append({"type": "forward", "sequence": sequence, "forward_mode": "extend", "success": True, "request_ids": [rid], "extend_lens": [4096]}); sequence += 1
    for group in (ids[:7], ids[7:]):
        records.append({"type": "forward", "sequence": sequence, "forward_mode": "decode", "success": True, "request_ids": group}); sequence += 1
    for _ in range(510):
        records.append({"type": "forward", "sequence": sequence, "forward_mode": "decode", "success": True, "request_ids": ids}); sequence += 1
    records.append({"type": "idle_flush", "last_sequence": sequence - 1})
    return records, ids


class NamedOwnerCPUFixtures(unittest.TestCase):
    def test_aliases_are_counted_once(self):
        result = M.named_memory(capacity())
        self.assertEqual((result["cache_named_bytes"], result["backend_unique_bytes"], result["named_total_bytes"]), (1000, 100, 1100))
        self.assertEqual(len(result["cache_groups"]), 1)

    def test_registered_plan_alias_deduplicated_across_independent_group_ids(self):
        c = capacity()
        c["gpu_memory_ledger"]["named_compute_shapes"]["fixed.coordinator.xm_fused_plan.device_locs"] = tensor(9, 40)
        c["gpu_memory_ledger"]["named_compute_bytes"] += 40
        c["xm_fused_backend_memory"]["retained_gpu_pool_shapes"]["plan.device_locs"] = tensor(20, 40)
        c["xm_fused_backend_memory"]["retained_gpu_pool_bytes"] += 40
        result = M.named_memory(c)
        self.assertEqual(result["named_total_bytes"], 1140)
        self.assertEqual(len(result["plan_groups_already_in_cache"]), 1)

    def test_alias_size_or_reported_total_disagreement_rejected(self):
        for fault in ("alias", "reported", "boolgroup", "boolsize"):
            with self.subTest(fault=fault):
                c = capacity()
                if fault == "alias": c["gpu_memory_ledger"]["named_compute_shapes"]["alias.k"]["storage_bytes"] += 1
                if fault == "reported": c["gpu_memory_ledger"]["named_compute_bytes"] += 1
                if fault == "boolgroup": c["gpu_memory_ledger"]["named_compute_shapes"]["alias.k"]["allocation_group"] = False
                if fault == "boolsize": c["gpu_memory_ledger"]["named_compute_shapes"]["alias.k"]["storage_bytes"] = True
                with self.assertRaises(ValueError): M.named_memory(c)

    def test_plan_not_registered_in_cache_cannot_be_subtracted(self):
        c = capacity(); c["xm_fused_backend_memory"]["retained_gpu_pool_shapes"] = {"plan.device_locs": tensor(0, 100)}
        with self.assertRaisesRegex(ValueError, "absent"): M.named_memory(c)

    def test_plan_alias_metadata_change_or_nonplan_shared_storage_rejected(self):
        c = capacity()
        c["gpu_memory_ledger"]["named_compute_shapes"]["fixed.coordinator.xm_fused_plan.device_locs"] = tensor(0, 1000)
        c["xm_fused_backend_memory"]["retained_gpu_pool_shapes"] = {"plan.device_locs": tensor(0, 100)}
        with self.assertRaisesRegex(ValueError, "differs"): M.named_memory(c)
        c["xm_fused_backend_memory"]["retained_gpu_pool_shapes"]["attention_output"] = tensor(0, 100)
        with self.assertRaisesRegex(ValueError, "mixes"): M.named_memory(c)

    def test_missing_backend_inventory_and_zero_observations_fail(self):
        c = capacity(); c.pop("xm_fused_backend_memory")
        with self.assertRaises(ValueError): M.named_memory(c)
        with self.assertRaises(ValueError): M.verify_budget([], 100)

    def test_budget_sum_is_per_observation_not_sum_of_maxima(self):
        result = M.verify_budget([capacity(1000, 100), capacity(100, 1000)], 1000)
        self.assertEqual(result["actual_named_total_max_bytes"], 1100)

    def test_backend_growth_and_total_overage_fail_without_recalibration(self):
        for c, calibrated in ((capacity(1000, 101), 100), (capacity(M.BUDGET, 100), 100), (capacity(M.BUDGET - 50, 50), 100)):
            with self.subTest(c=c):
                with self.assertRaises(ValueError): M.verify_budget([c], calibrated)
        with self.assertRaises(ValueError): M.verify_budget([capacity()], True)


class ActualBatchCPUFixtures(unittest.TestCase):
    def test_complete_mixedB_trajectory_counts_all511_decode_per_request(self):
        data, ids = trace(); proof = M.validate_pressure_trace(data, ids)
        self.assertEqual(proof["actual_decode_B_histogram"], {"7": 2, "14": 510})
        self.assertEqual(proof["client_concurrency_C"], 14)
        self.assertTrue(proof["actual_B_is_not_inferred_from_C"])

    def test_trace_rejects_missing_output_prefill_sequence_foreign_RID_or_PD(self):
        for fault in ("output", "prefill", "sequence", "foreign", "PD", "failed", "duplicateRID"):
            with self.subTest(fault=fault):
                data, ids = trace()
                if fault == "output": data[-2]["request_ids"] = ids[:-1]
                if fault == "prefill": data[1]["extend_lens"] = [4095]
                if fault == "sequence": data[1]["sequence"] = 9
                if fault == "foreign": data[-2]["request_ids"] = ["foreign"]
                if fault == "PD": data[0]["disaggregation_mode"] = "decode"
                if fault == "failed": data[-2]["success"] = False
                if fault == "duplicateRID": ids[-1] = ids[0]
                with self.assertRaises(ValueError): M.validate_pressure_trace(data, ids)

    def test_decode_before_complete_prefill_rejected(self):
        data, ids = trace(); data[1]["forward_mode"] = "decode"
        with self.assertRaisesRegex(ValueError, "precedes"): M.validate_pressure_trace(data, ids)


class OwnedTeardownCPUFixtures(unittest.TestCase):
    def test_pending_or_changed_teardown_bytes_cannot_produce_ready_dependency(self):
        with patch.object(M, "TEARDOWN_SHA", None):
            with self.assertRaisesRegex(ValueError, "freeze is pending"):
                M.verify_teardown_dependency(NS())
        root = Path(__file__).parent.parent / "cpu-pressure041-fixtures"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            tools = Path(temp)
            helper = tools / "source017_owned_teardown043.py"
            helper.write_text("# synthetic CPU helper bytes\n", encoding="utf-8")
            sha = M.identity(helper)["sha256"]
            with patch.object(M, "TEARDOWN_SHA", sha):
                self.assertEqual(M.verify_teardown_dependency(NS(tools=tools))["sha256"], sha)
                helper.write_text("# changed CPU helper bytes\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "helper changed"):
                    M.verify_teardown_dependency(NS(tools=tools))

    def test_teardown_contract_keeps_original_prelaunch_budget_and_placement(self):
        contract = M.pressure_capacity_contract()
        self.assertEqual(contract["minimum_required_bytes"], 77315702784 + 14 * 266 * 98304 + (12 << 30))
        self.assertEqual(contract["effective_allowed_nodes"], [0])
        self.assertEqual(contract["host_reserve_bytes"], 12 << 30)

    def test_capacity_observer_reuses_exact_original_gate_with_raw_NUMA(self):
        contract = M.pressure_capacity_contract()
        calls = []
        def check(nodes, planned, reserve, remaining):
            calls.append((nodes, planned, reserve, remaining))
            return {"status": "failed_preflight", "minimum_required_bytes": planned + reserve}
        numa = NS(observe_linux=lambda: ([0], {0: {"CPU_fixture": True}}, {"remaining": 900}, 900, {"global": "context"}), check_capacity=check)
        with patch.object(M, "identity", return_value={"sha256": M.NUMA_SHA}), patch.object(M, "load", return_value=numa):
            result = M.pressure_capacity_observation(NS(tools=Path("CPU-only")))
        self.assertEqual(result["status"], "failed_preflight")
        self.assertEqual(result["minimum_required_bytes"], contract["minimum_required_bytes"])
        self.assertEqual(result["raw_nodes"], {0: {"CPU_fixture": True}})
        self.assertEqual(calls[0][1:3], (M.PRESSURE_PLANNED_BACKING_SUMMARY_BYTES, M.PRESSURE_HOST_RESERVE_BYTES))

    def test_capacity_observer_rejects_changed_NUMA_placement_or_budget(self):
        for fault in ("placement", "budget"):
            numa = NS(observe_linux=lambda: ([0, 1] if fault == "placement" else [0], {}, {}, None, {}),
                check_capacity=lambda *unused: {"status": "passed_preflight", "minimum_required_bytes": 1})
            with self.subTest(fault=fault), patch.object(M, "identity", return_value={"sha256": M.NUMA_SHA}), patch.object(M, "load", return_value=numa):
                with self.assertRaises(ValueError):
                    M.pressure_capacity_observation(NS(tools=Path("CPU-only")))

    def test_owned_stop_callback_once_and_original_return_kept(self):
        root = Path(__file__).parent.parent / "cpu-pressure041-fixtures"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            destination = Path(temp)
            process = NS(pid=1234)
            proof = {"python_process_object_id": id(process), "CPU_fixture_only": True}
            calls = []
            def original(proc):
                calls.append(proc)
                return "unchanged native return"
            def stop(original_stop, proc, **kwargs):
                self.assertIs(kwargs["ownership_proof"], proof)
                self.assertEqual(kwargs["timeout_seconds"], 60)
                self.assertEqual(kwargs["capacity_contract"], M.pressure_capacity_contract())
                self.assertEqual(kwargs["capacity_observer"]()["status"], "failed_preflight")
                result = original_stop(proc)
                M.write_new(kwargs["receipt_path"], {"status": "passed_owned_teardown", "CPU_fixture_only": True})
                kwargs["receipt_path"].with_suffix(".ndjson").write_text('{"CPU_fixture_only":true}\n', encoding="utf-8")
                return result
            attempt = {}
            with patch.object(M, "pressure_capacity_observation", return_value={"status": "failed_preflight"}):
                result = M.stop_owned_point(NS(), NS(stop_server=original), process, {"destination": str(destination)}, attempt, NS(stop_and_wait_owned=stop), proof)
            self.assertEqual(result, "unchanged native return")
            self.assertEqual(calls, [process])
            self.assertEqual(set(attempt), {"owned_teardown", "owned_teardown_observations"})

    def test_failed_owned_stop_retains_raw_receipt_and_does_not_repeat_stop(self):
        root = Path(__file__).parent.parent / "cpu-pressure041-fixtures"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            calls = []
            process = NS(pid=1234)
            proof = {"python_process_object_id": id(process), "CPU_fixture_only": True}
            def original(proc):
                calls.append(proc.pid)
            def stop(original_stop, proc, **kwargs):
                original_stop(proc)
                M.write_new(kwargs["receipt_path"], {"status": "failed_teardown", "failure": "CPU synthetic timeout"})
                kwargs["receipt_path"].with_suffix(".ndjson").write_text('{"failed":true}\n', encoding="utf-8")
                raise ValueError("CPU synthetic timeout")
            attempt = {"status": "failed", "failure": "Original numeric failure"}
            with self.assertRaisesRegex(ValueError, "synthetic timeout"):
                M.stop_owned_point(NS(), NS(stop_server=original), process, {"destination": temp}, attempt, NS(stop_and_wait_owned=stop), proof)
            self.assertEqual(calls, [1234])
            self.assertEqual(attempt["failure"], "Original numeric failure")
            self.assertEqual(M.read(attempt["owned_teardown"]["path"])["status"], "failed_teardown")
            self.assertIn("owned_teardown_observations", attempt)

    def test_startproof_is_saved_and_same_in_memory_proof_is_preserved(self):
        root = Path(__file__).parent.parent / "cpu-pressure041-fixtures"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as temp:
            process = NS(pid=1234)
            proof = {"python_process_object_id": id(process), "CPU_fixture_only": True}
            calls = []
            def capture(proc):
                calls.append(proc)
                return proof
            attempt = {}
            result = M.capture_owned_point(process, {"destination": temp}, attempt, NS(capture_owned_identity=capture))
            self.assertIs(result, proof)
            self.assertEqual(calls, [process])
            self.assertEqual(M.read(attempt["owned_startproof"]["path"]), proof)
            with self.assertRaisesRegex(ValueError, "actual unchanged Popen"):
                M.capture_owned_point(NS(pid=1234), {"destination": temp}, {}, NS(capture_owned_identity=lambda unused: proof))

    def test_production_stop_rejects_missing_startproof_without_native_stop(self):
        with self.assertRaisesRegex(ValueError, "required for production"):
            M.stop_owned_point(NS(), NS(stop_server=lambda unused: self.fail("No unbound native stop")), NS(pid=1234), {}, {}, None, None)


class ScopeAndFreezeCPUFixtures(unittest.TestCase):
    def test_real_frozen_recipe_builds_exact_native_server_and_numeric_client_argv(self):
        root = Path(__file__).parent.parent
        archive = root / "source-xm-017.tar.gz"
        self.assertEqual(M.identity(archive)["sha256"], M.MARKER["source_archive_sha256"])
        fixtures = root / "cpu-pressure041-fixtures"; fixtures.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=fixtures) as temp:
            source = Path(temp) / "source"
            with tarfile.open(archive, "r:gz") as stream:
                for member in stream.getmembers():
                    if member.isfile() and member.name.startswith("benchmark/"):
                        target = (source / member.name).resolve()
                        self.assertTrue(target.is_relative_to(source.resolve()))
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(stream.extractfile(member).read())
            summary = M.load(source / "benchmark/xm_sparse/summary_batch_correctness.py", "CPU_fixture_frozen_recipe041")
            self.assertEqual(M.benchmark_fingerprint(source), M.BENCHMARK_CORE)
            args = NS(model="/models/qwen", workload=root / "frozen-xm-qwen-workload-001/raw/workload.json", port=30000,
                source=source, output_dir=Path(temp) / "plan", numeric_tools=Path(__file__).parent,
                input_json=root / "frozen-xm-qwen-workload-001/raw/input-16384.json")
            for arm in M.ARMS:
                point = Path(temp) / arm
                result = M.native_configuration(summary, args, arm, M.BUDGET - 100, point)
                server, client = result["server_command"], result["numeric_client_command"]
                self.assertNotIn("--xm-correctness-cohort-barrier", server)
                self.assertEqual(server[server.index("--max-running-requests") + 1], "14")
                self.assertEqual(server[server.index("--context-length") + 1], "16898")
                self.assertEqual(server[server.index("--cuda-graph-bs") + 1:], list(map(str, range(1, 15))))
                config = json.loads(server[server.index("--hisparse-config") + 1])
                self.assertEqual(config["xm_cache_hbm_budget_bytes"], M.BUDGET - 100)
                native = client[client.index("--") + 1:]
                self.assertEqual(native[native.index("--backend") + 1], "sglang")
                self.assertEqual(native[native.index("--max-concurrency") + 1], "14")
                self.assertEqual(native[native.index("--num-prompts") + 1], "14")
                self.assertEqual(native[native.index("--warmup-requests") + 1], "0")

    def test_final_034_029_freeze_and_actual_Linux43_are_separate(self):
        root = Path(__file__).parent.parent
        result = M.verify_numeric_freeze(NS(numeric_freeze=root / "pressure034-nativebinding029-CPU-tool-freeze032.json",
            numeric_linux_receipt=root / "source017-pressure034-029-Linux-CPU-custody032.json", numeric_tools=Path(__file__).parent))
        self.assertEqual(set(result["tools"]), M.NUMERIC_NAMES)
        self.assertEqual(result["freeze"]["sha256"], "c22768658d3e98ed9712636f7ef1d7693d721261a0a85eef0465c8d981181598")

    def test_missing_or_changed_numeric_freeze_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "fake.json"; path.write_text("{}")
            with self.assertRaisesRegex(ValueError, "freeze differs"):
                M.verify_numeric_freeze(NS(numeric_freeze=path))

    def test_unready_plan_cannot_execute_even_with_authorization(self):
        with patch.object(M.sys, "platform", "linux"):
            with self.assertRaisesRegex(ValueError, "Unready"):
                M.authorize(NS(root_authorization=Path("unused")), {"status": "blocked_waiting_original_control_and_numeric_freeze"})

    def test_failed_original_control_cannot_supply_calibration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            M.write_new(root / "largeCPU-control033.json", {"status": "failed", "source_marker": M.MARKER, "source_fingerprint": M.CORE})
            with self.assertRaisesRegex(ValueError, "has not passed"):
                M.original_control(NS(control_root=root), None, None)

    def test_absent_future_root_authorization_rejected(self):
        with patch.object(M.sys, "platform", "linux"):
            with self.assertRaisesRegex(ValueError, "authorization required"):
                M.authorize(NS(root_authorization=None), {"status": "ready_pending_explicit_root_authorization"})

    def test_default_missing_control_writes_blocker_without_budget_or_GPU(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp) / "blocked"
            with patch.object(M, "frozen_source", side_effect=ValueError("Original R14 control missing")), patch.object(M.subprocess, "run", side_effect=AssertionError("No process may start")):
                self.assertEqual(M.prepare(NS(output_dir=out)), 2)
            report = json.loads((out / "pressure-plan041.json").read_text())
            self.assertIsNone(report["backend_calibration"])
            self.assertEqual(report["points"], [])
            self.assertFalse(report["GPU_execution"])
            with self.assertRaisesRegex(ValueError, "fresh"):
                M.prepare(NS(output_dir=out))

    def test_point_schedule_is_explicit_R14_Graph_three_paired_repeats(self):
        self.assertEqual(len(M.ORDERS), 3)
        self.assertTrue(all(set(order) == set(M.ARMS) for order in M.ORDERS))
        self.assertEqual(M.R, 14)
        self.assertEqual(M.BUDGET, 8 << 30)


if __name__ == "__main__":
    unittest.main(verbosity=2)
