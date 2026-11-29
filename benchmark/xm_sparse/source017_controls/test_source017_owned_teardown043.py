"""CPU mocks for ownership, native stop composition and unchanged NUMA gate."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
import source017_owned_teardown043 as T


class Clock:
    def __init__(self):
        self.value = 1.0

    def now(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds


def member(pid, state="S", pgid=100, start=123):
    return {
        "pid": pid,
        "state": state,
        "pgid": pgid,
        "session_id": 100,
        "starttime_clock_ticks": start,
    }


class TeardownGuards(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clock = Clock()
        self.stops = []
        self.contract = {
            "minimum_required_bytes": 90566688768,
            "effective_allowed_nodes": [0],
            "reserve_bytes": 12 << 30,
        }

    def stop(self, process):
        self.stops.append(process.pid)
        return "exact-native-return"

    def cap(self, status="passed_preflight"):
        return {
            "status": status,
            "minimum_required_bytes": self.contract["minimum_required_bytes"],
            "effective_allowed_nodes": [0],
        }

    def gpu(self):
        return {"kind": "explicit_CPU_mock_no_GPU", "returncode": 0, "processes": []}

    def run_gate(self, group, cap=None, **updates):
        options = dict(
            receipt_path=self.root / "receipt.json",
            capacity_observer=cap or self.cap,
            capacity_contract=self.contract,
            group_observer=group,
            gpu_observer=self.gpu,
            getpgid=lambda pid: pid,
            clock=self.clock.now,
            sleeper=self.clock.sleep,
        )
        options.update(updates)
        return T.stop_and_wait_owned(self.stop, NS(pid=100), **options)

    def group(self, rows):
        return {"pgid": 100, "proc_census_complete": True, "members": rows}

    def receipt(self):
        return json.loads((self.root / "receipt.json").read_text())

    def test_waits_for_owned_non_zombie_exit_GPUidle_and_original_budget(self):
        groups = iter(
            [
                self.group([member(100), member(101)]),
                self.group([member(100, "Z"), member(101)]),
                self.group([member(100, "Z")]),
                self.group([]),
            ]
        )
        capacities = iter(
            [
                self.cap("failed_preflight"),
                self.cap("failed_preflight"),
                self.cap("failed_preflight"),
                self.cap(),
            ]
        )
        result = self.run_gate(lambda pgid: next(groups), lambda: next(capacities))
        self.assertEqual(result, "exact-native-return")
        self.assertEqual(self.stops, [100])
        report = self.receipt()
        self.assertEqual(report["status"], "passed_owned_teardown")
        self.assertEqual(report["teardown_wait_seconds"], 0.5)
        self.assertFalse(
            report["budget_changed"]
            or report["new_kill_signals_sent_by_helper"]
            or report["drop_cache_called"]
        )
        polls = [
            json.loads(line)
            for line in (self.root / "receipt.ndjson").read_text().splitlines()
        ]
        self.assertEqual(len(polls), 4)
        self.assertTrue(
            all(
                p["NUMA_capacity"]["minimum_required_bytes"] == 90566688768
                for p in polls
            )
        )

    def test_nonleader_PID_rejected_before_original_stop(self):
        with self.assertRaisesRegex(ValueError, "own PGID leader"):
            self.run_gate(
                lambda pgid: self.group([member(100)]), getpgid=lambda pid: 999
            )
        self.assertEqual(self.stops, [])
        self.assertFalse(self.receipt()["original_stop_called"])

    def test_live_owned_child_times_out_at60_with_failed_raw_receipt(self):
        with self.assertRaisesRegex(ValueError, "60-second"):
            self.run_gate(lambda pgid: self.group([member(100, "Z"), member(101)]))
        report = self.receipt()
        self.assertEqual(report["status"], "failed_teardown")
        self.assertEqual(report["teardown_wait_seconds"], 60.0)
        self.assertEqual(self.stops, [100])
        self.assertEqual(report["terminal_observation"]["non_zombie_owned_pids"], [101])
        self.assertFalse(report["new_kill_signals_sent_by_helper"])

    def test_GPU_busy_and_NUMA_short_do_not_become_success(self):
        for index, updates in enumerate(
            (
                {
                    "gpu_observer": lambda: {
                        "returncode": 0,
                        "processes": ["101, CPU_mock"],
                    }
                },
                {"capacity_observer": lambda: self.cap("failed_preflight")},
            )
        ):
            path = self.root / ("failure" + str(index) + ".json")
            groups = iter([self.group([member(100)]), self.group([])])

            def group(pgid):
                try:
                    return next(groups)
                except StopIteration:
                    return self.group([])

            with self.subTest(index=index), self.assertRaises(ValueError):
                self.run_gate(group, receipt_path=path, **updates)
            self.assertEqual(json.loads(path.read_text())["status"], "failed_teardown")

    def test_changed_budget_or_placement_is_rejected(self):
        for index, changes in enumerate(
            (
                {"minimum_required_bytes": 1},
                {"effective_allowed_nodes": [1]},
                {
                    "minimum_required_bytes": float(
                        self.contract["minimum_required_bytes"]
                    )
                },
                {"effective_allowed_nodes": [False]},
            )
        ):

            def cap():
                return {**self.cap(), **changes}

            with self.subTest(index=index), self.assertRaisesRegex(
                ValueError, "frozen budget"
            ):
                self.run_gate(
                    lambda pgid: self.group([member(100)]),
                    cap,
                    receipt_path=self.root / ("budget" + str(index) + ".json"),
                )
        self.assertEqual(self.stops, [100] * 4)
        for index in range(4):
            report = json.loads(
                (self.root / ("budget" + str(index) + ".json")).read_text()
            )
            self.assertEqual(report["status"], "failed_teardown")
            self.assertTrue(report["cleanup_original_stop_after_observer_failure"])

    def test_PID_starttime_reuse_and_incomplete_census_fail_closed(self):
        before = self.group([member(100)])
        after = self.group([member(100, "Z", start=999)])
        rows = iter([before, after])
        with self.assertRaisesRegex(ValueError, "starttime was reused"):
            self.run_gate(lambda pgid: next(rows))
        path = self.root / "incomplete.json"
        with self.assertRaisesRegex(ValueError, "census incomplete"):
            self.run_gate(
                lambda pgid: {
                    "pgid": 100,
                    "proc_census_complete": False,
                    "members": [],
                },
                receipt_path=path,
            )

    def test_oversized_timeout_and_late_success_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "exceed 60"):
            self.run_gate(lambda pgid: self.group([member(100)]), timeout_seconds=61)
        calls = 0

        def group(pgid):
            nonlocal calls
            calls += 1
            if calls == 1:
                return self.group([member(100)])
            self.clock.value += 61
            return self.group([])

        with self.assertRaisesRegex(ValueError, "no late success"):
            self.run_gate(group)

    def test_proc_parser_and_full_owned_census_excludes_other_PGID(self):
        def stat(pid, pgid, comm):
            fields = (
                ["S", "1", str(pgid), str(pgid)] + ["0"] * 15 + ["12345"] + ["0"] * 10
            )
            return str(pid) + " (" + comm + ") " + " ".join(fields) + "\n"

        parsed = T.parse_proc_stat(100, stat(100, 100, "complex ) name"))
        self.assertEqual(
            (parsed["pgid"], parsed["starttime_clock_ticks"], parsed["comm"]),
            (100, 12345, "complex ) name"),
        )
        proc = self.root / "proc"
        proc.mkdir()
        for pid, pgid in ((100, 100), (101, 100), (102, 102), (103, 0)):
            directory = proc / str(pid)
            directory.mkdir()
            (directory / "stat").write_text(stat(pid, pgid, "CPU-smoke"))
            for name in ("status", "cmdline", "cgroup"):
                (directory / name).write_bytes(b"full CPU fixture bytes\n")
        group = T.observe_owned_group(100, proc)
        self.assertEqual([r["pid"] for r in group["members"]], [100, 101])
        self.assertTrue(group["proc_census_complete"])
        self.assertEqual(
            bytes.fromhex(group["members"][0]["raw_status_hex"]),
            b"full CPU fixture bytes\n",
        )
        unowned = stat(103, 0, "kernel-thread").split()
        unowned[21] = "0"
        self.assertEqual(
            T.parse_proc_stat(103, " ".join(unowned))["starttime_clock_ticks"], 0
        )
        for raw in ("100 missing", "100 (name) S 1"):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                T.parse_proc_stat(100, raw)

    def test_observer_failure_still_calls_original_stop_for_confirmed_owned_PID(self):
        def cap():
            raise RuntimeError("unreadable NUMA")

        with self.assertRaisesRegex(RuntimeError, "unreadable NUMA"):
            self.run_gate(lambda pgid: self.group([member(100)]), cap)
        self.assertEqual(self.stops, [100])
        report = self.receipt()
        self.assertEqual(report["status"], "failed_teardown")
        self.assertTrue(report["cleanup_original_stop_after_observer_failure"])
        first = json.loads((self.root / "receipt.ndjson").read_text().splitlines()[0])
        self.assertEqual(first["owned_group"]["members"][0]["pid"], 100)
        self.assertIn("unreadable NUMA", first["observation_error"])

    def test_original_stop_failure_is_not_double_called(self):
        def stop(process):
            self.stops.append(process.pid)
            raise RuntimeError("native stop failed")

        with self.assertRaisesRegex(RuntimeError, "native stop failed"):
            T.stop_and_wait_owned(
                stop,
                NS(pid=100),
                receipt_path=self.root / "receipt.json",
                capacity_observer=self.cap,
                capacity_contract=self.contract,
                group_observer=lambda pgid: self.group([member(100)]),
                gpu_observer=self.gpu,
                getpgid=lambda pid: pid,
                clock=self.clock.now,
                sleeper=self.clock.sleep,
            )
        self.assertEqual(self.stops, [100])
        self.assertTrue(self.receipt()["original_stop_called"])

    def proof(self, process):
        return T.capture_owned_identity(
            process,
            group_observer=lambda pgid: self.group(
                [member(100), member(101, start=124)]
            ),
            getpgid=lambda pid: pid,
            clock=self.clock.now,
        )

    def proof_gate(self, process, proof, group, **updates):
        options = dict(
            receipt_path=self.root / "receipt.json",
            capacity_observer=self.cap,
            capacity_contract=self.contract,
            group_observer=group,
            gpu_observer=self.gpu,
            getpgid=lambda pid: pid,
            clock=self.clock.now,
            sleeper=self.clock.sleep,
            ownership_proof=proof,
            process_observer=lambda pid: member(100),
        )
        options.update(updates)
        return T.stop_and_wait_owned(self.stop, process, **options)

    def test_start_capture_binds_exact_live_Popen_PID_PGID_starttime_full_group(self):
        process = NS(pid=100)
        proof = self.proof(process)
        self.assertEqual(proof["python_process_object_id"], id(process))
        self.assertEqual(
            (
                proof["owned_pid"],
                proof["owned_pgid"],
                proof["owned_session_id"],
                proof["owned_leader_starttime_clock_ticks"],
            ),
            (100, 100, 100, 123),
        )
        self.assertEqual(
            proof["identity_sha256"],
            T.digest({k: v for k, v in proof.items() if k != "identity_sha256"}),
        )
        self.assertEqual(
            [r["pid"] for r in proof["owned_group_at_start"]["members"]], [100, 101]
        )
        for group in (
            self.group([member(100, "Z")]),
            self.group([member(100), member(101, start=1)]),
        ):
            with self.subTest(group=group), self.assertRaises(ValueError):
                T.capture_owned_identity(
                    process,
                    group_observer=lambda pgid: group,
                    getpgid=lambda pid: pid,
                    clock=self.clock.now,
                )

    def test_exited_leader_with_surviving_owned_leaf_uses_frozen_original_stop(self):
        process = NS(pid=100)
        proof = self.proof(process)
        groups = iter(
            [
                self.group([member(101, start=124)]),
                self.group([member(101, start=124)]),
                self.group([]),
            ]
        )

        def gone(pid):
            raise ProcessLookupError(pid)

        result = self.proof_gate(
            process,
            proof,
            lambda pgid: next(groups),
            getpgid=gone,
            process_observer=lambda pid: None,
        )
        self.assertEqual(result, "exact-native-return")
        self.assertEqual(self.stops, [100])
        report = self.receipt()
        self.assertTrue(report["leader_absent_at_teardown"])
        self.assertEqual(report["status"], "passed_owned_teardown")
        self.assertEqual(report["teardown_wait_seconds"], 0.25)

    def test_reused_leader_PID_outside_original_PGID_is_rejected_without_signal(self):
        process = NS(pid=100)
        proof = self.proof(process)
        with self.assertRaisesRegex(ValueError, "reused/mismatched"):
            self.proof_gate(
                process,
                proof,
                lambda pgid: self.group([member(101, start=124)]),
                process_observer=lambda pid: member(100, pgid=999, start=999),
            )
        self.assertEqual(self.stops, [])
        self.assertFalse(self.receipt()["original_stop_called"])

    def test_reused_known_leaf_or_wrong_session_is_rejected_without_signal(self):
        process = NS(pid=100)
        proof = self.proof(process)
        for index, row in enumerate(
            (member(101, start=999), {**member(101, start=124), "session_id": 999})
        ):
            with self.subTest(index=index), self.assertRaisesRegex(
                ValueError, "reused/mismatched"
            ):
                self.proof_gate(
                    process,
                    proof,
                    lambda pgid: self.group([member(100), row]),
                    receipt_path=self.root / ("reuse" + str(index) + ".json"),
                )
        self.assertEqual(self.stops, [])

    def test_different_Popen_object_or_mutated_proof_is_rejected_without_signal(self):
        process = NS(pid=100)
        proof = self.proof(process)
        changed = copy.deepcopy(proof)
        changed["owned_leader_starttime_clock_ticks"] = 999
        for index, (obj, credential) in enumerate(
            ((NS(pid=100), proof), (process, changed))
        ):
            with self.subTest(index=index), self.assertRaisesRegex(
                ValueError, "proof changed or mismatched"
            ):
                self.proof_gate(
                    obj,
                    credential,
                    lambda pgid: self.group([member(100)]),
                    receipt_path=self.root / ("proof" + str(index) + ".json"),
                )
        self.assertEqual(self.stops, [])

    def test_lost_leader_observer_failure_still_cleans_original_owned_group(self):
        process = NS(pid=100)
        proof = self.proof(process)

        def gone(pid):
            raise ProcessLookupError(pid)

        def cap():
            raise RuntimeError("NUMA observation unreadable")

        with self.assertRaisesRegex(RuntimeError, "NUMA observation unreadable"):
            self.proof_gate(
                process,
                proof,
                lambda pgid: self.group([member(101, start=124)]),
                getpgid=gone,
                process_observer=lambda pid: None,
                capacity_observer=cap,
            )
        self.assertEqual(self.stops, [100])
        self.assertTrue(self.receipt()["cleanup_original_stop_after_observer_failure"])

    def test_ownership_mutation_after_native_stop_fails_without_second_signal(self):
        process = NS(pid=100)
        proof = self.proof(process)
        calls = 0

        def group(pgid):
            nonlocal calls
            calls += 1
            if calls == 1:
                return self.group([member(100)])
            proof["owned_session_id"] = 999
            return self.group([])

        with self.assertRaisesRegex(ValueError, "proof was mutated"):
            self.proof_gate(process, proof, group)
        self.assertEqual(self.stops, [100])
        self.assertEqual(self.receipt()["status"], "failed_teardown")


if __name__ == "__main__":
    unittest.main(verbosity=2)
