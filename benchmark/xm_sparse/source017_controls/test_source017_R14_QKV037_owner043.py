"""CPU composition of the new owner with the real bounded teardown helper.

All process/GPU/NUMA observations are explicit CPU mocks; no server is launched.
"""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import source017_owned_teardown043 as T

HERE = Path(__file__).parent
spec = importlib.util.spec_from_file_location(
    "owner043", HERE / "source017_R14_QKV037_owner043.py"
)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)
old_spec = importlib.util.spec_from_file_location(
    "owner039", HERE / "source017_R14_QKV037_owner039.py"
)
OLD = importlib.util.module_from_spec(old_spec)
old_spec.loader.exec_module(OLD)


class Clock:
    def __init__(self):
        self.value = 1.0

    def now(self):
        return self.value

    def sleep(self, seconds):
        self.value += seconds


class OwnerComposition(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.clock = Clock()

    def fixture(
        self,
        *,
        gate_fail=False,
        teardown_fail=False,
        behavior="normal",
        capture_fail=False,
        capture_reuse=False
    ):
        calls, stops, gates, captures, teardown_calls, saved, states, commands = (
            [],
            [],
            [],
            [],
            [],
            [],
            {},
            [],
        )
        for arm in ("baseline", "fused", "combined"):
            for eager in (True, False):
                config = {
                    "xm_quest_bounds_offload": arm == "combined",
                    "xm_fused_retrieval_attention": arm != "baseline",
                }
                command = ["CPU-mocked-python", "--hisparse-config", json.dumps(config)]
                if eager:
                    command.append("--disable-cuda-graph")
                commands.append(command)

        def member(pid, child=False, state="S"):
            leader = pid - 1000 if child else pid
            return {
                "pid": pid,
                "pgid": leader,
                "session_id": leader,
                "starttime_clock_ticks": leader + (1 if child else 0),
                "state": state,
            }

        def original_start(*args, **kwargs):
            pid = 100 + len(calls)
            process = NS(pid=pid, poll=lambda: None)
            calls.append((args, kwargs, process))
            states[pid] = {"stopped": False, "after_polls": 0, "reused": False}
            return process

        def original_stop(process):
            stops.append(process)
            states[process.pid]["stopped"] = True
            return ("exact-native-stop-return", process.pid)

        def process_identity(pid):
            row = member(pid)
            if states[pid]["reused"]:
                row["starttime_clock_ticks"] += 999
            return row

        def group(pid):
            state = states[pid]
            if not state["stopped"]:
                rows = [member(pid), member(pid + 1000, child=True)]
            else:
                state["after_polls"] += 1
                rows = (
                    [member(pid, state="Z"), member(pid + 1000, child=True)]
                    if state["after_polls"] == 1
                    else []
                )
            return {"pgid": pid, "proc_census_complete": True, "members": rows}

        def capture(process):
            captures.append(process)
            if capture_fail:
                if capture_reuse:
                    states[process.pid]["reused"] = True
                raise RuntimeError("full owned census capture unreadable")
            return T.capture_owned_identity(
                process,
                group_observer=group,
                getpgid=lambda pid: pid,
                clock=self.clock.now,
            )

        def teardown(original, process, **kwargs):
            teardown_calls.append((original, process, kwargs.copy()))
            self.assertIs(original, original_stop)
            contract = kwargs["capacity_contract"]
            self.assertEqual(
                contract,
                {
                    "minimum_required_bytes": 90566688768,
                    "effective_allowed_nodes": [0],
                    "full_CPU_KV_bytes": 77315702784,
                    "conservative_summary_bytes": 14 * 266 * 98304,
                    "host_reserve_bytes": 12 << 30,
                },
            )
            self.assertEqual(kwargs["timeout_seconds"], 60)
            cap = lambda: {
                "status": "failed_preflight" if teardown_fail else "passed_preflight",
                "minimum_required_bytes": 90566688768,
                "effective_allowed_nodes": [0],
            }
            kwargs.update(
                receipt_path=self.root / Path(kwargs["receipt_path"]).name,
                capacity_observer=cap,
                group_observer=group,
                getpgid=lambda pid: pid,
                process_observer=process_identity,
                gpu_observer=lambda: {
                    "returncode": 0,
                    "processes": [],
                    "kind": "CPU_mock",
                },
                clock=self.clock.now,
                sleeper=self.clock.sleep,
            )
            return T.stop_and_wait_owned(original, process, **kwargs)

        proxy = NS(
            capture_owned_identity=capture,
            observe_process_identity=process_identity,
            stop_and_wait_owned=teardown,
        )
        common = NS(start_server=original_start, stop_server=original_stop)
        native = NS(RUN=NS(COMMON=common))

        def control_load(path, name):
            return native

        control = NS(load=control_load)

        def wrapper_load(path, name):
            return control

        wrapper = NS(load=wrapper_load)
        main_argv = []

        def main(argv):
            main_argv.append(argv)
            ctl = wrapper.load("033.py", "xm_qkv036_frozen033")
            loaded = ctl.load("native.py", "xm_frozen017_large_cpu033")
            for command in commands:
                process = loaded.RUN.COMMON.start_server(
                    "mockargs", command, "mocklog", env_updates={"unchanged": 1}
                )
                if behavior == "missing_native_stop":
                    raise RuntimeError("native stage failed before stop")
                if behavior == "wrong_object":
                    loaded.RUN.COMMON.stop_server(NS(pid=process.pid))
                if behavior == "untracked":
                    loaded.RUN.COMMON.stop_server(NS(pid=999))
                result = loaded.RUN.COMMON.stop_server(process)
                self.assertEqual(result, ("exact-native-stop-return", process.pid))
                if behavior == "double_stop":
                    loaded.RUN.COMMON.stop_server(process)
            return 2 if behavior == "native_failed_return" else 0

        wrapper.main = main

        def gate(command, path):
            gates.append((command, path))
            if gate_fail:
                raise ValueError("mocked busy GPU")
            config = json.loads(command[command.index("--hisparse-config") + 1])
            return {
                "arm": (
                    "combined"
                    if config["xm_quest_bounds_offload"]
                    else (
                        "fused"
                        if config["xm_fused_retrieval_attention"]
                        else "baseline"
                    )
                ),
                "eager": "--disable-cuda-graph" in command,
            }

        def load(path, name):
            return (
                proxy
                if Path(path).name == "source017_owned_teardown043.py"
                else wrapper
            )

        return NS(
            wrapper=wrapper,
            control=control,
            common=common,
            commands=commands,
            calls=calls,
            stops=stops,
            gates=gates,
            captures=captures,
            teardown_calls=teardown_calls,
            saved=saved,
            main_argv=main_argv,
            gate=gate,
            load=load,
            originals=(wrapper_load, control_load, original_start, original_stop),
        )

    def run_owner(self, fixture):
        with patch.object(M, "load", side_effect=fixture.load), patch.object(
            M, "per_start_gate", side_effect=fixture.gate
        ), patch.object(
            M,
            "save_new",
            side_effect=lambda path, value: fixture.saved.append((path, value)),
        ), patch.object(
            M.os, "getpgid", lambda pid: pid, create=True
        ):
            M.container_execute()

    def assert_restored(self, f):
        self.assertEqual(
            (
                f.wrapper.load,
                f.control.load,
                f.common.start_server,
                f.common.stop_server,
            ),
            f.originals,
        )

    def test_all_six_modes_preserve_exact_commands_Popen_returns_and_native_stop(self):
        f = self.fixture()
        before = M.digest(f.commands)
        self.run_owner(f)
        self.assertEqual(len(f.calls), 6)
        self.assertEqual(len(f.gates), 6)
        self.assertEqual(len(f.captures), 6)
        self.assertEqual(len(f.teardown_calls), 6)
        self.assertEqual(M.digest(f.commands), before)
        self.assertTrue(
            all(
                f.calls[i][0][1] is f.commands[i]
                and f.gates[i][0] is f.commands[i]
                and f.captures[i] is f.calls[i][2]
                and f.stops[i] is f.calls[i][2]
                for i in range(6)
            )
        )
        self.assertTrue(
            all(
                row[1]["ownership_proof"]["python_process_object_id"]
                == id(f.calls[i][2])
                for i, row in enumerate(f.saved)
            )
        )
        self.assertEqual(
            f.main_argv,
            [M.execute_args("/results/results/localQKV037-R14-B14-control043-001")[1:]],
        )
        self.assertTrue(
            all(
                json.loads(p.read_text())["status"] == "passed_owned_teardown"
                for p in self.root.glob("*.json")
            )
        )
        self.assert_restored(f)

    def test_prestart_failure_stops_before_server_and_restores_hooks(self):
        f = self.fixture(gate_fail=True)
        with self.assertRaisesRegex(ValueError, "busy GPU"):
            self.run_owner(f)
        self.assertEqual(f.calls, [])
        self.assertEqual(f.stops, [])
        self.assert_restored(f)

    def test_teardown_timeout_blocks_all_later_modes_and_restores_hooks(self):
        f = self.fixture(teardown_fail=True)
        with self.assertRaisesRegex(ValueError, "60-second"):
            self.run_owner(f)
        self.assertEqual(len(f.calls), 1)
        self.assertEqual(len(f.stops), 1)
        self.assertEqual(
            json.loads((self.root / "baseline-eager.json").read_text())["status"],
            "failed_teardown",
        )
        self.assert_restored(f)

    def test_native_exception_before_stop_cleans_tracked_Popen_once(self):
        f = self.fixture(behavior="missing_native_stop")
        with self.assertRaisesRegex(RuntimeError, "native stage failed before stop"):
            self.run_owner(f)
        self.assertEqual(len(f.stops), 1)
        self.assertIs(f.stops[0], f.calls[0][2])
        self.assert_restored(f)

    def test_untracked_or_same_PID_different_Popen_refused_and_owned_cleanup_preserved(
        self,
    ):
        for behavior in ("untracked", "wrong_object"):
            with self.subTest(behavior=behavior):
                f = self.fixture(behavior=behavior)
                with self.assertRaisesRegex(ValueError, "untracked/nonowned Popen"):
                    self.run_owner(f)
                self.assertEqual(len(f.stops), 1)
                self.assertIs(f.stops[0], f.calls[0][2])
                self.assert_restored(f)
                for path in self.root.glob("*"):
                    path.unlink()

    def test_double_stop_is_refused_without_second_native_signal(self):
        f = self.fixture(behavior="double_stop")
        with self.assertRaisesRegex(ValueError, "repeat an owned original stop"):
            self.run_owner(f)
        self.assertEqual(len(f.stops), 1)
        self.assert_restored(f)

    def test_capture_failure_cleans_just_created_verified_owned_Popen_once(self):
        f = self.fixture(capture_fail=True)
        with self.assertRaisesRegex(
            RuntimeError, "full owned census capture unreadable"
        ):
            self.run_owner(f)
        self.assertEqual(len(f.calls), 1)
        self.assertEqual(len(f.stops), 1)
        self.assertEqual(f.teardown_calls, [])
        self.assertEqual(len(f.saved), 1)
        failed = f.saved[0][1]
        self.assertEqual(failed["status"], "failed_ownership_capture")
        self.assertTrue(failed["original_cleanup_stop_called"])
        self.assertIn("full owned census", failed["failure"])
        self.assert_restored(f)

    def test_capture_failure_reused_PID_never_signals_foreign_process(self):
        f = self.fixture(capture_fail=True, capture_reuse=True)
        with self.assertRaisesRegex(
            RuntimeError, "full owned census capture unreadable"
        ):
            self.run_owner(f)
        self.assertEqual(f.stops, [])
        failed = f.saved[0][1]
        self.assertFalse(failed["original_cleanup_stop_called"])
        self.assertIn(
            "changed before original capture-failure cleanup",
            failed["cleanup_observation_or_original_stop_error"],
        )
        self.assert_restored(f)

    def test_native_failed_return_is_not_promoted_to_success(self):
        f = self.fixture(behavior="native_failed_return")
        with self.assertRaisesRegex(ValueError, "Frozen036 model/QKV control failed"):
            self.run_owner(f)
        self.assertEqual(len(f.stops), 6)
        self.assert_restored(f)

    def test_inner_argv_matches_frozen039_and_preserves_original_scope(self):
        output = "/results/results/localQKV037-R14-B14-control043-001"
        self.assertEqual(M.execute_args(output), OLD.execute_args(output))
        self.assertEqual(M.MARKER, OLD.MARKER)
        self.assertEqual(M.CORE, OLD.CORE)
        self.assertEqual(M.TOOLS, OLD.TOOLS)
        self.assertEqual(M.IMAGE, OLD.IMAGE)
        args = M.execute_args(output)
        self.assertEqual(args[args.index("--request-slots") + 1], "14")
        self.assertEqual(args[args.index("--actual-batch") + 1], "14")
        self.assertEqual(args[-1], "--execute")
        self.assertEqual(M.exact_entry()[-1], "container-execute")

    def test_benchmark_fingerprint_collects_all_py_json_in_POSIX_sorted_order(self):
        source = self.root / "source"
        bench = source / "benchmark"
        (bench / "z").mkdir(parents=True)
        (bench / "a").mkdir()
        (bench / "z/a.py").write_bytes(b"z")
        (bench / "a/b.json").write_bytes(b"{}")
        (bench / "skip.txt").write_bytes(b"ignored")
        digest = hashlib.sha256()
        for relative, raw in (
            ("benchmark/a/b.json", b"{}"),
            ("benchmark/z/a.py", b"z"),
        ):
            digest.update(relative.encode() + b"\0")
            digest.update(hashlib.sha256(raw).digest())
        self.assertEqual(
            M.benchmark_fingerprint(source), {"files": 2, "sha256": digest.hexdigest()}
        )

    def test_worker_records_actual_174_before_after_and_fails_on_change(self):
        for changed in (False, True):
            with self.subTest(changed=changed):
                folder = self.root / str(changed)
                folder.mkdir()
                before = M.BENCHMARK.copy()
                after = {**before, "sha256": "0" * 64} if changed else before
                with patch.object(
                    M, "authorize_check", return_value=({"argv": ["CPU_mock"]}, {})
                ), patch.object(
                    M, "benchmark_fingerprint", side_effect=[before, after]
                ), patch.object(
                    M,
                    "identity",
                    return_value={"path": "CPU_mock", "bytes": 1, "sha256": "1" * 64},
                ), patch.object(
                    M,
                    "load",
                    return_value=NS(posix_source_fingerprint=lambda source: M.CORE),
                ), patch.object(
                    M.subprocess, "run", return_value=NS(returncode=0)
                ), patch.object(
                    M, "JOB", folder / "job.json"
                ), patch.object(
                    M, "EXEC_LOG", folder / "log.txt"
                ):
                    M.worker()
                result = json.loads((folder / "job.json").read_text())
                self.assertEqual(result["benchmark_fingerprint_before"], before)
                self.assertEqual(result["benchmark_fingerprint_after"], after)
                self.assertEqual(
                    result["benchmark_before_after_identical"], not changed
                )
                self.assertEqual(result["status"], "failed" if changed else "finished")


if __name__ == "__main__":
    unittest.main(verbosity=2)
