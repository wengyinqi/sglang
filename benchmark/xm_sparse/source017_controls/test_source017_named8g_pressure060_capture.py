"""CPU mocks for052 capture-failure ownership; no process/GPU is started."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("pressure052_capture_tests", Path(__file__).with_name("source017_named8g_pressure060.py"))
M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)


class StartCaptureFailureCPUFixtures(unittest.TestCase):
    def setup_case(self, directory, observed=None, capture_error=None, stop_error=None):
        process = NS(pid=1234, poll=lambda: None)
        row = {"pid": 1234, "pgid": 1234, "session_id": 1234,
               "starttime_clock_ticks": 4321, "state": "S"}
        observed = list(observed or [row, row])
        calls = []
        def start(*args, **kwargs):
            calls.append("start"); return process
        def stop(proc):
            self.assertIs(proc, process); calls.append("original_stop")
            if stop_error: raise stop_error
            return "original-return"
        def observe(pid):
            self.assertEqual(pid, process.pid)
            value = observed.pop(0)
            if isinstance(value, BaseException): raise value
            return value
        proof = {"python_process_object_id": id(process),
                 "owned_leader_starttime_clock_ticks": 4321}
        def capture(proc):
            self.assertIs(proc, process); calls.append("capture")
            if capture_error: raise capture_error
            return proof
        common = NS(start_server=start, stop_server=stop)
        teardown = NS(observe_process_identity=observe, capture_owned_identity=capture)
        point = {"destination": directory, "server_command": ["frozen-native"],
                 "arm": "baseline", "repeat": 0}
        return process, proof, common, teardown, point, calls

    def invoke(self, common, teardown, point, attempt):
        with patch.object(M.os, "getpgid", return_value=1234, create=True):
            return M.start_owned_point052(common, NS(), point, attempt, teardown, None,
                                           env_updates={"unchanged": "native"})

    def test_success_preserves_same_Popen_and_full_proof_without_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            process, proof, common, teardown, point, calls = self.setup_case(temp)
            attempt = {}
            result = self.invoke(common, teardown, point, attempt)
            self.assertIs(result[0], process); self.assertIs(result[1], proof)
            self.assertEqual(calls, ["start", "capture"])
            self.assertEqual(M.read(attempt["owned_startproof"]["path"]), proof)
            self.assertNotIn("ownership_capture_failure052", attempt)

    def test_capture_exception_cleanup_uses_original_stop_once_and_original_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            process, proof, common, teardown, point, calls = self.setup_case(temp, capture_error=OSError("CPU capture fault"))
            attempt = {}; returned_process = None
            with self.assertRaisesRegex(RuntimeError, "OSError: CPU capture fault"):
                returned_process, unused = self.invoke(common, teardown, point, attempt)
            self.assertIsNone(returned_process)  # caller's finally cannot repeat stop
            self.assertEqual(calls, ["start", "capture", "original_stop"])
            record = attempt["ownership_capture_failure052"]
            self.assertTrue(record["original_cleanup_stop_called"])
            self.assertFalse(record["next_server_allowed"])
            self.assertFalse(record["helper_sent_new_signals"])
            self.assertFalse(record["owned_release_or_RAM_pass"])
            self.assertEqual(M.read(attempt["ownership_capture_failure_receipt052"]["path"]), record)

    def test_startproof_write_failure_cleanup_keeps_capture_failure(self):
        with tempfile.TemporaryDirectory() as temp:
            process, proof, common, teardown, point, calls = self.setup_case(temp)
            attempt = {}; original_write = M.write_new
            def fail_proof(path, value):
                if Path(path).name == "owned-startproof043.json":
                    raise OSError("CPU full proof disk fault")
                return original_write(path, value)
            with patch.object(M, "write_new", side_effect=fail_proof):
                with self.assertRaisesRegex(RuntimeError, "full proof disk fault"):
                    self.invoke(common, teardown, point, attempt)
            self.assertEqual(calls.count("original_stop"), 1)
            self.assertFalse(attempt["ownership_capture_failure052"]["next_server_allowed"])

    def test_initial_foreign_identity_never_authorizes_native_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            foreign = {"pid": 1234, "pgid": 999, "session_id": 999, "starttime_clock_ticks": 4321, "state": "S"}
            unused, proof, common, teardown, point, calls = self.setup_case(temp, observed=[foreign])
            attempt = {}
            with self.assertRaisesRegex(RuntimeError, "not verified"):
                self.invoke(common, teardown, point, attempt)
            self.assertEqual(calls, ["start"])
            self.assertIsNone(attempt["ownership_capture_failure052"]["created_owned_identity"])
            self.assertFalse(attempt["ownership_capture_failure052"]["original_cleanup_stop_called"])

    def test_fresh_foreign_reused_gone_or_observer_failure_never_stops_unverified_process(self):
        base = {"pid": 1234, "pgid": 1234, "session_id": 1234, "starttime_clock_ticks": 4321, "state": "S"}
        for fresh in ({**base, "pgid": 999}, {**base, "starttime_clock_ticks": 5432}, None, OSError("CPU proc unavailable")):
            with self.subTest(fresh=fresh), tempfile.TemporaryDirectory() as temp:
                unused, proof, common, teardown, point, calls = self.setup_case(temp, observed=[base, fresh], capture_error=OSError("original capture fault"))
                attempt = {}
                with self.assertRaisesRegex(RuntimeError, "original capture fault"):
                    self.invoke(common, teardown, point, attempt)
                self.assertEqual(calls, ["start", "capture"])
                failure = attempt["ownership_capture_failure052"]
                self.assertFalse(failure["original_cleanup_stop_called"])
                self.assertIn("cleanup_observation_or_original_stop_error", failure)
                self.assertFalse(failure["next_server_allowed"])

    def test_gone_Popen_before_fresh_observation_does_not_stop(self):
        with tempfile.TemporaryDirectory() as temp:
            process, proof, common, teardown, point, calls = self.setup_case(temp)
            def capture(proc):
                process.poll = lambda: 0
                raise OSError("capture failed after exit")
            teardown.capture_owned_identity = capture
            attempt = {}
            with self.assertRaisesRegex(RuntimeError, "capture failed after exit"):
                self.invoke(common, teardown, point, attempt)
            self.assertEqual(calls, ["start"])
            self.assertFalse(attempt["ownership_capture_failure052"]["original_cleanup_stop_called"])

    def test_original_stop_exception_is_recorded_without_repeat_or_claimed_release(self):
        with tempfile.TemporaryDirectory() as temp:
            unused, proof, common, teardown, point, calls = self.setup_case(temp, capture_error=ValueError("capture root failure"), stop_error=OSError("native stop failure"))
            attempt = {}
            with self.assertRaisesRegex(RuntimeError, "ValueError: capture root failure"):
                self.invoke(common, teardown, point, attempt)
            failure = attempt["ownership_capture_failure052"]
            self.assertEqual(calls.count("original_stop"), 1)
            self.assertEqual(failure["cleanup_observation_or_original_stop_error"], "OSError: native stop failure")
            self.assertFalse(failure["owned_release_or_RAM_pass"])

    def test_failure_receipt_disk_failure_stays_in_memory_for_raw_point_terminal(self):
        with tempfile.TemporaryDirectory() as temp:
            unused, proof, common, teardown, point, calls = self.setup_case(temp, capture_error=OSError("capture failure"))
            attempt = {}
            with patch.object(M, "write_new", side_effect=OSError("CPU total disk fault")):
                with self.assertRaisesRegex(RuntimeError, "capture failure"):
                    self.invoke(common, teardown, point, attempt)
            self.assertEqual(calls.count("original_stop"), 1)
            self.assertIn("ownership_capture_failure052", attempt)
            self.assertEqual(attempt["ownership_capture_failure_receipt_error052"], "OSError: CPU total disk fault")

    def test_captured_leader_starttime_mismatch_is_failed_and_stops_only_fresh_original(self):
        with tempfile.TemporaryDirectory() as temp:
            unused, proof, common, teardown, point, calls = self.setup_case(temp)
            proof["owned_leader_starttime_clock_ticks"] = 9999
            attempt = {}
            with self.assertRaisesRegex(RuntimeError, "changed during full ownership capture"):
                self.invoke(common, teardown, point, attempt)
            self.assertEqual(calls.count("original_stop"), 1)
            self.assertFalse(attempt["ownership_capture_failure052"]["next_server_allowed"])


if __name__ == "__main__":
    unittest.main()
