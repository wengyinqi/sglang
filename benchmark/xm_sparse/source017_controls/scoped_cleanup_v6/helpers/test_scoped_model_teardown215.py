"""CPU guard regressions; Linux-only small-file advice is explicit below."""
import copy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import shutil
import signal
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import source017_scoped_model_teardown215 as T
import scoped_model_cache_reclaimer214 as C
import test_source017_owned_teardown043 as OLD


# Exercise all original ownership/NUMA/deadline guards against the successor.
OLD.T = T


class OriginalGuards(OLD.TeardownGuards):
    pass


class ScopedAdviceGuards(OLD.TeardownGuards):
    def test_advice_waits_for_owned_and_GPUempty_and_keeps_same60deadline(self):
        groups = iter([self.group([OLD.member(100)]), self.group([OLD.member(100, "Z"), OLD.member(101)]), self.group([]), self.group([])])
        called = []
        def reclaim(binding, output, **kwargs):
            called.append(kwargs)
            self.assertEqual(kwargs["deadline"], 61.0)
            self.assertEqual(kwargs["owned_observation"]["non_zombie_owned_pids"], [])
            self.clock.value += 0.1
            return {"explicit_CPU_mock_advice": True}
        self.run_gate(lambda pgid: next(groups), cache_binding_path="explicit_CPU_mock_binding", cache_reclaimer=reclaim)
        self.assertEqual(len(called), 1)
        self.assertTrue(self.receipt()["scoped_advice_attempted"])
        self.assertEqual(self.receipt()["status"], "passed_owned_teardown")
        self.assertEqual(self.receipt()["deadline_monotonic"] - self.receipt()["after_original_stop_monotonic"], 60.0)

    def test_all_arms_apply_advice_once_even_when_original_NUMA_already_passes(self):
        groups = iter([self.group([OLD.member(100)]), self.group([]), self.group([])])
        called = []
        self.run_gate(lambda pgid: next(groups), cache_binding_path="CPU_mock", cache_reclaimer=lambda *a, **k: called.append(k) or {"CPU": True})
        self.assertEqual(len(called), 1)
        self.assertEqual(self.receipt()["NUMA_before_scoped_advice"]["status"], "passed_preflight")

    def test_advice_cannot_replace_or_lower_the_original_NUMA_gate(self):
        groups = iter([self.group([OLD.member(100)])])
        def group(pgid):
            return next(groups, self.group([]))
        with self.assertRaisesRegex(ValueError, "60-second"):
            self.run_gate(group, cap=lambda: self.cap("failed_preflight"), cache_binding_path="CPU_mock", cache_reclaimer=lambda *a, **k: {"advised": True})
        self.assertEqual(self.receipt()["status"], "failed_teardown")
        self.assertEqual(self.receipt()["frozen_capacity_contract"]["minimum_required_bytes"], 90566688768)

    def test_late_advice_and_advice_failure_fail_closed(self):
        for index, late in enumerate((True, False)):
            groups = iter([self.group([OLD.member(100)]), self.group([]), self.group([])])
            def reclaim(*a, **k):
                if late:
                    self.clock.value += 61.0
                    return {"late": True}
                raise ValueError("CPU_mock_advice_failed")
            with self.assertRaises(ValueError):
                self.run_gate(lambda pgid: next(groups), receipt_path=self.root / f"late{index}.json", cache_binding_path="CPU_mock", cache_reclaimer=reclaim)
            self.assertEqual(json.loads((self.root / f"late{index}.json").read_text())["status"], "failed_teardown")

    def test_default_GPU_query_passes_explicit_remaining_timeout(self):
        with patch.object(T.subprocess, "run", return_value=NS(returncode=0, stdout="", stderr="")) as run:
            T.observe_gpu(timeout_seconds=0.012)
        self.assertEqual(run.call_args.kwargs["timeout"], 0.012)


@unittest.skipUnless(sys.platform == "linux", "Actual O_NOFOLLOW/fadvise/mincore requires Linux")
class ActualLinuxFileGuards(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model = self.root / "model"
        self.model.mkdir()
        files = {}
        for index in range(2):
            path = self.model / f"weight{index}.bin"
            with path.open("wb") as stream:
                stream.write(bytes([index + 1]) * (2 << 20))
                stream.flush()
                os.fsync(stream.fileno())
            files[path.name] = {"role": "weight", "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        self.manifest = self.root / "manifest.json"
        C.write_new(self.manifest, {"status": "full-content-fingerprint", "full_checksum": True, "revision": "explicit_Linux_CPU_small_file_fixture", "files": files})
        self.binding = self.root / "binding.json"
        C.prepare_binding(self.manifest, self.model, C.identity(self.manifest)["sha256"], self.binding, expected_weights=2)

    def persist(self, name, data, paths=()):
        if not os.environ.get("SCOPED_CPU_EVIDENCE_DIR"):
            return
        directory = Path(os.environ["SCOPED_CPU_EVIDENCE_DIR"]) / name
        directory.mkdir()
        C.write_new(directory / "actual-CPU-receipt.json", data)
        for path in paths:
            shutil.copyfile(path, directory / Path(path).name)

    def test_real_small_file_fadvise_and_mincore_preserve_contents(self):
        from model_cache_readonly_probe213 import residency
        before = []
        for row in C.read(self.binding)["files"]:
            fd = os.open(row["path"], os.O_RDONLY | os.O_NOFOLLOW)
            try:
                before.append(residency(fd, row["actual_FD_identity"]["size"]))
            finally:
                os.close(fd)
        result = C.advise_worker(self.binding, self.root / "events.ndjson", self.root / "result.json", time.monotonic() + 5.0)
        self.assertEqual(len(result["events"]), 2)
        after = []
        for row in C.read(self.binding)["files"]:
            fd = os.open(row["path"], os.O_RDONLY | os.O_NOFOLLOW)
            try:
                after.append(residency(fd, row["actual_FD_identity"]["size"]))
            finally:
                os.close(fd)
            self.assertEqual(hashlib.sha256(Path(row["path"]).read_bytes()).hexdigest(), row["historical_content_sha256"])
        self.assertTrue(all(row["resident_page_bytes"] > 0 for row in before))
        self.assertTrue(all(row["resident_page_bytes"] == 0 for row in after))
        self.persist("actual-small-file-fadvise-mincore", {"scope": "Actual Linux2x2MiB regular fixture files; no model/GPU", "before_mincore": before, "after_mincore": after, "content_hashes_unchanged": True, "binding": C.read(self.binding), "worker_result": result}, (self.binding, self.root / "events.ndjson", self.root / "result.json"))

    def test_replaced_inode_or_symlink_is_rejected_before_any_advice(self):
        rows = C.read(self.binding)["files"]
        path = Path(rows[1]["path"])
        path.rename(path.with_suffix(".old"))
        path.symlink_to(path.with_suffix(".old"))
        advised = []
        with self.assertRaises(ValueError):
            C.advise_worker(self.binding, self.root / "events.ndjson", self.root / "result.json", time.monotonic() + 5.0, adviser=lambda *a: advised.append(a))
        self.assertEqual(advised, [])

    def test_unchanged_size_but_modified_content_metadata_rejected(self):
        path = self.model / "weight1.bin"
        with path.open("r+b") as stream:
            stream.write(b"changed")
        with self.assertRaisesRegex(ValueError, "FD dev/inode"):
            C.advise_worker(self.binding, self.root / "events.ndjson", self.root / "result.json", time.monotonic() + 5.0)

    def test_advice_error_is_durable_and_does_not_change_file_contents(self):
        def denied(*args):
            raise OSError("explicit_CPU_advice_failure")
        with self.assertRaises(OSError):
            C.advise_worker(self.binding, self.root / "events.ndjson", self.root / "result.json", time.monotonic() + 5.0, adviser=denied)
        self.assertEqual(C.read(self.root / "result.json")["status"], "failed")
        self.assertIn("explicit_CPU_advice_failure", (self.root / "events.ndjson").read_text())

    def test_FD_change_between_validation_and_later_file_advice_rejected(self):
        called = []
        def mutate_later(fd, *args):
            called.append(fd)
            with (self.model / "weight1.bin").open("r+b") as stream:
                stream.write(b"changed-later")
        with self.assertRaisesRegex(ValueError, "before advice"):
            C.advise_worker(self.binding, self.root / "events.ndjson", self.root / "result.json", time.monotonic() + 5.0, adviser=mutate_later)
        self.assertEqual(len(called), 1)
        self.assertEqual(C.read(self.root / "result.json")["status"], "failed")

    def test_FD_change_during_advice_rejected_with_post_FD_raw(self):
        def mutate_current(fd, *args):
            with (self.model / "weight0.bin").open("r+b") as stream:
                stream.write(b"changed-current")
        with self.assertRaisesRegex(ValueError, "in progress"):
            C.advise_worker(self.binding, self.root / "events.ndjson", self.root / "result.json", time.monotonic() + 5.0, adviser=mutate_current)
        raw = C.read(self.root / "result.json")
        self.assertEqual(raw["status"], "failed")
        self.assertNotEqual(raw["events"][0]["actual_FD_identity"], raw["events"][0]["post_advice_FD_identity"])

    def test_actual_hung_subprocess_is_bounded_and_preserved(self):
        observed = {"non_zombie_owned_pids": [], "GPU": {"returncode": 0, "processes": []}}
        def hung(argv, **kwargs):
            return subprocess.run([sys.executable, "-c", "import time; time.sleep(5)"], **kwargs)
        started = time.monotonic()
        with self.assertRaises(subprocess.TimeoutExpired):
            C.reclaim(self.binding, self.root / "hung", deadline=started + 0.05, owned_observation=observed, runner=hung)
        self.assertLess(time.monotonic() - started, 2.0)
        self.assertEqual(C.read(self.root / "hung-controller.json")["status"], "failed")
        controller = C.read(self.root / "hung-controller.json")
        self.assertEqual(controller["timeout_seconds"], controller["deadline_monotonic"] - controller["started_monotonic"])
        self.persist("actual-hung-subprocess-bounded", {"scope": "Actual sleeping CPU subprocess rejected by0.05s timeout, not a GPU query", "elapsed_seconds": time.monotonic() - started, "controller": C.read(self.root / "hung-controller.json")}, (self.root / "hung-controller.json",))

    def test_actual_owned_process_exit_and_advice_then_unchanged_gate(self):
        process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
        proof = T.capture_owned_identity(process)
        def stop(owned):
            os.killpg(owned.pid, signal.SIGTERM)
            owned.wait(timeout=2.0)
        try:
            contract = {"minimum_required_bytes": 1, "effective_allowed_nodes": [1], "explicit_CPU_fixture_NUMA_mock": True}
            T.stop_and_wait_owned(stop, process, receipt_path=self.root / "actual-owned215.json", capacity_observer=lambda: {"minimum_required_bytes": 1, "effective_allowed_nodes": [1], "status": "passed_preflight", "explicit_CPU_mock": True}, capacity_contract=contract, gpu_observer=lambda: {"returncode": 0, "processes": [], "explicit_CPU_mock_no_GPU_query": True}, ownership_proof=proof, timeout_seconds=5.0, cache_binding_path=self.binding)
            report = C.read(self.root / "actual-owned215.json")
            self.assertEqual(report["status"], "passed_owned_teardown")
            self.assertTrue(report["scoped_advice_attempted"])
            self.assertTrue(report["scoped_advice"]["NUMA_gate_still_required"])
            self.persist("actual-owned-group-and-small-advice", {"scope": "Actual owned CPU PGID/stop and small-file advice; GPU and NUMA explicitly mocked, not model evidence", "report": report}, (self.root / "actual-owned215.json", self.root / "actual-owned215.ndjson", self.root / "actual-owned215-model-advice214.json", self.root / "actual-owned215-model-advice214.ndjson", self.root / "actual-owned215-model-advice214-controller.json"))
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=2.0)


if __name__ == "__main__":
    unittest.main()
