"""CPU guards for actual Graph outcomes, idle IO and fail-closed startup."""
import copy
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

ROOT = Path(__file__).resolve().parent
OBS = ROOT / "graph_observer031"
sys.path.insert(0, str(OBS))
import xm_graph_observer031 as G


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


class ObserverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        timer_source = Path(os.environ.get("XM_GRAPH_OBSERVER_TEST_TIMER_SOURCE", str(ROOT.parent.parent.parent / "xm-qwen/python/sglang/srt/observability/mpu_stage_timing.py")))
        module = load(timer_source, "cpu_timer031")
        self.timer_cls = module.MPUStageForwardTimer
        self.identity = {"kind": "CPU_fixture_not_GPU_evidence", "source_commit": "fixture"}
        G.patch_timer(self.timer_cls, self.identity)

        class Event:
            def record(self, stream):
                pass
            def query(self):
                return True
            def synchronize(self):
                pass
            def elapsed_time(self, other):
                return 1

        self.timer = self.timer_cls(self.directory, {"tp_rank": 0, "pp_rank": 0, "dp_rank": 0}, event_factory=Event, stream_getter=lambda: NS(cuda_stream=123))

        class Runner:
            graph_runner = NS(bs=4)
            def forward(self, batch, *, flag=True):
                return NS(can_run_graph=flag, untouched="sentinel")

        G.patch_runner(Runner)
        self.runner_cls = Runner
        self.runner = Runner()
        self.batch = NS(forward_mode=NS(name="DECODE"), reqs=[NS(rid="r0"), NS(rid="r1")], batch_size=2)
        self.sidecar = self.timer.path.with_name("graphmode-" + self.timer.path.stem + ".ndjson")

    def run_forward(self, flag=True):
        with self.timer.wrap(self.batch):
            output = self.runner.forward(self.batch, flag=flag)
            self.assertEqual(output.untouched, "sentinel")
        return output

    def pair(self):
        self.run_forward()
        self.timer.flush_idle()
        return G.load_rows(self.timer.path), G.load_rows(self.sidecar)

    def check(self, n, g, **kwargs):
        return G.validate_join(n, g, expected_graph=kwargs.pop("expected_graph", True), required_sequences=kwargs.pop("required_sequences", [0]), request_slots_R=kwargs.pop("request_slots_R", 4), expected_identity=kwargs.pop("expected_identity", self.identity), **kwargs)

    def test_no_disk_write_during_forward_and_return_preserved(self):
        before = self.timer.path.read_bytes()
        self.run_forward()
        self.assertEqual(before, self.timer.path.read_bytes())
        self.assertFalse(self.sidecar.exists())
        self.timer.flush_idle()
        self.assertEqual(self.check(G.load_rows(self.timer.path), G.load_rows(self.sidecar))["actual_decode_graph_distribution"], {"B2:graph4": 1})

    def test_actual_eager_is_not_global_graph_enabled(self):
        self.run_forward(False)
        self.timer.flush_idle()
        n, g = G.load_rows(self.timer.path), G.load_rows(self.sidecar)
        self.assertEqual(self.check(n, g, expected_graph=False)["actual_decode_graph_distribution"], {"B2:eager": 1})
        with self.assertRaises(ValueError):
            self.check(n, g)

    def test_untracked_warmup_no_sidecar_record(self):
        self.runner.forward(self.batch)
        self.timer.flush_idle()
        self.assertFalse(self.sidecar.exists())

    def test_multiple_idle_flushes_join_complete_sequences(self):
        self.run_forward()
        self.timer.flush_idle()
        self.run_forward()
        self.timer.flush_idle()
        self.timer.flush_idle()
        n, g = G.load_rows(self.timer.path), G.load_rows(self.sidecar)
        self.assertEqual(self.check(n, g, required_sequences=[0, 1])["all_native_forwards_joined"], 2)
        self.assertEqual(sum(row["type"] == "graph_observer_session" for row in g), 1)

    def test_failed_forward_retained_no_false_pass(self):
        with self.assertRaises(RuntimeError):
            with self.timer.wrap(self.batch):
                raise RuntimeError("fixture failure")
        self.timer.flush_idle()
        n, g = G.load_rows(self.timer.path), G.load_rows(self.sidecar)
        self.assertFalse(g[1]["success"])
        with self.assertRaises(ValueError):
            self.check(n, g)

    def test_nested_timer_rejected(self):
        with self.assertRaises(ValueError):
            with self.timer.wrap(self.batch):
                with self.timer.wrap(self.batch):
                    pass

    def test_invalid_actual_flag_rejected(self):
        for flag in (None, 1, "true"):
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                with self.timer.wrap(self.batch):
                    self.runner.forward(self.batch, flag=flag)

    def test_invalid_actual_graph_batch_rejected(self):
        for size in (None, 1, True):
            self.runner.graph_runner = NS(bs=size)
            with self.subTest(size=size), self.assertRaises(ValueError):
                self.run_forward()

    def test_duplicate_install_rejected(self):
        with self.assertRaises(ValueError):
            G.patch_timer(self.timer_cls, self.identity)
        with self.assertRaises(ValueError):
            G.patch_runner(self.runner_cls)

    def test_buffer_limit_fails_closed(self):
        self.timer._xm_graph_observer031_pending = [None] * G.MAX_BUFFERED_FORWARDS
        with self.assertRaises(ValueError):
            self.run_forward()

    def test_join_rejection_matrix(self):
        n, g = self.pair()
        def change(row, key, value):
            row[key] = value
        mutations = [
            lambda n, g: change(g[0], "observer", {}),
            lambda n, g: change(g[1], "sequence", 1),
            lambda n, g: change(g[1], "request_ids", ["r1", "r0"]),
            lambda n, g: change(g[1], "forward_mode", "extend"),
            lambda n, g: change(g[1], "success", False),
            lambda n, g: change(g[1], "actual_batch_size", 3),
            lambda n, g: change(g[1], "model_runner_calls", []),
            lambda n, g: change(g[1], "model_runner_calls", g[1]["model_runner_calls"] * 2),
            lambda n, g: change(g[1]["model_runner_calls"][0], "can_run_graph", None),
            lambda n, g: change(g[1]["model_runner_calls"][0], "cuda_graph_batch", 5),
            lambda n, g: change(g[1]["model_runner_calls"][0], "actual_batch_size", 1),
            lambda n, g: change(g[-1], "last_sequence", 12),
            lambda n, g: change(n[-1], "last_sequence", 12),
            lambda n, g: g.append({"type": "unknown"}),
        ]
        for index, mutate in enumerate(mutations):
            a, b = copy.deepcopy(n), copy.deepcopy(g)
            mutate(a, b)
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.check(a, b)
        for sequences in ([], [0, 0], [1], ["0"]):
            with self.subTest(sequences=sequences), self.assertRaises(ValueError):
                self.check(n, g, required_sequences=sequences)
        with self.assertRaises(ValueError):
            self.check(n, g, request_slots_R=1)


class StartupTests(unittest.TestCase):
    def fixture(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        source = root / "source"
        modules = {
            "sglang.srt.observability.mpu_stage_timing": "class MPUStageForwardTimer:\n def wrap(self, batch): pass\n def flush_idle(self): pass\n",
            "sglang.srt.model_executor.model_runner": "class ModelRunner:\n def forward(self, batch): pass\n",
        }
        hashes = {}
        for name, text in modules.items():
            path = source / (name.replace(".", "/") + ".py")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
            parent = path.parent
            while parent != source:
                (parent / "__init__.py").touch()
                parent = parent.parent
        marker = {"source_commit": "3ca21f0089b30e13b254491f2b086f073ad11f10", "source_archive_sha256": "0398ab41b5220aa08fc083a3668541483bd967638270cea31e06cd45a9368e84", "provenance": "git_archive"}
        (source / ".mpu-source.json").write_text(json.dumps(marker))
        identity = {"kind": "source017_external_actual_graph_observer031", "source_commit": marker["source_commit"], "source_root": str(source), "source_marker": marker, "module_sha256": hashes, "observer_sha256": hashlib.sha256((OBS / "xm_graph_observer031.py").read_bytes()).hexdigest()}
        identity_path = root / "identity.json"
        identity_path.write_text(json.dumps(identity))
        env = {**os.environ, "PYTHONPATH": str(OBS) + os.pathsep + str(source), "SGLANG_XM_GRAPH_OBSERVER_ENABLED": "1", "SGLANG_XM_GRAPH_OBSERVER_IDENTITY": str(identity_path)}
        return root, source, identity, identity_path, env

    def run_child(self, env):
        code = "from sglang.srt.observability.mpu_stage_timing import MPUStageForwardTimer as T; from sglang.srt.model_executor.model_runner import ModelRunner as M; assert T._xm_graph_observer031_installed and M._xm_graph_observer031_installed; print('CPU_hook_pass')"
        return subprocess.run([sys.executable, "-c", code], env=env, text=True, capture_output=True, timeout=20)

    def test_spawn_import_hooks_activate_only_exact_modules(self):
        *_, env = self.fixture()
        result = self.run_child(env)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.strip(), "CPU_hook_pass")

    def test_startup_bad_identity_is_not_silently_ignored(self):
        root, source, identity, path, env = self.fixture()
        identity["observer_sha256"] = "0" * 64
        path.write_text(json.dumps(identity))
        result = self.run_child(env)
        self.assertEqual(result.returncode, 78)

    def test_startup_changed_source_marker_rejected(self):
        root, source, identity, path, env = self.fixture()
        (source / ".mpu-source.json").write_text("{}")
        self.assertEqual(self.run_child(env).returncode, 78)

    def test_changed_frozen_module_rejected_before_execution(self):
        root, source, identity, path, env = self.fixture()
        with (source / "sglang/srt/model_executor/model_runner.py").open("a") as output:
            output.write("raise RuntimeError('should not execute changed source')\n")
        result = self.run_child(env)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Changed frozen module bytes", result.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
