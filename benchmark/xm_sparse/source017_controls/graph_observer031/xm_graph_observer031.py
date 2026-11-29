"""External CPU-only forward outcome observer for frozen source017.

No CUDA call, tensor value read, synchronization or disk write is added to
forward. New sidecars are flushed after the original timer's idle flush.
The captured flag is the actual ModelRunnerOutput, not a configured Graph flag.
"""
import contextvars
import functools
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path

ACTIVE = contextvars.ContextVar("xm_graph_observer031_active", default=None)
MAX_BUFFERED_FORWARDS = 200000


def require(value, message):
    if not value:
        raise ValueError(message)


def patch_timer(cls, identity):
    require(not getattr(cls, "_xm_graph_observer031_installed", False), "Duplicate timer observer")
    original_wrap, original_flush = cls.wrap, cls.flush_idle

    @contextmanager
    @functools.wraps(original_wrap)
    def wrap(timer, batch):
        require(ACTIVE.get() is None, "Nested stage timer is unsupported")
        row = {
            "type": "forward_graph_outcome",
            "sequence": timer._sequence,
            "forward_mode": batch.forward_mode.name.lower(),
            "request_ids": [req.rid for req in batch.reqs],
            "actual_batch_size": len(batch.reqs),
            "success": False,
            "model_runner_calls": [],
        }
        pending = getattr(timer, "_xm_graph_observer031_pending", None)
        if pending is None:
            pending = timer._xm_graph_observer031_pending = []
        require(len(pending) < MAX_BUFFERED_FORWARDS, "Observer idle buffer exceeded reviewed limit")
        token = ACTIVE.set(row)
        try:
            with original_wrap(timer, batch):
                yield
                row["success"] = True
        finally:
            ACTIVE.reset(token)
            pending.append(row)

    @functools.wraps(original_flush)
    def flush_idle(timer):
        original_flush(timer)
        pending = getattr(timer, "_xm_graph_observer031_pending", [])
        if not pending:
            return
        path = Path(timer.path).with_name("graphmode-" + Path(timer.path).stem + ".ndjson")
        initialized = getattr(timer, "_xm_graph_observer031_initialized", False)
        with path.open("a" if initialized else "x", encoding="utf-8") as output:
            if not initialized:
                output.write(json.dumps({
                    "type": "graph_observer_session", "schema_version": 1,
                    "observer": identity, "pid": os.getpid(),
                    "native_trace_basename": Path(timer.path).name,
                    "scope": "External actual ModelRunnerOutput.can_run_graph; CPU metadata, idle-only IO",
                }) + "\n")
            for row in pending:
                output.write(json.dumps(row) + "\n")
            output.write(json.dumps({"type": "graph_observer_idle_flush", "last_sequence": pending[-1]["sequence"]}) + "\n")
            output.flush()
            os.fsync(output.fileno())
        timer._xm_graph_observer031_initialized = True
        pending.clear()

    cls.wrap, cls.flush_idle = wrap, flush_idle
    cls._xm_graph_observer031_installed = True


def patch_runner(cls):
    require(not getattr(cls, "_xm_graph_observer031_installed", False), "Duplicate runner observer")
    original_forward = cls.forward

    @functools.wraps(original_forward)
    def forward(runner, forward_batch, *args, **kwargs):
        output = original_forward(runner, forward_batch, *args, **kwargs)
        row = ACTIVE.get()
        if row is not None:
            flag = getattr(output, "can_run_graph", None)
            require(type(flag) is bool, "Actual ModelRunnerOutput.can_run_graph is missing or not boolean")
            batch_size = forward_batch.batch_size
            require(type(batch_size) is int and batch_size > 0, "Missing CPU batch_size")
            graph_bs = getattr(getattr(runner, "graph_runner", None), "bs", None) if flag else None
            if flag:
                require(type(graph_bs) is int and graph_bs >= batch_size, "Missing actual replay graph batch")
            row["model_runner_calls"].append({
                "can_run_graph": flag,
                "cuda_graph_batch": graph_bs,
                "actual_batch_size": batch_size,
                "forward_mode": forward_batch.forward_mode.name.lower(),
            })
        return output

    cls.forward = forward
    cls._xm_graph_observer031_installed = True


def validate_join(native_rows, graph_rows, *, expected_graph, required_sequences, request_slots_R, expected_identity):
    require(expected_graph is None or type(expected_graph) is bool, "Invalid expected Graph mode")
    require(type(request_slots_R) is int and request_slots_R > 0, "Invalid request layout R")
    require(native_rows and native_rows[0].get("type") == "session" and native_rows[-1].get("type") == "idle_flush", "Incomplete native trace")
    require(graph_rows and graph_rows[0].get("type") == "graph_observer_session" and graph_rows[-1].get("type") == "graph_observer_idle_flush", "Incomplete observer trace")
    require(graph_rows[0].get("observer") == expected_identity, "Changed observer/source identity")
    require(all(row.get("type") in ("graph_observer_session", "forward_graph_outcome", "graph_observer_idle_flush") for row in graph_rows), "Unknown observer row")
    require(sum(row.get("type") == "graph_observer_session" for row in graph_rows) == 1, "Repeated observer session")
    native = [row for row in native_rows if row.get("type") == "forward"]
    observed = [row for row in graph_rows if row.get("type") == "forward_graph_outcome"]
    require(native and [row.get("sequence") for row in native] == list(range(len(native))), "Incomplete native sequence")
    require([row.get("sequence") for row in observed] == list(range(len(native))), "Observer/native sequence mismatch")
    require(native_rows[-1].get("last_sequence") == graph_rows[-1].get("last_sequence") == len(native) - 1, "Incomplete final idle marker")
    require(required_sequences and all(type(seq) is int for seq in required_sequences) and len(set(required_sequences)) == len(required_sequences), "Invalid required decode sequence set")
    require(set(required_sequences) <= set(range(len(native))), "Required sequence absent")
    requested = set(required_sequences)
    histogram = {}
    for n, g in zip(native, observed):
        require(n.get("request_ids") == g.get("request_ids") and n.get("forward_mode") == g.get("forward_mode") and n.get("success") is g.get("success"), "Observer/native membership/mode/outcome mismatch")
        ids = n.get("request_ids")
        require(isinstance(ids, list) and len(ids) == len(set(ids)) and 0 < len(ids) <= request_slots_R and g.get("actual_batch_size") == len(ids), "Invalid actual B versus R")
        calls = g.get("model_runner_calls")
        require(isinstance(calls, list) and len(calls) == 1, "Require one actual ModelRunner forward per stage sequence")
        c = calls[0]
        require(c.get("actual_batch_size") == len(ids) and c.get("forward_mode") == n.get("forward_mode") and type(c.get("can_run_graph")) is bool, "Invalid actual ModelRunner outcome")
        flag, graph_bs = c["can_run_graph"], c.get("cuda_graph_batch")
        require((type(graph_bs) is int and len(ids) <= graph_bs <= request_slots_R) if flag else graph_bs is None, "Invalid actual graph batch")
        if n["sequence"] in requested:
            require(n.get("success") is True and n["forward_mode"] == "decode", "Required sequence is not successful decode")
            require(expected_graph is None or flag is expected_graph, "Actual decode Graph/eager outcome differs from requested mode")
            key = f"B{len(ids)}:" + (f"graph{graph_bs}" if flag else "eager")
            histogram[key] = histogram.get(key, 0) + 1
    return {
        "status": "passed", "all_native_forwards_joined": len(native),
        "required_decode_forwards": len(requested), "request_slots_R": request_slots_R,
        "actual_decode_graph_distribution": histogram,
        "scope": "Actual returned ModelRunner flag joined by sequence and exact request membership; no retrospective inference",
    }


def load_rows(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def install_import_hook(identity_path):
    """Activate before server/spawn-worker imports; only two exact modules match."""
    import importlib.abc
    import importlib.machinery
    import sys
    identity_path = Path(identity_path)
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    require(identity.get("kind") == "source017_external_actual_graph_observer031", "Invalid instrumentation identity")
    require(identity.get("source_commit") == "3ca21f0089b30e13b254491f2b086f073ad11f10", "Changed frozen source")
    require(hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == identity.get("observer_sha256"), "Changed observer bytes")
    marker = Path(identity["source_root"]) / ".mpu-source.json"
    require(json.loads(marker.read_text()) == identity["source_marker"], "Changed deployed source marker")
    targets = identity["module_sha256"]
    require(set(targets) == {"sglang.srt.observability.mpu_stage_timing", "sglang.srt.model_executor.model_runner"}, "Unexpected hook targets")
    require(not any(name in sys.modules for name in targets), "Observer activated after target import")

    class Loader(importlib.abc.Loader):
        def __init__(self, original, name, origin):
            self.original, self.name, self.origin = original, name, origin

        def create_module(self, spec):
            return self.original.create_module(spec) if hasattr(self.original, "create_module") else None

        def exec_module(self, module):
            require(Path(self.origin).resolve().is_relative_to(Path(identity["source_root"]).resolve()), "Unexpected target source root")
            require(hashlib.sha256(Path(self.origin).read_bytes()).hexdigest() == targets[self.name], "Changed frozen module bytes")
            self.original.exec_module(module)
            if self.name.endswith("mpu_stage_timing"):
                patch_timer(module.MPUStageForwardTimer, identity)
            else:
                patch_runner(module.ModelRunner)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname not in targets:
                return None
            spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            require(spec is not None and spec.loader is not None and spec.origin is not None, "Missing frozen hook target")
            spec.loader = Loader(spec.loader, fullname, spec.origin)
            return spec

    sys.meta_path.insert(0, Finder())
