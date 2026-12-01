"""Close failure must keep command buffers and GPU tensor owners alive."""

import ast
import gc
from pathlib import Path
from types import SimpleNamespace
import weakref

import pytest


SOURCE = Path(__file__).resolve().parents[3] / "python/sglang/jit_kernel/xm_bounds_batch.py"


def engine_class(checked):
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "HostBatchCopyEngine")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "close")
    module = ast.Module(body=[method], type_ignores=[])
    owners = []
    namespace = {"checked": checked, "_quarantined_engines": owners}
    exec(compile(module, str(SOURCE), "exec"), namespace)
    return type("EngineUnderTest", (), {"close": namespace["close"]}), owners


def test_successful_close_releases_handle_and_is_idempotent():
    calls = []
    cls, owners = engine_class(lambda *args: calls.append(args))
    engine = cls()
    engine.handle, engine.module = 123, object()
    engine.close()
    engine.close()
    assert engine.handle == 0 and not owners
    assert len(calls) == 1 and calls[0][1:] == ("xm_batch_destroy", 123)


def test_failed_close_preserves_native_handle_and_pinned_tensor_owners_until_retry():
    outcome = SimpleNamespace(fail=True)
    calls = []

    def checked(*args):
        calls.append(args)
        if outcome.fail:
            raise RuntimeError("CE cancellation has not completed")

    cls, owners = engine_class(checked)
    engine = cls()
    engine.handle, engine.module = 456, object()
    engine.tensor_owners = [type("PinnedGpuOwner", (), {})()]
    tensor_ref, engine_ref = weakref.ref(engine.tensor_owners[0]), weakref.ref(engine)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="cancellation"):
            engine.close()
        assert engine.handle == 456 and owners == [engine]
    del engine
    gc.collect()
    assert tensor_ref() is not None and engine_ref() is owners[0]
    outcome.fail = False
    recovered = owners[0]
    recovered.close()
    assert recovered.handle == 0 and not owners
    assert len(calls) == 3 and all(call[2] == 456 for call in calls)
    del recovered
    gc.collect()
    assert engine_ref() is None and tensor_ref() is None
