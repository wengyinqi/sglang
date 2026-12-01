"""CPU execution of registry and actual MoE methods with traced stream doubles."""

from __future__ import annotations

import ast
import gc
import importlib.util
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import MethodType, SimpleNamespace
from typing import NamedTuple

import pytest


ROOT = Path(__file__).resolve().parents[3]
DISPATCHERS = ROOT / "python/sglang/srt/layers/moe/token_dispatcher"
REGISTRY = ROOT / "python/sglang/srt/mem_cache/sparsity/prefetch_priority.py"
spec = importlib.util.spec_from_file_location("priority_hooks_under_test", REGISTRY)
priority = importlib.util.module_from_spec(spec)
spec.loader.exec_module(priority)


class Device:
    type = "cuda"

    def __init__(self, index=0):
        self.index = index

    def __str__(self):
        return f"cuda:{self.index}"


class Tensor:
    def __init__(self, shape=(2, 16), device=0, dtype="bfloat16"):
        self.shape = shape
        self.device = Device(device)
        self.dtype = dtype

    def to(self, *args, **kwargs):
        return self

    def view(self, *shape):
        return self


class Stream:
    def __init__(self, name, trace):
        self.name = name
        self.trace = trace

    def wait_stream(self, stream):
        self.trace.append(("stream_wait", self.name, stream.name))

    def wait_event(self, event):
        self.trace.append(
            ("event_dependency", self.name, getattr(event, "name", "external"))
        )


class Event:
    def __init__(self, name, trace):
        self.name = name
        self.trace = trace
        self.recorded_stream = None
        self.recorded_position = None

    def record(self, stream):
        self.recorded_stream = stream
        self.recorded_position = len(self.trace)
        self.trace.append(("event_record", self.name, stream.name))


class Cuda:
    def __init__(self, trace):
        self.trace = trace
        self.model = Stream("model", trace)
        self.comm = Stream("comm", trace)
        self.current = self.model
        self.capturing = False
        self.event_count = 0

    def current_device(self):
        return 0

    def current_stream(self, device=None):
        return self.current

    def is_current_stream_capturing(self):
        return self.capturing

    def Event(self):
        event = Event(f"event{self.event_count}", self.trace)
        self.event_count += 1
        return event

    @contextmanager
    def stream(self, stream):
        previous, self.current = self.current, stream
        try:
            yield
        finally:
            self.current = previous


class Controller:
    def __init__(self, trace):
        self.trace = trace
        self.active = set()

    def set_protected(self, protected, operation="attention", stream=None):
        if protected:
            self.active.add(operation)
        else:
            self.active.remove(operation)
        self.trace.append(("gate", operation, protected, stream.name))


@pytest.fixture
def environment(monkeypatch):
    priority._registrations.clear()
    trace = []
    cuda = Cuda(trace)
    monkeypatch.setattr(priority, "_cuda", lambda: cuda)
    controller = Controller(trace)
    priority.register_prefetch_controller(controller, 0)
    yield SimpleNamespace(trace=trace, cuda=cuda, controller=controller)
    priority._registrations.clear()


def load_methods(filename, class_name, method_names, namespace):
    source = DISPATCHERS / filename
    tree = ast.parse(source.read_text(encoding="utf-8"))
    owner = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    functions = [
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name in method_names
    ]
    assert len(functions) == len(method_names)
    for function in functions:
        function.decorator_list = []
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *functions,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return {name: namespace[name] for name in method_names}


def bind(owner, methods):
    for name, method in methods.items():
        setattr(owner, name, MethodType(method, owner))
    return owner


def prepared_types():
    source = DISPATCHERS / "deepep.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    names = {"_PreparedDispatchInputs", "_PreparedCombineInputs"}
    definitions = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name in names
    ]
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *definitions,
        ],
        type_ignores=[],
    )
    namespace = {"NamedTuple": NamedTuple}
    exec(compile(ast.fix_missing_locations(module), str(source), "exec"), namespace)
    return {name: namespace[name] for name in names}


def test_no_controller_never_queries_cuda(monkeypatch):
    priority._registrations.clear()
    monkeypatch.setattr(priority, "_cuda", lambda: pytest.fail("unexpected CUDA call"))
    with priority.prefetch_priority_scope("dispatch"):
        pass
    with priority.prefetch_priority_warm_scope(SimpleNamespace(), "combine", Tensor()):
        pass


def test_weak_registration_and_device_isolation(environment, monkeypatch):
    priority.unregister_prefetch_controller(environment.controller)
    temporary = Controller(environment.trace)
    priority.register_prefetch_controller(temporary, Device(1))
    monkeypatch.setattr(
        priority, "_cuda", lambda: pytest.fail("isolated device queried CUDA")
    )
    with priority.prefetch_priority_scope("attention", device=0):
        pass
    with priority.prefetch_priority_warm_scope(
        SimpleNamespace(), "dispatch", Tensor(device=0)
    ):
        pass
    assert len(priority._registrations) == 1
    del temporary
    gc.collect()
    assert not priority._registrations


def test_registration_is_idempotent_and_device_cannot_change(environment):
    priority.register_prefetch_controller(environment.controller, "cuda:0")
    assert len(priority._registrations) == 1
    with pytest.raises(ValueError, match="span CUDA devices"):
        priority.register_prefetch_controller(environment.controller, 1)
    with pytest.raises(ValueError, match="CUDA device"):
        priority.register_prefetch_controller(Controller([]), "cpu")


def test_three_stage_overlap_and_same_stage_nesting(environment):
    with priority.prefetch_priority_scope("attention", device=0):
        with priority.prefetch_priority_scope("dispatch", device=0):
            with priority.prefetch_priority_scope("dispatch", device=0):
                with priority.prefetch_priority_scope("combine", device=0):
                    assert environment.controller.active == {
                        "attention",
                        "dispatch",
                        "combine",
                    }
            assert environment.controller.active == {"attention", "dispatch"}
        assert environment.controller.active == {"attention"}
    assert not environment.controller.active
    assert [item for item in environment.trace if item[0] == "gate"] == [
        ("gate", "attention", True, "model"),
        ("gate", "dispatch", True, "model"),
        ("gate", "combine", True, "model"),
        ("gate", "combine", False, "model"),
        ("gate", "dispatch", False, "model"),
        ("gate", "attention", False, "model"),
    ]


def test_parallel_nested_scopes_join_before_last_resume(environment):
    first = priority.prefetch_priority_scope(
        "dispatch", device=0, stream=environment.cuda.model
    )
    second = priority.prefetch_priority_scope(
        "dispatch", device=0, stream=environment.cuda.comm
    )
    first.__enter__()
    second.__enter__()
    first.__exit__(None, None, None)
    assert environment.controller.active == {"dispatch"}
    second.__exit__(None, None, None)
    assert [item for item in environment.trace if item[0] != "event_record"] == [
        ("gate", "dispatch", True, "model"),
        ("event_dependency", "comm", "event1"),
        ("event_dependency", "comm", "event0"),
        ("gate", "dispatch", False, "comm"),
    ]


def test_sequential_scope_events_remain_bounded_and_capture_owned(environment):
    for _ in range(1000):
        with priority.prefetch_priority_scope("dispatch", device=0):
            pass
    assert environment.cuda.event_count == 2
    registration = priority._registrations[id(environment.controller)]
    assert len(registration.completion_event_pool["dispatch"]) == 1
    completion = registration.completion_event_pool["dispatch"][0]
    environment.cuda.capturing = True
    with priority.prefetch_priority_scope("dispatch", device=0):
        pass
    gc.collect()
    assert registration.completion_event_pool["dispatch"][0] is completion
    assert environment.cuda.event_count == 2


def test_scope_failure_restores_gate(environment):
    with pytest.raises(RuntimeError, match="failed"):
        with priority.prefetch_priority_scope("dispatch", device=0):
            raise RuntimeError("failed")
    assert not environment.controller.active


def test_event_allocation_failure_happens_before_gate_close(environment, monkeypatch):
    original = environment.cuda.Event

    def allocation():
        if environment.cuda.event_count == 1:
            raise RuntimeError("event allocation failed")
        return original()

    monkeypatch.setattr(environment.cuda, "Event", allocation)
    with pytest.raises(RuntimeError, match="event allocation failed"):
        with priority.prefetch_priority_scope("dispatch", device=0):
            pass
    assert not environment.controller.active
    assert not environment.trace


@pytest.mark.parametrize("failure_event", ["event0", "event1"])
def test_event_record_failure_still_reopens_gate(
    environment, monkeypatch, failure_event
):
    original = Event.record

    def record(event, stream):
        if event.name == failure_event:
            raise RuntimeError("event record failed")
        original(event, stream)

    monkeypatch.setattr(Event, "record", record)
    with pytest.raises(RuntimeError, match="event record failed"):
        with priority.prefetch_priority_scope("dispatch", device=0):
            pass
    assert not environment.controller.active
    assert environment.trace[-1] == ("gate", "dispatch", False, "model")
    assert priority._registrations[id(environment.controller)].depth["dispatch"] == 0


def test_cold_shape_success_arms_only_its_own_stage_and_shape(environment):
    owner = SimpleNamespace()
    tensor = Tensor()
    with priority.prefetch_priority_warm_scope(owner, "dispatch", tensor):
        assert not environment.controller.active
    with priority.prefetch_priority_warm_scope(owner, "dispatch", tensor):
        assert environment.controller.active == {"dispatch"}
    with priority.prefetch_priority_warm_scope(owner, "combine", tensor):
        assert not environment.controller.active
    with priority.prefetch_priority_warm_scope(owner, "dispatch", Tensor((3, 16))):
        assert not environment.controller.active
    assert len(owner._prefetch_priority_warm_shapes) == 3


def test_failed_cold_shape_does_not_arm_and_cannot_capture(environment):
    owner = SimpleNamespace()
    with pytest.raises(RuntimeError, match="cold failed"):
        with priority.prefetch_priority_warm_scope(owner, "dispatch", Tensor()):
            raise RuntimeError("cold failed")
    assert not getattr(owner, "_prefetch_priority_warm_shapes", set())
    environment.cuda.capturing = True
    with pytest.raises(RuntimeError, match="eager warmup before CUDA graph"):
        with priority.prefetch_priority_warm_scope(owner, "dispatch", Tensor()):
            pass
    assert not environment.trace


def test_warmed_capture_has_gate_ordering(environment):
    owner = SimpleNamespace()
    with priority.prefetch_priority_warm_scope(owner, "dispatch", Tensor()):
        pass
    environment.cuda.capturing = True
    with priority.prefetch_priority_warm_scope(owner, "dispatch", Tensor()):
        assert environment.controller.active == {"dispatch"}
    assert not environment.controller.active


class Completion:
    def __init__(self, environment, operation):
        self.environment = environment
        self.operation = operation

    def current_stream_wait(self):
        self.environment.trace.append(
            ("completion_wait", self.operation, self.environment.cuda.current.name)
        )


class DeepEPBufferDouble:
    def __init__(self, environment):
        self.env = environment
        self.fail = False

    def capture(self):
        self.env.trace.append(("capture", tuple(sorted(self.env.controller.active))))
        return "previous_event"

    def get_dispatch_layout(self, ids, experts, **kwargs):
        self.env.trace.append(("layout", kwargs["previous_event"]))
        return [2], None, [2], Tensor(), "layout_event"

    def dispatch(self, x, **kwargs):
        self._start("dispatch", kwargs["previous_event"])
        if not kwargs["async_finish"]:
            self.env.trace.append(("sync_complete", "dispatch"))
        return (
            x,
            kwargs["topk_idx"],
            kwargs["topk_weights"],
            [2],
            object(),
            Completion(self.env, "dispatch"),
        )

    def combine(self, x, handle, **kwargs):
        self._start("combine", kwargs["previous_event"])
        if not kwargs["async_finish"]:
            self.env.trace.append(("sync_complete", "combine"))
        return x, None, Completion(self.env, "combine")

    def low_latency_dispatch(self, x, ids, *args, **kwargs):
        self._start("dispatch", "current_stream")
        return (
            x,
            Tensor((2,)),
            object(),
            Completion(self.env, "dispatch"),
            self._hook("dispatch"),
        )

    def low_latency_combine(self, x, **kwargs):
        self._start("combine", "current_stream")
        return x, Completion(self.env, "combine"), self._hook("combine")

    def _start(self, operation, dependency):
        self.env.trace.append(
            (
                "comm_start",
                operation,
                self.env.cuda.current.name,
                dependency,
                operation in self.env.controller.active,
            )
        )
        if self.fail:
            raise RuntimeError("comm failed")

    def _hook(self, operation):
        return lambda: self.env.trace.append(
            ("recv_hook", operation, self.env.cuda.current.name)
        )


def make_deepep(
    environment,
    *,
    normal=False,
    async_finish=True,
    recv_hook=False,
    overlap=False,
    quantize=False,
):
    import sys

    buffer = DeepEPBufferDouble(environment)
    recorder = SimpleNamespace(
        on_deepep_dispatch_normal=lambda *args, **kwargs: None,
        on_deepep_dispatch_low_latency=lambda *args: None,
    )
    backend = SimpleNamespace(
        is_cutlass=lambda: not quantize, is_flashinfer_cutedsl=lambda: False
    )

    def quant(hidden_states, *args, **kwargs):
        assert not environment.controller.active
        environment.trace.append(("prepare_quant",))
        return Tensor(hidden_states.shape, dtype="float8"), Tensor(
            (hidden_states.shape[0], 1), dtype="float32"
        )

    def precompile_barrier():
        assert not environment.controller.active
        environment.trace.append(("prepare_barrier",))

    def config():
        assert not environment.controller.active
        environment.trace.append(("prepare_config",))
        return SimpleNamespace(normal_dispatch_config=None, normal_combine_config=None)

    namespace = {
        **prepared_types(),
        "Buffer": buffer,
        "DeepEPBuffer": SimpleNamespace(set_dispatch_mode_as_normal=lambda: None),
        "deep_gemm_wrapper": SimpleNamespace(
            ENABLE_JIT_DEEPGEMM=True,
            DEEPGEMM_BLACKWELL=False,
            DEEPGEMM_SCALE_UE8M0=True,
        ),
        "envs": SimpleNamespace(
            SGLANG_DEEPEP_BF16_DISPATCH=SimpleNamespace(get=lambda: False)
        ),
        "sglang_per_token_group_quant_fp8": quant,
        "get_moe_runner_backend": lambda: backend,
        "_deepep_precompile_tp_barrier": precompile_barrier,
        "DeepEPConfig": SimpleNamespace(get_instance=config),
        "get_global_expert_distribution_recorder": lambda: recorder,
        "DeepEPNormalDispatchOutput": lambda *args: args,
        "DeepEPLLDispatchOutput": lambda *args: args,
        "torch": SimpleNamespace(cuda=environment.cuda, int64="int64"),
        "is_blackwell": lambda: False,
        "nullcontext": nullcontext,
    }
    impl_class = (
        "_DeepEPDispatcherImplNormal" if normal else "_DeepEPDispatcherImplLowLatency"
    )
    names = {
        "dispatch_a",
        "prepare_dispatch_inputs",
        "dispatch_prepared",
        "dispatch_b",
        "combine_a",
        "prepare_combine_inputs",
        "combine_prepared",
        "combine_b",
        "_dispatch_core",
        "_combine_core",
        "_complete_pending_prefetch",
    }
    impl = bind(
        type(impl_class, (), {})(),
        load_methods("deepep.py", impl_class, names, namespace),
    )
    impl.async_finish = async_finish
    impl.return_recv_hook = recv_hook
    impl.num_experts = 2
    impl.num_max_dispatch_tokens_per_rank = 8
    impl.quant_config = {}
    impl.handle = None
    impl.src2dst = None

    def get_buffer():
        assert not environment.controller.active
        environment.trace.append(("prepare_buffer",))
        return buffer

    impl._get_buffer = get_buffer
    buffer.group_size = 1
    impl.device_module = environment.cuda
    impl.overlap_args = (
        SimpleNamespace(
            stream=environment.cuda.comm,
            wait_event=object(),
            overlap=True,
            signal=None,
            threshold=1,
            num_sms=1,
        )
        if overlap
        else None
    )
    impl.meta_overlap_args = {"block_m": 16, "threshold": 1}
    wrapper_names = {
        "dispatch",
        "dispatch_a",
        "dispatch_b",
        "combine",
        "combine_a",
        "combine_b",
        "_finish_prefetch_priority",
        "_update_stage",
    }
    stages = SimpleNamespace(
        INITIAL="initial",
        AFTER_DISPATCH_A="dispatch_a",
        AFTER_DISPATCH_B="dispatch_b",
        AFTER_COMBINE_A="combine_a",
    )
    wrapper_namespace = {
        "sys": sys,
        "prefetch_priority_warm_scope": priority.prefetch_priority_warm_scope,
        "_Stage": stages,
    }
    owner = bind(
        SimpleNamespace(),
        load_methods("deepep.py", "DeepEPDispatcher", wrapper_names, wrapper_namespace),
    )
    owner._get_impl = lambda: impl
    owner._stage = stages.INITIAL
    owner._deepep_dispatch_hooks = None
    return owner, buffer


def run_deepep_cycle(owner, environment, *, split):
    x, ids, weights = Tensor(), Tensor((2, 2)), Tensor((2, 2), dtype="float32")
    topk = SimpleNamespace(topk_ids=ids, topk_weights=weights)
    if split:
        owner.dispatch_a(x, topk)
        owner.dispatch_b()
    else:
        owner.dispatch(x, topk)
    environment.trace.append(
        ("expert_compute", tuple(sorted(environment.controller.active)))
    )
    if split:
        owner.combine_a((x, ids, weights))
        owner.combine_b()
    else:
        owner.combine((x, ids, weights))


@pytest.mark.parametrize(
    "normal,async_finish,recv_hook,overlap",
    [
        (True, True, False, False),
        (True, False, False, False),
        (False, True, False, False),
        (False, True, True, False),
        (False, True, False, True),
        (False, True, True, True),
    ],
)
@pytest.mark.parametrize("split", [False, True])
def test_deepep_gate_depends_on_start_and_actual_completion(
    environment, normal, async_finish, recv_hook, overlap, split
):
    owner, _ = make_deepep(
        environment,
        normal=normal,
        async_finish=async_finish,
        recv_hook=recv_hook,
        overlap=overlap,
    )
    run_deepep_cycle(owner, environment, split=split)
    assert not any(item[0] == "gate" for item in environment.trace)
    environment.trace.clear()
    run_deepep_cycle(owner, environment, split=split)
    trace = environment.trace
    for operation in ("dispatch", "combine"):
        enter = trace.index(("gate", operation, True, "model"))
        start = next(
            index
            for index, item in enumerate(trace)
            if item[:2] == ("comm_start", operation)
        )
        completion_kind = (
            "sync_complete"
            if normal and not async_finish
            else "recv_hook"
            if recv_hook
            else "completion_wait"
        )
        completion = next(
            index
            for index, item in enumerate(trace)
            if item[:2] == (completion_kind, operation)
        )
        resume = trace.index(("gate", operation, False, "model"))
        assert enter < start < completion < resume
        assert trace[start][-1] is True
        if normal and async_finish:
            capture = next(
                index
                for index, item in enumerate(trace)
                if item == ("capture", (operation,))
            )
            assert enter < capture < start
    assert ("expert_compute", ()) in trace
    if overlap:
        combine_enter = trace.index(("gate", "combine", True, "model"))
        dependency = next(
            index
            for index, item in enumerate(trace)
            if index > combine_enter
            and item[:2] == ("event_dependency", "comm")
            and item[-1] != "external"
        )
        start = next(
            index
            for index, item in enumerate(trace)
            if item[:3] == ("comm_start", "combine", "comm")
        )
        join = trace.index(("stream_wait", "model", "comm"))
        resume = trace.index(("gate", "combine", False, "model"))
        assert combine_enter < dependency < start < join < resume


def test_deepep_split_does_not_arm_or_resume_at_a_return(environment):
    owner, _ = make_deepep(environment)
    x, ids, weights = Tensor(), Tensor((2, 2)), Tensor((2, 2))
    topk = SimpleNamespace(topk_ids=ids, topk_weights=weights)
    owner.dispatch_a(x, topk)
    assert not getattr(owner, "_prefetch_priority_warm_shapes", set())
    owner.dispatch_b()
    owner.combine((x, ids, weights))
    environment.trace.clear()
    owner.dispatch_a(x, topk)
    assert environment.controller.active == {"dispatch"}
    assert not any(item[0] == "completion_wait" for item in environment.trace)
    owner.dispatch_b()
    assert not environment.controller.active


def test_deepep_armed_communication_error_restores_gate(environment):
    owner, buffer = make_deepep(environment)
    run_deepep_cycle(owner, environment, split=False)
    environment.trace.clear()
    buffer.fail = True
    with pytest.raises(RuntimeError, match="comm failed"):
        run_deepep_cycle(owner, environment, split=False)
    assert not environment.controller.active
    assert environment.trace[-1] == ("gate", "dispatch", False, "model")


@pytest.mark.parametrize("recv_hook", [False, True])
def test_deepep_started_ll_dispatch_hook_error_waits_before_resume(
    environment, recv_hook
):
    owner, _ = make_deepep(environment, recv_hook=recv_hook)
    run_deepep_cycle(owner, environment, split=False)
    environment.trace.clear()

    def failing_shared_expert_hook(dispatcher):
        environment.trace.append(("shared_expert_hook_failed",))
        raise RuntimeError("shared expert failed")

    owner._deepep_dispatch_hooks = failing_shared_expert_hook
    with pytest.raises(RuntimeError, match="shared expert failed"):
        run_deepep_cycle(owner, environment, split=False)
    trace = environment.trace
    start = next(
        index
        for index, item in enumerate(trace)
        if item[:2] == ("comm_start", "dispatch")
    )
    failed = trace.index(("shared_expert_hook_failed",))
    kind = "recv_hook" if recv_hook else "completion_wait"
    completion = next(
        index for index, item in enumerate(trace) if item[:2] == (kind, "dispatch")
    )
    resume = trace.index(("gate", "dispatch", False, "model"))
    assert start < failed < completion < resume
    assert owner._get_impl()._dispatch_prefetch_completion is None
    assert not environment.controller.active


@pytest.mark.parametrize("async_finish", [False, True])
def test_deepep_normal_recorder_error_joins_started_dispatch(environment, async_finish):
    owner, _ = make_deepep(environment, normal=True, async_finish=async_finish)
    run_deepep_cycle(owner, environment, split=False)
    environment.trace.clear()

    def record_failure(*args, **kwargs):
        environment.trace.append(("recorder_failed",))
        raise RuntimeError("recorder failed")

    namespace = owner._get_impl()._dispatch_core.__func__.__globals__
    namespace["get_global_expert_distribution_recorder"] = lambda: SimpleNamespace(
        on_deepep_dispatch_normal=record_failure
    )
    with pytest.raises(RuntimeError, match="recorder failed"):
        run_deepep_cycle(owner, environment, split=False)
    trace = environment.trace
    start = next(
        index
        for index, item in enumerate(trace)
        if item[:2] == ("comm_start", "dispatch")
    )
    kind = "completion_wait" if async_finish else "sync_complete"
    completion = next(
        index for index, item in enumerate(trace) if item[:2] == (kind, "dispatch")
    )
    resume = trace.index(("gate", "dispatch", False, "model"))
    assert start < completion < resume
    if async_finish:
        assert trace.index(("recorder_failed",)) < completion
    assert not environment.controller.active


@pytest.mark.parametrize("recv_hook", [False, True])
def test_deepep_ll_combine_error_finishes_pending_overlap_before_resume(
    environment, monkeypatch, recv_hook
):
    owner, _ = make_deepep(environment, recv_hook=recv_hook, overlap=True)
    run_deepep_cycle(owner, environment, split=False)
    environment.trace.clear()
    original_wait = environment.cuda.comm.wait_stream
    failed_once = False

    def wait_stream(stream):
        nonlocal failed_once
        if not failed_once:
            failed_once = True
            environment.trace.append(("overlap_wait_failed",))
            raise RuntimeError("overlap wait failed")
        return original_wait(stream)

    monkeypatch.setattr(environment.cuda.comm, "wait_stream", wait_stream)
    with pytest.raises(RuntimeError, match="overlap wait failed"):
        run_deepep_cycle(owner, environment, split=False)
    trace = environment.trace
    start = next(
        index
        for index, item in enumerate(trace)
        if item[:2] == ("comm_start", "combine")
    )
    failed = trace.index(("overlap_wait_failed",))
    kind = "recv_hook" if recv_hook else "completion_wait"
    completion = next(
        index for index, item in enumerate(trace) if item[:2] == (kind, "combine")
    )
    join = trace.index(("stream_wait", "model", "comm"))
    resume = trace.index(("gate", "combine", False, "model"))
    assert start < failed < completion < join < resume
    assert owner._get_impl()._combine_prefetch_completion is None
    assert not environment.controller.active


def test_deepep_no_controller_has_no_extra_cuda_calls(environment, monkeypatch):
    owner, _ = make_deepep(environment, normal=True)
    priority.unregister_prefetch_controller(environment.controller)
    monkeypatch.setattr(
        priority,
        "_cuda",
        lambda: pytest.fail("priority called CUDA without controller"),
    )
    run_deepep_cycle(owner, environment, split=True)
    assert not any(item[0] == "gate" for item in environment.trace)


@pytest.mark.parametrize(
    "normal,quantize", [(True, False), (True, True), (False, False)]
)
@pytest.mark.parametrize("enabled", [False, True])
def test_deepep_prepares_cast_quant_and_lazy_setup_before_gate(
    environment, normal, quantize, enabled
):
    owner, _ = make_deepep(environment, normal=normal, quantize=quantize)
    if not enabled:
        priority.unregister_prefetch_controller(environment.controller)

    class AllocatingIds(Tensor):
        def to(self, dtype):
            assert not environment.controller.active
            environment.trace.append(("prepare_cast", dtype))
            return Tensor(self.shape, dtype=dtype)

    x, ids, weights = (
        Tensor(),
        AllocatingIds((2, 2), dtype="int32"),
        Tensor((2, 2), dtype="float32"),
    )
    topk = SimpleNamespace(topk_ids=ids, topk_weights=weights)

    def cycle():
        owner.dispatch_a(x, topk)
        owner.dispatch_b()
        owner.combine((x, ids, weights))

    cycle()
    environment.trace.clear()
    cycle()
    trace = environment.trace
    assert trace.count(("prepare_cast", "int64")) == 1
    assert trace.count(("prepare_buffer",)) == 2
    assert trace.count(("prepare_barrier",)) == 2
    assert trace.count(("prepare_quant",)) == int(quantize)
    assert trace.count(("prepare_config",)) == (2 if normal else 0)
    if enabled:
        close = trace.index(("gate", "dispatch", True, "model"))
        assert trace.index(("prepare_cast", "int64")) < close
        assert trace.index(("prepare_buffer",)) < close
        assert trace.index(("prepare_barrier",)) < close
        if quantize:
            assert trace.index(("prepare_quant",)) < close
        dispatch_key = next(
            key for key in owner._prefetch_priority_warm_shapes if key[0] == "dispatch"
        )
        assert dispatch_key[2][0][1] == "int64"
        if quantize:
            assert dispatch_key[2][1][0][1] == "float8"
    else:
        assert not any(item[0] == "gate" for item in trace)


@pytest.mark.parametrize("normal", [True, False])
def test_deepep_impl_direct_dispatch_does_not_double_prepare(environment, normal):
    owner, _ = make_deepep(environment, normal=normal, quantize=normal)
    impl = owner._get_impl()
    x, ids, weights = Tensor(), Tensor((2, 2)), Tensor((2, 2))
    state = impl.dispatch_a(x, SimpleNamespace(topk_ids=ids, topk_weights=weights))
    impl.dispatch_b(*state)
    assert environment.trace.count(("prepare_buffer",)) == 1
    assert environment.trace.count(("prepare_barrier",)) == 1
    assert environment.trace.count(("prepare_quant",)) == int(normal)


@pytest.mark.parametrize("backend", ["standard", "flashinfer"])
def test_standard_and_flashinfer_real_communication_scopes(environment, backend):
    x, ids, weights = Tensor(), Tensor((2, 2)), Tensor((2, 2))
    topk = SimpleNamespace(topk_ids=ids, topk_weights=weights, router_logits=None)

    def communicate(operation, output):
        environment.trace.append(
            ("comm_start", operation, operation in environment.controller.active)
        )
        environment.trace.append(("sync_complete", operation))
        return output

    namespace = {
        "prefetch_priority_warm_scope": priority.prefetch_priority_warm_scope,
        "get_dp_global_num_tokens": lambda: [2],
    }
    if backend == "standard":
        group = SimpleNamespace(
            all_gatherv=lambda tensors, **kwargs: communicate("dispatch", tensors),
            reduce_scatterv=lambda *args, **kwargs: communicate("combine", None),
        )
        namespace.update(
            {
                "should_use_flashinfer_cutlass_moe_fp4_allgather": lambda: True,
                "fp4_quantize_flashinfer": lambda *args, **kwargs: (x, Tensor((2, 1))),
                "nvfp4_block_scale_interleave_flashinfer": lambda value: value,
                "use_symmetric_memory": lambda *args, **kwargs: nullcontext(),
                "is_allocation_symmetric": lambda: False,
                "get_tp_group": lambda: group,
                "get_local_dp_buffer": lambda: x,
                "StandardTopKOutput": lambda **kwargs: SimpleNamespace(**kwargs),
                "StandardDispatchOutput": lambda **kwargs: SimpleNamespace(**kwargs),
            }
        )
        owner = bind(
            SimpleNamespace(
                quant_config={"input_global_scale": 1},
                moe_ep_size=1,
                local_expert_mapping=None,
            ),
            load_methods(
                "standard.py", "StandardDispatcher", {"dispatch", "combine"}, namespace
            ),
        )
        combine_input = (x,)
    else:
        namespace.update(
            {
                "StandardTopKOutput": lambda *args: args,
                "FlashinferDispatchOutput": lambda *args: args,
            }
        )
        a2a = SimpleNamespace(
            dispatch=lambda *args, **kwargs: communicate("dispatch", (x, ids, weights)),
            combine=lambda *args, **kwargs: communicate("combine", x),
        )
        owner = bind(
            SimpleNamespace(
                quant_config={}, moe_a2a=a2a, ep_size=1, payload_in_workspace=False
            ),
            load_methods(
                "flashinfer.py",
                "FlashinferDispatcher",
                {"dispatch", "combine"},
                namespace,
            ),
        )
        combine_input = SimpleNamespace(hidden_states=x)
    owner.dispatch(x, topk)
    owner.combine(combine_input)
    assert not any(item[0] == "gate" for item in environment.trace)
    environment.trace.clear()
    owner.dispatch(x, topk)
    environment.trace.append(
        ("expert_compute", tuple(sorted(environment.controller.active)))
    )
    owner.combine(combine_input)
    for operation in ("dispatch", "combine"):
        assert environment.trace.index(
            ("gate", operation, True, "model")
        ) < environment.trace.index(("comm_start", operation, True))
        assert environment.trace.index(
            ("sync_complete", operation)
        ) < environment.trace.index(("gate", operation, False, "model"))
    assert ("expert_compute", ()) in environment.trace
