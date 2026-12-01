"""Execute decode publication checkpoints without CUDA or payload synchronization."""

from __future__ import annotations

import ast
import contextlib
import importlib.util
import sys
from pathlib import Path
from types import MethodType, ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]
REGISTRY = ROOT / "python/sglang/srt/mem_cache/sparsity/prefetch_priority.py"
spec = importlib.util.spec_from_file_location(
    "publication_registry_under_test", REGISTRY
)
priority = importlib.util.module_from_spec(spec)
spec.loader.exec_module(priority)


class PublicationController:
    def __init__(self, trace, target=5):
        self.trace = trace
        self.target = target
        self.model_queued = False
        self.payload_complete = False

    def set_protected(self, *args, **kwargs):
        pytest.fail("Unprotected publication controller closed a priority gate")

    def publication_target(self):
        self.trace.append(("publication_target", self.target))
        return self.target

    def wait_forward_publication(self, target):
        assert self.model_queued
        assert target == self.target
        assert not self.payload_complete
        self.trace.append(("publication_wait", target))


@pytest.fixture
def environment(monkeypatch):
    priority._registrations.clear()
    monkeypatch.setattr(
        priority, "_cuda", lambda: pytest.fail("Publication entered CUDA")
    )
    trace = []
    controller = PublicationController(trace)
    priority.register_prefetch_controller(controller, 0, protect_enabled=False)
    yield SimpleNamespace(trace=trace, controller=controller)
    priority._registrations.clear()


def methods(path, class_name, names, namespace):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    owner = next(
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    functions = [
        node
        for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name in names
    ]
    assert len(functions) == len(names)
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            *functions,
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
    return {name: namespace[name] for name in names}


def bind(owner, functions):
    for name, function in functions.items():
        setattr(owner, name, MethodType(function, owner))
    return owner


def make_runner(
    environment,
    *,
    decode=True,
    graph=False,
    fail=False,
    elastic_retry=False,
    batch_size=2,
):
    @contextlib.contextmanager
    def recorder_context(*args):
        environment.trace.append(("recorder_enter",))
        yield {"metrics": "metrics"}
        environment.trace.append(("recorder_exit",))

    def post_forward(**kwargs):
        environment.trace.append(("post_forward_d2h",))
        return "routed_output"

    def enqueue(*args):
        environment.trace.append(
            ("gpu_graph_enqueue" if graph else "gpu_model_enqueue",)
        )
        if fail:
            raise RuntimeError("forward failed")
        environment.controller.model_queued = True
        return SimpleNamespace(can_run_graph=graph)

    elastic_state = None
    eplb_manager = None
    if elastic_retry:
        elastic_state = SimpleNamespace(
            is_active_equal_last=lambda: False,
            snapshot_active_to_last=lambda: environment.trace.append(
                ("elastic_snapshot",)
            ),
            sync_active_to_cpu=lambda: environment.trace.append(("elastic_d2h",)),
        )
        eplb_manager = SimpleNamespace(
            rebalance=lambda: iter(()), on_forward_pass_end=lambda: None
        )
    namespace = {
        "contextlib": contextlib,
        "torch": SimpleNamespace(
            autograd=SimpleNamespace(_profiler_enabled=lambda: False)
        ),
        "get_global_expert_distribution_recorder": lambda: SimpleNamespace(
            with_forward_pass=recorder_context
        ),
        "ElasticEPStateManager": SimpleNamespace(instance=lambda: elastic_state),
        "logging": SimpleNamespace(info=lambda *args: None),
        "get_global_experts_capturer": lambda: SimpleNamespace(
            on_forward_end=post_forward
        ),
        "dumper": SimpleNamespace(may_enable=False),
        "begin_prefetch_publication": priority.begin_prefetch_publication,
        "wait_prefetch_publication": priority.wait_prefetch_publication,
    }
    owner = bind(
        SimpleNamespace(
            forward_pass_id=0,
            msprobe_debugger=None,
            device="cuda",
            gpu_id=0,
            model=object(),
            server_args=SimpleNamespace(disable_overlap_schedule=False),
            graph_runner=SimpleNamespace(bs=2),
            eplb_manager=eplb_manager,
            _forward_raw=enqueue,
        ),
        methods(
            ROOT / "python/sglang/srt/model_executor/model_runner.py",
            "ModelRunner",
            {"forward", "_forward_with_prefetch_publication"},
            namespace,
        ),
    )
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: decode), batch_size=batch_size
    )
    return owner, batch


@pytest.mark.parametrize("graph", [False, True])
def test_decode_publishes_commands_before_cpu_copy_hooks(environment, graph):
    owner, batch = make_runner(environment, graph=graph)
    output = owner.forward(batch)
    assert environment.trace == [
        ("recorder_enter",),
        ("publication_target", 5),
        ("gpu_graph_enqueue" if graph else "gpu_model_enqueue",),
        ("publication_wait", 5),
        ("recorder_exit",),
        ("post_forward_d2h",),
    ]
    assert output.can_run_graph is graph
    assert output.expert_distribution_metrics == "metrics"
    assert output.routed_experts_output == "routed_output"
    assert not environment.controller.payload_complete


def test_prefill_does_not_take_or_wait_decode_target(environment):
    owner, batch = make_runner(environment, decode=False)
    owner.forward(batch)
    assert not any(item[0].startswith("publication_") for item in environment.trace)


def test_empty_decode_does_not_wait_for_a_skipped_gpu_marker(environment):
    owner, batch = make_runner(environment, batch_size=0)
    owner.forward(batch)
    assert not any(item[0].startswith("publication_") for item in environment.trace)


def test_failed_decode_does_not_wait_for_a_missing_gpu_marker(environment):
    owner, batch = make_runner(environment, fail=True)
    with pytest.raises(RuntimeError, match="forward failed"):
        owner.forward(batch)
    assert ("publication_target", 5) in environment.trace
    assert not any(item[0] == "publication_wait" for item in environment.trace)


def test_elastic_retry_has_its_own_publication_checkpoint(environment):
    owner, batch = make_runner(environment, elastic_retry=True)
    owner.forward(batch)
    trace = environment.trace
    assert trace.count(("publication_target", 5)) == 2
    assert trace.count(("publication_wait", 5)) == 2
    assert trace.index(("publication_wait", 5)) < trace.index(("elastic_d2h",))
    assert max(
        index for index, item in enumerate(trace) if item[0] == "publication_wait"
    ) < trace.index(("recorder_exit",))


def test_unprotected_controller_has_no_priority_cuda_behavior(environment):
    with priority.prefetch_priority_scope("attention"):
        pass
    with priority.prefetch_priority_warm_scope(
        SimpleNamespace(), "dispatch", SimpleNamespace(device="cuda:0")
    ):
        pass
    assert not environment.trace


def test_publication_is_device_local_and_all_controllers_are_included(environment):
    other_device = PublicationController(environment.trace, target=9)
    priority.register_prefetch_controller(other_device, 1, protect_enabled=True)
    targets = priority.begin_prefetch_publication(0)
    assert len(targets) == 1
    environment.controller.model_queued = True
    priority.wait_prefetch_publication(targets)
    assert environment.trace == [("publication_target", 5), ("publication_wait", 5)]


def test_empty_registry_forward_keeps_default_behavior_without_cuda(environment):
    priority.unregister_prefetch_controller(environment.controller)
    owner, batch = make_runner(environment)
    owner.forward(batch)
    assert priority.begin_prefetch_publication() == []
    priority.wait_prefetch_publication(())
    assert not any(item[0].startswith("publication_") for item in environment.trace)


@pytest.mark.parametrize("protect", [False, True])
def test_real_batch_tier_registers_publication_and_unregisters_on_close(
    environment, monkeypatch, protect
):
    priority.unregister_prefetch_controller(environment.controller)
    package = "sglang.srt.mem_cache.sparsity.prefetch_priority"
    for name in (
        "sglang",
        "sglang.srt",
        "sglang.srt.mem_cache",
        "sglang.srt.mem_cache.sparsity",
    ):
        if name not in sys.modules:
            module = ModuleType(name)
            module.__path__ = []
            monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setitem(sys.modules, package, priority)

    class Tensor:
        def __getitem__(self, index):
            return self

        def fill_(self, value):
            return self

    def device(kind, index=None):
        if not isinstance(kind, str):
            return kind
        return SimpleNamespace(type=kind, index=index)

    class Engine:
        def __init__(self, tier, **kwargs):
            self.gate = Tensor()
            self.tensor_owners = []
            self.allocation_metadata = {}
            self.options = kwargs

        def publication_target(self):
            return 7

        def wait_forward_publication(self, target):
            environment.trace.append(("tier_publication_wait", target))

        def close(self):
            environment.trace.append(("engine_close",))

    fake_torch = SimpleNamespace(
        device=device,
        cuda=SimpleNamespace(
            is_available=lambda: True,
            current_device=lambda: 0,
            device=lambda value: contextlib.nullcontext(),
            current_stream=lambda value: SimpleNamespace(synchronize=lambda: None),
        ),
        version=SimpleNamespace(hip=False),
        empty=lambda *args, **kwargs: Tensor(),
        tensor=lambda *args, **kwargs: Tensor(),
        finfo=lambda dtype: SimpleNamespace(max=1, min=-1),
        bfloat16="bfloat16",
        int64="int64",
    )
    namespace = {
        "torch": fake_torch,
        "HostBatchCopyEngine": Engine,
        "mapped_host_pointer": lambda *args: 1,
    }
    tier = bind(
        type("BatchTierUnderTest", (), {})(),
        methods(
            ROOT
            / "python/sglang/srt/mem_cache/sparsity/algorithms/quest_bounds_batch_tier.py",
            "QuestBoundsBatchTier",
            {
                "__init__",
                "close",
                "set_protected",
                "publication_target",
                "wait_forward_publication",
            },
            namespace,
        ),
    )
    tier.__init__(
        (2, 4, 8, 2, 16, 2),
        device("cuda", 0),
        prefetch_mode="lookahead",
        protect=protect,
    )
    entry = priority._registrations[id(tier)]
    assert entry.protect_enabled is protect
    targets = priority.begin_prefetch_publication(0)
    assert len(targets) == 1
    priority.wait_prefetch_publication(targets)
    assert environment.trace == [("tier_publication_wait", 7)]
    tier.close()
    tier.close()
    assert not priority._registrations
    assert environment.trace.count(("engine_close",)) == 1
