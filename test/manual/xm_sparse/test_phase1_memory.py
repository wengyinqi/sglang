"""Synthetic storage/Graph-pool and stable-phase contracts; no GPU imports."""

import builtins
import copy
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "benchmark/xm_sparse/memory_hooks.py"


def load(name="phase1_memory_under_test"):
    spec = importlib.util.spec_from_file_location(name, SOURCE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


M = load()


class FakeDevice:
    def __init__(self, kind="cuda", index=0):
        self.type, self.index = kind, index

    def __str__(self):
        return self.type + (f":{self.index}" if self.index is not None else "")


class FakeStorage:
    def __init__(self, pointer, size):
        self.pointer, self.size = pointer, size

    def data_ptr(self):
        return self.pointer

    def nbytes(self):
        return self.size


class FakeTensor:
    def __init__(self, storage, shape=(4,), device=None, offset=0):
        self.storage, self.shape = storage, shape
        self.device = device or FakeDevice()
        self.is_cuda = self.device.type == "cuda"
        self.dtype = "torch.bfloat16"
        self.offset = offset

    def untyped_storage(self):
        return self.storage

    def stride(self):
        result, count = [], 1
        for dimension in reversed(self.shape):
            result.append(count)
            count *= dimension
        return tuple(reversed(result))

    def storage_offset(self):
        return self.offset

    def element_size(self):
        return 2

    def numel(self):
        count = 1
        for dimension in self.shape:
            count *= dimension
        return count


def test_memory_module_import_requires_no_torch_or_core(monkeypatch):
    original = builtins.__import__

    def guard(name, *args, **kwargs):
        assert name.split(".")[0] not in {"torch", "sglang", "triton", "cupy"}
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard)
    assert load("phase1_memory_import_guard").PhaseTracker is not None


def test_aliases_across_cache_and_backend_groups_count_one_storage():
    storage = FakeStorage(0x777123, 128)
    result = M.unique_tensor_inventory(
        {
            "cache": {"key": FakeTensor(storage, shape=(8, 8))},
            "backend": {"view": FakeTensor(storage, shape=(4,), offset=16)},
        }
    )
    assert result["named_torch_bytes"] == 128
    assert len(result["allocations"]) == 1
    allocation = result["allocations"][0]
    assert set(allocation["alias_names"]) == {"cache.key", "backend.view"}
    assert allocation["storage_bytes"] == 128
    assert type(allocation["allocation_group"]) is int
    shapes = result["named_shapes"]
    assert shapes["cache.key"]["shape"] == [8, 8]
    assert shapes["backend.view"]["shape"] == [4]
    assert shapes["cache.key"]["allocation_group"] == shapes["backend.view"][
        "allocation_group"
    ]
    assert shapes["backend.view"]["storage_bytes"] == 128


def test_same_pointer_on_distinct_CUDA_devices_is_two_allocations():
    result = M.unique_tensor_inventory(
        {
            "gpu0": FakeTensor(FakeStorage(0x777123, 128), device=FakeDevice(index=0)),
            "gpu1": FakeTensor(FakeStorage(0x777123, 128), device=FakeDevice(index=1)),
        }
    )
    assert result["named_torch_bytes"] == 256
    assert len(result["allocations"]) == 2
    assert result["named_shapes"]["gpu0"]["allocation_group"] != result[
        "named_shapes"
    ]["gpu1"]["allocation_group"]


def test_same_pointer_with_distinct_storage_sizes_is_not_an_alias():
    result = M.unique_tensor_inventory(
        {
            "small": FakeTensor(FakeStorage(0x777123, 128)),
            "large": FakeTensor(FakeStorage(0x777123, 256)),
        }
    )
    assert result["named_torch_bytes"] == 384
    assert len(result["allocations"]) == 2


def test_CPU_tensor_cannot_enter_GPU_named_accounting():
    tensor = FakeTensor(FakeStorage(0x777123, 128), device=FakeDevice("cpu", None))
    with pytest.raises(ValueError):
        M.unique_tensor_inventory({"cpu": tensor})


def test_non_tensor_metadata_does_not_contribute_named_bytes():
    result = M.unique_tensor_inventory(
        {"count": 4, "enabled": True, "label": "cache", "missing": None}
    )
    assert result["named_torch_bytes"] == 0
    assert result["allocations"] == []
    assert result["named_shapes"] == {}


def test_tensor_tree_does_not_enter_dynamic_torch_module_namespaces():
    namespace = ModuleType("torch.classes")

    def dynamic(name):
        raise RuntimeError(f"Dynamic class lookup must not run: {name}")

    namespace.__getattr__ = dynamic
    tensor = FakeTensor(FakeStorage(0x991, 128))
    owner = SimpleNamespace(tensor=tensor, namespace=namespace, function=dynamic)
    assert M.tensor_tree(owner) == {"tensor": tensor}


def test_tensor_tree_visits_owned_fields_without_dynamic_hasattr():
    class DynamicOwner:
        def __init__(self, tensor):
            self.tensor = tensor

        def __getattr__(self, name):
            raise RuntimeError(f"Dynamic lookup must not run: {name}")

    tensor = FakeTensor(FakeStorage(0x992, 64))
    assert M.tensor_tree(DynamicOwner(tensor)) == {"tensor": tensor}


def test_inventory_exposes_no_raw_storage_pointer():
    result = M.unique_tensor_inventory(
        {"key": FakeTensor(FakeStorage(0x777123, 128))}
    )
    payload = json.dumps(result)
    assert "ptr" not in payload.lower()
    assert "pointer" not in payload.lower()
    assert str(0x777123) not in payload


def segment(pool, total, allocated, active):
    return {
        "segment_pool_id": pool,
        "total_size": total,
        "allocated_size": allocated,
        "active_size": active,
    }


def test_Graph_pool_sums_only_matching_snapshot_segments():
    result = M.summarize_graph_pool(
        [
            segment((41, 0), 1024, 256, 384),
            segment([41, 0], 2048, 512, 768),
            segment((42, 0), 4096, 1024, 1536),
            segment((0, 0), 65536, 32768, 40000),
            segment((43, 0), 8192, 4096, 6000),
        ],
        [(41, 0), (42, 0)],
    )
    assert result["status"] == "observed"
    assert result["reserved_bytes"] == 7168
    assert result["allocated_bytes"] == 1792
    assert result["active_bytes"] == 2688


def test_Graph_pool_missing_metadata_remains_not_observed():
    segments = [{"total_size": 10000, "allocated_size": 5000, "active_size": 6000}]
    result = M.summarize_graph_pool(segments, [(41, 0)])
    assert result["status"] == "not_observed"
    assert result.get("reserved_bytes") is None
    assert result.get("allocated_bytes") is None
    assert result.get("active_bytes") is None


def test_Graph_pool_ignores_unrelated_initialization_growth_fields():
    observed = segment((41, 0), 1024, 256, 384)
    observed["init_to_warmup_delta_bytes"] = 1_000_000
    result = M.summarize_graph_pool([observed], [(41, 0)])
    assert result["reserved_bytes"] == 1024
    assert result["allocated_bytes"] == 256
    assert result["active_bytes"] == 384


def advance(tracker, count, indices=(0, 1, 2, 3)):
    return [tracker.observe("decode", indices) for _ in range(count)]


def test_stable_decode_gate_requires_sixteen_successful_same_B4_steps():
    tracker = M.PhaseTracker(batch_size=4, stable_steps=16)
    assert advance(tracker, 15) == [False] * 15
    assert tracker.observe("decode", (0, 1, 2, 3)) is True
    assert tracker.observe("decode", (0, 1, 2, 3)) is True


def test_stable_decode_cohort_is_RID_set_and_ignores_order():
    tracker = M.PhaseTracker(batch_size=4, stable_steps=16)
    assert advance(tracker, 15) == [False] * 15
    assert tracker.observe("decode", (3, 1, 0, 2)) is True


@pytest.mark.parametrize("mode", ["prefill", "extend"])
def test_prefill_resets_the_stable_decode_counter(mode):
    tracker = M.PhaseTracker(batch_size=4, stable_steps=16)
    advance(tracker, 15)
    assert tracker.observe(mode, (0, 1, 2, 3)) is False
    assert advance(tracker, 15) == [False] * 15
    assert tracker.observe("decode", (0, 1, 2, 3)) is True


def test_changed_request_cohort_starts_a_new_sixteen_step_window():
    tracker = M.PhaseTracker(batch_size=4, stable_steps=16)
    advance(tracker, 15)
    assert tracker.observe("decode", (4, 5, 6, 7)) is False
    assert advance(tracker, 14, (4, 5, 6, 7)) == [False] * 14
    assert tracker.observe("decode", (4, 5, 6, 7)) is True


def test_failed_forward_cannot_open_or_preserve_the_stable_gate():
    tracker = M.PhaseTracker(batch_size=4, stable_steps=16)
    assert advance(tracker, 16)[-1] is True
    assert tracker.observe("decode", (0, 1, 2, 3), success=False) is False
    assert advance(tracker, 15) == [False] * 15
    assert tracker.observe("decode", (0, 1, 2, 3)) is True


@pytest.mark.parametrize("indices", [(), (0, 1, 2), (0, 1, 2, 3, 4), (0, 1, 2, 2)])
def test_non_B4_or_duplicate_requests_cannot_satisfy_stability(indices):
    tracker = M.PhaseTracker(batch_size=4, stable_steps=16)
    advance(tracker, 15)
    assert tracker.observe("decode", indices) is False
    assert advance(tracker, 15) == [False] * 15
    assert tracker.observe("decode", (0, 1, 2, 3)) is True


class FakeIndices:
    def __init__(self, values):
        self.values = list(values)

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return list(self.values)


def forward_batch(mode="decode", indices=(0, 1, 2, 3)):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_decode=lambda: mode == "decode",
            is_extend=lambda: mode in {"prefill", "extend"},
        ),
        req_pool_indices=FakeIndices(indices),
        seq_lens=FakeIndices([16384] * len(indices)),
        batch_size=len(indices),
    )


@pytest.fixture
def installed_hooks(monkeypatch):
    events, recorders = [], []

    class FakeModelRunner:
        def __init__(self):
            self.device, self.tp_size, self.pp_size = "cuda", 1, 1
            self.forward_pass_id = 0
            self.fail_forward, self.fail_graphs = False, False

        def kernel_warmup(self, marker=None):
            events.append(("core_warmup", marker))
            return "warmup-complete"

        def init_device_graphs(self, marker=None):
            events.append(("core_graphs", marker))
            if self.fail_graphs:
                raise RuntimeError("synthetic graph failure")
            return "graphs-complete"

        def forward(self, batch, marker=None):
            events.append(("core_forward", marker))
            if self.fail_forward:
                raise RuntimeError("synthetic forward failure")
            self.forward_pass_id += 1
            return SimpleNamespace(can_run_graph=True, marker=marker)

    class FakeRecorder:
        def __init__(self, config, runner):
            self.config, self.runner = config, runner
            self.tracker = M.PhaseTracker(config["batch_size"], config["stable_steps"])
            self.prefill_seen, self.stable_samples = False, 0
            self.snapshots = []
            recorders.append(self)

        def snapshot(self, phase, boundary, hook, **kwargs):
            row = dict(phase=phase, boundary=boundary, hook=hook, **kwargs)
            self.snapshots.append(copy.deepcopy(row))
            events.append(("snapshot", phase, boundary, hook))

    module = ModuleType("sglang.srt.model_executor.model_runner")
    module.ModelRunner = FakeModelRunner
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(M, "MemoryRecorder", FakeRecorder)
    config = {"batch_size": 4, "stable_steps": 16, "decode_samples": 4}
    M.install_hooks(config)
    return SimpleNamespace(
        runner=FakeModelRunner(),
        runner_class=FakeModelRunner,
        events=events,
        recorders=recorders,
        config=config,
    )


def test_warmup_hook_records_initialization_before_original_method(installed_hooks):
    fixture = installed_hooks
    assert fixture.runner.kernel_warmup(marker="init") == "warmup-complete"
    assert fixture.events == [
        (
            "snapshot",
            "initialization",
            "complete",
            "ModelRunner.kernel_warmup:enter",
        ),
        ("core_warmup", "init"),
    ]
    assert fixture.recorders[0].snapshots[0]["reset_peak"] is True


def test_graph_hook_records_after_successful_original_method(installed_hooks):
    fixture = installed_hooks
    assert fixture.runner.init_device_graphs(marker="capture") == "graphs-complete"
    assert fixture.events == [
        ("core_graphs", "capture"),
        (
            "snapshot",
            "graph_warmup",
            "complete",
            "ModelRunner.init_device_graphs:exit",
        ),
    ]
    assert fixture.recorders[0].snapshots[0]["reset_peak"] is True


def test_failed_graph_warmup_does_not_emit_complete_phase(installed_hooks):
    fixture = installed_hooks
    fixture.runner.fail_graphs = True
    with pytest.raises(RuntimeError, match="synthetic graph failure"):
        fixture.runner.init_device_graphs()
    assert fixture.events == [("core_graphs", None)]
    assert fixture.recorders == []


def test_forward_hook_samples_only_after_sixteen_real_same_B4_steps(installed_hooks):
    fixture = installed_hooks
    for _ in range(16):
        result = fixture.runner.forward(forward_batch(), marker="warm")
        assert result.marker == "warm"
    state = fixture.recorders[0]
    assert state.snapshots == []
    assert state.tracker.consecutive == 16
    fixture.events.clear()
    fixture.runner.forward(forward_batch(indices=(3, 1, 2, 0)), marker="sample")
    assert fixture.events == [
        ("snapshot", "stable_decode", "enter", "ModelRunner.forward:enter"),
        ("core_forward", "sample"),
        ("snapshot", "stable_decode", "exit", "ModelRunner.forward:exit"),
    ]
    assert state.stable_samples == 1
    entry, exit = state.snapshots
    assert entry["reset_peak"] is True
    assert entry["forward"]["actual_batch_size"] == 4
    assert entry["forward"]["forward_pass_id"] == 17
    assert exit["forward"]["consecutive_actual_decode_steps"] == 17
    assert exit["forward"]["actual_graph_enabled"] is True


def test_forward_hook_failure_emits_no_successful_decode_exit(installed_hooks):
    fixture = installed_hooks
    for _ in range(16):
        fixture.runner.forward(forward_batch())
    fixture.runner.fail_forward = True
    with pytest.raises(RuntimeError, match="synthetic forward failure"):
        fixture.runner.forward(forward_batch())
    state = fixture.recorders[0]
    assert [(row["phase"], row["boundary"]) for row in state.snapshots] == [
        ("stable_decode", "enter")
    ]
    assert state.tracker.consecutive == 0
    assert state.stable_samples == 0
    fixture.runner.fail_forward = False
    for _ in range(16):
        fixture.runner.forward(forward_batch())
    assert len(state.snapshots) == 1
    fixture.runner.forward(forward_batch())
    assert state.snapshots[-1]["boundary"] == "exit"
    assert state.stable_samples == 1


def test_prefill_hook_records_enter_exit_and_resets_decode_stability(installed_hooks):
    fixture = installed_hooks
    for _ in range(16):
        fixture.runner.forward(forward_batch())
    fixture.events.clear()
    fixture.runner.forward(forward_batch("prefill"))
    state = fixture.recorders[0]
    assert fixture.events == [
        ("snapshot", "prefill", "enter", "ModelRunner.forward:enter"),
        ("core_forward", None),
        ("snapshot", "prefill", "exit", "ModelRunner.forward:exit"),
    ]
    assert state.tracker.consecutive == 0
    assert state.snapshots[0]["reset_peak"] is True
    assert state.snapshots[1]["forward"]["mode"] == "prefill"
    fixture.runner.forward(forward_batch("prefill"))
    assert state.snapshots[2]["reset_peak"] is True


def test_prefill_failure_emits_no_successful_exit(installed_hooks):
    fixture = installed_hooks
    fixture.runner.fail_forward = True
    with pytest.raises(RuntimeError, match="synthetic forward failure"):
        fixture.runner.forward(forward_batch("prefill"))
    state = fixture.recorders[0]
    assert [(row["phase"], row["boundary"]) for row in state.snapshots] == [
        ("prefill", "enter")
    ]
    assert state.tracker.consecutive == 0


def test_forward_hook_changed_RIDs_require_new_stable_window(installed_hooks):
    fixture = installed_hooks
    for _ in range(16):
        fixture.runner.forward(forward_batch())
    for _ in range(16):
        fixture.runner.forward(forward_batch(indices=(4, 5, 6, 7)))
    state = fixture.recorders[0]
    assert state.snapshots == []
    fixture.runner.forward(forward_batch(indices=(4, 5, 6, 7)))
    assert len(state.snapshots) == 2
    assert state.snapshots[-1]["forward"]["request_pool_indices"] == [4, 5, 6, 7]


def test_memory_hooks_install_once_without_duplicate_snapshots(installed_hooks):
    fixture = installed_hooks
    M.install_hooks(fixture.config)
    fixture.runner.kernel_warmup()
    fixture.runner.init_device_graphs()
    assert len(fixture.recorders) == 1
    assert len(fixture.recorders[0].snapshots) == 2
    assert [event[0] for event in fixture.events].count("core_warmup") == 1
    assert [event[0] for event in fixture.events].count("core_graphs") == 1


def load_memory_categories():
    for name in ("phase1_campaign", "phase1_diagnostics"):
        if name not in sys.modules:
            spec = importlib.util.spec_from_file_location(
                name, ROOT / f"benchmark/xm_sparse/{name}.py"
            )
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
    spec = importlib.util.spec_from_file_location(
        "phase1_memory_taxonomy_under_test", ROOT / "benchmark/xm_sparse/memory_matrix.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.allocation_categories


@pytest.fixture
def runner_memory_ledger_mock(monkeypatch):
    calls = []
    ledger = ModuleType("sglang.srt.observability.quest_memory_ledger")

    def cuda_attributes(owner, exclude=()):
        calls.append((owner, tuple(exclude)))
        if owner is None:
            return {}
        return {
            name: value
            for name, value in vars(owner).items()
            if name not in exclude
            and callable(getattr(value, "untyped_storage", None))
            and value.device.type == "cuda"
        }

    ledger.cuda_attributes = cuda_attributes
    ledger.collect_quest_memory = lambda coordinator: {}
    monkeypatch.setitem(sys.modules, ledger.__name__, ledger)
    return calls


def quest_runner_pair():
    summary_storage = FakeStorage(0x777123, 384)
    tier_storage = FakeStorage(0x777124, 16)
    workspace_storage = FakeStorage(0x777125, 256)
    summary = FakeTensor(summary_storage, shape=(3, 64))
    tier = SimpleNamespace(stage_bounds=FakeTensor(tier_storage, shape=(8,)))
    quest = SimpleNamespace(
        page_k_bounds=summary,
        bounds_tier=tier,
        _summary_req_indices=FakeTensor(summary_storage, shape=(4,)),
        _summary_active_count=FakeTensor(summary_storage, shape=(1,)),
    )
    coordinator = SimpleNamespace(
        quest_algorithm=quest,
        summary_alias=FakeTensor(summary_storage, shape=(64,)),
        mem_pool_host=None,
    )
    model = SimpleNamespace(named_parameters=lambda: [], named_buffers=lambda: [])
    common = dict(
        model=model,
        req_to_token_pool=None,
        token_to_kv_pool=None,
        token_to_kv_pool_allocator=None,
    )
    cpu = SimpleNamespace(
        **common,
        hisparse_coordinator=coordinator,
        attn_backend=SimpleNamespace(
            summary_alias=FakeTensor(summary_storage, shape=(64,)),
            workspace=FakeTensor(workspace_storage, shape=(128,)),
        ),
    )
    hbm = SimpleNamespace(
        **common,
        hisparse_coordinator=None,
        attn_backend=SimpleNamespace(
            quest=quest,
            summary_alias=FakeTensor(summary_storage, shape=(64,)),
            workspace=FakeTensor(workspace_storage, shape=(128,)),
        ),
    )
    return cpu, hbm, quest


def test_CPU_and_HBM_Quest_summary_aliases_share_cache_taxonomy(
    runner_memory_ledger_mock,
):
    cpu, hbm, quest = quest_runner_pair()
    cpu_inventory, hbm_inventory = (M.named_runner_memory(runner) for runner in (cpu, hbm))
    categories = load_memory_categories()
    expected = {
        "model_bytes": 0,
        "cache_bytes": 400,
        "unique_backend_bytes": 256,
        "graph_io_bytes": 0,
        "other_bytes": 0,
    }
    assert categories(cpu_inventory) == categories(hbm_inventory) == expected
    assert cpu_inventory["named_torch_bytes"] == hbm_inventory["named_torch_bytes"] == 656
    assert len(cpu_inventory["allocations"]) == len(hbm_inventory["allocations"]) == 3
    for inventory in (cpu_inventory, hbm_inventory):
        assert "quest.page_k_bounds" in inventory["named_shapes"]
        assert "quest_summary_tier.stage_bounds" in inventory["named_shapes"]
        summary = next(
            row
            for row in inventory["allocations"]
            if "quest.page_k_bounds" in row["alias_names"]
        )
        assert summary["storage_bytes"] == 384
        assert "attention_backend.summary_alias" in summary["alias_names"]
        workspace = next(
            row
            for row in inventory["allocations"]
            if "attention_backend.workspace" in row["alias_names"]
        )
        assert workspace["storage_bytes"] == 256
        assert workspace["allocation_group"] != summary["allocation_group"]
    calls = [excluded for owner, excluded in runner_memory_ledger_mock if owner is quest]
    assert calls == [("_summary_req_indices", "_summary_active_count")] * 2


def test_HBM_Quest_explicit_summary_group_deduplicates_backend_Quest_alias(
    runner_memory_ledger_mock,
):
    _, hbm, _ = quest_runner_pair()
    inventory = M.named_runner_memory(hbm)
    shapes = inventory["named_shapes"]
    assert shapes["quest.page_k_bounds"]["allocation_group"] == shapes[
        "attention_backend.quest.page_k_bounds"
    ]["allocation_group"]
    assert shapes["quest_summary_tier.stage_bounds"]["allocation_group"] == shapes[
        "attention_backend.quest.bounds_tier.stage_bounds"
    ]["allocation_group"]
    assert inventory["named_external_hbm_bytes"] == 0
    assert inventory["external_native_allocations"] == {}


def test_HBM_Quest_hybrid_decode_wrapper_owns_summary_once(
    runner_memory_ledger_mock,
):
    _, hbm, quest = quest_runner_pair()
    decode = hbm.attn_backend
    hbm.attn_backend = SimpleNamespace(
        decode_backend=decode, prefill_backend=SimpleNamespace()
    )
    inventory = M.named_runner_memory(hbm)
    assert M.backend_quest(hbm.attn_backend) is quest
    assert inventory["named_torch_bytes"] == 656
    assert load_memory_categories()(inventory)["cache_bytes"] == 400
    shapes = inventory["named_shapes"]
    assert shapes["quest.page_k_bounds"]["allocation_group"] == shapes[
        "attention_backend.decode_backend.quest.page_k_bounds"
    ]["allocation_group"]


def test_backend_quest_decode_precedence_and_wrapper_cycles():
    first, second = object(), object()
    backend = SimpleNamespace(
        decode_backend=SimpleNamespace(quest=first),
        prefill_backend=SimpleNamespace(quest=second),
    )
    assert M.backend_quest(backend) is first
    backend.decode_backend = backend
    assert M.backend_quest(backend) is second
    backend.prefill_backend = backend
    assert M.backend_quest(backend) is None
