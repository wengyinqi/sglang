"""CPU contracts for byte DMA geometry, publication ordering and ownership."""

import importlib.util
import math
from pathlib import Path
import re
import sys
from types import ModuleType, SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "python/sglang/kernels/jit/xm_index_pages.py"
NATIVE = SOURCE.parent / "csrc/xm_index_pages.cu"


class FakeTensor:
    counter = 0x100000

    def __init__(
        self, shape, dtype="uint8", device="cuda:0", *, contiguous=True, pinned=False
    ):
        self.shape = tuple(shape) if isinstance(shape, (tuple, list)) else (shape,)
        self.ndim = len(self.shape)
        self.dtype = dtype
        self.device = SimpleNamespace(type=device.split(":")[0], index=0)
        self.contiguous, self.pinned = contiguous, pinned
        self.cpu_calls = 0
        self.pointer = FakeTensor.counter
        FakeTensor.counter += 0x100000

    def is_contiguous(self):
        return self.contiguous

    def is_pinned(self):
        return self.pinned

    def numel(self):
        return math.prod(self.shape)

    def data_ptr(self):
        return self.pointer

    def cpu(self):
        self.cpu_calls += 1
        return self

    def tolist(self):
        return [0] * self.numel()


class FakeNative:
    _xm_source_sha256 = "a" * 64
    _xm_command_header_sha256 = "b" * 64

    def __init__(self):
        self.calls, self.failures = [], set()

    def __getattr__(self, name):
        def call(*args):
            self.calls.append((name, args))
            if name == "xm_pages_last_error":
                return b"injected native failure"
            if name == "xm_pages_provider_metadata":
                return b'{"publications":0,"native_doorbell_writes":0}'
            if name in self.failures:
                return -1
            if name == "xm_pages_create":
                args[-1]._obj.value = 0xABCD
            elif name == "xm_pages_mapped_pointer":
                args[-1]._obj.value = args[0] + 0x100000000
            elif name == "xm_pages_forward_target":
                args[-1]._obj.value = 1
            elif name == "xm_pages_command_metadata":
                for index, value in enumerate(
                    (1, 512, 4096, 8, 0, 0, 0, 0, 0, 2 << 20, 8192, 4096, 0, 0)
                ):
                    args[1][index] = value
            return 0

        return call


@pytest.fixture
def module(monkeypatch):
    fake = ModuleType("torch")
    fake.Tensor = FakeTensor
    fake.uint8, fake.int32, fake.int64 = "uint8", "int32", "int64"
    fake.device = lambda value: value
    fake.zeros = lambda shape, dtype, device: FakeTensor(
        shape, dtype, device.type + ":0"
    )
    fake.ones = fake.zeros
    fake.zeros_like = lambda tensor: FakeTensor(tensor.shape, tensor.dtype)
    stream = SimpleNamespace(
        device=SimpleNamespace(type="cuda", index=0), cuda_stream=0xCAFE
    )
    stream.synchronize = lambda: None
    fake.cuda = SimpleNamespace(
        current_stream=lambda device: stream, is_available=lambda: False
    )
    fake.version = SimpleNamespace(hip=None)
    utils = ModuleType("sglang.kernels.jit.utils")
    utils.cache_once = lambda function: function
    monkeypatch.setitem(sys.modules, "torch", fake)
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    spec = importlib.util.spec_from_file_location("index_pages_contract", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    native = FakeNative()
    module.native_module = lambda device: native
    return module, native


@pytest.fixture
def engine(module):
    module, native = module
    instance = module.HostPageCopyEngine(
        FakeTensor((8, 33, 8448), device="cpu", pinned=True),
        FakeTensor((2, 33, 8448)),
    )
    native.calls.clear()
    return instance, native, module


def test_stage_and_page_geometry_has_no_per_request_range_limit(module):
    module, native = module
    engine = module.HostPageCopyEngine(
        FakeTensor((8, 33, 8448), device="cpu", pinned=True),
        FakeTensor((2, 33, 8448)),
    )
    create = next(args for name, args in native.calls if name == "xm_pages_create")
    assert create[2:8] == (8448, 33, 8, 33, 8, 0)
    assert engine.page_generations.numel() == 33
    assert engine.stage_generations.numel() == engine.coverage.numel() == 66
    assert engine.ready.shape == (2, 2)
    assert engine.scratch.numel() == 33
    assert engine.counters.numel() == 30
    assert engine.backing_uva_ptr == engine.backing.data_ptr() + 0x100000000
    assert set(engine.allocation_metadata) == {
        "allocated_prefetch_command_host_bytes",
        "allocated_prefetch_mapped_queue_host_bytes",
        "allocated_prefetch_rm_hbm_bytes",
        "allocated_prefetch_rm_host_bytes",
        "prefetch_rm_mmio_mapping_bytes",
    }


@pytest.mark.parametrize(
    "kwargs",
    [
        {"range_capacity": 0},
        {"range_capacity": 34},
        {"range_capacity": True},
        {"queue_depth": 1},
        {"queue_depth": 1025},
        {"queue_depth": True},
        {"segment_bytes": 0},
        {"segment_bytes": 1 << 31},
        {"segment_bytes": True},
        {"protect": 1},
    ],
)
def test_geometry_rejected_before_native_creation(module, kwargs):
    module, native = module
    with pytest.raises(ValueError):
        module.HostPageCopyEngine(
            FakeTensor((8, 33, 8448), device="cpu", pinned=True),
            FakeTensor((2, 33, 8448)),
            **kwargs,
        )
    assert not native.calls


@pytest.mark.parametrize(
    "backing,stages",
    [
        (FakeTensor((8, 33, 8448), device="cpu"), FakeTensor((2, 33, 8448))),
        (
            FakeTensor((8, 33, 8448), dtype="bf16", device="cpu", pinned=True),
            FakeTensor((2, 33, 8448)),
        ),
        (
            FakeTensor((8, 33, 8448), device="cpu", pinned=True),
            FakeTensor((8, 33, 8448)),
        ),
        (
            FakeTensor((8, 33, 8448), device="cpu", pinned=True),
            FakeTensor((2, 33, 8448), device="cpu"),
        ),
        (
            FakeTensor((8, 33, 8448), device="cpu", pinned=True, contiguous=False),
            FakeTensor((2, 33, 8448)),
        ),
    ],
)
def test_byte_page_layout_requires_pinned_host_and_contiguous_cuda(
    module, backing, stages
):
    module, _ = module
    with pytest.raises(ValueError):
        module.HostPageCopyEngine(backing, stages)


def test_current_read_includes_gpu_write_locations_and_dynamic_counts(engine):
    engine, native, _ = engine
    table, lengths = FakeTensor((4, 512), "int32"), FakeTensor(4, "int32")
    locations, rows, tokens = (
        FakeTensor(4, "int64"),
        FakeTensor(1, "int32"),
        FakeTensor(1, "int32"),
    )
    engine.request_load(
        3, 1, table, lengths, rows, write_locs=locations, active_token_count=tokens
    )
    name, args = native.calls[-1]
    assert name == "xm_pages_request"
    assert args == (
        0xABCD,
        3,
        1,
        table.data_ptr(),
        lengths.data_ptr(),
        4,
        512,
        rows.data_ptr(),
        locations.data_ptr(),
        4,
        tokens.data_ptr(),
        0,
        0,
        0xCAFE,
    )
    assert all(
        value.cpu_calls == 0 for value in (table, lengths, locations, rows, tokens)
    )


@pytest.mark.parametrize(
    "mutation", ["dtype", "device", "contiguity", "shape", "count", "ordinal"]
)
def test_read_validation_requires_gpu_metadata_without_copying_it(engine, mutation):
    engine, native, _ = engine
    table, lengths = FakeTensor((4, 512), "int32"), FakeTensor(4, "int32")
    count, ordinal, stage = FakeTensor(1, "int32"), 3, 1
    if mutation == "dtype":
        table.dtype = "int64"
    elif mutation == "device":
        lengths.device.type = "cpu"
    elif mutation == "contiguity":
        table.contiguous = False
    elif mutation == "shape":
        lengths.shape = (3,)
    elif mutation == "count":
        count.shape = (2,)
    else:
        stage = 0
    with pytest.raises(ValueError):
        engine.request_load(ordinal, stage, table, lengths, count)
    assert not native.calls


def test_dirty_commit_has_separate_direction_completion(engine):
    engine, native, _ = engine
    locations = FakeTensor(4, "int64")
    engine.commit_pages(3, 1, locations)
    engine.wait_load(1)
    engine.wait_writeback(1)
    assert [name for name, _ in native.calls] == [
        "xm_pages_commit",
        "xm_pages_wait",
        "xm_pages_wait",
    ]
    assert native.calls[-2][1][1:3] == (0, 1)
    assert native.calls[-1][1][1:3] == (1, 1)


def test_forward_drain_publishes_before_host_blocking_cuda_sync(engine):
    engine, native, _ = engine
    engine.drain()
    assert [name for name, _ in native.calls] == [
        "xm_pages_forward_target",
        "xm_pages_mark_forward",
        "xm_pages_publish_wait",
        "xm_pages_drain",
    ]


def test_page_reuse_invalidates_only_after_dma_drain(engine):
    engine, native, _ = engine
    pages = FakeTensor(3, "int32")
    engine.invalidate_pages(pages)
    assert native.calls[-2][0] == "xm_pages_drain"
    assert native.calls[-1] == (
        "xm_pages_invalidate",
        (0xABCD, pages.data_ptr(), 3, 0xCAFE),
    )


def test_live_statistics_do_not_drain_or_read_gpu_counters(engine):
    engine, native, _ = engine
    result = engine.statistics(synchronize=False)
    assert engine.counters.cpu_calls == 0
    assert "xm_pages_drain" not in {name for name, _ in native.calls}
    assert result["command_producer"] == "gpu_commands"
    assert result["gpu_counters_synchronized"] is False
    assert "h2d_bytes" not in result
    assert result["host_memcpy_api_calls"] == 0


def test_failed_close_quarantines_all_address_owners_and_can_retry(engine):
    engine, native, module = engine
    native.failures.add("xm_pages_destroy")
    with pytest.raises(RuntimeError, match="injected native failure"):
        engine.close()
    assert engine.handle == 0xABCD
    assert module._quarantined_engines == [engine]
    assert (
        engine.backing in engine.tensor_owners and engine.stages in engine.tensor_owners
    )
    assert native.calls[0][0] == "xm_pages_close_prepare"
    native.failures.clear()
    engine.close()
    assert engine.handle == 0 and not module._quarantined_engines
    with pytest.raises(RuntimeError, match="closed"):
        engine.publication_target()


def test_native_abi_argument_counts_match_ctypes_creation_and_page_requests():
    native = NATIVE.read_text()
    for name, expected in (
        ("xm_pages_create", 21),
        ("xm_pages_request", 14),
        ("xm_pages_commit", 7),
    ):
        declaration = re.search(
            r'extern "C" int ' + name + r"\((.*?)\)\s*\{", native, re.S
        )
        assert declaration is not None
        assert len(declaration[1].split(",")) == expected
    worker = native[
        native.index("  void run() {") : native.index("  void assert_healthy() {")
    ]
    assert "hopper_publish(hopper, command_pointer, batch->command_dwords)" in worker
    assert "cuMemcpyBatchAsync" not in worker and "cudaGraphLaunch" not in worker
    assert "state.ready + ready_slot" in native
    assert "direction ? gpu : host" in native and "direction ? host : gpu" in native
