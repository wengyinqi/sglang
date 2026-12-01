"""Host-only tests of CE segmentation and attention priority lifecycle.

The C++ cases compile the same CUDA-free segment helper used by the native CPU
publisher. The lifecycle cases execute actual backend methods with stream fakes;
real gate, CE and asynchronous communication ordering is checked on the GPU.
"""

import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


ROOT = Path(__file__).resolve().parents[3]
SEGMENT_HEADER = ROOT / "python/sglang/jit_kernel/csrc/xm_bounds_segments.h"
BACKEND_SOURCE = (
    ROOT / "python/sglang/srt/layers/attention/flashinfer_hisparse_backend.py"
)
PRIORITY_SOURCE = ROOT / "python/sglang/srt/mem_cache/sparsity/prefetch_priority.py"


@pytest.fixture(scope="module")
def segment_program(tmp_path_factory):
    compiler = next(
        (
            path
            for name in (os.environ.get("CXX"), "g++", "g++-13", "clang++", "c++")
            if name and (path := shutil.which(name))
        ),
        None,
    )
    if compiler is None:
        pytest.skip("Host C++ compiler is needed to test the real segment helper")
    directory = tmp_path_factory.mktemp("ce-segment-helper")
    source = directory / "segments.cpp"
    program = directory / ("segments.exe" if compiler.endswith(".exe") else "segments")
    source.write_text(
        r'''
#include "xm_bounds_segments.h"
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  try {
    if (argc < 2 || ((argc - 2) % 3)) throw std::invalid_argument("arguments");
    const size_t budget = static_cast<size_t>(std::stoull(argv[1]));
    std::vector<const void*> sources;
    std::vector<void*> destinations;
    std::vector<size_t> sizes;
    for (int i = 2; i < argc; i += 3) {
      sources.push_back(reinterpret_cast<const void*>(
          static_cast<uintptr_t>(std::stoull(argv[i]))));
      destinations.push_back(reinterpret_cast<void*>(
          static_cast<uintptr_t>(std::stoull(argv[i + 1]))));
      sizes.push_back(static_cast<size_t>(std::stoull(argv[i + 2])));
    }
    xm_bounds::for_each_copy_segment(
        sources.data(), destinations.data(), sizes.data(), sizes.size(), budget,
        [](const std::vector<const void*>& src, const std::vector<void*>& dst,
           const std::vector<size_t>& bytes, size_t total) {
          std::cout << "{\"bytes\":" << total << ",\"ranges\":[";
          for (size_t i = 0; i < bytes.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << "[" << reinterpret_cast<uintptr_t>(src[i]) << ","
                      << reinterpret_cast<uintptr_t>(dst[i]) << "," << bytes[i] << "]";
          }
          std::cout << "]}\n";
        });
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 2;
  }
}
''',
        encoding="utf-8",
    )
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-I", str(SEGMENT_HEADER.parent),
         str(source), "-o", str(program)],
        check=True,
        capture_output=True,
        text=True,
    )
    return program


def run_segments(program, budget, ranges):
    result = subprocess.run(
        [str(program), str(budget), *(str(value) for row in ranges for value in row)],
        check=False,
        capture_output=True,
        text=True,
    )
    return result, [json.loads(line) for line in result.stdout.splitlines()]


@pytest.mark.parametrize(
    "budget,ranges,expected",
    [
        (16, [], []),
        (16, [(4096, 8192, 35)], [
            {"bytes": 16, "ranges": [[4096, 8192, 16]]},
            {"bytes": 16, "ranges": [[4112, 8208, 16]]},
            {"bytes": 3, "ranges": [[4128, 8224, 3]]},
        ]),
        (16, [(4096, 8192, 8), (20480, 24576, 12), (36864, 40960, 4)], [
            {"bytes": 16, "ranges": [[4096, 8192, 8], [20480, 24576, 8]]},
            {"bytes": 8, "ranges": [[20488, 24584, 4], [36864, 40960, 4]]},
        ]),
        (16, [(4096, 8192, 16), (20480, 24576, 16)], [
            {"bytes": 16, "ranges": [[4096, 8192, 16]]},
            {"bytes": 16, "ranges": [[20480, 24576, 16]]},
        ]),
    ],
)
def test_real_segment_helper_preserves_offsets_and_total_batch_byte_cap(
    segment_program, budget, ranges, expected
):
    result, segments = run_segments(segment_program, budget, ranges)
    assert result.returncode == 0, result.stderr
    assert segments == expected
    assert sum(segment["bytes"] for segment in segments) == sum(row[2] for row in ranges)
    assert all(0 < segment["bytes"] <= budget for segment in segments)
    assert all(
        sum(row[2] for row in segment["ranges"]) == segment["bytes"]
        for segment in segments
    )


@pytest.mark.parametrize("budget", [1, 3, 7, 16, 64])
def test_real_segment_helper_copies_each_original_byte_once(segment_program, budget):
    ranges = [(4096, 8192, 1), (20480, 24576, 5),
              (36864, 40960, 17), (53248, 57344, 11)]
    result, segments = run_segments(segment_program, budget, ranges)
    assert result.returncode == 0, result.stderr
    wanted = [(source + offset, destination + offset)
              for source, destination, size in ranges for offset in range(size)]
    copied = [(source + offset, destination + offset)
              for segment in segments
              for source, destination, size in segment["ranges"]
              for offset in range(size)]
    assert copied == wanted
    assert all(0 < segment["bytes"] <= budget for segment in segments)
    assert all(sum(row[2] for row in segment["ranges"]) == segment["bytes"]
               for segment in segments)


@pytest.mark.parametrize(
    "budget,ranges",
    [
        (0, []),
        (0, [(4096, 8192, 1)]),
        (16, [(4096, 8192, 0)]),
        (16, [((1 << 64) - 8, 8192, 16)]),
        (16, [(4096, (1 << 64) - 8, 16)]),
    ],
)
def test_real_segment_helper_rejects_zero_size_budget_and_pointer_wrap(
    segment_program, budget, ranges
):
    result, segments = run_segments(segment_program, budget, ranges)
    assert result.returncode == 2
    assert result.stderr.strip()
    assert segments == []


def actual_forward(capturing, allocate=None):
    tree = ast.parse(BACKEND_SOURCE.read_text(encoding="utf-8"))
    owner = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "FlashInferHiSparseDecodeBackend"
    )
    method = next(
        node for node in owner.body
        if isinstance(node, ast.FunctionDef) and node.name == "forward_decode"
    )
    module = ast.Module(
        body=[
            ast.ImportFrom(
                module="__future__", names=[ast.alias(name="annotations")], level=0
            ),
            method,
        ],
        type_ignores=[],
    )
    namespace = {
        "torch": SimpleNamespace(
            cuda=SimpleNamespace(is_current_stream_capturing=capturing),
            empty=allocate or Mock(return_value="prepared-output"),
        )
    }
    exec(compile(ast.fix_missing_locations(module), str(BACKEND_SOURCE), "exec"), namespace)
    return namespace["forward_decode"]


def priority_fixture(*, ready=False, failure=False, fused=True):
    timeline = []
    gate_closed = False

    def protect(closed):
        nonlocal gate_closed
        timeline.append(("protect", closed))
        gate_closed = closed

    def retrieve(**kwargs):
        assert not gate_closed, "Summary readiness must never wait behind a closed CE gate"
        timeline.append(("retrieve", kwargs["layer_id"]))
        return None, None

    def attention(q, layer, batch, positions, out=None):
        if gate_closed and not fused:
            assert out == "prepared-output"
        timeline.append(("attention", layer.layer_id))
        if failure:
            raise RuntimeError("priority attention failure")
        return "output"

    backend = SimpleNamespace(
        _current_bs=4,
        num_qo_heads=2,
        head_dim=32,
        _cached_sm_scale=1.0,
        _cached_logits_soft_cap=0.0,
        _prefetch_protection_ready={4} if ready else set(),
        coord=SimpleNamespace(num_real_reqs=object()),
        quest=SimpleNamespace(
            start_layer=2,
            end_layer=6,
            bounds_tier=object(),
            xm_transfer_backend="cpu_batch",
            xm_prefetch_protect=True,
            set_prefetch_protected=protect,
            begin_summary_step=Mock(),
            retrieve_topk=retrieve,
            finish_summary_step=Mock(),
        ),
        xm_fused_retrieval_attention=fused,
        _run_fused_attention=attention,
        _run_separate_attention=attention,
    )
    batch = SimpleNamespace(
        req_pool_indices=object(),
        seq_lens=object(),
        out_cache_loc=object(),
        token_to_kv_pool=SimpleNamespace(_resolve_write_loc=Mock(return_value=object())),
    )
    return backend, batch, timeline


def prepared_query(timeline):
    query = SimpleNamespace(dtype="bfloat16", device="cuda")

    def contiguous():
        timeline.append(("prepare_query", None))
        return query

    query.contiguous = contiguous
    return query


@pytest.mark.parametrize("fused", [False, True])
def test_summary_wait_precedes_gate_close_and_attention_finally_reopens(fused):
    backend, batch, timeline = priority_fixture(ready=True, fused=fused)
    def allocate(*args, **kwargs):
        timeline.append(("allocate_output", None))
        return "prepared-output"
    forward = actual_forward(Mock(return_value=False), allocate=allocate)
    assert forward(
        backend, prepared_query(timeline), None, None, SimpleNamespace(layer_id=4), batch,
        save_kv_cache=False,
    ) == "output"
    assert timeline == [
        ("retrieve", 4), ("prepare_query", None),
        *([] if fused else [("allocate_output", None)]),
        ("protect", True), ("attention", 4), ("protect", False),
    ]


def test_attention_failure_reopens_gate_before_leaving_backend():
    forward = actual_forward(Mock(return_value=False))
    backend, batch, timeline = priority_fixture(ready=True, failure=True)
    with pytest.raises(RuntimeError, match="priority attention failure"):
        forward(
            backend, prepared_query(timeline), None, None, SimpleNamespace(layer_id=4), batch,
            save_kv_cache=False,
        )
    assert timeline[-1] == ("protect", False)


def test_query_allocation_failure_leaves_ce_gate_open():
    forward = actual_forward(Mock(return_value=False))
    backend, batch, timeline = priority_fixture(ready=True)
    query = SimpleNamespace(contiguous=Mock(side_effect=RuntimeError("query allocation failed")))
    with pytest.raises(RuntimeError, match="query allocation failed"):
        forward(backend, query, None, None, SimpleNamespace(layer_id=4), batch, save_kv_cache=False)
    assert timeline == [("retrieve", 4)]


def test_separate_output_allocation_failure_leaves_ce_gate_open():
    forward = actual_forward(Mock(return_value=False), allocate=Mock(side_effect=RuntimeError("output allocation failed")))
    backend, batch, timeline = priority_fixture(ready=True, fused=False)
    with pytest.raises(RuntimeError, match="output allocation failed"):
        forward(backend, prepared_query(timeline), None, None, SimpleNamespace(layer_id=4), batch, save_kv_cache=False)
    assert timeline == [("retrieve", 4), ("prepare_query", None)]


def test_cold_eager_forward_keeps_gate_open_until_all_layers_have_warmed():
    forward = actual_forward(Mock(return_value=False))
    backend, batch, timeline = priority_fixture()
    for layer_id in range(2, 6):
        forward(
            backend, object(), None, None, SimpleNamespace(layer_id=layer_id), batch,
            save_kv_cache=False,
        )
        assert backend._prefetch_protection_ready == ({4} if layer_id == 5 else set())
    assert all(name != "protect" for name, value in timeline)


def test_cold_graph_capture_rejects_before_retrieval_or_gate_close():
    forward = actual_forward(Mock(return_value=True))
    backend, batch, timeline = priority_fixture()
    with pytest.raises(RuntimeError, match="complete eager.*batch shape 4"):
        forward(
            backend, object(), None, None, SimpleNamespace(layer_id=2), batch,
            save_kv_cache=False,
        )
    assert timeline == []
    backend.quest.begin_summary_step.assert_not_called()


@pytest.mark.parametrize("operation", ["dispatch", "combine"])
def test_parallel_scope_completion_captures_exit_point_before_later_summary_work(
    monkeypatch, operation
):
    spec = importlib.util.spec_from_file_location("ce_priority_scope_under_test", PRIORITY_SOURCE)
    priority = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(priority)

    class Stream:
        def __init__(self, name):
            self.name = name
            self.commands = []

        def enqueue(self, name):
            self.commands.append((name,))

        def wait_stream(self, other):
            self.commands.append(("wait_stream", other, len(other.commands)))

        def wait_event(self, event):
            self.commands.append(("wait_event", event.stream, event.point))

    class Event:
        def __init__(self, *args, **kwargs):
            self.stream = None
            self.point = None

        def record(self, stream):
            self.stream, self.point = stream, len(stream.commands)
            stream.commands.append(("record_event", self))

    class Controller:
        def __init__(self):
            self.calls = []

        def set_protected(self, protected, operation, stream):
            self.calls.append((protected, operation, stream))
            stream.enqueue("close_gate" if protected else "open_gate")

    monkeypatch.setattr(priority, "_cuda", lambda: SimpleNamespace(Event=Event))
    controller = Controller()
    priority.register_prefetch_controller(controller, 0)
    first, last = Stream("first"), Stream("last")
    scope_first = priority.prefetch_priority_scope(operation, device=0, stream=first)
    scope_last = priority.prefetch_priority_scope(operation, device=0, stream=last)
    try:
        scope_first.__enter__()
        first.enqueue("communication_first")
        scope_last.__enter__()
        last.enqueue("communication_last")
        protected_end = len(first.commands)
        scope_first.__exit__(None, None, None)
        # A later summary wait on the first stream must not become part of the
        # last scope's dependency before it queues its GPU gate-open command.
        first.enqueue("later_summary_read_waits_for_ce")
        scope_last.__exit__(None, None, None)
        completion_waits = [
            command for command in last.commands
            if command[0] == "wait_event" and command[1] is first
        ]
        assert completion_waits, "Each completed scope needs a fixed CUDA event"
        assert all(command[2] <= protected_end for command in completion_waits)
        assert controller.calls == [(True, operation, first), (False, operation, last)]
        assert last.commands[-1] == ("open_gate",)
    finally:
        priority.unregister_prefetch_controller(controller)
