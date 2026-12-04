"""Compile the real portable encoder and independently decode Hopper CE words.

The probe emits method words only. It creates no CUDA context, submits no CE
commands, and never dereferences the encoded source/destination addresses.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
HEADER = ROOT / "python/sglang/kernels/jit/csrc/xm_dma_commands.h"
UINT64_MAX = (1 << 64) - 1
POISON = 0xDEADBEEF
GUARD = 0xA5C33C5A
GATE = 0x1234567800000100
READY = 0x3456789A00000200
COMPLETION = 0x56789ABC00000300


@pytest.fixture(scope="module")
def command_program(tmp_path_factory):
    compiler = next(
        (
            path
            for name in (os.environ.get("CXX"), "g++", "g++-13", "clang++", "c++")
            if name and (path := shutil.which(name))
        ),
        None,
    )
    if compiler is None:
        pytest.skip(
            "Host C++ compiler is required to execute the actual portable command encoder"
        )
    directory = tmp_path_factory.mktemp("xm-dma-commands-host")
    source = directory / "commands.cpp"
    program = directory / ("commands.exe" if compiler.endswith(".exe") else "commands")
    source.write_text(
        r"""
#include "xm_dma_commands.h"
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
  try {
    if (argc < 2) throw std::invalid_argument("missing operation");
    const std::string operation = argv[1];
    if (operation == "capacity") {
      if (argc != 6) throw std::invalid_argument("capacity arguments");
      std::cout << "{\"capacity\":" << xm_dma::capacity_words(
          std::stoull(argv[2]), std::stoull(argv[3]), std::stoull(argv[4]),
          std::stoull(argv[5]) != 0) << "}\n";
      return 0;
    }
    if ((operation != "encode" && operation != "reset") || argc < 9 || ((argc - 9) % 3))
      throw std::invalid_argument("encode arguments");
    const uint64_t cap = std::stoull(argv[2]);
    const uint64_t capacity = std::stoull(argv[3]);
    if (capacity > (1ULL << 20)) throw std::invalid_argument("probe allocation limit");
    std::vector<uint32_t> allocation(capacity + 4, 0xdeadbeefU);
    allocation[0] = allocation[1] = allocation[capacity + 2] = allocation[capacity + 3] = 0xa5c33c5aU;
    xm_dma::Encoder encoder{
        std::stoull(argv[8]) ? nullptr : allocation.data() + 2, capacity, cap,
        std::stoull(argv[4]), std::stoull(argv[5]), std::stoull(argv[6]),
        std::stoull(argv[7]) != 0};
    encoder.begin();
    for (int i = 9; i < argc; i += 3)
      encoder.append(std::stoull(argv[i]), std::stoull(argv[i + 1]), std::stoull(argv[i + 2]));
    encoder.finish();
    if (operation == "reset") {
      encoder.begin();
      encoder.append(0x123400001000ULL, 0x567800002000ULL, 1);
      encoder.finish();
    }
    const auto& s = encoder.stats;
    std::cout << "{\"stats\":{\"dwords\":" << s.dwords << ",\"copies\":" << s.copies
              << ",\"checkpoints\":" << s.checkpoints << ",\"segments\":" << s.segments
              << ",\"max_segment_bytes\":" << s.max_segment_bytes
              << ",\"overflow\":" << (s.overflow ? "true" : "false") << "},\"allocation\":[";
    for (size_t i = 0; i < allocation.size(); ++i) {
      if (i) std::cout << ",";
      std::cout << allocation[i];
    }
    std::cout << "]}\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 2;
  }
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-I",
            str(HEADER.parent),
            str(source),
            "-o",
            str(program),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return program


def run_probe(program, *arguments):
    result = subprocess.run(
        [str(program), *(str(x) for x in arguments)],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


def encode(
    program,
    cap,
    ranges,
    *,
    capacity=None,
    priority=True,
    gate=GATE,
    ready=READY,
    completion=COMPLETION,
    null_words=False,
    reset=False,
):
    if capacity is None:
        capacity = run_probe(
            program,
            "capacity",
            len(ranges),
            sum(x[2] for x in ranges),
            cap,
            int(priority),
        )["capacity"]
    result = run_probe(
        program,
        "reset" if reset else "encode",
        cap,
        capacity,
        gate,
        ready,
        completion,
        int(priority),
        int(null_words),
        *(x for row in ranges for x in row),
    )
    allocation = result["allocation"]
    assert allocation[:2] == allocation[-2:] == [GUARD, GUARD]
    assert result["stats"]["dwords"] <= capacity
    result["words"] = allocation[2 : 2 + result["stats"]["dwords"]]
    result["padding"] = allocation[2 + result["stats"]["dwords"] : -2]
    return result


def decode_hopper_methods(words):
    """Decode packets using public method offsets, independently of the header.

    Hopper HOPPER_DMA_COPY_A class 0xc8b5 on subchannel 4; host semaphore acquire
    methods 0x5c..0x6c on subchannel 0. Addresses use each method's documented
    word order, which differs between copy/release and acquire packets.
    """
    if any(type(word) is not int or not 0 <= word < (1 << 32) for word in words):
        raise ValueError("method words must be uint32")
    packets = []
    cursor = 0
    while cursor < len(words):
        header = words[cursor]
        if header >> 29 != 1:
            raise ValueError("expected an incrementing method packet")
        count = (header >> 16) & 0x1FFF
        subchannel = (header >> 13) & 7
        method = (header & 0x1FFF) * 4
        if count == 0 or cursor + 1 + count > len(words):
            raise ValueError("truncated or empty method packet")
        packets.append((subchannel, method, words[cursor + 1 : cursor + 1 + count]))
        cursor += 1 + count
    if not packets or packets[0] != (4, 0, [0xC8B5]):
        raise ValueError("missing Hopper copy-engine SET_OBJECT")
    operations = []
    cursor = 1
    while cursor < len(packets):
        subchannel, method, payload = packets[cursor]
        if (subchannel, method) == (0, 0x5C) and len(payload) == 5:
            if payload[2:] != [0, 0, 0x1000]:
                raise ValueError("acquire must be 32-bit EQ zero with TSG switching")
            operations.append(
                {"kind": "wait", "address": payload[0] | payload[1] << 32}
            )
            cursor += 1
        elif (subchannel, method) == (4, 0x400) and len(payload) == 4:
            if cursor + 2 >= len(packets):
                raise ValueError("truncated COPY method sequence")
            length, launch = packets[cursor + 1 : cursor + 3]
            if length[:2] != (4, 0x418) or len(length[2]) != 1 or length[2][0] == 0:
                raise ValueError("COPY must include positive LINE_LENGTH_IN")
            if launch != (4, 0x300, [0x182]):
                raise ValueError("COPY requires virtual, pitch, non-pipelined launch")
            source = payload[0] << 32 | payload[1]
            destination = payload[2] << 32 | payload[3]
            size = length[2][0]
            if (
                not source
                or not destination
                or source + size > UINT64_MAX
                or destination + size > UINT64_MAX
            ):
                raise ValueError("COPY address range overflows uint64")
            operations.append(
                {
                    "kind": "copy",
                    "source": source,
                    "destination": destination,
                    "bytes": size,
                }
            )
            cursor += 3
        elif (subchannel, method) == (4, 0x240) and len(payload) == 3:
            if (
                payload[2] != 1
                or cursor + 1 >= len(packets)
                or packets[cursor + 1] != (4, 0x300, [0xC])
            ):
                raise ValueError(
                    "RELEASE must flush DMA writes then store one 32-bit word"
                )
            operations.append(
                {
                    "kind": "release",
                    "address": payload[0] << 32 | payload[1],
                    "value": 1,
                }
            )
            cursor += 2
        else:
            raise ValueError("unexpected native method packet")
    if len(operations) < 2 or any(x["kind"] != "release" for x in operations[-2:]):
        raise ValueError("missing terminal ready/completion releases")
    if any(x["kind"] == "release" for x in operations[:-2]):
        raise ValueError("release appeared before all copies")
    return operations


def assert_stream(result, cap, ranges, priority):
    stats = result["stats"]
    assert not stats["overflow"]
    operations = decode_hopper_methods(result["words"])
    assert operations[-2:] == [
        {"kind": "release", "address": READY, "value": 1},
        {"kind": "release", "address": COMPLETION, "value": 1},
    ]
    body = operations[:-2]
    copies = [x for x in body if x["kind"] == "copy"]
    waits = [x for x in body if x["kind"] == "wait"]
    wanted = [
        (source + offset, destination + offset)
        for source, destination, size in ranges
        for offset in range(size)
    ]
    actual = [
        (copy["source"] + offset, copy["destination"] + offset)
        for copy in copies
        for offset in range(copy["bytes"])
    ]
    assert actual == wanted
    assert all(x["address"] == GATE for x in waits)
    used = 0
    segments = []
    waiting = False
    for operation in body:
        if operation["kind"] == "wait":
            assert priority and not waiting and used == 0
            waiting = True
        else:
            if priority and used == 0:
                assert waiting
            assert 0 < operation["bytes"] <= cap - used
            used += operation["bytes"]
            if used == cap:
                segments.append(used)
                used = 0
                waiting = False
    if used:
        segments.append(used)
    assert not waiting or used > 0
    assert stats["segments"] == len(segments)
    assert stats["copies"] == len(copies)
    assert stats["checkpoints"] == len(waits) == (len(segments) if priority else 0)
    assert stats["max_segment_bytes"] == max(segments, default=0)
    assert stats["dwords"] == 14 + 9 * len(copies) + 6 * len(waits)
    return operations


@pytest.mark.parametrize("cap", [1, 3, 7, 16, 64])
@pytest.mark.parametrize("priority", [False, True])
def test_actual_encoder_native_stream_covers_each_byte_once_with_total_segment_cap(
    command_program, cap, priority
):
    ranges = [
        (0x123400001000, 0x567800002000, 1),
        (0x234500003000, 0x678900004000, 5),
        (0x345600005000, 0x789A00006000, 17),
        (0x456700007000, 0x89AB00008000, 11),
    ]
    assert_stream(
        encode(command_program, cap, ranges, priority=priority), cap, ranges, priority
    )


@pytest.mark.parametrize(
    "ranges",
    [
        [],
        [(4096, 8192, 0)],
        [(4096, 8192, 16)],
        [(4096, 8192, 8), (20480, 24576, 12), (36864, 40960, 4)],
    ],
)
@pytest.mark.parametrize("priority", [False, True])
def test_zero_and_exact_boundary_ranges_have_no_empty_copy_or_checkpoint(
    command_program, ranges, priority
):
    result = encode(command_program, 16, ranges, priority=priority)
    assert_stream(result, 16, ranges, priority)


def test_capacity_prefix_ignores_poisoned_padding_and_begin_resets_actual_count(
    command_program,
):
    ranges = [(4096, 8192, 35), (20480, 24576, 40)]
    full = encode(command_program, 16, ranges, capacity=256)
    assert_stream(full, 16, ranges, True)
    assert full["padding"] and set(full["padding"]) == {POISON}
    with pytest.raises(ValueError):
        decode_hopper_methods(full["words"] + full["padding"])
    reset = encode(command_program, 16, ranges, capacity=256, reset=True)
    assert_stream(reset, 16, [(0x123400001000, 0x567800002000, 1)], True)
    assert reset["stats"]["dwords"] < full["stats"]["dwords"]
    stale_count = full["stats"]["dwords"] - reset["stats"]["dwords"]
    assert reset["padding"][:stale_count] == full["words"][reset["stats"]["dwords"] :]
    with pytest.raises(ValueError):
        decode_hopper_methods(reset["words"] + reset["padding"])


@pytest.mark.parametrize("priority,required", [(False, 23), (True, 29)])
def test_exact_command_capacity_and_one_word_short_preserve_allocation_guards(
    command_program, priority, required
):
    ranges = [(4096, 8192, 1)]
    assert_stream(
        encode(command_program, 16, ranges, capacity=required, priority=priority),
        16,
        ranges,
        priority,
    )
    short = encode(
        command_program, 16, ranges, capacity=required - 1, priority=priority
    )
    assert short["stats"]["overflow"] is True
    assert short["stats"]["dwords"] == required - 1


@pytest.mark.parametrize("capacity", [0, 1, 2, 13])
def test_small_capacity_reports_overflow_without_writing_out_of_bounds(
    command_program, capacity
):
    result = encode(command_program, 16, [], capacity=capacity)
    assert result["stats"]["overflow"] is True
    assert result["stats"]["dwords"] <= capacity


@pytest.mark.parametrize(
    "kwargs",
    [
        {"null_words": True},
        {"gate": 0},
        {"gate": GATE + 1},
        {"ready": 0},
        {"ready": READY + 1},
        {"completion": 0},
        {"completion": COMPLETION + 1},
    ],
)
def test_invalid_words_or_semaphore_addresses_reject_before_writing_commands(
    command_program, kwargs
):
    result = encode(command_program, 16, [], capacity=64, **kwargs)
    assert result["stats"]["overflow"] is True
    assert result["stats"]["dwords"] == 0
    assert set(result["padding"]) == {POISON}


def test_unprotected_encoder_does_not_require_or_emit_gate_waits(command_program):
    result = encode(command_program, 16, [(4096, 8192, 35)], priority=False, gate=0)
    assert_stream(result, 16, [(4096, 8192, 35)], False)


@pytest.mark.parametrize(
    "ranges",
    [
        [(0, 8192, 1)],
        [(4096, 0, 1)],
        [(UINT64_MAX - 7, 8192, 8)],
        [(4096, UINT64_MAX - 7, 8)],
    ],
)
def test_invalid_copy_addresses_and_pointer_wrap_stop_emission(command_program, ranges):
    result = encode(command_program, 16, ranges, capacity=64)
    assert result["stats"]["overflow"] is True
    assert result["stats"]["copies"] == result["stats"]["checkpoints"] == 0
    assert result["stats"]["dwords"] == 2


def test_exact_uint64_pointer_boundary_and_large_transfer_lengths_are_encoded_without_truncation(
    command_program,
):
    edge = encode(command_program, 16, [(UINT64_MAX - 8, UINT64_MAX - 16, 8)])
    assert_stream(edge, 16, [(UINT64_MAX - 8, UINT64_MAX - 16, 8)], True)
    cap = 0x7FFFFFFF
    size = 3 * cap + 1
    result = encode(
        command_program, cap, [(0x123400001000, 0x567800002000, size)], capacity=128
    )
    assert result["stats"]["overflow"] is False
    operations = decode_hopper_methods(result["words"])
    copies = [x for x in operations if x["kind"] == "copy"]
    assert [x["bytes"] for x in copies] == [cap, cap, cap, 1]
    assert [x["source"] for x in copies] == [0x123400001000 + x * cap for x in range(4)]
    assert [x["destination"] for x in copies] == [
        0x567800002000 + x * cap for x in range(4)
    ]
    assert result["stats"]["segments"] == result["stats"]["checkpoints"] == 4


@pytest.mark.parametrize("cap", [0, 0x80000000, UINT64_MAX])
def test_invalid_segment_budget_rejects_encoder_and_capacity_estimator(
    command_program, cap
):
    assert run_probe(command_program, "capacity", 1, 1, cap, 1)["capacity"] == 0
    result = encode(command_program, cap, [], capacity=64)
    assert result["stats"]["overflow"] is True
    assert result["stats"]["dwords"] == 0


@pytest.mark.parametrize(
    "ranges,max_bytes,cap,priority",
    [
        (0, 1, 16, False),
        (UINT64_MAX, 1, 1, False),
        ((UINT64_MAX - 14) // 9 + 1, 0, 1, False),
        (1, (UINT64_MAX - 14) // 9 - 1, 1, True),
        (1, UINT64_MAX, 1, False),
        (1, UINT64_MAX, 1, True),
    ],
)
def test_capacity_estimator_rejects_uint64_add_multiply_and_priority_overflow(
    command_program, ranges, max_bytes, cap, priority
):
    assert (
        run_probe(command_program, "capacity", ranges, max_bytes, cap, int(priority))[
            "capacity"
        ]
        == 0
    )


def test_overflow_is_sticky_until_begin_and_finish_cannot_emit_success_release(
    command_program,
):
    ranges = [(4096, 8192, 1), (UINT64_MAX - 7, 24576, 8), (36864, 40960, 1)]
    result = encode(command_program, 16, ranges, capacity=128)
    assert result["stats"]["overflow"] is True
    assert result["stats"]["copies"] == result["stats"]["checkpoints"] == 1
    assert result["stats"]["dwords"] == 17
    with pytest.raises(ValueError, match="terminal"):
        decode_hopper_methods(result["words"])


def test_decoder_known_native_method_vector_uses_independent_address_word_order():
    words = [
        0x20018000,
        0xC8B5,
        0x20050017,
        0x100,
        0x12345678,
        0,
        0,
        0x1000,
        0x20048000 | 0x100,
        0x11112222,
        0x33334444,
        0x55556666,
        0x77778888,
        0x20018000 | 0x106,
        7,
        0x20018000 | 0xC0,
        0x182,
        0x20038000 | 0x90,
        0x3456789A,
        0x200,
        1,
        0x20018000 | 0xC0,
        0xC,
        0x20038000 | 0x90,
        0x56789ABC,
        0x300,
        1,
        0x20018000 | 0xC0,
        0xC,
    ]
    assert decode_hopper_methods(words) == [
        {"kind": "wait", "address": GATE},
        {
            "kind": "copy",
            "source": 0x1111222233334444,
            "destination": 0x5555666677778888,
            "bytes": 7,
        },
        {"kind": "release", "address": READY, "value": 1},
        {"kind": "release", "address": COMPLETION, "value": 1},
    ]


@pytest.mark.parametrize(
    "words",
    [
        [],
        [0x20018000],
        [0x20018000, 0xC9B5],
        [0xDEADBEEF],
        [0x20018000, 0xC8B5, 0x20050017, 1],
        [0x20018000, 0xC8B5, 0x20018000 | 0xC0, 0x182],
        [1 << 32],
        [-1],
    ],
)
def test_independent_decoder_rejects_truncation_wrong_class_unknown_packets_and_non_uint32(
    words,
):
    with pytest.raises(ValueError):
        decode_hopper_methods(words)
