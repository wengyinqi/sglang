"""Execute the real provider ownership protocol with faulting RM/UVM spies."""

from pathlib import Path
import json
import os
import shutil
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[3]
HEADER = ROOT / "python/sglang/jit_kernel/csrc/xm_hopper_queue_lifecycle.h"
STEPS = [
    "unschedule", "unregister_channel", "free_ce", "free_channel", "free_group",
    "free_control_range", "unmap_control_cpu", "unmap_mmio_cpu",
    "unmap_channel_reserve", "free_usermode", "free_control_memory",
    "release_primary", "close_fd:8", "close_fd:9",
]


@pytest.fixture(scope="module")
def lifecycle_program(tmp_path_factory):
    compiler = next((path for name in (os.environ.get("CXX"), "g++", "g++-13", "clang++", "c++")
                     if name and (path := shutil.which(name))), None)
    if not compiler:
        pytest.skip("Host C++ compiler is required for the actual lifecycle protocol")
    directory = tmp_path_factory.mktemp("hopper-lifecycle-host")
    source = directory / "lifecycle.cpp"
    program = directory / ("lifecycle.exe" if compiler.endswith(".exe") else "lifecycle")
    source.write_text(r'''
#include "xm_hopper_queue_lifecycle.h"
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>
struct State {
  bool scheduled=true, registered=true, destroying=false, control_external_range=true;
  uint32_t ce=1, channel=2, tsg=3, usermode=4, control_memory=5;
  uint64_t control_gpu=4096;
  void* control_cpu=reinterpret_cast<void*>(4096);
  void* mmio_cpu=reinterpret_cast<void*>(8192);
  void* channel_reserve=reinterpret_cast<void*>(12288);
  void* ring=control_cpu;
  void* gpget=control_cpu;
  void* gpput=control_cpu;
  void* doorbell=mmio_cpu;
  void* primary=reinterpret_cast<void*>(16384);
  int ctl_fd=8, uvm_fd=9;
};
struct Spy {
  std::string failure;
  std::vector<std::string> calls;
  int call(const std::string& operation) {
    calls.push_back(operation);
    return operation==failure ? -1 : 0;
  }
  int unschedule(State&) { return call("unschedule"); }
  int unregister_channel(State&) { return call("unregister_channel"); }
  int free_ce(State&) { return call("free_ce"); }
  int free_channel(State&) { return call("free_channel"); }
  int free_group(State&) { return call("free_group"); }
  int free_control_range(State&) { return call("free_control_range"); }
  int unmap_control_cpu(State&) { return call("unmap_control_cpu"); }
  int unmap_mmio_cpu(State&) { return call("unmap_mmio_cpu"); }
  int unmap_channel_reserve(State&) { return call("unmap_channel_reserve"); }
  int free_usermode(State&) { return call("free_usermode"); }
  int free_control_memory(State&) { return call("free_control_memory"); }
  int release_primary(State&) { return call("release_primary"); }
  int close_fd(int fd) { return call("close_fd:"+std::to_string(fd)); }
};
void calls(const std::vector<std::string>& values) {
  std::cout << '[';
  for (size_t i=0;i<values.size();++i) {
    if (i) std::cout << ',';
    std::cout << '"' << values[i] << '"';
  }
  std::cout << ']';
}
void state(const State& q) {
  std::cout << "{\"scheduled\":" << q.scheduled << ",\"registered\":" << q.registered
    << ",\"destroying\":" << q.destroying << ",\"ce\":" << q.ce
    << ",\"channel\":" << q.channel << ",\"tsg\":" << q.tsg
    << ",\"control_external_range\":" << q.control_external_range
    << ",\"control_cpu\":" << bool(q.control_cpu) << ",\"mmio_cpu\":" << bool(q.mmio_cpu)
    << ",\"channel_reserve\":" << bool(q.channel_reserve)
    << ",\"control_memory\":" << q.control_memory << ",\"usermode\":" << q.usermode
    << ",\"primary\":" << bool(q.primary) << ",\"ctl_fd\":" << q.ctl_fd
    << ",\"uvm_fd\":" << q.uvm_fd << '}';
}
int main(int argc,char** argv) {
  if (argc!=2) return 2;
  State q;
  bool retained=true;
  Spy first{argv[1],{}};
  int first_rc=xm_hopper::destroy_owned_queue(q,first,[&]{retained=false;});
  std::cout << "{\"first_rc\":" << first_rc << ",\"first_owner_retained\":" << retained;
  std::cout << ",\"first_calls\":"; calls(first.calls);
  std::cout << ",\"first_state\":"; state(q);
  Spy retry;
  int retry_rc=xm_hopper::destroy_owned_queue(q,retry,[&]{retained=false;});
  std::cout << ",\"retry_rc\":" << retry_rc << ",\"retry_owner_retained\":" << retained;
  std::cout << ",\"retry_calls\":"; calls(retry.calls);
  std::cout << ",\"final_state\":"; state(q);
  std::cout << "}\n";
}
''')
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-Wall", "-Wextra", "-I" + str(HEADER.parent),
         str(source), "-o", str(program)],
        check=True, capture_output=True, text=True,
    )
    return program


def execute(program, failure):
    return json.loads(subprocess.run(
        [str(program), failure], check=True, capture_output=True, text=True,
    ).stdout)


@pytest.mark.parametrize("failure_index", range(len(STEPS)))
def test_failed_cleanup_stops_at_fault_preserves_owner_and_retries(lifecycle_program, failure_index):
    result = execute(lifecycle_program, STEPS[failure_index])
    assert result["first_rc"] == -1
    assert result["first_owner_retained"] == 1
    assert result["first_calls"] == STEPS[:failure_index + 1]
    first = result["first_state"]
    assert first["destroying"] == 1
    if failure_index <= 3:
        # Failed stop, unregister or channel destruction cannot reach UVM_FREE
        # or unmap any memory referenced by the live raw channel.
        assert first["channel"] != 0
        assert first["control_external_range"] == 1
        assert first["control_cpu"] == first["mmio_cpu"] == 1
        assert first["control_memory"] != 0
        assert first["primary"] == 1
    retry_start = failure_index + (failure_index >= 12)
    assert result["retry_calls"] == STEPS[retry_start:]
    assert result["retry_rc"] == 0
    assert result["retry_owner_retained"] == 0
    final = result["final_state"]
    for name, value in final.items():
        assert value == (1 if name == "destroying" else -1 if name.endswith("_fd") else 0)


def test_successful_cleanup_releases_owner_only_after_all_callbacks(lifecycle_program):
    result = execute(lifecycle_program, "")
    assert result["first_rc"] == 0
    assert result["first_calls"] == STEPS
    assert result["first_owner_retained"] == 0
    assert result["retry_calls"] == []
    assert result["retry_rc"] == 0
