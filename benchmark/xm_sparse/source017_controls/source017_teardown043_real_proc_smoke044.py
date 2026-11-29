"""Linux-only real /proc/PGID CPU smoke with two32MiB child allocations.

GPU observer is explicitly mocked and proves no actual GPU-query capability.
Only the unchanged frozen native stop_server sends signals to this owned group.
"""

import argparse
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import source017_owned_teardown043 as TEARDOWN

COMMON_SHA = "646a48646d296363d5b5859e044f38667530677d3bd3dbae0d8db7116dfe28aa"
CHILD_BYTES = 32 << 20
MINIMUM_REQUIRED_BYTES = 128 << 20


def load_original_stop(source):
    path = Path(source) / "benchmark/mpu_stages/common.py"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == COMMON_SHA
    spec = importlib.util.spec_from_file_location(
        "teardown044_frozen_native_common", path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.stop_server, path


def allowed_nodes():
    raw = Path("/proc/self/status").read_text()
    match = re.search(r"^Mems_allowed_list:\s*(\S+)\s*$", raw, re.MULTILINE)
    assert match is not None
    nodes = []
    for part in match.group(1).split(","):
        if "-" in part:
            a, b = map(int, part.split("-"))
            nodes += list(range(a, b + 1))
        else:
            nodes.append(int(part))
    return nodes, raw


def actual_small_NUMA_capacity():
    nodes, status = allowed_nodes()
    raw = Path("/sys/devices/system/node/node1/meminfo").read_text()
    match = re.search(r"^Node 1 MemFree:\s*(\d+) kB\s*$", raw, re.MULTILINE)
    assert match is not None and nodes == [1]
    memfree = int(match.group(1)) * 1024
    return {
        "status": (
            "passed_preflight"
            if memfree >= MINIMUM_REQUIRED_BYTES
            else "failed_preflight"
        ),
        "minimum_required_bytes": MINIMUM_REQUIRED_BYTES,
        "effective_allowed_nodes": nodes,
        "actual_node1_MemFree_bytes": memfree,
        "actual_node1_meminfo": raw,
        "actual_proc_self_status": status,
        "scope": "Actual node1 MemFree lower-bound against a small128MiB CPU smoke budget only; not the real Qwen/CPU-DDR RAM budget.",
    }


def CPU_no_GPU_query_mock():
    return {
        "kind": "explicit_CPU_only_mock_no_GPU_query",
        "returncode": 0,
        "stdout": "",
        "stderr": "",
        "processes": [],
        "actual_GPU_query": False,
        "GPU_execution": False,
    }


LEAF_CODE = """import ctypes,json,os,sys,time
from pathlib import Path
ctypes.CDLL(None).prctl(15,b'mpu (cpu) leaf',0,0,0)
data=bytearray(32<<20)
for i in range(0,len(data),4096):data[i]=1
Path(sys.argv[1]).write_text(json.dumps({'pid':os.getpid(),'bytes':len(data)}))
while True:time.sleep(1)
"""


def group_leader_code(leaf_code):
    return """import ctypes,json,os,subprocess,sys,time
from pathlib import Path
ctypes.CDLL(None).prctl(15,b'mpu (cpu) lead',0,0,0)
root=Path(sys.argv[1]);data=bytearray(32<<20)
for i in range(0,len(data),4096):data[i]=1
child=subprocess.Popen([sys.executable,'-c',LEAF_CODE,str(root/'leaf-ready.json')])
deadline=time.monotonic()+10
while not (root/'leaf-ready.json').exists():
    if child.poll() is not None or time.monotonic()>deadline:raise RuntimeError('small leaf startup failed')
    time.sleep(.01)
(root/'owned-ready.json').write_text(json.dumps({'leader_pid':os.getpid(),'leaf_pid':child.pid,'each_allocation_bytes':len(data),'total_explicit_allocation_bytes':2*len(data)}))
while True:
    if (root/'exit-leader').exists():raise SystemExit(0)
    time.sleep(.01)
""".replace("LEAF_CODE", repr(leaf_code))


def cleanup_identity_matches(process, proof, current):
    """A failed smoke may clean only the same independently observed group."""
    if not isinstance(proof, dict):
        return False
    unsigned = {key: value for key, value in proof.items() if key != "identity_sha256"}
    if (
        proof.get("identity_sha256") != TEARDOWN.digest(unsigned)
        or proof.get("python_process_object_id") != id(process)
        or proof.get("owned_pid") != process.pid
        or proof.get("owned_pgid") != process.pid
        or current.get("pgid") != process.pid
        or current.get("proc_census_complete") is not True
    ):
        return False
    leader_start = proof["owned_leader_starttime_clock_ticks"]
    session = proof["owned_session_id"]
    known = {
        row["pid"]: row["starttime_clock_ticks"]
        for row in proof["owned_group_at_start"]["members"]
    }
    leader = TEARDOWN.observe_process_identity(process.pid)
    if leader is not None and (
        leader["pgid"] != process.pid
        or leader["session_id"] != session
        or leader["starttime_clock_ticks"] != leader_start
    ):
        return False
    return all(
        row["pgid"] == process.pid
        and row["session_id"] == session
        and row["starttime_clock_ticks"] >= leader_start
        and (
            row["pid"] not in known or row["starttime_clock_ticks"] == known[row["pid"]]
        )
        for row in current["members"]
    )


def run_smoke(source, output_dir, *, leader_exited=False):
    assert sys.platform == "linux" and os.environ.get("CUDA_VISIBLE_DEVICES") == "-1"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=False)
    nodes, _ = allowed_nodes()
    assert nodes == [1]
    original_stop, original_path = load_original_stop(source)
    contract = {
        "minimum_required_bytes": MINIMUM_REQUIRED_BYTES,
        "effective_allowed_nodes": [1],
    }
    process = subprocess.Popen(
        [sys.executable, "-c", group_leader_code(LEAF_CODE), str(output_dir)],
        start_new_session=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    original_calls = []
    ownership_proof = None

    def stopped(owned):
        original_calls.append(owned.pid)
        return original_stop(owned)

    try:
        ownership_proof = TEARDOWN.capture_owned_identity(process)
        deadline = time.monotonic() + 12
        ready_path = output_dir / "owned-ready.json"
        while not ready_path.exists():
            assert (
                process.poll() is None
            ), "Owned CPU group leader exited before readiness"
            assert time.monotonic() <= deadline, "Owned CPU group readiness timeout"
            time.sleep(0.01)
        ready = json.loads(ready_path.read_text())
        assert (
            ready["leader_pid"] == process.pid
            and ready["total_explicit_allocation_bytes"] == 64 << 20
        )
        before = TEARDOWN.observe_owned_group(process.pid)
        expected = {process.pid, ready["leaf_pid"]}
        assert (
            before["proc_census_complete"] is True
            and {row["pid"] for row in before["members"]} == expected
        )
        for row in before["members"]:
            assert row["pgid"] == os.getpgid(row["pid"]) == process.pid
            assert row["session_id"] == os.getsid(row["pid"]) == process.pid
            assert (
                row["starttime_clock_ticks"] > 0
                and row["state"] != "Z"
                and "(cpu)" in row["comm"]
            )
            raw_status = bytes.fromhex(row["raw_status_hex"]).decode()
            assert re.search(
                r"^Pid:\s*" + str(row["pid"]) + r"\s*$", raw_status, re.MULTILINE
            )
            rss = re.search(r"^VmRSS:\s*(\d+) kB", raw_status, re.MULTILINE)
            assert rss is not None and int(rss.group(1)) >= CHILD_BYTES // 1024
            assert TEARDOWN.parse_proc_stat(row["pid"], row["raw_stat"]) == {
                key: row[key]
                for key in (
                    "pid",
                    "state",
                    "ppid",
                    "pgid",
                    "session_id",
                    "starttime_clock_ticks",
                    "comm",
                    "raw_stat",
                )
            }
        ownership_proof = TEARDOWN.capture_owned_identity(process)
        assert isinstance(ownership_proof, dict)
        with (output_dir / "saved-owned-start-proof044.json").open("x") as stream:
            json.dump(ownership_proof, stream, indent=2)
            stream.write("\n")
        after_leader_exit = None
        if leader_exited:
            (output_dir / "exit-leader").write_text(
                "normal_exit_after_owned_identity_capture\n"
            )
            assert process.wait(timeout=10) == 0
            assert not Path("/proc", str(process.pid), "stat").exists()
            after_leader_exit = TEARDOWN.observe_owned_group(process.pid)
            assert after_leader_exit["proc_census_complete"] is True
            assert {
                row["pid"]
                for row in after_leader_exit["members"]
                if row["state"] != "Z"
            } == {ready["leaf_pid"]}
            assert (
                os.getpgid(ready["leaf_pid"])
                == os.getsid(ready["leaf_pid"])
                == process.pid
            )
            leaf_before = next(
                row for row in before["members"] if row["pid"] == ready["leaf_pid"]
            )
            leaf_after = next(
                row
                for row in after_leader_exit["members"]
                if row["pid"] == ready["leaf_pid"]
            )
            assert (
                leaf_before["starttime_clock_ticks"]
                == leaf_after["starttime_clock_ticks"]
            )
        receipt = output_dir / "owned-teardown043.json"
        returned = TEARDOWN.stop_and_wait_owned(
            stopped,
            process,
            receipt_path=receipt,
            capacity_observer=actual_small_NUMA_capacity,
            capacity_contract=contract,
            gpu_observer=CPU_no_GPU_query_mock,
            timeout_seconds=60.0,
            ownership_proof=ownership_proof,
        )
        result = json.loads(receipt.read_text())
        assert (
            returned is None
            and original_calls == [process.pid]
            and process.poll() is not None
        )
        assert (
            result["status"] == "passed_owned_teardown"
            and result["original_stop_called"] is True
        )
        assert (
            result["new_kill_signals_sent_by_helper"] is False
            and result["nonowned_processes_signalled_by_helper"] is False
        )
        assert (
            result["budget_changed"] is False and result["drop_cache_called"] is False
        )
        assert result["terminal_observation"]["non_zombie_owned_pids"] == []
        assert result["terminal_observation"]["GPU"]["actual_GPU_query"] is False
        assert (
            result["terminal_observation"]["NUMA_capacity"]["status"]
            == "passed_preflight"
        )
        after = TEARDOWN.observe_owned_group(process.pid)
        assert after["proc_census_complete"] is True and all(
            row["state"] == "Z" for row in after["members"]
        )
        summary = {
            "kind": "source017_owned_teardown043_real_proc_small_CPU_smoke044",
            "status": "passed_CPU_only_real_proc_small_group",
            "actual_proc_PID_PGID_starttime_status_verified": True,
            "real_owned_two_process_group_before": before,
            "leader_exited_before_original_stop": leader_exited,
            "real_leaf_survival_after_leader_exit": after_leader_exit,
            "real_owned_group_after": after,
            "each_explicit_child_allocation_bytes": CHILD_BYTES,
            "total_explicit_child_allocation_bytes": 2 * CHILD_BYTES,
            "small_NUMA_minimum_required_bytes": MINIMUM_REQUIRED_BYTES,
            "maximum_observation_timeout_seconds": 60,
            "original_stop_file": {"path": str(original_path), "sha256": COMMON_SHA},
            "original_stop_calls": original_calls,
            "original_stop_return_preserved": True,
            "owned_teardown_receipt": str(receipt),
            "actual_GPU_query_proven": False,
            "GPU_execution": False,
            "model_execution": False,
            "real_model_RAM_gate_proven": False,
            "scope": "Real Linux /proc/PGID/starttime/parenthesis-comm and unchanged native stop_server over two32MiB CPU children. Actual small128MiB node1 MemFree gate; GPU query is an explicit CPU mock. No Qwen/GPU/NUMA0 large-model/P2P/performance proof.",
        }
        with (output_dir / "real-proc-smoke044.json").open("x") as stream:
            json.dump(summary, stream, indent=2)
            stream.write("\n")
        return summary
    finally:
        current = TEARDOWN.observe_owned_group(process.pid)
        active = [row for row in current["members"] if row["state"] != "Z"]
        if active and cleanup_identity_matches(process, ownership_proof, current):
            original_stop(process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--leader-exited", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            run_smoke(args.source, args.output_dir, leader_exited=args.leader_exited)
        )
    )


if __name__ == "__main__":
    main()
