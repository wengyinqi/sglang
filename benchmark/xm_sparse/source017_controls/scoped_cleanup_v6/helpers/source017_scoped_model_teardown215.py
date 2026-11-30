"""Observe owned-PGID teardown after the unchanged native stop_server.

Only the caller's original stop function sends signals. This helper observes
the owned process group, GPU query and the caller's frozen NUMA budget for at
most 60 seconds after original stop returns. Every observation is fsynced.
"""

import errno
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import scoped_model_cache_reclaimer214 as CACHE214

MAX_TEARDOWN_SECONDS = 60.0
POLL_SECONDS = 0.25


def require(value, message):
    if not value:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def parse_proc_stat(pid, raw):
    require(
        type(pid) is int and pid > 0 and raw.startswith(str(pid) + " ("),
        "Invalid proc stat PID/prefix",
    )
    prefix, separator, tail = raw.rpartition(") ")
    fields = tail.split()
    require(
        separator and len(fields) >= 20 and len(fields[0]) == 1, "Incomplete proc stat"
    )
    record = {
        "pid": pid,
        "state": fields[0],
        "ppid": int(fields[1]),
        "pgid": int(fields[2]),
        "session_id": int(fields[3]),
        "starttime_clock_ticks": int(fields[19]),
        "comm": prefix[len(str(pid)) + 2 :],
        "raw_stat": raw,
    }
    require(
        record["pgid"] >= 0
        and record["session_id"] >= 0
        and record["ppid"] >= 0
        and record["starttime_clock_ticks"] >= 0,
        "Invalid proc stat ownership/accounting",
    )
    return record


def observe_owned_group(pgid, proc_root=Path("/proc")):
    require(type(pgid) is int and pgid > 1, "Owned positive PGID required")
    members = []
    errors = []
    for directory in proc_root.iterdir():
        if not directory.name.isdecimal():
            continue
        pid = int(directory.name)
        try:
            record = parse_proc_stat(pid, (directory / "stat").read_text())
        except OSError as error:
            if error.errno in (errno.ENOENT, errno.ESRCH):
                continue
            errors.append(
                {
                    "pid": pid,
                    "operation": "stat",
                    "errno": error.errno,
                    "error": str(error),
                }
            )
            continue
        if record["pgid"] != pgid:
            continue
        for name in ("status", "cmdline", "cgroup"):
            try:
                raw = (directory / name).read_bytes()
                record["raw_" + name + "_hex"] = raw.hex()
                record["raw_" + name + "_sha256"] = hashlib.sha256(raw).hexdigest()
            except OSError as error:
                record[name + "_read_error"] = {
                    "errno": error.errno,
                    "error": str(error),
                    "vanished_after_stat": error.errno in (errno.ENOENT, errno.ESRCH),
                }
                if error.errno not in (errno.ENOENT, errno.ESRCH):
                    errors.append(
                        {
                            "pid": pid,
                            "operation": name,
                            "errno": error.errno,
                            "error": str(error),
                        }
                    )
        members.append(record)
    return {
        "pgid": pgid,
        "members": sorted(members, key=lambda r: r["pid"]),
        "proc_census_complete": not errors,
        "proc_read_errors": errors,
        "scope": "All /proc numeric entries whose observed stat pgrp equals the owned PGID; exact stat/starttime and status/cmdline/cgroup bytes retained. Disappearing entries are recorded or omitted as exited; permission/read errors fail closed.",
    }


def observe_gpu(timeout_seconds=5.0):
    argv = [
        "nvidia-smi",
        "--query-compute-apps=pid,process_name",
        "--format=csv,noheader",
    ]
    result = subprocess.run(argv, text=True, capture_output=True, timeout=timeout_seconds)
    return {
        "kind": "actual_readonly_GPU_compute_process_query",
        "argv": argv,
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
        "processes": result.stdout.splitlines(),
    }


def observe_process_identity(pid, proc_root=Path("/proc")):
    """Observe a leader PID independently of pgrp, so PID reuse cannot hide."""
    try:
        return parse_proc_stat(pid, (proc_root / str(pid) / "stat").read_text())
    except OSError as error:
        if error.errno in (errno.ENOENT, errno.ESRCH):
            return None
        raise


def capture_owned_identity(
    process, *, group_observer=observe_owned_group, getpgid=None, clock=time.monotonic
):
    """Freeze the live Popen/PID/PGID/starttime identity immediately at start."""
    require(
        type(process.pid) is int and process.pid > 1, "Owned subprocess PID required"
    )
    getpgid = getpgid or getattr(os, "getpgid", None)
    require(
        callable(getpgid), "A Linux getpgid observer or explicit CPU mock is required"
    )
    pgid = getpgid(process.pid)
    require(
        pgid == process.pid,
        "The owned subprocess must be its own PGID leader at capture",
    )
    group = group_observer(pgid)
    require(
        group.get("pgid") == pgid
        and group.get("proc_census_complete") is True
        and isinstance(group.get("members"), list),
        "Owned capture /proc census incomplete",
    )
    leaders = [r for r in group["members"] if r.get("pid") == process.pid]
    require(len(leaders) == 1, "Missing exact live owned leader at capture")
    leader = leaders[0]
    require(
        type(leader.get("starttime_clock_ticks")) is int
        and leader["starttime_clock_ticks"] > 0
        and type(leader.get("session_id")) is int
        and leader["session_id"] > 0
        and leader.get("state") != "Z",
        "Invalid live owned leader capture identity",
    )
    require(
        all(
            type(r.get("pid")) is int
            and r["pid"] > 1
            and r.get("pgid") == pgid
            and r.get("session_id") == leader["session_id"]
            and type(r.get("starttime_clock_ticks")) is int
            and r["starttime_clock_ticks"] >= leader["starttime_clock_ticks"]
            for r in group["members"]
        )
        and len({r["pid"] for r in group["members"]}) == len(group["members"]),
        "Invalid captured owned group identity",
    )
    proof = {
        "kind": "start_time_live_owned_Popen_PGID_identity043",
        "owned_pid": process.pid,
        "owned_pgid": pgid,
        "owned_session_id": leader["session_id"],
        "owned_leader_starttime_clock_ticks": leader["starttime_clock_ticks"],
        "python_process_object_id": id(process),
        "captured_monotonic_seconds": clock(),
        "owned_group_at_start": group,
    }
    return {**proof, "identity_sha256": digest(proof)}


def stop_and_wait_owned(
    original_stop,
    process,
    *,
    receipt_path,
    capacity_observer,
    capacity_contract,
    group_observer=observe_owned_group,
    gpu_observer=observe_gpu,
    ownership_proof=None,
    process_observer=observe_process_identity,
    getpgid=None,
    clock=time.monotonic,
    sleeper=time.sleep,
    timeout_seconds=MAX_TEARDOWN_SECONDS,
    cache_binding_path=None,
    cache_reclaimer=CACHE214.reclaim
):
    require(
        type(timeout_seconds) in (int, float)
        and 0 < timeout_seconds <= MAX_TEARDOWN_SECONDS,
        "Teardown gate cannot exceed 60 seconds",
    )
    require(
        type(process.pid) is int and process.pid > 1, "Owned subprocess PID required"
    )
    getpgid = getpgid or getattr(os, "getpgid", None)
    require(
        callable(getpgid), "A Linux getpgid observer or explicit CPU mock is required"
    )
    require(
        isinstance(capacity_contract, dict)
        and type(capacity_contract.get("minimum_required_bytes")) is int
        and capacity_contract["minimum_required_bytes"] > 0
        and isinstance(capacity_contract.get("effective_allowed_nodes"), list)
        and capacity_contract["effective_allowed_nodes"]
        and all(
            type(node) is int and node >= 0
            for node in capacity_contract["effective_allowed_nodes"]
        ),
        "Frozen positive NUMA capacity contract required",
    )
    receipt_path = Path(receipt_path)
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    poll_path = receipt_path.with_suffix(".ndjson")
    require(
        not receipt_path.exists() and not poll_path.exists(),
        "Fresh teardown receipt/log required",
    )
    contract_sha = digest(capacity_contract)
    report = {
        "kind": "bounded_owned_PGID_scoped_model_cache_teardown215",
        "cache_binding_path": str(cache_binding_path) if cache_binding_path is not None else None,
        "scoped_advice_attempted": False,
        "status": "failed_teardown",
        "owned_pid": process.pid,
        "owned_pgid": None,
        "timeout_seconds": timeout_seconds,
        "maximum_allowed_seconds": MAX_TEARDOWN_SECONDS,
        "poll_interval_seconds": POLL_SECONDS,
        "frozen_capacity_contract": capacity_contract,
        "capacity_contract_sha256": contract_sha,
        "original_stop_called": False,
        "new_kill_signals_sent_by_helper": False,
        "nonowned_processes_signalled_by_helper": False,
        "drop_cache_called": False,
        "budget_changed": False,
        "observations": 0,
        "scope": "Owned PGID/non-zombie exit, actual GPU query and unchanged caller NUMA budget gate only; no model/numeric/performance/P2P conclusion.",
    }
    original_result = None
    started = clock()
    leader_start = None
    pgid = None
    ownership_verified = False
    session = None
    known_members = {}
    deadline = None
    with poll_path.open("x", encoding="utf-8") as log:

        def observe(phase):
            nonlocal ownership_verified
            item = {
                "phase": phase,
                "observed_monotonic_seconds": clock(),
                "capacity_contract_sha256": contract_sha,
            }
            try:
                require(
                    digest(capacity_contract) == contract_sha,
                    "Frozen capacity contract was mutated",
                )
                if ownership_proof is not None:
                    proof_now = {
                        k: v
                        for k, v in ownership_proof.items()
                        if k != "identity_sha256"
                    }
                    if ownership_proof.get("identity_sha256") != digest(proof_now):
                        ownership_verified = False
                        raise ValueError(
                            "Frozen ownership proof was mutated during teardown"
                        )
                group = group_observer(pgid)
                item["owned_group"] = group
                require(
                    group.get("pgid") == pgid
                    and group.get("proc_census_complete") is True
                    and isinstance(group.get("members"), list),
                    "Owned /proc census incomplete",
                )
                require(
                    all(
                        type(r.get("pid")) is int
                        and r.get("pgid") == pgid
                        and isinstance(r.get("state"), str)
                        and type(r.get("starttime_clock_ticks")) is int
                        and r["starttime_clock_ticks"] > 0
                        for r in group["members"]
                    ),
                    "Malformed owned PGID members",
                )
                current_leaders = [
                    r for r in group["members"] if r["pid"] == process.pid
                ]
                if leader_start is not None and current_leaders:
                    if not all(
                        r.get("starttime_clock_ticks") == leader_start
                        for r in current_leaders
                    ):
                        ownership_verified = False
                        raise ValueError("Owned leader PID/starttime was reused")
                if ownership_proof is not None:
                    independent_leader = process_observer(process.pid)
                    item["independent_leader_PID_identity"] = independent_leader
                    identities_ok = (
                        independent_leader is None
                        or independent_leader.get("pid") == process.pid
                        and independent_leader.get("pgid") == pgid
                        and independent_leader.get("session_id") == session
                        and independent_leader.get("starttime_clock_ticks")
                        == leader_start
                    )
                    identities_ok = identities_ok and all(
                        r.get("session_id") == session
                        and r["starttime_clock_ticks"] >= leader_start
                        and (
                            r["pid"] not in known_members
                            or r["starttime_clock_ticks"] == known_members[r["pid"]]
                        )
                        for r in group["members"]
                    )
                    if not identities_ok:
                        ownership_verified = False
                        raise ValueError(
                            "Frozen owned PID/PGID/session/starttime or known member identity was reused/mismatched"
                        )
                    known_members.update(
                        {r["pid"]: r["starttime_clock_ticks"] for r in group["members"]}
                    )
                item["non_zombie_owned_pids"] = [
                    r["pid"] for r in group["members"] if r["state"] != "Z"
                ]
                capacity = capacity_observer()
                item["NUMA_capacity"] = capacity
                require(
                    type(capacity.get("minimum_required_bytes")) is int
                    and capacity["minimum_required_bytes"]
                    == capacity_contract["minimum_required_bytes"]
                    and digest(capacity.get("effective_allowed_nodes"))
                    == digest(capacity_contract["effective_allowed_nodes"])
                    and capacity.get("status")
                    in ("passed_preflight", "failed_preflight"),
                    "NUMA observation changed the frozen budget/placement contract",
                )
                if gpu_observer is observe_gpu:
                    remaining = 5.0 if deadline is None else deadline - clock()
                    require(remaining > 0, 'Owned GPU query would begin after original60 deadline')
                    gpu = observe_gpu(timeout_seconds=min(5.0, remaining))
                else:
                    gpu = gpu_observer()
                item["GPU"] = gpu
                require(
                    gpu.get("returncode") == 0
                    and isinstance(gpu.get("processes"), list),
                    "GPU idle query failed",
                )
                require(
                    digest(capacity_contract) == contract_sha,
                    "Frozen capacity contract was mutated during observation",
                )
                if ownership_proof is not None and ownership_proof.get(
                    "identity_sha256"
                ) != digest(
                    {k: v for k, v in ownership_proof.items() if k != "identity_sha256"}
                ):
                    ownership_verified = False
                    raise ValueError(
                        "Frozen ownership proof was mutated during teardown observation"
                    )
            except BaseException as error:
                item["observation_error"] = type(error).__name__ + ": " + str(error)
                raise
            finally:
                log.write(json.dumps(item, allow_nan=False) + "\n")
                log.flush()
                os.fsync(log.fileno())
                report["observations"] += 1
            return item

        try:
            if ownership_proof is not None:
                require(
                    isinstance(ownership_proof, dict),
                    "Start-time ownership proof must be a dictionary",
                )
                proof = {
                    k: v for k, v in ownership_proof.items() if k != "identity_sha256"
                }
                require(
                    ownership_proof.get("identity_sha256") == digest(proof)
                    and proof.get("kind")
                    == "start_time_live_owned_Popen_PGID_identity043"
                    and proof.get("owned_pid") == process.pid
                    and proof.get("owned_pgid") == process.pid
                    and proof.get("python_process_object_id") == id(process),
                    "Frozen Popen/PID/PGID ownership proof changed or mismatched",
                )
                pgid = proof["owned_pgid"]
                leader_start = proof["owned_leader_starttime_clock_ticks"]
                session = proof["owned_session_id"]
                require(
                    type(leader_start) is int
                    and leader_start > 0
                    and type(session) is int
                    and session > 0,
                    "Frozen owned starttime/session invalid",
                )
                known_members = {
                    r["pid"]: r["starttime_clock_ticks"]
                    for r in proof["owned_group_at_start"]["members"]
                }
                report["start_time_ownership_proof"] = ownership_proof
                independent_leader = process_observer(process.pid)
                require(
                    independent_leader is None
                    or independent_leader.get("pid") == process.pid
                    and independent_leader.get("pgid") == pgid
                    and independent_leader.get("session_id") == session
                    and independent_leader.get("starttime_clock_ticks") == leader_start,
                    "Frozen owned leader PID/PGID/session/starttime was reused/mismatched",
                )
                try:
                    current_pgid = getpgid(process.pid)
                except ProcessLookupError:
                    current_pgid = None
                require(
                    current_pgid in (None, pgid),
                    "Frozen owned leader PGID was reused/mismatched",
                )
                report["leader_absent_at_teardown"] = independent_leader is None
            else:
                pgid = getpgid(process.pid)
                require(
                    pgid == process.pid,
                    "The owned subprocess must be its own PGID leader before original stop",
                )
            report["owned_pgid"] = pgid
            ownership_verified = True
            before = observe("before_unchanged_original_stop")
            leaders = [
                r for r in before["owned_group"]["members"] if r["pid"] == process.pid
            ]
            if ownership_proof is None:
                require(
                    len(leaders) == 1
                    and type(leaders[0].get("starttime_clock_ticks")) is int
                    and leaders[0]["starttime_clock_ticks"] > 0,
                    "Missing exact owned leader proc/starttime identity",
                )
                leader_start = leaders[0]["starttime_clock_ticks"]
            report["owned_leader_starttime_clock_ticks"] = leader_start
            report["original_stop_called"] = True
            original_result = original_stop(process)
            report["original_stop_return_repr"] = repr(original_result)
            after_original = clock()
            report["original_stop_elapsed_seconds"] = after_original - started
            deadline = after_original + timeout_seconds
            report['after_original_stop_monotonic'] = after_original
            report['deadline_monotonic'] = deadline
            while True:
                item = observe("after_unchanged_original_stop")
                if clock() > deadline:
                    report.update(
                        terminal_observation=item,
                        teardown_wait_seconds=clock() - after_original,
                    )
                    raise ValueError(
                        "Owned teardown observation exceeded its 60-second maximum; no late success is accepted"
                    )
                if (cache_binding_path is not None and not report['scoped_advice_attempted']
                    and not item['non_zombie_owned_pids'] and not item['GPU']['processes']):
                    report['scoped_advice_attempted'] = True
                    report['NUMA_before_scoped_advice'] = item['NUMA_capacity']
                    report['scoped_advice'] = cache_reclaimer(cache_binding_path, receipt_path.with_name(receipt_path.stem + '-model-advice214'), deadline=deadline, owned_observation=item, clock=clock)
                    continue
                if (
                    not item["non_zombie_owned_pids"]
                    and not item["GPU"]["processes"]
                    and item["NUMA_capacity"]["status"] == "passed_preflight"
                ):
                    report.update(
                        status="passed_owned_teardown",
                        terminal_observation=item,
                        teardown_wait_seconds=clock() - after_original,
                    )
                    break
                if clock() >= deadline:
                    report.update(
                        terminal_observation=item,
                        teardown_wait_seconds=clock() - after_original,
                    )
                    raise ValueError(
                        "Owned teardown did not meet non-zombie exit/GPUempty/unchanged NUMA budget within its 60-second maximum"
                    )
                sleeper(min(POLL_SECONDS, max(0, deadline - clock())))
        except BaseException as error:
            report["failure"] = type(error).__name__ + ": " + str(error)
            if ownership_verified and not report["original_stop_called"]:
                report["cleanup_original_stop_after_observer_failure"] = True
                report["original_stop_called"] = True
                try:
                    original_result = original_stop(process)
                    report["cleanup_original_stop_return_repr"] = repr(original_result)
                except BaseException as cleanup_error:
                    report["cleanup_original_stop_error"] = (
                        type(cleanup_error).__name__ + ": " + str(cleanup_error)
                    )
            log.write(
                json.dumps(
                    {
                        "phase": "terminal_failure",
                        "failure": report["failure"],
                        "observed_monotonic_seconds": clock(),
                    },
                    allow_nan=False,
                )
                + "\n"
            )
            log.flush()
            os.fsync(log.fileno())
            raise
        finally:
            report["elapsed_seconds"] = clock() - started
            report["poll_log"] = {
                "path": str(poll_path),
                "bytes": poll_path.stat().st_size,
                "sha256": hashlib.sha256(poll_path.read_bytes()).hexdigest(),
            }
            with receipt_path.open("x", encoding="utf-8") as result:
                json.dump(report, result, indent=2, allow_nan=False)
                result.write("\n")
                result.flush()
                os.fsync(result.fileno())
    return original_result
