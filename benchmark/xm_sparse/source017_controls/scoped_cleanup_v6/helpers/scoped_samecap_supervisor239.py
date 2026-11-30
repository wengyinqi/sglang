"""One fresh exact-root-authorized campaign; no automatic retry or acceptance."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time

ROOT = Path("/home/user/Workspace/mpu/xm-sparse-qwen-20261127-001")
BASE = ROOT / "results/scoped-samecap227-R14-prepare228-001"
PLAN = BASE / "extension231/scoped-cleanup-control-plan230.json"
TEMPLATE = BASE / "extension231/fresh-root-authorization-template230.json"
AUTH = ROOT / "tools/source017-R14-scoped-samecap227-root-authorization001.json"
STEM = "scoped-samecap227-R14-execution239-001"
IMAGE = "sha256:2e5dc318b02a18a16579bb6a9a25119db101108603bbe9a4074ac6e0b6090425"


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def identity(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def host(path):
    require(path.startswith("/results/"), "Only explicit results namespace allowed")
    return ROOT / path[len("/results/"):]


def verify(row):
    actual = identity(host(row["path"]))
    require(all(actual[key] == row[key] for key in ("bytes", "sha256")), "Exact registered source changed: " + row["path"])
    return actual


def query(argv, timeout=5.0):
    try:
        process = subprocess.run(argv, text=True, capture_output=True, timeout=timeout)
        return {"argv": argv, "returncode": process.returncode, "stdout": process.stdout, "stderr": process.stderr, "timeout_seconds": timeout}
    except BaseException as error:
        return {"argv": argv, "returncode": -1, "stdout": "", "stderr": type(error).__name__ + ": " + str(error), "timeout_seconds": timeout, "query_exception_preserved": True}


def fingerprint(folder, suffixes):
    source = ROOT / "source-017"
    paths = [path for path in (source / folder).rglob("*") if path.is_file() and path.suffix in suffixes]
    digest = hashlib.sha256()
    for path in sorted(paths, key=lambda item: item.relative_to(source).as_posix()):
        digest.update(path.relative_to(source).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"files": len(paths), "sha256": digest.hexdigest()}


def write_new(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def proc_identity(pid):
    directory = Path("/proc") / str(pid)
    try:
        raw_stat = (directory / "stat").read_text()
        tail = raw_stat.rpartition(") ")[2].split()
        raw_cmdline = (directory / "cmdline").read_bytes()
        require(len(tail) >= 20, "Actual host process stat incomplete")
        return {"pid": pid, "state": tail[0], "ppid": int(tail[1]), "pgid": int(tail[2]), "session_id": int(tail[3]), "starttime_clock_ticks": int(tail[19]), "raw_stat": raw_stat, "raw_cmdline_hex": raw_cmdline.hex(), "raw_cmdline_sha256": hashlib.sha256(raw_cmdline).hexdigest(), "observed_cmdline_tokens": [item.decode("utf-8", errors="replace") for item in raw_cmdline.split(b"\0") if item], "observed_monotonic": time.monotonic()}
    except FileNotFoundError:
        return {"pid": pid, "absent": True, "observed_monotonic": time.monotonic()}


def launch_exact(argv, *, cwd, stream):
    process = subprocess.Popen(argv, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT)
    require(process.args == argv, "Popen actual args differ from frozen argv")
    observed = proc_identity(process.pid)
    require(observed.get("starttime_clock_ticks", 0) > 0, "Missing initial actual host PID/starttime proof")
    tokens = observed["observed_cmdline_tokens"]
    if tokens and Path(tokens[0]).name == "env" and tokens[1:] == argv[1:]:
        phase = "observed_exact_env_stage"
    elif tokens and Path(tokens[0]).name == "bash" and tokens[1:] == argv[4:]:
        phase = "observed_bash_exec_stage_of_frozen_env_launcher"
    elif observed["state"] == "Z" and not tokens:
        phase = "already_exited_owned_launcher_zombie"
    else:
        phase = "observed_exec_stage_requires_raw_proc_review"
    return process, {"pid": process.pid, "args": list(process.args), "parent_supervisor_pid": os.getpid(), "initial_proc": observed, "initial_launcher_stage": phase, "launcher_transition_scope": "env execs frozen bash run_h800.sh in the same PID/starttime; the shell forks its docker command. Raw process cmdline may legitimately differ from Popen.args after exec; original argv is not claimed as raw proc content."}


def wait_with_terminal_proc(process, initial):
    # Peek exit without reaping so terminal zombie stat is actually observable.
    while True:
        waited = os.waitid(os.P_PID, process.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        if waited is not None:
            terminal = proc_identity(process.pid)
            require(terminal.get("starttime_clock_ticks") == initial["starttime_clock_ticks"] and terminal.get("state") == "Z", "Terminal host PID/starttime changed before reaping")
            returned = process.wait()
            return returned, {"waitid_before_reaping": {"pid": waited.si_pid, "code": waited.si_code, "status": waited.si_status}, "terminal_proc_before_reaping": terminal, "Popen_returncode": returned, "post_wait_proc": proc_identity(process.pid)}
        time.sleep(0.1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--authorization-sha256", required=True)
    parser.add_argument("--authorization-bytes", required=True, type=int)
    args = parser.parse_args()
    require(identity(PLAN)["bytes"] == 65678 and identity(PLAN)["sha256"] == "ab6a56c90397906cb85fab3cedf73b121c87e02128cc7a042b281437c4e6ebca", "Exact CPUprepared scoped230 plan changed")
    require(identity(TEMPLATE)["sha256"] == "d898f155a5ef921b2022301738525f9e9ec28ea02a15a063b46db081ee7690f3", "Concrete authorization template changed")
    authorization = identity(AUTH)
    require(authorization["bytes"] == args.authorization_bytes and authorization["sha256"] == args.authorization_sha256, "Exact root-issued authorization bytes changed")
    plan, auth, template = read(PLAN), read(AUTH), read(TEMPLATE)
    require(all(auth.get(key) == value for key, value in template.items()), "Root authorization differs from complete scoped230 template")
    require(auth.get("scoped_supervisor239") == identity(Path(__file__)), "Root must bind this exact fresh supervisor239 source")
    require("wrapper_Linux_CPU234" in auth and "wrapper_D_custody238" in auth and "independent_scoped_prelaunch_review" in auth, "Fresh227 LinuxCPU and independent218/219 prelaunch prerequisites required")
    for key in ("wrapper_Linux_CPU234", "wrapper_D_custody238", "independent_scoped_prelaunch_review"):
        verify(auth[key])
    cpu = read(host(auth["wrapper_Linux_CPU234"]["path"]))
    require(cpu["returncode"] == 0 and cpu["GPU_execution"] is False and cpu["model_execution"] is False, "WrapperCPU234 original evidence not passed CPU only")
    require(plan["status"] == "prepared_pending_fresh_exact_root_GPU_authorization" and len(plan["points"]) == 9 and plan["GPU_execution"] is False, "Only fresh CPUprepared controlled9 scope")
    for row in plan["cleanup_dependencies"].values():
        verify(row)
    for key in ("native_plan", "native_runner190", "native_contract191", "executing_wrapper227"):
        verify(plan[key])
    for row in plan["native_import_closure"].values():
        verify(row)
    argv = plan["exact_external_argv"]
    require(hashlib.sha256(json.dumps(argv, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest() == plan["exact_external_argv_sha256"] == "ee859184d52ac85c816cca141c443d3c6f5fc2365863a4fdee393dfb5bf2a6e8", "Exact external argv changed")
    require(auth["exact_external_argv"] == argv and auth["stop_on_failure"] is True and auth["accept_without_final_independent_raw_review"] is False, "Only root-approved stop-on-first-failure execution")
    launcher = identity(Path(argv[4]))
    require(launcher["bytes"] == 2920 and launcher["sha256"] == "c1299d0c10b57342c20e855663d9abfcb33ee82e87ef279482fbe67810ff8620", "Frozen source017 shell launcher bytes changed")
    for point in plan["points"]:
        require(sorted(path.name for path in host(point["stage_identity"]["path"]).parent.iterdir()) == ["stage.json"], "Fresh9 stage-only point destinations required")
    output, logpath = ROOT / (STEM + ".json"), ROOT / (STEM + ".log")
    require(not output.exists() and not logpath.exists(), "Fresh239 outer output required; never retry")
    gpu = query(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"])
    docker = query(["docker", "ps", "--format", "{{.ID}} {{.Names}}"])
    require(gpu["returncode"] == docker["returncode"] == 0 and not gpu["stdout"].strip() and not docker["stdout"].strip(), "Fresh GPU/active Docker must be empty")
    native = read(host(plan["native_plan"]["path"]))
    core = fingerprint("python/sglang", {".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc"})
    benchmark = fingerprint("benchmark", {".py", ".json"})
    require(core == native["source_core"] and benchmark == native["source_benchmark"], "Exact source before launch changed")
    record = {"kind": "scoped227_rootauthorized_actual_host_supervisor239_v1", "status": "running", "started_UTC": datetime.datetime.now(datetime.timezone.utc).isoformat(), "authorization": authorization, "scoped_plan": identity(PLAN), "exact_argv": argv, "exact_argv_sha256": plan["exact_external_argv_sha256"], "helper": identity(Path(__file__)), "frozen_launcher_before": launcher, "fresh_GPU": gpu, "fresh_docker": docker, "hardware_topology": query(["nvidia-smi", "topo", "-m"]), "GPU_inventory": query(["nvidia-smi", "--query-gpu=index,name,uuid,memory.total,driver_version", "--format=csv,noheader"]), "source_core_before": core, "source_benchmark_before": benchmark, "actual_running_container": None, "inspect_errors": [], "capacity_result": False, "performance_result": False, "MPU_P2P_proof": False, "scope": "One fresh root-exact controlled9 model campaign with external215 cleanup only. No automatic retry, no raw status modification, no acceptance before independent218/219."}
    write_new(output, record)
    stop = threading.Event()
    def observe():
        while not stop.is_set():
            try:
                ids = query(["docker", "ps", "-q"])
                require(ids["returncode"] == 0, "Docker active census failed")
                if ids["stdout"].splitlines():
                    result = query(["docker", "inspect", *ids["stdout"].splitlines()])
                    require(result["returncode"] == 0, "Docker inspect failed")
                    actual = [item for item in json.loads(result["stdout"]) if item["Config"]["Cmd"] == argv[5:] and item["Image"] == IMAGE]
                    if actual:
                        require(len(actual) == 1, "Only one exact227 runtime container allowed")
                        path = ROOT / (STEM + "-actual-running-container.json")
                        write_new(path, actual[0])
                        record["actual_running_container"] = identity(path)
                        return
            except BaseException as error:
                record["inspect_errors"].append(type(error).__name__ + ": " + str(error))
            stop.wait(2.0)
    thread = threading.Thread(target=observe, daemon=True)
    thread.start()
    started, since = time.monotonic(), int(time.time()) - 1
    try:
        with logpath.open("x", encoding="utf-8") as stream:
            process, popen = launch_exact(argv, cwd=ROOT / "source-017", stream=stream)
            record["host_Popen"] = popen
            record["actual_external_argv"] = list(process.args)
            initial_path = ROOT / (STEM + "-host-Popen-initial.json")
            write_new(initial_path, popen)
            record["host_Popen_initial_raw"] = identity(initial_path)
            returned, terminal_proc = wait_with_terminal_proc(process, popen["initial_proc"])
            record["host_Popen"].update(terminal_proc)
        record["returncode"] = returned
        nativepath = BASE / "prepared/controlled-samecap-campaign-execution-terminal190.json"
        wrapperpath = BASE / "prepared/scoped-runtime-wrapper227-terminal.json"
        terminal = read(nativepath) if nativepath.is_file() else None
        record.update(native_terminal=identity(nativepath) if terminal else None, native_original_status=terminal["status"] if terminal else None, native_point_count=len(terminal["points"]) if terminal else 0, native_failure=terminal.get("failure") if terminal else None, wrapper_terminal=identity(wrapperpath) if wrapperpath.is_file() else None)
        record["status"] = "completed_scoped227_ninepoint_pending_independent218_review" if returned == 0 and terminal and terminal["status"] == "completed_pending_independent_raw_review" and len(terminal["points"]) == 9 and wrapperpath.is_file() else "failed_scoped227_campaign_preserved"
    except BaseException as error:
        record.update(status="failed_scoped239_outer_preserved", supervisor_exception=type(error).__name__ + ": " + str(error))
        raise
    finally:
        stop.set()
        thread.join(timeout=5.0)
        record.update(ended_UTC=datetime.datetime.now(datetime.timezone.utc).isoformat(), elapsed_seconds=time.monotonic() - started, log=identity(logpath) if logpath.is_file() else None, terminal_GPU=query(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"]), terminal_docker=query(["docker", "ps", "--format", "{{.ID}} {{.Names}}"]), source_core_after=fingerprint("python/sglang", {".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc"}), source_benchmark_after=fingerprint("benchmark", {".py", ".json"}))
        record["frozen_launcher_after"] = identity(Path(argv[4]))
        if record["source_core_after"] != core or record["source_benchmark_after"] != benchmark or record["frozen_launcher_after"] != launcher:
            record["status"] = "failed_scoped239_source_changed_preserved"
        if any(record[key]["returncode"] != 0 or record[key]["stdout"].strip() for key in ("terminal_GPU", "terminal_docker")):
            record["status"] = "failed_scoped239_terminal_resource_gate_preserved"
        if record["actual_running_container"]:
            container_id = read(Path(record["actual_running_container"]["path"]))["Id"]
            inspected = query(["docker", "inspect", container_id])
            record["terminal_container_inspect_query"] = inspected
            if inspected["returncode"] == 0:
                terminal_objects = json.loads(inspected["stdout"])
                require(len(terminal_objects) == 1 and terminal_objects[0]["Id"] == container_id and terminal_objects[0]["Image"] == IMAGE, "Terminal inspect owned identity changed")
                record["actual_terminal_container"] = terminal_objects[0]
            else:
                record["actual_terminal_container"] = None
                record["terminal_container_scope"] = "Frozen launcher uses --rm; exact owned ID's actual gone-query plus die/destroy events prove exit/removal, not an invented terminal inspect object."
        eventsargv = ["docker", "events", "--since", str(since), "--until", str(int(time.time()) + 1), "--filter", "type=container"]
        if record["actual_running_container"]:
            eventsargv += ["--filter", "container=" + read(Path(record["actual_running_container"]["path"]))["Id"]]
        eventsargv += ["--format", "{{json .}}"]
        events = query(eventsargv, timeout=10.0)
        eventpath = ROOT / (STEM + "-docker-events.ndjson")
        eventpath.write_bytes(events["stdout"].encode())
        record["Docker_events"] = {key: value for key, value in events.items() if key != "stdout"}
        record["Docker_events"]["raw_stdout"] = identity(eventpath)
        with output.open("w", encoding="utf-8") as stream:
            json.dump(record, stream, indent=2, allow_nan=False)
            stream.write("\n")
        print(json.dumps({"status": record["status"], "receipt": identity(output), "returncode": record.get("returncode"), "native_point_count": record.get("native_point_count")}))


if __name__ == "__main__":
    main()
