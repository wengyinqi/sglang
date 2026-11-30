"""Successor244 corrects218 Python sys.argv versus process argv semantics.

Strict fresh-nine controlled replay plus independently replayed214/215 cleanup.

All140 numerical/Graph/staging/source/budget/completion code is reused in an
isolated function-global environment; neither140 nor141 is modified. The owned
checker below reads actual215 proc/NUMA/deadline and the complete advice chain.
Keeping the manifest v3 kind does not allow an old review through this module.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import re
import stat
import types
import xml.etree.ElementTree as ET
import source017_native_metadata_pressure_review140 as ORIGINAL

RAW = ORIGINAL.RAW
require = ORIGINAL.require
HERE = Path(__file__).resolve().parent
WORKER_SHA = "fe110bf0c1c5fcb9e58ab7b40b2c842fc498159195916170444791ac082ebcf9"
ADAPTER_SHA = "5f941ea8ff57a38acf4b9cdc32bf75dc55fdc7cd519800f0867b288e30e3eab8"
FREEZE_SHA = "31ff6fbb0752d9cda59e7c520afecc6150399b0f393a34dcf5380b11fa2047b8"
CPU_SHA = "abcaea855437c0d6cf8fc9e555a0b38fc8a45716edfabc9206192f927fdff6f4"
CLEANUP_LOGICAL = {
    "adapter215":"cleanup_adapter215", "worker214":"cleanup_worker214",
    "model_manifest":"cleanup_model_manifest", "model_FD_binding":"cleanup_model_FD_binding",
    "Linux_CPU217":"cleanup_Linux_CPU217", "Linux_CPU_host222":"cleanup_CPU_host218",
    "CPU_freeze220":"cleanup_CPU_freeze216", "D_CPU_custody223":"cleanup_D_custody223",
    "cleanup_only225":"cleanup_only225", "D_cleanup_custody226":"cleanup_D_custody226",
    "original_host_binding224":"cleanup_original_host_binding224", "readonly_probe213":"cleanup_readonly_probe213",
}
CLEANUP_KEYS = set(CLEANUP_LOGICAL)
CLEANUP_SHA = {
    "adapter215":ADAPTER_SHA, "worker214":WORKER_SHA,
    "model_manifest":"e1e2d4c865d8438044f7ee2967232c188adbafcb7c85645f57b116877b9d0f9a",
    "model_FD_binding":"0c9f814c40cc37c60b893f6924a15a52875c8e90cd1526f97157f3b5385b2c73",
    "Linux_CPU217":CPU_SHA, "Linux_CPU_host222":"015742df467976e9bd149cf4fff30a5c38f82d81d4f9934d727483d6fbe2ed07",
    "CPU_freeze220":FREEZE_SHA, "D_CPU_custody223":"06dcc95563be682bf164610cbce7bf3c338db3451ee3e0b2ce1561fb3aeee012",
    "cleanup_only225":"2147cf2c1b5a4452761999e670adb6ffffc0192fa1656bdd5ca1b9648713196c",
    "D_cleanup_custody226":"1479450b2a1d305e68d1936a092e163306474989fda439ff12b7e3f4b286b50b",
    "original_host_binding224":"96945dcf48a41c888d3be0a546d2b43697031c3ecfe72108e1859f52a11e5cf5",
    "readonly_probe213":"ae79fe1831762b19a4125fe6f90fa7ed2434fe2adf452f3ab209b2f1f61c60b1",
}
HOST_MODEL_ROOT = "/home/user/Workspace/mpu/models/Qwen3-30B-A3B-Thinking-2507-144afc2f"
SUPERVISOR239_SHA = "38a157e2d791cd770d77d31a084fd9e6a0175cc11d411afd301c1d4b2331ad65"
LAUNCHER_SHA = "c1299d0c10b57342c20e855663d9abfcb33ee82e87ef279482fbe67810ff8620"
DEPENDENCIES = {**ORIGINAL.DEPENDENCIES, "scoped_cleanup_review_tool":Path(__file__), "scoped_cleanup_request_tool":HERE / "source017_scoped_cleanup_request_builder245.py", "cleanup_adapter215":HERE / "source017_scoped_model_teardown215.py", "cleanup_worker214":HERE / "scoped_model_cache_reclaimer214.py"}
REQUIRED = ORIGINAL.REQUIRED | set(DEPENDENCIES) | set(CLEANUP_LOGICAL.values()) | {"cleanup_advice_result", "cleanup_advice_events", "cleanup_advice_controller", "cleanup_execution_plan230", "cleanup_wrapper227", "cleanup_wrapper_terminal", "cleanup_runtime_entry", "cleanup_actual_host_outer239", "cleanup_native_CPU_prepare228", "cleanup_native_CPU_host229", "cleanup_original_failed190_terminal", "cleanup_original_failed190_outer202"}
MANIFEST_KIND = ORIGINAL.MANIFEST_KIND


def finite(value, label):
    require(type(value) in (int,float) and math.isfinite(value) and value >= 0, "Invalid finite " + label)
    return value


def same_created_terminal_HostConfig(before,after):
    # Docker's recorded create/exit inspect changes only the default nullable
    # OomKillDisable field from false to null; all actual resource fields match.
    if before == after:return True
    return set(before) == set(after) and before.get("OomKillDisable") is False and after.get("OomKillDisable") is None and all(before[k] == after[k] for k in before if k != "OomKillDisable")


def validate_FD_projection(binding, host):
    """Only path spelling may differ from the independently prepared host FD."""
    extras = {"original_host_binding224", "mount_path_adaptation"}
    require(set(binding) == set(host) | extras and host["model_root"] == HOST_MODEL_ROOT and binding["model_root"] == "/models/qwen" and isinstance(binding["mount_path_adaptation"],str) and binding["mount_path_adaptation"], "FD projection added/removed fields or wrong root")
    for key in set(host) - {"files","model_root","source_manifest","worker"}:
        require(binding[key] == host[key], "FD projection changed original field: " + key)
    for key in ("source_manifest","worker"):
        require(set(binding[key]) == set(host[key]) == {"path","bytes","sha256"} and all(binding[key][k] == host[key][k] for k in ("bytes","sha256")) and binding[key]["path"] == host[key]["path"].replace("/home/user/Workspace/mpu/xm-sparse-qwen-20261127-001/","/results/",1), "FD projection source/worker is not exact mount path adaptation")
    require(len(binding["files"]) == len(host["files"]) == 16, "All16 projected FDs required")
    for mounted, original in zip(binding["files"],host["files"]):
        require(set(mounted) == set(original) and PurePosixPath(original["path"]).parent == PurePosixPath(HOST_MODEL_ROOT) and mounted["path"] == "/models/qwen/" + PurePosixPath(original["path"]).name and all(mounted[key] == original[key] for key in original if key != "path"), "FD projection changed order/stat/history or weight path")
    return {"status":"passed_exact_host224_to_readonly_mount230_path_only_projection", "file_count":16, "all_FD_stats_and_historical_SHA_preserved":True}


def require_post_advice_terminal(teardown, qualifying_poll, terminal_poll, controller):
    require(terminal_poll["observed_monotonic_seconds"] > qualifying_poll["observed_monotonic_seconds"] and terminal_poll["observed_monotonic_seconds"] >= controller["ended_monotonic"] and terminal_poll["observed_monotonic_seconds"] <= teardown["deadline_monotonic"], "New independent post-advice GPU/NUMA terminal poll required")


def review_cleanup_setup(reader, external, plan):
    deps = external["cleanup_dependencies"]
    for key,name in CLEANUP_LOGICAL.items():
        RAW.same_artifact(reader,deps[key],name)
        require(reader.record(name)["sha256"] == CLEANUP_SHA[key], "Frozen planned cleanup provenance changed: " + key)
    binding, host = reader.json("cleanup_model_FD_binding"), reader.json("cleanup_original_host_binding224")
    RAW.same_artifact(reader,binding["original_host_binding224"],"cleanup_original_host_binding224")
    projection = validate_FD_projection(binding,host)
    for key,name in (("source_manifest","cleanup_model_manifest"),("worker","cleanup_worker214")):
        RAW.same_artifact(reader,host[key],name)
    setup, d = reader.json("cleanup_only225"), reader.json("cleanup_D_custody226")
    require(setup["kind"] == "independent_frozen_model_file_cleanup_only225_v1" and setup["status"] == "passed_independent_model_file_cleanup_with_unchanged_NUMA_gate" and d["kind"] == "independent_model_cleanup_only225_Dcustody226_v1" and d["status"] == "passed_exact_D_independent_cleanup_only_provenance" and d["original190_failed_unchanged"] is setup["original_failed_status_unchanged"] is True, "Independent225 setup provenance differs")
    require(all(setup[k] is False for k in ("GPU_execution","model_execution","model_payload_read","global_drop_cache_called","model_file_modified","unrelated_file_advised","samecap_numerical_or_performance_acceptance")) and all(d[k] is False for k in ("GPU_execution","model_execution","model_or_performance_acceptance")), "Independent225 improperly promoted or cache policy changed")
    for ref,name in ((d["cleanup225"],"cleanup_only225"),(d["binding224"],"cleanup_original_host_binding224"),(d["original_model_manifest"],"cleanup_model_manifest"),(d["original_failed_outer202"],"cleanup_original_failed190_outer202"),(setup["worker214"],"cleanup_worker214"),(setup["model_FD_binding"],"cleanup_original_host_binding224"),(setup["historical_model_manifest"],"cleanup_model_manifest"),(setup["original_failed_outer202"],"cleanup_original_failed190_outer202")):
        RAW.same_artifact(reader,ref,name)
    for row in d["advice_payloads"]: reader.record(row)
    for key in ("binding","result","events","controller","worker"): reader.record(setup["advice"][key])
    require({(r["bytes"],r["sha256"]) for r in d["advice_payloads"]} == {(setup["advice"][k]["bytes"],setup["advice"][k]["sha256"]) for k in ("result","events","controller")}, "Original225 advice payload inventory differs")
    require(d["explicit_files"] == 16 and d["unchanged_minimum"] == setup["before_NUMA"]["minimum_required_bytes"] == setup["after_NUMA"]["minimum_required_bytes"] == ORIGINAL.C.RAM_contract(14)["minimum_required_bytes"] and setup["after_NUMA"]["status"] == "passed_preflight" and d["elapsed_seconds"] == setup["elapsed_seconds"] <= 60 and setup["ended_monotonic"] <= setup["deadline_monotonic"] == setup["started_monotonic"] + 60, "Independent225 original minimum/deadline differs")
    for key,view in (("before_cache_bytes","before_mincore"),("after_cache_bytes","after_mincore")):
        require(d[key] == setup[view]["global_resident_page_bytes"] == sum(row["mincore"]["resident_page_bytes"] for row in setup[view]["files"]) and len(setup[view]["files"]) == 16 and setup[view]["per_file_NUMA_or_active_attribution_proven"] is False, "Independent225 cache context arithmetic differs")
    require(d["before_NUMA_available"] == setup["before_NUMA"]["effective_available_after_cgroup_bytes"] and d["after_NUMA_available"] == setup["after_NUMA"]["effective_available_after_cgroup_bytes"], "Independent225 NUMA context projection differs")
    old_terminal, old_outer = reader.json("cleanup_original_failed190_terminal"), reader.json("cleanup_original_failed190_outer202")
    require(old_terminal["status"] != "completed_pending_independent_raw_review" and old_terminal.get("failure") and old_outer["status"] != "completed_pending_independent_raw_review", "Original190 failure must remain failed")
    prepare, cpu_host = reader.json("cleanup_native_CPU_prepare228"), reader.json("cleanup_native_CPU_host229")
    require(prepare["kind"] == "source017_controlled_samecap_actual_CPU_prepare199_v1" and prepare["status"] == "passed_actual_CPU_only_controlled9_plan_GPU_held" and prepare["GPU_execution"] is prepare["model_execution"] is prepare["capacity_result"] is prepare["performance_result"] is prepare["NoPD_dynamic_pressure"] is False and prepare["blocked_native_calls"] == [], "Actual native CPUprepare228 differs")
    require(cpu_host["kind"] == "source017_controlled_samecap_actual_CPU_prepare_host200_v1" and cpu_host["status"] == "passed_actualCPU_prepare_GPU_held" and cpu_host["CPU_returncode"] == cpu_host["CPU_exitcode"] == 0 and cpu_host["GPU_execution"] is cpu_host["model_execution"] is cpu_host["pressure_started"] is False and cpu_host["container_removed"] is True and cpu_host["raw_gone_query"]["returncode"] == 1, "Actual native CPUhost229 incomplete")
    for ref,name in ((external["native_CPU_prepare228"],"cleanup_native_CPU_prepare228"),(external["native_CPU_host229"],"cleanup_native_CPU_host229"),(external["original_failed190_native_terminal"],"cleanup_original_failed190_terminal"),(external["original_failed190_outer202"],"cleanup_original_failed190_outer202"),(external["native_contract191"],"controlled_cohort_contract"),(prepare["producer"],"controlled_cohort_runner"),(prepare["contract"],"controlled_cohort_contract"),(prepare["plan"],"plan"),(cpu_host["entry"],"cleanup_native_CPU_prepare228"),(cpu_host["plan"],"plan")):
        RAW.same_artifact(reader,ref,name)
    closure = external["native_import_closure"]
    require(set(closure) == set(plan["controlled_cohort_dependencies"]["tools"]) == set(prepare["files_before"]) == set(prepare["files_after"]) and len(closure) == 21, "Full21 native import closure required")
    for name,ref in closure.items():
        require(all(reader.record(ref)[k] == reader.record(plan["controlled_cohort_dependencies"]["tools"][name])[k] == prepare["files_before"][name][k] == prepare["files_after"][name][k] for k in ("bytes","sha256")), "Native prepare21 closure changed: " + name)
    before,after = [reader.json(cpu_host[k]) for k in ("actual_before_inspect","actual_terminal_inspect")]
    require(before["Id"] == after["Id"] and before["Image"] == after["Image"] == "sha256:2e5dc318b02a18a16579bb6a9a25119db101108603bbe9a4074ac6e0b6090425" and same_created_terminal_HostConfig(before["HostConfig"],after["HostConfig"]) and after["State"]["Running"] is False and after["State"]["OOMKilled"] is False and after["State"]["ExitCode"] == 0, "Actual native prepare container identity differs")
    cfg = before["HostConfig"]
    require(cfg["Runtime"] == "runc" and not cfg["DeviceRequests"] and not cfg["Devices"] and cfg["NetworkMode"] == "none" and cfg["CpusetCpus"] == "32-33" and cfg["CpusetMems"] == "1" and cfg["Memory"] == cfg["MemorySwap"] == 4 << 30 and any(m["Target"] == "/opt/mpu/ci-stage01/source" and m["ReadOnly"] is True for m in cfg["Mounts"]), "Actual native prepare resource/source isolation differs")
    reader.record(cpu_host["log"]); reader.record(cpu_host["helper"])
    return {"status":"passed_independent_frozen12_cleanup_setup_provenance", "FD_projection":projection, "original190_failed_unchanged":True, "independent225_context_only":True, "native_CPU_prepare21_closure":True}


def review_cleanup_CPU(reader):
    cpu, d = reader.json("cleanup_Linux_CPU217"), reader.json("cleanup_D_custody223")
    require(reader.record("cleanup_Linux_CPU217")["sha256"] == CPU_SHA and cpu["kind"] == "actual_isolated_Linux_CPU_scoped_cleanup217_v1" and cpu["status"] == "passed_actual_Linux_CPU_scoped_cleanup" and cpu["returncode"] == 0 and cpu["GPU_execution"] is cpu["model_execution"] is cpu["actual_model_file_advice"] is False, "Frozen cleanup CPU receipt differs")
    require(d["status"] == "passed_exact_D_Linux_CPU_original_artifacts" and d["GPU_execution"] is d["model_execution"] is d["actual_model_file_advice"] is False, "Actual D cleanup custody missing")
    RAW.same_artifact(reader,d["CPU217"],"cleanup_Linux_CPU217")
    RAW.same_artifact(reader,d["host218"],"cleanup_CPU_host218")
    RAW.same_artifact(reader,cpu["input_freeze"],"cleanup_CPU_freeze216")
    require(reader.record("cleanup_CPU_freeze216")["sha256"] == FREEZE_SHA, "Cleanup CPU freeze changed")
    freeze = reader.json("cleanup_CPU_freeze216")
    require(freeze["kind"] == "scoped_model_cleanup215_CPU216_frozen_input_v1" and freeze["GPU_execution"] is freeze["model_execution"] is freeze["actual_model_file_advice"] is False and set(freeze["files"]) == set(cpu["input_files"]) and len(freeze["files"]) == 7, "Complete seven-source cleanup closure required")
    for name, ref in cpu["input_files"].items():
        require(all(reader.record(ref)[k] == freeze["files"][name][k] for k in ("bytes","sha256")), "Cleanup CPU source bytes differ")
    require(reader.record(cpu["input_files"]["scoped_model_cache_reclaimer214.py"])["sha256"] == WORKER_SHA and reader.record(cpu["input_files"]["source017_scoped_model_teardown215.py"])["sha256"] == ADAPTER_SHA and reader.record(cpu["input_files"]["source017_owned_teardown043.py"])["sha256"] == "a78b85a9a5abdf40a1570c7be3269df706c99fe4b228adcc50810cb89c2916fc", "Original043 or new214/215 changed")
    for ref in [*d["original_inputs"],*d["original_outputs"],*cpu["raw_output_files"]]:
        reader.record(ref)
    xml = [ref for ref in cpu["raw_output_files"] if PurePosixPath(ref["path"]).name == "Linux-CPU217.xml"]
    require(len(xml) == 1, "Original cleanup CPU XML absent")
    xml_root=ET.parse(reader.path(xml[0])).getroot()
    tests=list(xml_root.iter("testcase"));suites=list(xml_root.iter("testsuite"))
    require(len(tests) == 47 and len(suites) == 1 and suites[0].get("tests") == "75" and all(suites[0].get(k) == "0" for k in ("failures","errors","skipped")) and not any(list(t.iter(tag)) for t in tests for tag in ("failure","error","skipped")), "Actual full cleanup CPU47 plus28 subtests XML differs")
    host = reader.json("cleanup_CPU_host218")
    require(host["kind"] == "scoped_cleanup215_actual_owned_Linux_CPU_host218_v1" and host["status"] == "passed_isolated_actual_Linux_CPU" and host["CPU_original_exitcode"] == 0 and host["GPU_execution"] is host["model_execution"] is host["actual_model_file_advice"] is False, "Actual cleanup CPU host terminal differs")
    before, after = host["actual_created_container"], host["actual_terminal_container"]
    require(before["Id"] == after["Id"] and before["Image"] == after["Image"] == "sha256:2e5dc318b02a18a16579bb6a9a25119db101108603bbe9a4074ac6e0b6090425" and same_created_terminal_HostConfig(before["HostConfig"],after["HostConfig"]) and after["State"]["Running"] is False and after["State"]["OOMKilled"] is False and after["State"]["ExitCode"] == 0, "Actual isolated cleanup CPU container changed")
    cfg = before["HostConfig"]
    require(cfg["Runtime"] == "runc" and not cfg["Devices"] and not cfg["DeviceRequests"] and cfg["NetworkMode"] == "none" and cfg["CpusetCpus"] == "34-35" and cfg["CpusetMems"] == "1" and cfg["Memory"] == cfg["MemorySwap"] == 4 << 30 and any(m["Target"] == "/evidence" and m["ReadOnly"] is True for m in cfg["Mounts"]), "Actual cleanup CPU resource isolation differs")
    require("Mems_allowed_list:\t1" in cpu["proc_self_status"] and cpu["GPU_env"] == {"CUDA_VISIBLE_DEVICES":"-1", "NVIDIA_VISIBLE_DEVICES":"void"}, "Actual cleanup CPU process mask differs")
    removed = host["owned_removed"]
    require(removed.get("returncode") == 0 and removed.get("argv") == ["docker","rm",before["Name"][1:]] and removed.get("stdout", "").strip() == before["Name"][1:], "Owned CPU removal not proven")
    return {"status":"passed_independent_complete_cleanup_CPU75_closure", "CPU":reader.record("cleanup_Linux_CPU217"), "D_custody":reader.record("cleanup_D_custody223"), "freeze":reader.record("cleanup_CPU_freeze216"), "host":reader.record("cleanup_CPU_host218"), "XML_testcase_elements":47, "testcases_including_subtests":75, "GPU_model_fixture_claim":False}


def review_advice_chain(reader, teardown, qualifying_poll, *, expected_weights=16):
    binding, manifest = reader.json("cleanup_model_FD_binding"), reader.json("cleanup_model_manifest")
    require(binding["kind"] == "frozen_verified_model_file_FD_binding214_v1" and binding["expected_weights"] == expected_weights and len(binding["files"]) == expected_weights and binding["model_payload_read"] is binding["fresh_weight_SHA_computed"] is False and reader.record(binding["worker"])["sha256"] == WORKER_SHA, "Exact frozen FD binding/worker differs")
    RAW.same_artifact(reader,binding["source_manifest"],"cleanup_model_manifest")
    require(manifest["status"] == "full-content-fingerprint" and manifest["full_checksum"] is True and binding["model_revision"] == manifest.get("revision"), "Original full-content model manifest differs")
    root = PurePosixPath(binding["model_root"])
    require(root.is_absolute() and str(root) == "/models/qwen", "Unexpected actual model root")
    historical = {name:value for name,value in manifest["files"].items() if value["role"] == "weight"}
    require(len(historical) == expected_weights and len({row["path"] for row in binding["files"]}) == expected_weights, "Frozen weights duplicated/missing")
    for row in binding["files"]:
        path = PurePosixPath(row["path"]); fd = row["actual_FD_identity"]
        require(path.parent == root and path.name in historical and stat.S_ISREG(fd["mode"]) and set(fd) == {"dev","ino","size","mtime_ns","ctime_ns","mode"} and all(type(v) is int and v >= 0 for v in fd.values()), "Bound weight FD/path is not exact regular file")
        old = historical[path.name]
        require(fd["size"] == old["size"] and fd["mtime_ns"] == old["mtime_ns"] and row["historical_content_sha256"] == old["sha256"] and re.fullmatch(r"[a-f0-9]{64}",old["sha256"]), "Historical model SHA/size/mtime binding differs")
    require(teardown["scoped_advice_attempted"] is True and reader.name(teardown["cache_binding_path"]) == reader.name("cleanup_model_FD_binding"), "One fresh scoped advice binding required")
    require(qualifying_poll["non_zombie_owned_pids"] == [] and qualifying_poll["GPU"]["returncode"] == 0 and qualifying_poll["GPU"]["processes"] == [] and not qualifying_poll["GPU"].get("stdout", "").strip() and RAW.typed_digest(teardown["NUMA_before_scoped_advice"]) == RAW.typed_digest(qualifying_poll["NUMA_capacity"]), "Advice ran before owned/GPU exit or wrong NUMA poll")
    advice = teardown["scoped_advice"]
    for key,name in (("binding","cleanup_model_FD_binding"),("result","cleanup_advice_result"),("events","cleanup_advice_events"),("controller","cleanup_advice_controller"),("worker","cleanup_worker214")):
        RAW.same_artifact(reader,advice[key],name)
    controller, worker, events = reader.json("cleanup_advice_controller"), reader.json("cleanup_advice_result"), reader.rows("cleanup_advice_events")
    deadline = finite(teardown["deadline_monotonic"],"original deadline")
    start = finite(controller["started_monotonic"],"controller start")
    require(deadline == finite(teardown["after_original_stop_monotonic"],"original stop return") + teardown["timeout_seconds"] and controller["deadline_monotonic"] == worker["deadline_monotonic"] == advice["deadline_monotonic"] == deadline and 0 < controller["timeout_seconds"] == advice["timeout_seconds"] == deadline - start <= 60, "Advice used a fresh/extended deadline")
    require(controller["kind"] == "bounded_advice214_controller_v1" and controller["status"] == "passed_worker_advice_pending_unchanged_NUMA_gate" and controller["returncode"] == advice["returncode"] == 0 and controller["new_GPU_execution"] is controller["model_file_modified"] is False and "failure" not in controller and "failure" not in worker and controller["exact_argv"] == advice["exact_argv"] and start >= qualifying_poll["observed_monotonic_seconds"] and start <= finite(worker["started_monotonic"],"worker start") <= finite(controller["ended_monotonic"],"controller end") <= deadline, "Actual advice controller return/time/provenance differs")
    argv = advice["exact_argv"]
    require(argv[0] == "/opt/mpu/ci-stage01/runtime/bin/python" and reader.name(argv[1]) == reader.name("cleanup_worker214") and argv[2:] == ["worker","--binding",advice["binding"]["path"],"--events",advice["events"]["path"],"--result",advice["result"]["path"],"--deadline",repr(deadline)], "Exact actual advice argv differs")
    require(worker["kind"] == "bounded_frozen_model_file_FADV_DONTNEED_worker214_v1" and worker["status"] == "advised_all_frozen_files_within_original_deadline_pending_NUMA_gate" and worker["events"] == events and len(events) == expected_weights and worker["model_payload_read"] is worker["model_file_modified"] is worker["unrelated_file_advised"] is worker["global_drop_cache_called"] is False and advice["NUMA_gate_still_required"] is True, "Actual worker not complete single advice or policy differs")
    RAW.same_artifact(reader,worker["binding"],"cleanup_model_FD_binding")
    previous = worker["started_monotonic"]
    for event,row in zip(events,binding["files"]):
        require(event["path"] == row["path"] and event["historical_content_sha256"] == row["historical_content_sha256"] and event["actual_FD_identity"] == event["post_advice_FD_identity"] == row["actual_FD_identity"] and event["advice"] == "POSIX_FADV_DONTNEED" and event["offset"] == 0 and event["length"] == row["actual_FD_identity"]["size"] and type(event["return_code"]) is int and event["return_code"] == 0 and "failure" not in event, "Actual single-file FD/advice result differs")
        require(previous <= finite(event["started_monotonic"],"file start") <= finite(event["completed_monotonic"],"file end") <= deadline, "File advice reordered/late")
        previous = event["completed_monotonic"]
    require(previous <= controller["ended_monotonic"] and previous - worker["started_monotonic"] <= finite(worker["elapsed_seconds"],"worker elapsed") <= deadline - worker["started_monotonic"], "Worker late/elapsed mismatch")
    require_post_advice_terminal(teardown,qualifying_poll,teardown["terminal_observation"],controller)
    return {"status":"passed_independent_exact16_FD_single_advice_original60_chain", "binding":reader.record("cleanup_model_FD_binding"), "manifest":reader.record("cleanup_model_manifest"), "controller":reader.record("cleanup_advice_controller"), "result":reader.record("cleanup_advice_result"), "events":reader.record("cleanup_advice_events"), "file_count":expected_weights, "advice_per_file":1, "deadline_monotonic":deadline, "remaining_seconds":controller["timeout_seconds"], "global_drop_cache_called":False, "fresh_model_SHA_recomputed":False, "unchanged_NUMA_gate_required":True}


def review_runtime_entry(reader, external, auth, wrapper_terminal):
    runtime = reader.json("cleanup_runtime_entry")
    RAW.same_artifact(reader,wrapper_terminal["actual_runtime_entry"],"cleanup_runtime_entry")
    require(runtime["kind"] == "scoped227_actual_verified_runtime_entry_v1" and runtime["cleanup_dependencies"] == external["cleanup_dependencies"] and runtime["invocation"] == wrapper_terminal["invocation"], "Actual227 entry/terminal invocation differs")
    for ref,name in ((runtime["authorization"],"root_authorization"),(runtime["scoped_cleanup_plan"],"cleanup_execution_plan230"),(runtime["invocation"]["executing_wrapper227"],"cleanup_wrapper227")):
        RAW.same_artifact(reader,ref,name)
    invocation = runtime["invocation"]
    expected_sys_argv = external["exact_external_argv"][5:]
    expected_proc_argv = ["/opt/mpu/ci-stage01/runtime/bin/python",*expected_sys_argv]
    require(invocation["actual_container_sys_argv"] == expected_sys_argv and invocation["verified_forwarded_native_argv"] == external["exact_native_argv"] and invocation["declared_host_external_argv"] == external["exact_external_argv"] and invocation["declared_host_external_argv_sha256"] == external["exact_external_argv_sha256"] and invocation["host_execution_proof_required_from_outer_supervisor"] is True, "Actual runtime Python sys.argv/source/native forwarding differs")
    raw = bytes.fromhex(invocation["actual_container_proc_cmdline_hex"])
    require(raw.endswith(b"\0") and raw[:-1].split(b"\0") == [v.encode() for v in expected_proc_argv], "Actual runtime raw proc cmdline differs from interpreter plus Python sys.argv")
    return {"status":"passed_independent_actual227_runtime_entry_binding", "runtime_entry":reader.record("cleanup_runtime_entry"), "exact_Python_sys_argv":expected_sys_argv, "exact_container_process_argv":expected_proc_argv, "actual_host_execution_proof_still_required":True}


def validate_host_proc239(value, *, pid, parent, starttime=None):
    match = re.fullmatch(r"(\d+) \((.*)\) (.+)",value["raw_stat"].strip())
    require(match is not None,"Actual host raw stat missing/malformed")
    fields = match.group(3).split()
    require(len(fields) >= 20 and int(match.group(1)) == value["pid"] == pid and fields[0] == value["state"] and int(fields[1]) == value["ppid"] == parent and int(fields[2]) == value["pgid"] and int(fields[3]) == value["session_id"] and int(fields[19]) == value["starttime_clock_ticks"] > 0 and (starttime is None or value["starttime_clock_ticks"] == starttime),"Actual host stat PID/parent/group/starttime differs")
    raw = bytes.fromhex(value["raw_cmdline_hex"])
    require(hashlib.sha256(raw).hexdigest() == value["raw_cmdline_sha256"] and (not raw or raw.endswith(b"\0")) and [item.decode("utf-8") for item in raw.split(b"\0") if item] == value["observed_cmdline_tokens"],"Actual host raw cmdline digest/tokens differs")
    finite(value["observed_monotonic"],"host observed clock")
    return value["observed_cmdline_tokens"]


def review_host_outer239(reader, external, auth):
    outer = reader.json("cleanup_actual_host_outer239")
    require(outer["kind"] == "scoped227_rootauthorized_actual_host_supervisor239_v1" and outer["status"] == "completed_scoped227_ninepoint_pending_independent218_review" and outer["returncode"] == 0 and outer["native_original_status"] == "completed_pending_independent_raw_review" and outer["native_point_count"] == 9 and outer["native_failure"] is None and outer["inspect_errors"] == [] and "supervisor_exception" not in outer and outer["capacity_result"] is outer["performance_result"] is outer["MPU_P2P_proof"] is False,"Actual host outer239 full9 terminal differs")
    for ref,name in ((outer["authorization"],"root_authorization"),(outer["scoped_plan"],"cleanup_execution_plan230"),(outer["native_terminal"],"execution_terminal"),(outer["wrapper_terminal"],"cleanup_wrapper_terminal")):
        RAW.same_artifact(reader,ref,name)
    require(reader.record(outer["helper"])["sha256"] == SUPERVISOR239_SHA and reader.record(auth["scoped_supervisor239"])["sha256"] == SUPERVISOR239_SHA,"Actual frozen239 supervisor differs from root authorization")
    RAW.same_artifact(reader,outer["helper"],auth["scoped_supervisor239"])
    for key in ("wrapper_Linux_CPU234","wrapper_D_custody238","independent_scoped_prelaunch_review"):
        reader.record(auth[key])
    argv=external["exact_external_argv"]
    require(outer["exact_argv"] == outer["actual_external_argv"] == outer["host_Popen"]["args"] == auth["exact_external_argv"] == argv and outer["exact_argv_sha256"] == external["exact_external_argv_sha256"] == RAW.typed_digest(argv),"Actual host Popen argv differs from root/external plan")
    initial=reader.json(outer["host_Popen_initial_raw"])
    actual=outer["host_Popen"]
    require({key:actual[key] for key in initial} == initial,"Actual host initial raw proof differs from outer projection")
    pid,parent=RAW.integer(actual["pid"],"host PID",2),RAW.integer(actual["parent_supervisor_pid"],"parent PID",2)
    tokens=validate_host_proc239(actual["initial_proc"],pid=pid,parent=parent)
    stage=actual["initial_launcher_stage"]
    require((stage == "observed_exact_env_stage" and tokens and PurePosixPath(tokens[0]).name == "env" and tokens[1:] == argv[1:]) or (stage == "observed_bash_exec_stage_of_frozen_env_launcher" and tokens and PurePosixPath(tokens[0]).name == "bash" and tokens[1:] == argv[4:]),"Actual host cmdline is not exact env or frozen bash exec stage")
    terminal=actual["terminal_proc_before_reaping"]
    validate_host_proc239(terminal,pid=pid,parent=parent,starttime=actual["initial_proc"]["starttime_clock_ticks"])
    require(terminal["state"] == "Z" and terminal["raw_cmdline_hex"] == "" and terminal["observed_monotonic"] >= actual["initial_proc"]["observed_monotonic"] and actual["waitid_before_reaping"] == {"pid":pid,"code":1,"status":0} and actual["Popen_returncode"] == 0 and actual["post_wait_proc"]["pid"] == pid and actual["post_wait_proc"]["absent"] is True and actual["post_wait_proc"]["observed_monotonic"] >= terminal["observed_monotonic"],"Actual host WNOWAIT terminal/exit/reaped identity differs")
    require(outer["source_core_before"] == outer["source_core_after"] == ORIGINAL.C.CORE and outer["source_benchmark_before"] == outer["source_benchmark_after"] == ORIGINAL.C.BENCHMARK,"Actual host source before/after changed")
    for key in ("frozen_launcher_before","frozen_launcher_after"):
        ref=reader.record(outer[key]);require(ref["bytes"] == 2920 and ref["sha256"] == LAUNCHER_SHA,"Actual frozen shell launcher changed")
    for key,expected in (("fresh_GPU",["nvidia-smi","--query-compute-apps=pid,process_name","--format=csv,noheader"]),("terminal_GPU",["nvidia-smi","--query-compute-apps=pid,process_name","--format=csv,noheader"]),("fresh_docker",["docker","ps","--format","{{.ID}} {{.Names}}"]),("terminal_docker",["docker","ps","--format","{{.ID}} {{.Names}}"] )):
        query=outer[key]
        require(query["argv"] == expected and query["returncode"] == 0 and not query["stdout"].strip() and not query.get("query_exception_preserved"),"Actual host fresh/terminal resource query failed")
    running=reader.json(outer["actual_running_container"])
    require(running["Image"] == "sha256:2e5dc318b02a18a16579bb6a9a25119db101108603bbe9a4074ac6e0b6090425" and running["State"]["Running"] is True and running["State"]["OOMKilled"] is False and running["Config"]["Cmd"] == argv[5:] and running["Config"]["Entrypoint"] == ["/opt/mpu/ci-stage01/runtime/bin/python"],"Actual runtime container image/command differs")
    cfg=running["HostConfig"]
    require(cfg["CpusetCpus"] == "0-31,64-95" and cfg["CpusetMems"] == "0" and cfg["NetworkMode"] == cfg["IpcMode"] == "host" and cfg["AutoRemove"] is True and cfg["DeviceRequests"] and any(m["Target"] == "/opt/mpu/ci-stage01/source" and m["Source"] == "/home/user/Workspace/mpu/xm-sparse-qwen-20261127-001/source-017" and m["ReadOnly"] is True for m in cfg["Mounts"]) and any(m["Target"] == "/models/qwen" and m["Source"] == HOST_MODEL_ROOT and m["ReadOnly"] is True for m in cfg["Mounts"]),"Actual runtime NUMA/GPU/readonly source/model mounts differ")
    require("CUDA_VISIBLE_DEVICES=0" in running["Config"]["Env"],"Actual compute device differs")
    events_query=outer["Docker_events"]
    require(events_query["returncode"] == 0 and events_query["argv"][:2] == ["docker","events"] and "container=" + running["Id"] in events_query["argv"] and events_query["argv"][-2:] == ["--format","{{json .}}"] and not events_query.get("query_exception_preserved"),"Actual owned Docker events query failed/unscoped")
    events=reader.rows(events_query["raw_stdout"])
    require(events and all(row["Type"] == "container" and row["Actor"]["ID"] == running["Id"] for row in events),"Actual Docker event IDs differ")
    died=[row for row in events if row["Action"] == "die"]
    removed=[row for row in events if row["Action"] == "destroy"]
    require(len(died) == len(removed) == 1 and died[0]["Actor"]["Attributes"]["exitCode"] == "0" and died[0]["timeNano"] <= removed[0]["timeNano"],"Actual owned container exit0/destroy not proven")
    inspected=outer["terminal_container_inspect_query"]
    require(inspected["argv"] == ["docker","inspect",running["Id"]] and inspected["returncode"] == 1 and json.loads(inspected["stdout"]) == [] and "no such object" in inspected["stderr"].lower() and outer["actual_terminal_container"] is None and not inspected.get("query_exception_preserved"),"Actual --rm container gone-query differs")
    reader.record(outer["log"])
    for key in ("hardware_topology","GPU_inventory"):
        require(outer[key]["returncode"] == 0,"Actual topology/inventory query failed")
    finite(outer["elapsed_seconds"],"outer elapsed")
    return {"status":"passed_independent_actual_host239_Popen_proc_container_exit_provenance", "actual_host_outer":reader.record("cleanup_actual_host_outer239"), "PID":pid, "actual_container_ID":running["Id"], "same_ID_exit0_and_destroy":True, "actual_gone_query":True, "source_before_after_unchanged":True}


def review_owned215(raw, reader, point, *, R):
    require(R == 14, "Only controlled R14 cleanup accepted")
    plan, auth, terminal = reader.json("plan"), reader.json("root_authorization"), reader.json("execution_terminal")
    external, wrapper_terminal = reader.json("cleanup_execution_plan230"), reader.json("cleanup_wrapper_terminal")
    deps = external.get("cleanup_dependencies")
    require(isinstance(deps,dict) and set(deps) == CLEANUP_KEYS and RAW.typed_digest(deps) == RAW.typed_digest(auth.get("cleanup_dependencies")) == RAW.typed_digest(wrapper_terminal.get("cleanup_dependencies")), "Exact fresh external cleanup plan/auth/wrapper chain required")
    require(external["kind"] == "scoped_cleanup215_controlled_samecap_ninepoint_plan230_v1" and external["status"] == "prepared_pending_fresh_exact_root_GPU_authorization" and len(external["points"]) == 9 and wrapper_terminal["kind"] == "scoped_cleanup215_native190_external_wrapper227_terminal_v1" and wrapper_terminal["returncode"] == 0 and wrapper_terminal["native_original_status"] == terminal["status"] == "completed_pending_independent_raw_review" and wrapper_terminal["original_raw_or_status_modified"] is wrapper_terminal["model_source_modified"] is wrapper_terminal["capacity_or_performance_acceptance"] is False, "Original complete native9 plus successful external227 terminal required")
    for ref,name in ((external["native_plan"],"plan"),(external["native_runner190"],"controlled_cohort_runner"),(external["executing_wrapper227"],"cleanup_wrapper227"),(auth["scoped_cleanup_plan"],"cleanup_execution_plan230"),(auth["executing_wrapper227"],"cleanup_wrapper227"),(wrapper_terminal["scoped_cleanup_plan"],"cleanup_execution_plan230"),(wrapper_terminal["native_original_terminal"],"execution_terminal")):
        RAW.same_artifact(reader,ref,name)
    require(auth["exact_external_argv_sha256"] == external["exact_external_argv_sha256"] == RAW.typed_digest(external["exact_external_argv"]) and external["exact_native_argv"][external["exact_native_argv"].index("--root-authorization") + 1] == external["future_authorization_path"], "Original exact external/native argv/auth differs")
    require(external["points"] == plan["points"] and external["exact_native_argv"] == reader.json("cleanup_native_CPU_prepare228")["exact_default_prepare_parse_argv"] + ["--root-authorization",external["future_authorization_path"],"--execute"] and external["source017_or_original190_191_043_modified"] is external["GPU_execution"] is external["capacity_or_performance_acceptance"] is external["reuse190_authorization_allowed"] is False and external["stop_on_first_failure"] is True, "Fresh plan full9/original native prepare/stop boundary changed")
    setup = review_cleanup_setup(reader,external,plan)
    runtime = review_runtime_entry(reader,external,auth,wrapper_terminal)
    outer = review_host_outer239(reader,external,auth)
    require(reader.record("cleanup_worker214")["sha256"] == WORKER_SHA and reader.record("cleanup_adapter215")["sha256"] == ADAPTER_SHA, "Actual cleanup214/215 source changed")
    cpu = review_cleanup_CPU(reader)
    proof, teardown, polls = reader.json("owned_startproof"), reader.json("owned_teardown"), reader.rows("owned_teardown_observations")
    require(proof["kind"] == "start_time_live_owned_Popen_PGID_identity043" and proof["identity_sha256"] == RAW.typed_digest({k:v for k,v in proof.items() if k != "identity_sha256"}) and teardown["kind"] == "bounded_owned_PGID_scoped_model_cache_teardown215" and teardown["status"] == "passed_owned_teardown" and "failure" not in teardown and RAW.typed_digest(teardown["start_time_ownership_proof"]) == RAW.typed_digest(proof), "Actual new215 owned terminal/proof differs")
    pid, start = RAW.integer(proof["owned_pid"],"owned PID",2), RAW.integer(proof["owned_leader_starttime_clock_ticks"],"owned starttime",1)
    require(proof["owned_pgid"] == proof["owned_session_id"] == teardown["owned_pid"] == teardown["owned_pgid"] == pid and type(proof["python_process_object_id"]) is int and proof["python_process_object_id"] > 0, "Original Popen/PID/PGID/session changed")
    group = proof["owned_group_at_start"]
    require(group["pgid"] == pid and group["proc_census_complete"] is True and group["proc_read_errors"] == [] and len({m["pid"] for m in group["members"]}) == len(group["members"]), "Original start census malformed")
    leaders = [m for m in group["members"] if m["pid"] == pid]
    require(len(leaders) == 1 and leaders[0]["state"] != "Z" and RAW.review_owned_member(leaders[0],pid,pid,start)[:-1].split("\0") == point["server_command"], "Exact original owned server argv differs")
    known = {}
    for m in group["members"]:
        RAW.review_owned_member(m,pid,pid,start); known[m["pid"]] = m["starttime_clock_ticks"]
    require(teardown["original_stop_called"] is True and all(teardown[k] is False for k in ("new_kill_signals_sent_by_helper","nonowned_processes_signalled_by_helper","drop_cache_called","budget_changed")), "Original stop/cache/global policy changed")
    contract = teardown["frozen_capacity_contract"]
    require(contract == ORIGINAL.C.RAM_contract(R) and teardown["capacity_contract_sha256"] == RAW.typed_digest(contract), "Original conservative RAM contract changed")
    RAW.same_artifact(reader,teardown["poll_log"],"owned_teardown_observations")
    require(type(teardown["observations"]) is int and teardown["observations"] == len(polls) and polls[0]["phase"] == "before_unchanged_original_stop" and 0 < teardown["timeout_seconds"] <= 60 and finite(teardown["teardown_wait_seconds"],"owned wait") <= teardown["timeout_seconds"], "Owned original60 poll ledger incomplete/late")
    after = finite(teardown["after_original_stop_monotonic"],"original stop return")
    deadline = finite(teardown["deadline_monotonic"],"deadline")
    require(deadline == after + teardown["timeout_seconds"] and polls[0]["observed_monotonic_seconds"] <= after and after + teardown["teardown_wait_seconds"] <= deadline, "Original stop/deadline changed")
    previous, compact, qualifying = None,0,None
    for i,p in enumerate(polls):
        when = finite(p["observed_monotonic_seconds"],"poll clock")
        require((previous is None or when >= previous) and when <= after + teardown["teardown_wait_seconds"] and p["phase"] == ("before_unchanged_original_stop" if i == 0 else "after_unchanged_original_stop") and "observation_error" not in p and p["capacity_contract_sha256"] == teardown["capacity_contract_sha256"], "Original poll/order/probe/error differs")
        if i: require(when >= after, "Poststop poll predates original return")
        previous = when; g = p["owned_group"]
        require(g["pgid"] == pid and g["proc_census_complete"] is True and g["proc_read_errors"] == [] and len({m["pid"] for m in g["members"]}) == len(g["members"]), "Actual owned census malformed")
        for m in g["members"]:
            RAW.review_owned_member(m,pid,pid,start)
            require(m["pid"] not in known or known[m["pid"]] == m["starttime_clock_ticks"], "Owned PID reused")
            known[m["pid"]] = m["starttime_clock_ticks"]
        if p.get("independent_leader_PID_identity") is not None:
            ORIGINAL.ALLOCATION.compact_probe(p["independent_leader_PID_identity"],g,pid,start); compact += 1
        require(p["non_zombie_owned_pids"] == [m["pid"] for m in g["members"] if m["state"] != "Z"], "Actual non-zombie list differs")
        require(p["NUMA_capacity"]["effective_allowed_nodes"] == [0], "NUMA placement changed")
        RAW.review_NUMA_capacity_values(p["NUMA_capacity"],contract["minimum_required_bytes"])
        gpu = p["GPU"]
        require(gpu["kind"] == "actual_readonly_GPU_compute_process_query" and gpu["returncode"] == 0 and gpu["argv"] == ["nvidia-smi","--query-compute-apps=pid,process_name","--format=csv,noheader"] and isinstance(gpu["processes"],list), "Actual bounded GPU query differs")
        if i and qualifying is None and not p["non_zombie_owned_pids"] and not gpu["processes"] and not gpu.get("stdout", "").strip(): qualifying = p
    worker = re.search(r"-pid(\d+)\.jsonl$",reader.path("native_trace").name)
    last = polls[-1]
    require(worker is not None and any(m["pid"] == int(worker.group(1)) for m in polls[0]["owned_group"]["members"]) and compact >= 1 and qualifying is not None and RAW.typed_digest(teardown["terminal_observation"]) == RAW.typed_digest(last) and last["non_zombie_owned_pids"] == last["GPU"]["processes"] == [] and not last["GPU"].get("stdout", "").strip() and last["NUMA_capacity"]["status"] == "passed_preflight", "Actual new215 native ownership/GPU/NUMA terminal incomplete")
    cleanup = review_advice_chain(reader,teardown,qualifying)
    return {"status":"passed_independent_scoped_model215_owned_raw_v1", "owned_pid":pid, "native_worker_pid":int(worker.group(1)), "observations":len(polls), "compact_probes":compact, "raw_fields_reconstructed":False, "exact_R_original_NUMA_and_actual_GPU_queries":True, "scoped_cleanup":cleanup, "cleanup_CPU_provenance":cpu, "cleanup_setup_provenance":setup, "actual_runtime_entry":runtime, "actual_host_outer":outer}


# Clone function objects, not source/raw values. All original code objects are
# unchanged. Calls resolve our independently implemented owned and extra gates.
_ENV = dict(vars(ORIGINAL))
_ENV.update(__file__=__file__, DEPENDENCIES=DEPENDENCIES, REQUIRED=REQUIRED)
_allocation = types.SimpleNamespace(**vars(ORIGINAL.ALLOCATION))
_allocation.review_owned = review_owned215
_ENV["ALLOCATION"] = _allocation
_CORE = {}
for _name,_value in vars(ORIGINAL).items():
    if isinstance(_value,types.FunctionType) and _value.__module__ == ORIGINAL.__name__:
        _clone = types.FunctionType(_value.__code__,_ENV,_value.__name__,_value.__defaults__,_value.__closure__)
        _clone.__kwdefaults__ = _value.__kwdefaults__
        _CORE[_name] = _clone
_ENV.update(_CORE)


def validate_pressure_review(value):
    _CORE["validate_pressure_review"](value)
    owned = value["owned_teardown"]
    require(owned["status"] == "passed_independent_scoped_model215_owned_raw_v1" and owned["raw_fields_reconstructed"] is False and owned["scoped_cleanup"]["status"] == "passed_independent_exact16_FD_single_advice_original60_chain" and owned["scoped_cleanup"]["file_count"] == 16 and owned["cleanup_CPU_provenance"]["status"] == "passed_independent_complete_cleanup_CPU75_closure" and owned["actual_host_outer"]["status"] == "passed_independent_actual_host239_Popen_proc_container_exit_provenance", "New218 independently replayed cleanup and actual host proof required")
    return value


_ENV["validate_pressure_review"] = validate_pressure_review


def review(request, *, request_path):
    return _CORE["review"](request,request_path=request_path)


_ENV["review"] = review


def validate_manifest(value, *, open_reviews=True, replay_raw=True):
    return _CORE["validate_manifest"](value,open_reviews=open_reviews,replay_raw=replay_raw)


_ENV["validate_manifest"] = validate_manifest


def build_manifest(paths):
    return _CORE["build_manifest"](paths)


def validate_request(request):
    return _CORE["validate_request"](request)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--request",type=Path)
    p.add_argument("--manifest",type=Path)
    p.add_argument("--output",type=Path)
    args = p.parse_args()
    require(bool(args.request) != bool(args.manifest), "Select exactly one request or manifest")
    if args.request:
        require(args.output is not None, "New review output required")
        value = review(RAW.decode_json(args.request.read_text(encoding="utf-8")),request_path=args.request)
        ORIGINAL.C.write_new(args.output,value)
        print(json.dumps(RAW.identity(args.output),allow_nan=False))
    else:
        value = validate_manifest(RAW.decode_json(args.manifest.read_text(encoding="utf-8")),open_reviews=True,replay_raw=True)
        print(json.dumps({"status":value["status"],"manifest":RAW.identity(args.manifest)},allow_nan=False))


if __name__ == "__main__": main()
