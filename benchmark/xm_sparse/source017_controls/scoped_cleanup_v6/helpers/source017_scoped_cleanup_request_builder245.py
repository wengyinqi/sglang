"""Build218 raw requests from explicit custody, preserving frozen141 body."""
import argparse
from pathlib import Path, PurePosixPath
import source017_native_metadata_pressure_request_builder141 as OLD
import source017_scoped_cleanup_controlled_review244 as REVIEW


def build(catalog_value, raw_origin, terminal_origin, source_tree, scoped_plan_origin, wrapper_terminal_origin, host_outer_origin):
    base = OLD.build(catalog_value,raw_origin,terminal_origin,source_tree)
    catalog = OLD.Catalog(catalog_value)
    b = OLD.Builder(catalog)
    b.bindings = base["artifact_bindings"]
    b.names = {r["name"]:r for r in b.bindings}
    external = catalog.json(scoped_plan_origin)
    b.bind("cleanup_execution_plan230",scoped_plan_origin)
    b.bind("cleanup_wrapper_terminal",wrapper_terminal_origin)
    b.bind("cleanup_actual_host_outer239",host_outer_origin)
    b.bind("cleanup_wrapper227",external["executing_wrapper227"])
    deps = external["cleanup_dependencies"]
    REVIEW.require(set(deps) == REVIEW.CLEANUP_KEYS,"Exact external cleanup dependency fields required")
    for key,logical in REVIEW.CLEANUP_LOGICAL.items(): b.bind(logical,deps[key])
    wrapper = catalog.json(wrapper_terminal_origin)
    b.bind("cleanup_runtime_entry",wrapper["actual_runtime_entry"])
    for key,name in (("native_CPU_prepare228","cleanup_native_CPU_prepare228"),("native_CPU_host229","cleanup_native_CPU_host229"),("original_failed190_native_terminal","cleanup_original_failed190_terminal"),("original_failed190_outer202","cleanup_original_failed190_outer202")):
        b.bind(name,external[key])
    d = catalog.json(deps["D_CPU_custody223"])
    cpu = catalog.json(deps["Linux_CPU217"])
    b.identity_alias("cleanup_CPU_host218",d["host218"])
    b.identity_alias("cleanup_Linux_CPU217",d["CPU217"])
    b.identity_alias("cleanup_CPU_freeze216",cpu["input_freeze"])
    inputs = {Path(row["path"]).name:row for row in d["original_inputs"]}
    REVIEW.require(set(inputs) == set(cpu["input_files"]),"Actual CPU217 source inventory differs")
    for i,(name,reference) in enumerate(cpu["input_files"].items()):
        logical = f"cleanup-original-CPU-input-{i}"
        b.bind(logical,inputs[name])
        b.identity_alias(logical,reference)
    for i,reference in enumerate(d["original_outputs"]):
        b.bind(f"cleanup-original-CPU-output-{i}",reference)
    for i,reference in enumerate(cpu["raw_output_files"]):
        origin = reference["path"]
        REVIEW.require(origin.startswith("/out/"),"Exact CPU217 output prefix required")
        actual = str(Path(d["D_raw_root"]) / origin[len("/out/"):])
        row = catalog.row(actual)
        REVIEW.require(all(row[k] == reference[k] for k in ("bytes","sha256")),"CPU217 actual path projection differs")
        logical = f"cleanup-original-CPU-runtime-output-{i}"
        b.bind(logical,actual)
        b.identity_alias(logical,reference)
    raw = catalog.json(raw_origin)
    teardown = catalog.json(raw["owned_teardown"])
    REVIEW.require(teardown["kind"] == "bounded_owned_PGID_scoped_model_cache_teardown215" and teardown["status"] == "passed_owned_teardown" and teardown["scoped_advice_attempted"] is True,"Completed new215 owned raw required")
    advice = teardown["scoped_advice"]
    for key,logical in (("result","cleanup_advice_result"),("events","cleanup_advice_events"),("controller","cleanup_advice_controller")):
        b.bind(logical,advice[key])
    b.identity_alias("cleanup_model_FD_binding",advice["binding"])
    b.identity_alias("cleanup_worker214",advice["worker"])
    binding = catalog.json(deps["model_FD_binding"])
    b.identity_alias("cleanup_model_manifest",binding["source_manifest"])
    b.identity_alias("cleanup_worker214",binding["worker"])
    host_binding = catalog.json(deps["original_host_binding224"])
    b.identity_alias("cleanup_model_manifest",host_binding["source_manifest"])
    b.identity_alias("cleanup_worker214",host_binding["worker"])
    b.identity_alias("cleanup_original_host_binding224",binding["original_host_binding224"])
    setup, setup_d = catalog.json(deps["cleanup_only225"]), catalog.json(deps["D_cleanup_custody226"])
    for ref,name in ((setup_d["cleanup225"],"cleanup_only225"),(setup_d["binding224"],"cleanup_original_host_binding224"),(setup_d["original_model_manifest"],"cleanup_model_manifest"),(setup_d["original_failed_outer202"],"cleanup_original_failed190_outer202"),(setup["worker214"],"cleanup_worker214"),(setup["model_FD_binding"],"cleanup_original_host_binding224"),(setup["historical_model_manifest"],"cleanup_model_manifest"),(setup["original_failed_outer202"],"cleanup_original_failed190_outer202")):
        b.identity_alias(name,ref)
    setup_payloads = {(row["bytes"],row["sha256"]):row for row in setup_d["advice_payloads"]}
    for key in ("result","events","controller"):
        ref = setup["advice"][key]
        REVIEW.require((ref["bytes"],ref["sha256"]) in setup_payloads,"Exact225 D advice custody missing")
        name = "cleanup-setup225-advice-" + key
        b.bind(name,setup_payloads[(ref["bytes"],ref["sha256"])])
        b.identity_alias(name,ref)
    for key,name in (("binding","cleanup_original_host_binding224"),("worker","cleanup_worker214")):
        b.identity_alias(name,setup["advice"][key])
    prepare, cpu_host = catalog.json(external["native_CPU_prepare228"]),catalog.json(external["native_CPU_host229"])
    for ref,name in ((external["native_contract191"],"controlled_cohort_contract"),(prepare["producer"],"controlled_cohort_runner"),(prepare["contract"],"controlled_cohort_contract"),(prepare["plan"],"plan"),(cpu_host["entry"],"cleanup_native_CPU_prepare228"),(cpu_host["plan"],"plan")):
        b.identity_alias(name,ref)
    for key in ("actual_before_inspect","actual_terminal_inspect","log","helper"):
        b.bind("cleanup-native-prepare229-" + key,cpu_host[key])
    for i,ref in enumerate(external["native_import_closure"].values()):
        b.bind("cleanup-native-import-closure-" + str(i),ref)
    runtime = catalog.json(wrapper["actual_runtime_entry"])
    for ref,name in ((runtime["authorization"],"root_authorization"),(runtime["scoped_cleanup_plan"],"cleanup_execution_plan230"),(runtime["invocation"]["executing_wrapper227"],"cleanup_wrapper227")):
        b.identity_alias(name,ref)
    outer = catalog.json(host_outer_origin)
    for ref,name in ((outer["authorization"],"root_authorization"),(outer["scoped_plan"],"cleanup_execution_plan230"),(outer["native_terminal"],"execution_terminal"),(outer["wrapper_terminal"],"cleanup_wrapper_terminal")):
        b.identity_alias(name,ref)
    auth = catalog.json(outer["authorization"])
    b.bind("cleanup-actual-supervisor239",outer["helper"])
    b.identity_alias("cleanup-actual-supervisor239",auth["scoped_supervisor239"])
    for key in ("wrapper_Linux_CPU234","wrapper_D_custody238","independent_scoped_prelaunch_review"):
        b.bind("cleanup-auth-prerequisite-" + key,auth[key])
    for key in ("host_Popen_initial_raw","actual_running_container","log","frozen_launcher_before"):
        b.bind("cleanup-actual-outer239-" + key,outer[key])
    b.identity_alias("cleanup-actual-outer239-frozen_launcher_before",outer["frozen_launcher_after"])
    b.bind("cleanup-actual-outer239-Docker-events",outer["Docker_events"]["raw_stdout"])
    for name,path in REVIEW.DEPENDENCIES.items():
        if name in b.names:
            REVIEW.require(all(b.names[name][k] == REVIEW.RAW.identity(path)[k] for k in ("bytes","sha256")),"Independent218 dependency differs")
        else:
            b.pin(name,REVIEW.RAW.identity(path)["sha256"])
    result = {**base,"artifact_bindings":b.bindings}
    REVIEW.validate_request(result)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--catalog",type=Path,required=True)
    p.add_argument("--raw-point-origin",required=True)
    p.add_argument("--terminal-origin",required=True)
    p.add_argument("--source-tree",type=Path,required=True)
    p.add_argument("--scoped-plan-origin",required=True)
    p.add_argument("--wrapper-terminal-origin",required=True)
    p.add_argument("--host-outer-origin",required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    value=build(REVIEW.RAW.decode_json(args.catalog.read_text(encoding="utf-8")),args.raw_point_origin,args.terminal_origin,args.source_tree,args.scoped_plan_origin,args.wrapper_terminal_origin,args.host_outer_origin)
    REVIEW.ORIGINAL.C.write_new(args.output,value)
    print({"request":REVIEW.RAW.identity(args.output),"status":"built_pending_full218_independent_replay","GPU_started":False})


if __name__ == "__main__": main()
