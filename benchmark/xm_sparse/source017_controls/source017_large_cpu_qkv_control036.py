"""Explicit baseline-QKV instrumentation around frozen largeCPU control033."""
import argparse
import hashlib
import importlib.util
import json
import os
import re
from pathlib import Path


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


def require(condition,message):
    if not condition:raise ValueError(message)


def identity(path):
    data=Path(path).read_bytes()
    return {"path":str(path),"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}


def validate_package(directory):
    package=json.loads((Path(directory)/"identity.json").read_text())
    require(package.get("kind")=="source017_baseline_eager_QKV034_frozen_bootstrap","Wrong QKV package")
    require(package.get("graph_observer_identity_sha256")=="87e5ee5c28ee6e97aa21b5c906c6326cd8dfb9fe4fedc2fd1fb8a0e16a5d3bb3","Wrong frozen Graph dependency")
    require(set(package.get("files",{}))=={"sitecustomize.py","xm_local_qkv034.py"},"Unexpected QKV package members")
    for name,record in package["files"].items():
        actual=identity(Path(directory)/name)
        require((actual["bytes"],actual["sha256"])==(record["bytes"],record["sha256"]),f"Changed QKV package {name}")
    return package


def capture_config(package,directory,selected):
    return {"kind":"source017_baseline_eager_localQKV_capture034","source_marker":package["source_marker"],"source_root":str(selected.source.resolve()),"request_slots_R":selected.request_slots,"actual_batch_B":selected.actual_batch,"layers":[0,23,38,47],"decode_ordinals":[1,65],"input_len":16384,"output_len":512,"context_len":16898,"summary_pages":265,"baseline_eager_only":True,"performance_result":False,"output_dir":str(selected.output_dir.resolve()/"baseline-eager-QKV034"),"capture_module_sha256":package["files"]["xm_local_qkv034.py"]["sha256"],"capture_bootstrap_sha256":package["files"]["sitecustomize.py"]["sha256"],"backend_module_sha256":package["backend_module_sha256"],"capture_package_identity":identity(Path(directory)/"identity.json")}


def is_baseline_eager(command):
    if "--disable-cuda-graph" not in command:return False
    require(command.count("--hisparse-config")==1,"Missing explicit HiSparse config")
    config=json.loads(command[command.index("--hisparse-config")+1])
    return config.get("xm_fused_retrieval_attention") is False and config.get("xm_quest_bounds_offload") is False and config.get("xm_prefetch_protect") is False


def numa0_available_estimate(path=Path("/sys/devices/system/node/node0/meminfo")):
    fields={}
    for line in Path(path).read_text().splitlines():
        match=re.fullmatch(r"Node\s+0\s+(\w+):\s+(\d+)\s+kB",line.strip())
        if match:fields[match[1]]=int(match[2])*1024
    require(all(key in fields for key in ("MemFree","FilePages","SReclaimable","Shmem")),"Incomplete freshNUMA0 memory record")
    return {"source":str(path),"fields_bytes":fields,"available_estimate_bytes":max(0,fields["MemFree"]+fields["FilePages"]+fields["SReclaimable"]-fields["Shmem"]),"scope":"FreshNUMA0 MemFree+FilePages+SReclaimable−Shmem estimate, withruntime10GiB reserve separately; actualpin/allocation remains a gate."}


def extra_CPU_reserve(arm,R):
    require(arm in ("baseline","fused","combined") and type(R) is int and 14<=R<=18,"Unexpected control arm/R")
    return (2<<30) if arm=="baseline" else 4*48*R*265*4*128 if arm=="combined" else 0


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__,add_help=False)
    parser.add_argument("--qkv-bootstrap-dir",type=Path,required=True)
    options,forwarded=parser.parse_known_args(argv)
    helper=Path(__file__).parent
    frozen=helper/"source017_large_cpu_control033.py"
    require(identity(frozen)["sha256"]=="aba39e3e61f561c3f4d178c86f07411d9c6c463dca451b3124ffcc431c9c108d","Frozen033 changed")
    control=load(frozen,"xm_qkv036_frozen033")
    selected=control.parse(forwarded)
    package=validate_package(options.qkv_bootstrap_dir)
    require(package["source_marker"]==control.MARKER,"QKV source marker differs")
    backend_path=selected.source.resolve()/"python/sglang/srt/layers/attention/flashinfer_hisparse_backend.py"
    require(identity(backend_path)["sha256"]==package["backend_module_sha256"],"Source backend bytes differ from frozen QKV package")
    config=capture_config(package,options.qkv_bootstrap_dir,selected)
    config_path=selected.output_dir.parent/(selected.output_dir.name+"-QKV-config034.json")
    require(not config_path.exists(),"New QKV configuration identity required")
    control.write_new(config_path,config)
    report={"kind":"frozen033_with_explicit_eager_baseline_QKV034", "status":"planned", "frozen033":identity(frozen),"capture_package":identity(options.qkv_bootstrap_dir/"identity.json"),"capture_config":identity(config_path),"source_marker":control.MARKER,"R":selected.request_slots,"B":selected.actual_batch,"performance_result":False,"full_model_HBM_proof":False,"execution_scope":"Original033 control/greedy/LP/Graph gates unchanged; QKV hook onlyoriginalFI eager reference, additionalGPUgathers/CPUcopies andidleartifact writes listed separately."}
    original_load=control.load
    patched=[]
    def adapted_load(path,name):
        module=original_load(path,name)
        if name=="xm_frozen017_large_cpu033":
            original_start=module.RUN.COMMON.start_server
            original_ram=module.cpu_ram_preflight
            def extended_ram(stage,args,B):
                result=original_ram(stage,args,B)
                arm=stage["xm_adaptation"]["arm"]
                extra=extra_CPU_reserve(arm,selected.request_slots)
                node=numa0_available_estimate()
                required=result["minimum_available_bytes_required"]+extra
                available=min(result["effective_available_bytes"],node["available_estimate_bytes"])
                return {**result,"status":"passed" if available>=required else "failed","known_extra_CPU_reserve_bytes":extra,"extra_scope":"Baseline2GiB QKVbufferbound for either mode; combined48layer R/P265 DDRsummary; fused0. Actualpin and fullprocess memory are not inferred.","minimum_available_bytes_required":required,"fresh_NUMA0":node,"effective_available_with_NUMA0_bytes":available}
            def start(*args,**kwargs):
                updates=dict(kwargs.get("env_updates") or {})
                if is_baseline_eager(args[1]):
                    env=module.RUN.COMMON.subprocess_env()
                    updates["PYTHONPATH"]=str(options.qkv_bootstrap_dir.resolve())+os.pathsep+env.get("PYTHONPATH","")
                    updates["SGLANG_XM_LOCAL_QKV_CONFIG"]=str(config_path.resolve())
                else:
                    updates["SGLANG_XM_LOCAL_QKV_CONFIG"]=""
                kwargs["env_updates"]=updates
                return original_start(*args,**kwargs)
            module.RUN.COMMON.start_server=start
            module.cpu_ram_preflight=extended_ram
            patched.append((module,original_start,original_ram))
        return module
    result=2
    try:
        control.load=adapted_load
        result=control.main(forwarded)
        if result!=0:
            report.update(status="failed_control033",returncode=result)
        elif selected.execute:
            original=control.read(selected.output_dir/"largeCPU-control033.json")
            require(original["status"]=="success" and len(original["comparisons"])==12,"Original033 numeric/control gate incomplete")
            baseline=next(case for case in original["cases"] if case["arm"]=="baseline")
            eager=next(group for group in baseline["groups"] if group["eager"])
            native_paths=list(Path(eager["trace_dir"]).glob("forward-*.jsonl"))
            require(len(native_paths)==1,"Unique original baseline eagertrace required")
            capture=load(helper/"local_qkv034/xm_local_qkv034.py","xm_qkv036_capture_review")
            replay=load(helper/"source017_local_qkv_replay035.py","xm_qkv036_native_binding")
            rows=[json.loads(line) for path in Path(config["output_dir"]).glob("worker-pid*/capture.ndjson") for line in path.read_text().splitlines() if line.strip()]
            report["capture_gate"]=capture.validate_capture_rows(rows,config)
            native=[json.loads(line) for line in native_paths[0].read_text().splitlines() if line.strip()]
            report["native_binding"]=replay.validate_native_binding(rows,native)
            for row in rows:require(identity(row["snapshot"]["path"])==row["snapshot"],"Captured QKV artifact changed")
            report["snapshots"]=[row["snapshot"] for row in rows]
            report["original_control_manifest"]=identity(selected.output_dir/"largeCPU-control033.json")
            report["native_baseline_eager_trace"]=identity(native_paths[0])
            report["status"]="passed_original033_and_eager_baseline_QKV_capture"
    except (ValueError,OSError,RuntimeError,ImportError) as error:
        result=2;report.update(status="failed",error=str(error))
    finally:
        control.load=original_load
        for module,start,ram in patched:
            module.RUN.COMMON.start_server=start
            module.cpu_ram_preflight=ram
        report["frozen033_unchanged"]=identity(frozen)["sha256"]=="aba39e3e61f561c3f4d178c86f07411d9c6c463dca451b3124ffcc431c9c108d"
        report["runtime_patches_restored"]=True
        path=selected.output_dir.parent/(selected.output_dir.name+"-QKV-suite036.json")
        control.write_new(path,report)
    print(path)
    return result


if __name__=="__main__":raise SystemExit(main())
