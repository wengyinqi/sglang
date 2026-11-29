"""External three-arm CPU-DDR model control with distinct R/B, default plan only.

This reuses frozen017 native correctness/trace/comparison functions. It never
promotes large CPU-DDR comparisons into a complete large-HBM model proof.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

ARMS = ("baseline", "fused", "combined")
MARKER = {"source_commit":"3ca21f0089b30e13b254491f2b086f073ad11f10", "source_archive_sha256":"0398ab41b5220aa08fc083a3668541483bd967638270cea31e06cd45a9368e84", "provenance":"git_archive"}
CORE = {"files":1973,"sha256":"d763476a8bc735c8197a9c0208a49493e0c4a66eb9c34974b46ccd5615fcade0"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(path):
    data = Path(path).read_bytes()
    return {"path":str(path),"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}


def load(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def posix_source_fingerprint(source):
    """Same Linux relative-path order, including exact LF/CRLF source bytes."""
    source=Path(source)
    files=[path for path in (source/"python/sglang").rglob("*") if path.is_file() and path.suffix in (".py",".cu",".cuh",".h",".hpp",".cpp",".cc")]
    digest=hashlib.sha256()
    for path in sorted(files,key=lambda item:item.relative_to(source).as_posix()):
        digest.update(path.relative_to(source).as_posix().encode()+b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"files":len(files),"sha256":digest.hexdigest()}


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("x",encoding="utf-8") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def single_flag(command, flag):
    require(command.count(flag)==1 and command.index(flag)+1<len(command),f"Missing/duplicate {flag}")
    return command[command.index(flag)+1]


def assert_layout(command, request_slots, actual_batch, *, eager):
    require(type(request_slots) is int and type(actual_batch) is int and 1<=actual_batch<=request_slots,"Distinct positive R/B required")
    require(single_flag(command,"--max-running-requests")==str(request_slots),"Command R differs from allocated request layout")
    require(single_flag(command,"--context-length")=="16898","Control must use O512 context16898/P265")
    require(single_flag(command,"--max-total-tokens")=="98304","Fixed reference98304 required")
    require(single_flag(command,"--xm-correctness-cohort-timeout-seconds")=="30.0","Original timeout30 required")
    require(command.count("--xm-correctness-cohort-barrier")==1,"Correctness cohort barrier required")
    require(command.count("--disable-cuda-graph")==int(eager),"Actual requested eager/Graph mode mismatch")
    require(command.count("--cuda-graph-bs")==1,"Explicit all-shape Graph capture list required")
    start=command.index("--cuda-graph-bs")+1
    shapes=[]
    for value in command[start:]:
        if value.startswith("--"):
            break
        shapes.append(value)
    require(shapes==list(map(str,range(1,request_slots+1))),"Capture list must be exact1..R")
    config=read_config(command)
    require(config.get("backing_store")=="cpu" and config.get("host_to_device_ratio")==8,"CPU pinnedDDR/r8 required")
    require(config.get("xm_prefetch_protect") is False and "xm_cache_hbm_budget_bytes" not in config,"Reference must have no protection or cachebudget")


def read_config(command):
    return json.loads(single_flag(command,"--hisparse-config"))


def validate_server_info(info,R,*,context=16898,capture_shapes=None):
    require(info.get("max_running_requests")==R and info.get("context_length")==context,"Actual top-level R/context differs from control")
    states=info.get("internal_states")
    require(isinstance(states,list) and len(states)==1,"One actual compute server state required")
    state=states[0]
    require(state.get("max_running_requests")==R and state.get("context_length")==context,"Actual internal R/context differs from control")
    if capture_shapes is not None:
        require(set(capture_shapes)<=set(info.get("cuda_graph_bs",[])) and set(capture_shapes)<=set(state.get("cuda_graph_bs",[])),"Top/internal actual capture list missing requested shapes")
    return {"status":"passed","top_level_request_slots_R":R,"internal_request_slots_R":state["max_running_requests"],"configured_context":context,"top_capture_shapes":info.get("cuda_graph_bs"),"internal_capture_shapes":state.get("cuda_graph_bs"),"scope":"Actual recorded top/internal configuration; perforward Graph sidecar separately proves actual replay."}


def strict_raw_round(payload, *, batch, output_len=512):
    require(type(batch) is int and batch>0,"Positive actual B required")
    inputs=payload.get("input_ids")
    outputs=payload.get("responses")
    require(isinstance(inputs,list) and len(inputs)==batch and all(isinstance(row,list) and row and all(type(token) is int and token>=0 for token in row) for row in inputs),"Missing complete input rows")
    require(isinstance(outputs,list) and len(outputs)==batch,"Missing complete responses")
    ids=[]
    normalized=[]
    for prompt,output in zip(inputs,outputs):
        meta=output.get("meta_info",{})
        rid=meta.get("id")
        require(isinstance(rid,str) and rid,"Missing native RID")
        ids.append(rid)
        require(meta.get("prompt_tokens")==len(prompt) and meta.get("completion_tokens")==output_len,"Actual prompt/output lengths mismatch")
        records=meta.get("output_token_logprobs")
        require(isinstance(records,list) and len(records)==output_len,"Full O512 LP required")
        tokens=[]
        lp=[]
        for record in records:
            require(isinstance(record,(list,tuple)) and len(record)>=2,"Malformed LP record")
            value,token=record[:2]
            require(type(value) in (float,int) and math.isfinite(value) and type(token) is int and token>=0,"Nonfinite/bool LP or malformed token")
            lp.append(value)
            tokens.append(token)
        normalized.append({"tokens":tokens,"logprobs":lp})
    require(len(set(ids))==batch,"Duplicate native response IDs")
    return inputs,normalized,ids


def compare_raw_round(left,right,*,batch,compare):
    x,a,_=strict_raw_round(left,batch=batch)
    y,b,_=strict_raw_round(right,batch=batch)
    require(x==y,"Full actual input token rows/order differ")
    result=compare([a],[b],0.02)
    require(result.get("exact_greedy_token_match") is True and result.get("logprob_atol")==0.02,"Missing exact greedy/LP.02 proof")
    return {"actual_B":batch,"output_tokens_per_request":512,"input_values_order_exact":True,**result}


@contextlib.contextmanager
def replaced(module, **values):
    old={name:getattr(module,name) for name in values}
    for name,value in values.items():
        setattr(module,name,value)
    try:
        yield
    finally:
        for name,value in old.items():
            setattr(module,name,value)


def input_witness(original, directory, context):
    counter=0
    records=[]
    def request(*args,**kwargs):
        nonlocal counter
        if len(args)>=3 and args[1]=="generate" and isinstance(args[2],dict) and "input_ids" in args[2]:
            payload=args[2]
            before=Path(directory)/f"request-{counter:04d}-beforeHTTP.json"
            binding=Path(directory)/f"request-{counter:04d}-response-binding.json"
            counter+=1
            write_new(before,{"kind":"full_actual_payload_saved_before_original_HTTP",**context,"original_payload":payload,"transport_changed":False})
            output=original(*args,**kwargs)
            responses=output if isinstance(output,list) else [output]
            ids=[row.get("meta_info",{}).get("id") for row in responses if isinstance(row,dict)]
            item={"before_HTTP":identity(before),"native_response_ids_in_original_order":ids,"transport_return_modified":False}
            write_new(binding,item)
            records.append({**item,"binding":identity(binding)})
            return output
        return original(*args,**kwargs)
    return request,records


def verify_input_witnesses(args,group,witnesses):
    found=[]
    for index in range(3):
        payload=read(args.output_dir/f"{group['id']}-round{index}.json")
        ids=[row["meta_info"]["id"] for row in payload["responses"]]
        matches=[item for item in witnesses if item["native_response_ids_in_original_order"]==ids]
        require(len(matches)==1,"Round has no unique beforeHTTP witness/RID binding")
        item=matches[0]
        require(identity(item["before_HTTP"]["path"])==item["before_HTTP"],"BeforeHTTP payload changed")
        before=read(item["before_HTTP"]["path"])
        require(before["original_payload"]["input_ids"]==payload["input_ids"],"Native round inputs differ from preHTTP saved values")
        require(before["original_payload"].get("return_logprob") is True and before["original_payload"]["sampling_params"]["max_new_tokens"]==512,"BeforeHTTP missing complete numeric generation settings")
        found.append(item)
    return {"status":"passed","full_round_payloads_before_HTTP":found}


def make_control(summary,control,R,B,arm):
    stage,args,_=summary.native_settings(control,R,arm)
    groups=summary.make_groups(stage,args,B)
    for group in groups:
        group["server_command"] += ["--cuda-graph-bs",*map(str,range(1,R+1))]
        assert_layout(group["server_command"],R,B,eager=group["eager"])
        group["external_control"]={"request_slots_R":R,"actual_batch_target_B":B,"Graph_capture_shapes":list(range(1,R+1)),"command_addition":"explicit --cuda-graph-bs1..R; frozen stage recipe unchanged"}
    return stage,args,groups


def strict_trace_wrapper(summary,original,observer,observer_identity,R,witnesses):
    def verify(group,args,B):
        result,normalized=original(group,args,B)
        native_paths=list(Path(group["trace_dir"]).glob("forward-*.jsonl"))
        require(len(native_paths)==1,"Missing unique original forward trace")
        native_rows=[json.loads(line) for line in native_paths[0].read_text().splitlines() if line.strip()]
        sidecar=Path(group["trace_dir"])/("graphmode-"+native_paths[0].stem+".ndjson")
        require(sidecar.is_file(),"Actual perforwardGraph observer evidence missing")
        graph_rows=[json.loads(line) for line in sidecar.read_text().splitlines() if line.strip()]
        required_sequences=[sequence for round_info in result["rounds"] for sequence in round_info["sequences"]]
        graph_proof=observer.validate_join(native_rows,graph_rows,expected_graph=not group["eager"],required_sequences=required_sequences,request_slots_R=R,expected_identity=observer_identity)
        info=read(args.output_dir/f"{group['id']}-server-info.json")
        result["actual_server_R_context_capture_schema"]=validate_server_info(info,R,capture_shapes=list(range(1,R+1)))
        assert_layout(group["server_command"],R,B,eager=group["eager"])
        result["actual_graph_perforward_join"]=graph_proof
        result["actual_graph_sidecar"]=identity(sidecar)
        result["request_slots_R"]=R
        result["before_HTTP_witness"]=verify_input_witnesses(args,group,witnesses)
        return result,normalized
    return verify


def parse(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--model",required=True)
    parser.add_argument("--workload",type=Path,required=True)
    parser.add_argument("--correctness-campaign",type=Path,required=True)
    parser.add_argument("--request-slots",type=int,required=True)
    parser.add_argument("--actual-batch",type=int,required=True)
    parser.add_argument("--observer-dir",type=Path)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--port",type=int,default=30000)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args(argv)
    require(14<=args.request_slots<=18 and 1<=args.actual_batch<=args.request_slots,"Use reviewed R14..18 and distinct B1..R")
    require(not args.output_dir.exists(),"Use a fresh evidence directory")
    return args


def main(argv=None):
    selected=parse(argv)
    source=selected.source.resolve()
    summary_path=source/"benchmark/xm_sparse/summary_batch_correctness.py"
    summary=load(summary_path,"xm_frozen017_large_cpu033")
    require(posix_source_fingerprint(source)==CORE,"Frozen source017 core identity mismatch")
    R,B=selected.request_slots,selected.actual_batch
    control=SimpleNamespace(model=selected.model,workload=selected.workload.resolve(),correctness_campaign=selected.correctness_campaign.resolve(),input_len=16384,batch_sizes=[B],output_len=512,max_total_tokens=98304,capacity_ratio=8,port=selected.port,logprob_atol=0.02,output_dir=selected.output_dir.resolve())
    control.output_dir.mkdir(parents=True,exist_ok=False)
    report={"kind":"independent_original_FI_CPU_DDR_three_arm_exactR_B_equivalence", "status":"planned", "source_marker":MARKER,"source_fingerprint":CORE,"request_slots_R":R,"actual_B_target":B,"O":512,"context":16898,"metadata_context":16902,"P":265,"fixed_physical_slots":98304,"ratio":8,"small_HBM_precursor":{"status":"pending","path":str(control.correctness_campaign)},"cases":[],"comparisons":[],"external_tool":identity(Path(__file__)),"frozen_native_tool":identity(summary_path),"large_batch_full_HBM_model_proof":False,"performance_result":False,"input_before_HTTP_transport_changed":False,"native_generic_scope_text_not_reinterpreted":True,"reference_scope":"Actual stages/observed commands govern this external control: originalFI CPU-DDR resident-Quest reference versus fused/combined; frozen summary.execute_native generic samefused scope text is not a description of this adapted comparison."}
    output=control.output_dir/"largeCPU-control033.json"
    summary.CAMPAIGN.write(output,report)
    measured={}
    settings={}
    try:
        observer=None
        if selected.execute:
            require(read(source/".mpu-source.json")==MARKER,"Execute only deployed exact frozen017 marker")
            require(selected.observer_dir is not None,"Frozen Graph observer required before execution")
            observer_dir=selected.observer_dir.resolve()
            require(identity(observer_dir/"identity.json")["sha256"]=="87e5ee5c28ee6e97aa21b5c906c6326cd8dfb9fe4fedc2fd1fb8a0e16a5d3bb3","Observer freeze identity changed")
            observer_identity=read(observer_dir/"identity.json")
            require(identity(observer_dir/"xm_graph_observer031.py")["sha256"]==observer_identity["observer_sha256"] and identity(observer_dir/"sitecustomize.py")["sha256"]==observer_identity["sitecustomize_sha256"],"Observer bootstrap/module bytes changed")
            require(Path(observer_identity["source_root"]).resolve()==source,"Observer source root differs from executed source")
            observer=load(observer_dir/"xm_graph_observer031.py","xm_graph033_validation")
            config_path=Path(control.model)/"config.json"
            config=read(config_path)
            require((config.get("num_hidden_layers"),config.get("num_attention_heads"),config.get("num_key_value_heads"),config.get("head_dim"))==(48,32,4,128),"Actual model config is not Qwen3-30B BF16 KV shape")
            report["actual_model_config"]=identity(config_path)
            report["actual_model_path"]=str(Path(control.model).resolve())
            report["observer_identity"]=identity(observer_dir/"identity.json")
            with replaced(summary,ARMS=ARMS):
                report["small_HBM_precursor"]={"status":"passed",**summary.small_hbm_gate(control)}
        for arm in ARMS:
            stage,args,groups=make_control(summary,control,R,B,arm)
            case={"arm":arm,"stage":stage,"request_slots_R":R,"actual_B_target":B,"groups":groups,"status":"planned","native_manifest":str(args.output_dir/"manifest.json")}
            report["cases"].append(case)
            summary.CAMPAIGN.write(output,report)
            if not selected.execute:
                continue
            original_env=summary.RUN.COMMON.subprocess_env
            def instrumented_env():
                env=original_env()
                env["PYTHONPATH"]=str(observer_dir)+os.pathsep+env.get("PYTHONPATH","")
                env["SGLANG_XM_GRAPH_OBSERVER_ENABLED"]="1"
                env["SGLANG_XM_GRAPH_OBSERVER_IDENTITY"]=str(observer_dir/"identity.json")
                return env
            witnessed,receipts=input_witness(summary.RUN.COMMON.request_json,control.output_dir/("inputs-"+arm),{"arm":arm,"request_slots_R":R,"target_actual_B":B,"source_marker":MARKER})
            verified=strict_trace_wrapper(summary,summary.verify_round_trace,observer,observer_identity,R,receipts)
            case["status"]="running"
            summary.CAMPAIGN.write(output,report)
            with replaced(summary.RUN.COMMON,subprocess_env=instrumented_env,request_json=witnessed), replaced(summary,verify_round_trace=verified):
                measured[arm]=summary.execute_native(stage,args,groups,B)
            case["status"]="success"
            case["all_generate_preHTTP_witnesses"]=receipts
            settings[arm]=args
            summary.CAMPAIGN.write(output,report)
        if selected.execute:
            baseline=measured["baseline"]
            for arm in ARMS[1:]:
                for left,right in zip(baseline["groups"],measured[arm]["groups"]):
                    require(left["eager"]==right["eager"] and left["rounds"]==right["rounds"],"Different actual mode/rounds")
                    require(left.get("status")==right.get("status")=="success","Incomplete native groups")
                    require(left["capacity"][0]["physical_compute_slots"]==right["capacity"][0]["physical_compute_slots"]==98304,"Control physical allocations differ")
                    for index in range(3):
                        x=read(settings["baseline"].output_dir/f"{left['id']}-round{index}.json")
                        y=read(settings[arm].output_dir/f"{right['id']}-round{index}.json")
                        report["comparisons"].append({"reference_arm":"baseline","arm":arm,"eager":left["eager"],"round":index,"request_slots_R":R,**compare_raw_round(x,y,batch=B,compare=summary.CORRECTNESS.COMPARE.compare)})
            report["status"]="success"
            report["numeric_output_tokens_verified"]=512
    except (ValueError,RuntimeError,OSError,ImportError,KeyboardInterrupt) as error:
        report.update(status="failed",error=str(error))
        for case in report["cases"]:
            if case["status"]=="running":
                case["status"]="failed"
    finally:
        require(posix_source_fingerprint(source)==CORE,"Frozen source changed during control")
        summary.CAMPAIGN.write(output,report)
    print(output)
    return 2 if report["status"]=="failed" else 0


if __name__=="__main__":
    raise SystemExit(main())
