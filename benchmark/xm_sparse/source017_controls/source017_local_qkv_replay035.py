"""Strict local-HBM same-QKV supplement using frozen017 replay, plan by default."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path


def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def require(condition,message):
    if not condition:raise ValueError(message)


def identity(path):
    data=Path(path).read_bytes()
    return {"path":str(path),"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}


def strict_replay_record(record):
    for key in ("same_dense_fi_vs_saved_fi","mma_vs_fi","mapped_vs_hot","graph_hot_vs_fi","graph_mapped_vs_fi"):
        error=record.get(key,{})
        require(error.get("torch_equal") is True and error.get("unequal")==0 and error.get("max_abs")==0 and error.get("rms")==0,f"Same-QKV exact arithmetic gate failed: {key}")
        require(all(type(error.get(value)) in (int,float) and math.isfinite(error[value]) for value in ("max_abs","rms")),"Nonfinite replay error")
    for key in ("mapped_refill_k_exact","mapped_refill_v_exact","graph_refill_k_exact","graph_refill_v_exact","graph_addresses_stable"):
        require(record.get(key) is True,f"Missing exact payload/refill/Graph pointer gate: {key}")
    require(record.get("fused_model_correctness_verified") is False and record.get("performance_result") is False,"Replay scope must remain local attention only")
    return {"status":"passed_exact_same_selected_QKV_localHBM_and_mappedDDR", "model_logprob_atol_not_reused_for_attention_units":True, "full_model_HBM_proof":False,"performance_result":False}


def validate_native_binding(rows,native):
    require(native and native[0].get("type")=="session" and native[-1].get("type")=="idle_flush","Incomplete native trace")
    forwards=[row for row in native if row.get("type")=="forward"]
    require([row.get("sequence") for row in forwards]==list(range(len(forwards))) and native[-1].get("last_sequence")==len(forwards)-1,"Incomplete/reordered native sequence")
    prefill={};decode={};by_sequence={}
    for forward in forwards:
        ids=forward.get("request_ids",[])
        require(len(ids)==len(set(ids)) and forward.get("success") is True,"Invalid actual forward membership/outcome")
        if forward["forward_mode"]=="extend":
            require(len(forward["extend_lens"])==len(ids),"Missing actual prefill accounting")
            for rid,count in zip(ids,forward["extend_lens"]):prefill[rid]=prefill.get(rid,0)+count
        elif forward["forward_mode"]=="decode":
            for rid in ids:decode[rid]=decode.get(rid,0)+1
        by_sequence[forward["sequence"]]=(forward,dict(prefill),dict(decode))
    for row in rows:
        require(row["sequence"] in by_sequence,"QKV capture missing actual native sequence")
        forward,prefill_seen,decode_seen=by_sequence[row["sequence"]]
        require(forward["forward_mode"]=="decode" and forward["request_ids"]==row["request_ids"],"QKV/native request order differs")
        require(all(prefill_seen.get(rid)==16384 and decode_seen.get(rid)==row["decode_ordinal"] for rid in row["request_ids"]),"QKV capture does not match perrequest completeprefill/decode ordinal")
    return {"status":"passed_complete_native_QKV_sequence_RID_ordinal_binding", "snapshots":len(rows),"unique_capture_sequences":sorted({row["sequence"] for row in rows})}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--capture-config",type=Path,required=True)
    parser.add_argument("--capture-dir",type=Path,required=True)
    parser.add_argument("--native-trace",type=Path,required=True)
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--execute",action="store_true")
    args=parser.parse_args(argv)
    require(not args.output_dir.exists(),"Use fresh replay evidence directory")
    helper=Path(__file__).parent
    capture=load(helper/"local_qkv034/xm_local_qkv034.py","xm_qkv035_capture_validation")
    control=load(helper/"source017_large_cpu_control033.py","xm_qkv035_source_validation")
    config=json.loads(args.capture_config.read_text())
    rows=[json.loads(line) for path in args.capture_dir.glob("worker-pid*/capture.ndjson") for line in path.read_text().splitlines() if line.strip()]
    proof=capture.validate_capture_rows(rows,config)
    native=[json.loads(line) for line in args.native_trace.read_text().splitlines() if line.strip()]
    binding=validate_native_binding(rows,native)
    for row in rows:require(identity(row["snapshot"]["path"])==row["snapshot"],"Captured snapshot bytes changed")
    require(control.posix_source_fingerprint(args.source)==control.CORE,"Frozen core changed")
    report={"kind":"source017_real_baseline_QKV_localHBM_replay", "status":"planned", "capture_metadata":proof,"native_binding":binding,"source_marker":control.MARKER,"capture_config":identity(args.capture_config),"native_trace":identity(args.native_trace),"snapshots":[row["snapshot"] for row in rows],"records":[],"full_model_HBM_proof":False,"performance_result":False,"kernel_arithmetic_policy":"Exact FI/MMA/hot/mapped eager+Graph with exactrefill; modelLP.02 is not an attentiontensor tolerance","helper":identity(__file__)}
    args.output_dir.mkdir(parents=True,exist_ok=False)
    output=args.output_dir/"localQKV-replay035.json"
    try:
        if args.execute:
            require(json.loads((args.source/".mpu-source.json").read_text())==control.MARKER,"Wrong deployed archive marker")
            probe=load(args.source/"benchmark/xm_sparse/probe_mma_snapshot.py","xm_frozen017_localHBM035")
            report["frozen_probe"]=identity(args.source/"benchmark/xm_sparse/probe_mma_snapshot.py")
            for row in rows:
                view=args.output_dir/f"ordinal{row['decode_ordinal']}-layer{row['layer']}-one-snapshot-view"
                view.mkdir()
                target=view/f"step0-layer{row['layer']}.pt"
                os.link(row["snapshot"]["path"],target)
                records=probe.replay_snapshots(view,include_graph=True)
                require(len(records)==1 and records[0]["snapshot_sha256"]==row["snapshot"]["sha256"],"Wrong original snapshot replayed")
                gate=strict_replay_record(records[0])
                report["records"].append({"original_snapshot":row["snapshot"],"native_sequence":row["sequence"],"decode_ordinal":row["decode_ordinal"],"layer":row["layer"],"record":records[0],"strict_gate":gate})
            report["status"]="passed_exact_localHBM_attention_supplement"
    except (ValueError,RuntimeError,OSError,ImportError) as error:
        report.update(status="failed",error=str(error))
    finally:
        with output.open("x",encoding="utf-8") as stream:
            json.dump(report,stream,indent=2,allow_nan=False);stream.write("\n")
        require(control.posix_source_fingerprint(args.source)==control.CORE,"Frozen core changed during replay")
    print(output)
    return 2 if report["status"]=="failed" else 0


if __name__=="__main__":raise SystemExit(main())
