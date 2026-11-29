"""Baseline eager-only same-QKV capture; writes tensor artifacts only at idle."""
import contextlib
import hashlib
import json
import os
import threading
from pathlib import Path

LOCAL=threading.local()
LAYERS=(0,23,38,47)
ORDINALS=(1,65)
MARKER={"source_commit":"3ca21f0089b30e13b254491f2b086f073ad11f10","source_archive_sha256":"0398ab41b5220aa08fc083a3668541483bd967638270cea31e06cd45a9368e84","provenance":"git_archive"}


def require(condition,message):
    if not condition:raise ValueError(message)


def identity(path):
    data=Path(path).read_bytes()
    return {"path":str(path),"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}


def validate_config(config):
    require(config.get("kind")=="source017_baseline_eager_localQKV_capture034","Wrong capture kind")
    require(config.get("source_marker")==MARKER,"Wrong frozen source marker")
    R,B=config.get("request_slots_R"),config.get("actual_batch_B")
    require(type(R) is int and type(B) is int and 14<=R<=18 and 1<=B<=R,"Invalid distinct R/B")
    require(config.get("layers")==list(LAYERS) and config.get("decode_ordinals")==list(ORDINALS),"Changed four-layer/two-ordinal coverage")
    require((config.get("input_len"),config.get("output_len"),config.get("context_len"),config.get("summary_pages"))==(16384,512,16898,265),"Wrong O512 context/P")
    require(config.get("baseline_eager_only") is True and config.get("performance_result") is False,"Capture is diagnostic eager-only")
    return config


def validate_capture_rows(rows,config):
    validate_config(config)
    expected={(ordinal,layer) for ordinal in ORDINALS for layer in LAYERS}
    observed=[(row.get("decode_ordinal"),row.get("layer")) for row in rows]
    require(len(observed)==len(expected) and set(observed)==expected,"Missing/duplicate QKV coverage")
    for row in rows:
        require(row.get("request_slots_R")==config["request_slots_R"] and row.get("actual_batch_B")==config["actual_batch_B"],"Captured R/B layout changed")
        require(row.get("source_marker")==config["source_marker"] and row.get("selected_payload_exact") is True,"Captured source/payload mismatch")
        ids=row.get("request_ids")
        require(isinstance(ids,list) and len(ids)==config["actual_batch_B"] and len(set(ids))==len(ids),"Invalid captured request IDs")
        require(type(row.get("sequence")) is int and row["sequence"]>=0 and row.get("forward_mode")=="decode","Missing actual native sequence")
        require(row.get("seq_lens")==[config["input_len"]+row["decode_ordinal"]]*config["actual_batch_B"],"Context/ordinal mismatch")
        require(row.get("actual_lens")==[2048]*config["actual_batch_B"],"Incomplete selected topk payload")
        require(row.get("reference_returned") is True and row.get("resolver_calls")==1 and row.get("raw_output_modified") is False,"Capture changed original FI output/resolve path")
        require(row.get("performance_result") is False,"QKV capture cannot be a performance sample")
    sets={tuple(row["request_ids"]) for row in rows}
    require(len(sets)==1,"Capture changed cohort membership/order")
    return {"status":"passed_eager_baseline_sameQKV_capture_metadata", "snapshots":len(rows),"request_slots_R":config["request_slots_R"],"actual_batch_B":config["actual_batch_B"],"coverage":sorted(expected),"performance_result":False,"full_model_HBM_proof":False}


def install_backend(cls,config):
    import torch
    from sglang.srt.observability.mpu_stage_timing import MPUStageForwardTimer
    validate_config(config)
    require(not getattr(cls,"_xm_local_qkv034",False),"Repeated QKV instrumentation")
    original=cls._run_separate_attention
    original_wrap=MPUStageForwardTimer.wrap
    original_flush=MPUStageForwardTimer.flush_idle
    counters={}
    pending=[]
    saved=[]
    seen=set()
    cohort=None
    output=Path(config["output_dir"])/f"worker-pid{os.getpid()}"

    @contextlib.contextmanager
    def wrap(timer,batch):
        require(getattr(LOCAL,"current",None) is None,"Nested stage forward unsupported")
        ids=[req.rid for req in batch.reqs]
        mode=batch.forward_mode.name.lower()
        key=tuple(ids)
        current={"sequence":timer._sequence,"request_ids":ids,"forward_mode":mode,"actual_batch_B":len(ids),"decode_ordinal":counters.get(key,0)+1 if mode=="decode" else None}
        LOCAL.current=current
        successful=False
        try:
            with original_wrap(timer,batch):
                yield
                successful=True
        finally:
            if successful and mode=="decode":counters[key]=current["decode_ordinal"]
            LOCAL.current=None

    def capture(backend,q,layer,forward_batch,topk_token_positions):
        nonlocal cohort
        current=getattr(LOCAL,"current",None)
        eligible=current is not None and current["forward_mode"]=="decode" and current["actual_batch_B"]==config["actual_batch_B"] and current["decode_ordinal"] in ORDINALS and layer.layer_id in LAYERS
        lengths=None
        if eligible:
            require(not torch.cuda.is_current_stream_capturing(),"QKV capture cannot read tensors inside Graph capture")
            lengths=getattr(forward_batch,"seq_lens_cpu",None)
            if lengths is None:lengths=forward_batch.seq_lens.detach().cpu()
            eligible=lengths.tolist()==[config["input_len"]+current["decode_ordinal"]]*config["actual_batch_B"] and (cohort is None or tuple(current["request_ids"])==cohort)
            if eligible and cohort is None:cohort=tuple(current["request_ids"])
        if eligible:
            require(backend.xm_fused_retrieval_attention is False and getattr(backend.quest,"bounds_tier",None) is None,"Original resident-Quest FI baseline required")
            require(backend.max_bs==config["request_slots_R"] and backend._current_bs==config["actual_batch_B"],"Backend R/B layout mismatch")
            require(all(getattr(layer,name,None) in (None,1) for name in ("k_scale_float","v_scale_float")),"Local BF16 QKV replay does not support quantized scales")
        reference=original(backend,q,layer,forward_batch,topk_token_positions)
        if not eligible:return reference
        B=config["actual_batch_B"]
        key=(current["decode_ordinal"],layer.layer_id)
        require(key not in seen,"Repeated requested QKV snapshot")
        seen.add(key)
        actual=backend._actual_lens_buf[:B].detach().cpu()
        require(actual.tolist()==[2048]*B,"QKV supplement requires complete2048 selection per request")
        seq_lens=lengths.tolist()
        require(seq_lens==[config["input_len"]+current["decode_ordinal"]]*B,"Captured ordinal/input lengths differ")
        indices=backend._kv_indices_buf[:B*2048].view(B,2048).clone()
        raw_k,raw_v=forward_batch.token_to_kv_pool.get_kv_buffer(layer.layer_id)
        keys=raw_k[indices.long()].detach().cpu()
        values=raw_v[indices.long()].detach().cpu()
        positions=topk_token_positions[:B].clone()
        host_locs=backend.coord.req_to_host_pool[forward_batch.req_pool_indices[:B,None].long(),positions.clamp_min(0).long()].detach().cpu()
        backed=(host_locs>=0)&(positions.detach().cpu()>=0)
        require(backed.any().item(),"Missing real historical DDR-backed selection")
        pool=backend.coord.mem_pool_host
        expected_k=pool.k_buffer[layer.layer_id][host_locs[backed].long()].clone()
        expected_v=pool.v_buffer[layer.layer_id][host_locs[backed].long()].clone()
        payload_exact=torch.equal(keys[backed],expected_k) and torch.equal(values[backed],expected_v)
        require(payload_exact,"Original FI resolved rows disagree with actual DDR payload")
        stats={**current,"layer":layer.layer_id,"request_slots_R":config["request_slots_R"],"source_marker":config["source_marker"],"seq_lens":seq_lens,"actual_lens":actual.tolist(),"selected_payload_exact":True,"selected_backed_tokens":int(backed.sum()),"scaling":layer.scaling,"logits_soft_cap":getattr(layer,"logit_cap",0.0) or 0.0,"max_abs_output_error":0.0,"reference_returned":True,"resolver_calls":1,"raw_output_modified":False,"performance_result":False,"instrumentation":"Extra GPU selected-row gather and synchronous CPUtensor copies; buffered untilidle, baseline eager diagnostics only"}
        blob={"q":q.detach().cpu(),"selected_k":keys,"selected_v":values,"valid":torch.ones((B,2048),dtype=torch.bool),"host_backed":backed,"host_k_selected":expected_k,"host_v_selected":expected_v,"device_locs":indices.detach().cpu(),"topk_positions":positions.detach().cpu(),"host_locs":host_locs,"actual_lens":actual,"reference_output":reference.detach().cpu(),"stats":stats,"scope":"Original FI baseline unchanged output; same-selected-QKV localHBM kernel supplement only"}
        pending.append((stats,blob))
        return reference

    def flush(timer):
        original_flush(timer)
        if not pending:return
        output.mkdir(parents=True,exist_ok=True)
        for stats,blob in pending:
            path=output/f"ordinal{stats['decode_ordinal']:03d}-layer{stats['layer']:02d}-pid{os.getpid()}.pt"
            with path.open("xb") as stream:
                torch.save(blob,stream)
                stream.flush();os.fsync(stream.fileno())
            saved.append({**stats,"snapshot":identity(path)})
        pending.clear()
        manifest=output/"capture.ndjson"
        with manifest.open("a",encoding="utf-8") as stream:
            for row in saved:
                if not row.get("written"):
                    stream.write(json.dumps(row,allow_nan=False)+"\n")
                    row["written"]=True
            stream.flush();os.fsync(stream.fileno())

    cls._run_separate_attention=capture
    cls._xm_local_qkv034=True
    MPUStageForwardTimer.wrap=wrap
    MPUStageForwardTimer.flush_idle=flush


def install_import_hook(config_path):
    import importlib.abc
    import importlib.machinery
    import sys
    config=json.loads(Path(config_path).read_text(encoding="utf-8"))
    validate_config(config)
    require(identity(__file__)["sha256"]==config["capture_module_sha256"],"Capture module bytes changed")
    source=Path(config["source_root"])
    require(json.loads((source/".mpu-source.json").read_text())==config["source_marker"],"Deployed source marker changed")
    target="sglang.srt.layers.attention.flashinfer_hisparse_backend"
    require(target not in sys.modules,"Capture hook installed after backend import")
    class Loader(importlib.abc.Loader):
        def __init__(self,original,origin):self.original=original;self.origin=origin
        def create_module(self,spec):return self.original.create_module(spec)
        def exec_module(self,module):
            require(Path(self.origin).resolve().is_relative_to(source.resolve()),"Unexpected backend source root")
            require(identity(self.origin)["sha256"]==config["backend_module_sha256"],"Backend source bytes changed")
            self.original.exec_module(module)
            install_backend(module.FlashInferHiSparseDecodeBackend,config)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self,fullname,path=None,target_object=None):
            if fullname!=target:return None
            spec=importlib.machinery.PathFinder.find_spec(fullname,path)
            require(spec is not None and spec.loader is not None,"Backend import unavailable")
            spec.loader=Loader(spec.loader,spec.origin)
            return spec
    sys.meta_path.insert(0,Finder())
