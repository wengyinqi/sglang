import contextlib
import copy
import importlib.util
import sys
import os
from pathlib import Path
from types import ModuleType,SimpleNamespace
import pytest

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

HERE=Path(__file__).parent
QKVDIR=Path(os.environ.get("XM_QKV_BOOTSTRAP_DIR",str(HERE/"local_qkv037")))
C=load(QKVDIR/"xm_local_qkv034.py","qkv_capture_test034")
R=load(HERE/"source017_local_qkv_replay035.py","qkv_replay_test035")
W=load(HERE/"source017_large_cpu_qkv_control036.py","qkv_wrapper_test036")

def config(tmp_path):
    return {"kind":"source017_baseline_eager_localQKV_capture034","source_marker":dict(C.MARKER),"request_slots_R":14,"actual_batch_B":14,"layers":[0,23,38,47],"decode_ordinals":[1,65],"input_len":16384,"output_len":512,"context_len":16898,"summary_pages":265,"baseline_eager_only":True,"performance_result":False,"output_dir":str(tmp_path/"captures")}

def rows_and_trace(tmp_path):
    settings=config(tmp_path);ids=[f"RID{i}" for i in range(14)]
    forwards=[]
    for rid in ids:
        for _ in range(4):forwards.append({"type":"forward","sequence":len(forwards),"request_ids":[rid],"forward_mode":"extend","extend_lens":[4096],"success":True})
    rows=[]
    for ordinal in range(1,66):
        sequence=len(forwards)
        forwards.append({"type":"forward","sequence":sequence,"request_ids":ids,"forward_mode":"decode","extend_lens":None,"success":True})
        if ordinal in (1,65):
            for layer in (0,23,38,47):rows.append({"decode_ordinal":ordinal,"layer":layer,"request_slots_R":14,"actual_batch_B":14,"source_marker":dict(C.MARKER),"selected_payload_exact":True,"request_ids":ids,"sequence":sequence,"forward_mode":"decode","seq_lens":[16384+ordinal]*14,"actual_lens":[2048]*14,"reference_returned":True,"resolver_calls":1,"raw_output_modified":False,"performance_result":False})
    trace=[{"type":"session"},*forwards,{"type":"idle_flush","last_sequence":len(forwards)-1}]
    return settings,rows,trace

def replay_record():
    record={key:{"torch_equal":True,"unequal":0,"max_abs":0,"rms":0} for key in ("same_dense_fi_vs_saved_fi","mma_vs_fi","mapped_vs_hot","graph_hot_vs_fi","graph_mapped_vs_fi")}
    record.update({key:True for key in ("mapped_refill_k_exact","mapped_refill_v_exact","graph_refill_k_exact","graph_refill_v_exact","graph_addresses_stable")})
    record.update(fused_model_correctness_verified=False,performance_result=False)
    return record

def test_complete_eight_snapshots_bind_native_ordinals(tmp_path):
    settings,rows,trace=rows_and_trace(tmp_path)
    assert C.validate_capture_rows(rows,settings)["snapshots"]==8
    assert R.validate_native_binding(rows,trace)["unique_capture_sequences"]==[56,120]
    assert R.strict_replay_record(replay_record())["status"].startswith("passed")

@pytest.mark.parametrize("change",[{"source_marker":{}},{"request_slots_R":13},{"actual_batch_B":15},{"layers":[0,23,47]},{"decode_ordinals":[1]},{"output_len":128},{"summary_pages":259},{"baseline_eager_only":False},{"performance_result":True}])
def test_bad_capture_configuration_rejected(tmp_path,change):
    settings=config(tmp_path);settings.update(change)
    with pytest.raises(ValueError):C.validate_config(settings)

@pytest.mark.parametrize("kind",["missing","duplicate","wrongB","wrongOrdinal","nonexactPayload","outputChanged","doubleResolve","cohortChange"])
def test_bad_snapshot_metadata_rejected(tmp_path,kind):
    settings,rows,_=rows_and_trace(tmp_path)
    if kind=="missing":rows.pop()
    if kind=="duplicate":rows[-1]=copy.deepcopy(rows[0])
    if kind=="wrongB":rows[0]["actual_batch_B"]=13
    if kind=="wrongOrdinal":rows[0]["seq_lens"]=[16384]*14
    if kind=="nonexactPayload":rows[0]["selected_payload_exact"]=False
    if kind=="outputChanged":rows[0]["raw_output_modified"]=True
    if kind=="doubleResolve":rows[0]["resolver_calls"]=2
    if kind=="cohortChange":rows[0]["request_ids"]=list(reversed(rows[0]["request_ids"]))
    with pytest.raises(ValueError):C.validate_capture_rows(rows,settings)

@pytest.mark.parametrize("kind",["missingNative","changedRID","changedOrdinal","prefillIncomplete","missingIdle"])
def test_bad_native_bindings_rejected(tmp_path,kind):
    _,rows,trace=rows_and_trace(tmp_path)
    if kind=="missingNative":rows[0]["sequence"]=999
    if kind=="changedRID":rows[0]["request_ids"]=list(reversed(rows[0]["request_ids"]))
    if kind=="changedOrdinal":rows[0]["decode_ordinal"]=2
    if kind=="prefillIncomplete":trace[1]["extend_lens"]=[4095]
    if kind=="missingIdle":trace.pop()
    with pytest.raises(ValueError):R.validate_native_binding(rows,trace)

@pytest.mark.parametrize("kind",["MMAerror","missingGraph","refillFailure","nonfinite","modelScope","boolMetric"])
def test_local_arithmetic_payload_scope_rejection(kind):
    record=replay_record()
    if kind=="MMAerror":record["mma_vs_fi"]["max_abs"]=0.001
    if kind=="missingGraph":record.pop("graph_hot_vs_fi")
    if kind=="refillFailure":record["mapped_refill_k_exact"]=False
    if kind=="nonfinite":record["mma_vs_fi"]["rms"]=float("nan")
    if kind=="modelScope":record["fused_model_correctness_verified"]=True
    if kind=="boolMetric":record["mma_vs_fi"]["max_abs"]=False
    with pytest.raises(ValueError):R.strict_replay_record(record)

def install_fake(monkeypatch,tmp_path,*,capturing):
    torch=ModuleType("torch");torch.cuda=SimpleNamespace(is_current_stream_capturing=lambda:capturing)
    monkeypatch.setitem(sys.modules,"torch",torch)
    class Timer:
        def __init__(self):self._sequence=0;self.original_wraps=0;self.original_flushes=0
        @contextlib.contextmanager
        def wrap(self,batch):
            self.original_wraps+=1;self._sequence+=1;yield
        def flush_idle(self):self.original_flushes+=1
    for name in ("sglang","sglang.srt","sglang.srt.observability"):
        package=ModuleType(name);package.__path__=[];monkeypatch.setitem(sys.modules,name,package)
    module=ModuleType("sglang.srt.observability.mpu_stage_timing");module.MPUStageForwardTimer=Timer
    monkeypatch.setitem(sys.modules,module.__name__,module)
    class Backend:
        def __init__(self):self.calls=0
        def _run_separate_attention(self,*args):self.calls+=1;return "originalFIoutput"
    C.install_backend(Backend,config(tmp_path))
    return Timer,Backend

def test_hook_chains_original_once_and_warmup_touches_no_tensors(monkeypatch,tmp_path):
    Timer,Backend=install_fake(monkeypatch,tmp_path,capturing=False)
    timer,backend=Timer(),Backend()
    batch=SimpleNamespace(reqs=[SimpleNamespace(rid="warmup")],forward_mode=SimpleNamespace(name="EXTEND"))
    with timer.wrap(batch):assert backend._run_separate_attention(None,SimpleNamespace(layer_id=0),None,None)=="originalFIoutput"
    timer.flush_idle()
    assert (backend.calls,timer.original_wraps,timer.original_flushes)==(1,1,1)
    assert not (tmp_path/"captures").exists()

def test_graph_capture_rejected_before_tensor_or_resolver_access(monkeypatch,tmp_path):
    Timer,Backend=install_fake(monkeypatch,tmp_path,capturing=True)
    timer,backend=Timer(),Backend()
    batch=SimpleNamespace(reqs=[SimpleNamespace(rid=f"RID{i}") for i in range(14)],forward_mode=SimpleNamespace(name="DECODE"))
    with pytest.raises(ValueError):
        with timer.wrap(batch):backend._run_separate_attention(None,SimpleNamespace(layer_id=0),None,None)
    assert backend.calls==0 and C.LOCAL.current is None
    assert not (tmp_path/"captures").exists()

def test_only_baseline_eager_instrumented():
    baseline={"xm_fused_retrieval_attention":False,"xm_quest_bounds_offload":False,"xm_prefetch_protect":False}
    import json
    def command(config,eager=True):return ["python","--hisparse-config",json.dumps(config)]+(["--disable-cuda-graph"] if eager else [])
    assert W.is_baseline_eager(command(baseline))
    assert not W.is_baseline_eager(command(baseline,False))
    for changed in ({"xm_fused_retrieval_attention":True},{"xm_quest_bounds_offload":True},{"xm_prefetch_protect":True}):
        candidate=dict(baseline);candidate.update(changed)
        assert not W.is_baseline_eager(command(candidate))

def test_frozen_package_hash_rejects_changed_bootstrap(tmp_path):
    import shutil
    package=tmp_path/"package";shutil.copytree(QKVDIR,package)
    W.validate_package(package)
    with (package/"sitecustomize.py").open("a") as stream:stream.write("\n# changed\n")
    with pytest.raises(ValueError):W.validate_package(package)

def cpu_hook_environment(monkeypatch,tmp_path,*,bad_host=False,bad_R=False):
    import json
    import torch
    G=load(HERE/"graph_observer031/xm_graph_observer031.py","actualGraph_chain_test034")
    monkeypatch.setattr(torch.cuda,"is_current_stream_capturing",lambda:False)
    class Timer:
        def __init__(self):
            self._sequence=0;self.path=tmp_path/"forward-cpu-fixture.jsonl";self.pending=[];self.wraps=0;self.flushes=0
            self.path.write_text(json.dumps({"type":"session"})+"\n")
        @contextlib.contextmanager
        def wrap(self,batch):
            self.wraps+=1
            row={"type":"forward","sequence":self._sequence,"request_ids":[r.rid for r in batch.reqs],"forward_mode":batch.forward_mode.name.lower(),"extend_lens":getattr(batch,"extend_lens",None),"success":False}
            self._sequence+=1
            try:yield;row["success"]=True
            finally:self.pending.append(row)
        def flush_idle(self):
            self.flushes+=1
            with self.path.open("a") as stream:
                for row in self.pending:stream.write(json.dumps(row)+"\n")
                stream.write(json.dumps({"type":"idle_flush","last_sequence":self._sequence-1})+"\n")
            self.pending.clear()
    for name in ("sglang","sglang.srt","sglang.srt.observability"):
        package=ModuleType(name);package.__path__=[];monkeypatch.setitem(sys.modules,name,package)
    timing=ModuleType("sglang.srt.observability.mpu_stage_timing");timing.MPUStageForwardTimer=Timer
    monkeypatch.setitem(sys.modules,timing.__name__,timing)
    graph_identity=json.loads((HERE/"graph_observer031/identity.json").read_text())
    G.patch_timer(Timer,graph_identity)
    keys=torch.arange(2048*4*128,dtype=torch.float32).view(2048,4,128).remainder(13).to(torch.bfloat16)
    values=keys.clone();hot_keys=keys.clone();hot_values=values.clone()
    if bad_host:hot_keys[0,0,0]+=1
    class Backend:
        def __init__(self):
            self.calls=0;self.max_bs=13 if bad_R else 14;self._current_bs=1;self.xm_fused_retrieval_attention=False;self.quest=SimpleNamespace(bounds_tier=None)
            self._actual_lens_buf=torch.tensor([2048]);self._kv_indices_buf=torch.arange(2048,dtype=torch.int32)
            self.coord=SimpleNamespace(req_to_host_pool=torch.arange(2048).view(1,-1),mem_pool_host=SimpleNamespace(k_buffer=[keys]*48,v_buffer=[values]*48))
        def _run_separate_attention(self,q,*args):self.calls+=1;return q.view(1,-1)
    settings=config(tmp_path);settings["actual_batch_B"]=1
    C.install_backend(Backend,settings)
    backend=Backend()
    class Runner:
        graph_runner=None
        def forward(self,batch):
            if batch.forward_mode.name=="DECODE":
                for layer in (0,23,38,47):backend._run_separate_attention(torch.ones((1,32,128),dtype=torch.bfloat16),SimpleNamespace(layer_id=layer,scaling=128**-0.5),batch,torch.arange(2048).view(1,-1))
            return SimpleNamespace(can_run_graph=False)
    G.patch_runner(Runner)
    pool=SimpleNamespace(get_kv_buffer=lambda layer:(hot_keys,hot_values))
    def forward(timer,runner,rid,*,mode,ordinal=1,prefill=4096,seq_len=None):
        batch=SimpleNamespace(reqs=[SimpleNamespace(rid=rid)],forward_mode=SimpleNamespace(name=mode),batch_size=1,extend_lens=[prefill] if mode=="EXTEND" else None,seq_lens_cpu=torch.tensor([seq_len if seq_len is not None else 16384+ordinal]),req_pool_indices=torch.tensor([0]),token_to_kv_pool=pool)
        with timer.wrap(batch):runner.forward(batch)
    return settings,Timer(),Runner(),backend,forward,G,graph_identity

def test_real_CPU_tensor_hook_first_long_cohort_and031_bool_chain(monkeypatch,tmp_path):
    import json
    settings,timer,runner,backend,forward,G,graph_identity=cpu_hook_environment(monkeypatch,tmp_path)
    forward(timer,runner,"shortFirst",mode="EXTEND",prefill=65)
    forward(timer,runner,"shortFirst",mode="DECODE",ordinal=1,seq_len=66)
    for _ in range(4):forward(timer,runner,"longA",mode="EXTEND")
    for ordinal in range(1,66):forward(timer,runner,"longA",mode="DECODE",ordinal=ordinal)
    forward(timer,runner,"shortB",mode="EXTEND",prefill=65)
    forward(timer,runner,"shortB",mode="DECODE",ordinal=1)
    for _ in range(4):forward(timer,runner,"longC",mode="EXTEND")
    forward(timer,runner,"longC",mode="DECODE",ordinal=1)
    assert not list(tmp_path.rglob("*.pt")) and not list(tmp_path.glob("graphmode-*"))
    timer.flush_idle()
    rows=[json.loads(line) for path in (tmp_path/"captures").glob("worker-pid*/capture.ndjson") for line in path.read_text().splitlines()]
    assert len(rows)==8 and {tuple(row["request_ids"]) for row in rows}=={("longA",)}
    C.validate_capture_rows(rows,settings)
    native=[json.loads(line) for line in timer.path.read_text().splitlines()]
    R.validate_native_binding(rows,native)
    graph=[json.loads(line) for line in timer.path.with_name("graphmode-"+timer.path.stem+".ndjson").read_text().splitlines()]
    proof=G.validate_join(native,graph,expected_graph=False,required_sequences=list(range(6,71)),request_slots_R=14,expected_identity=graph_identity)
    assert proof["required_decode_forwards"]==65 and timer.flushes==1
    assert backend.calls==(65+1+1+1)*4 and timer.wraps==78

@pytest.mark.parametrize("failure",["host","R"])
def test_real_CPU_hook_rejects_wrong_host_payload_or_layout(monkeypatch,tmp_path,failure):
    _,timer,runner,backend,forward,_,_=cpu_hook_environment(monkeypatch,tmp_path,bad_host=failure=="host",bad_R=failure=="R")
    with pytest.raises(ValueError):forward(timer,runner,"longA",mode="DECODE",ordinal=1)
    assert C.LOCAL.current is None and not list(tmp_path.rglob("*.pt"))
    assert backend.calls==(1 if failure=="host" else 0)

def test_source_module_hash_rejects_before_hook_activation(tmp_path):
    import json
    settings=config(tmp_path);settings.update(capture_module_sha256="0"*64,source_root=str(tmp_path))
    path=tmp_path/"config.json";path.write_text(json.dumps(settings))
    with pytest.raises(ValueError,match="module bytes changed"):C.install_import_hook(path)

def test_changed_deployed_source_marker_rejected(tmp_path):
    import json
    settings=config(tmp_path);settings.update(capture_module_sha256=C.identity(C.__file__)["sha256"],source_root=str(tmp_path))
    (tmp_path/".mpu-source.json").write_text(json.dumps({"source_commit":"wrong"}))
    path=tmp_path/"config.json";path.write_text(json.dumps(settings))
    with pytest.raises(ValueError,match="source marker changed"):C.install_import_hook(path)

def test_fresh_NUMA0_and_extra_known_CPU_reserve(tmp_path):
    path=tmp_path/"meminfo"
    path.write_text("Node 0 MemFree: 100000 kB\nNode 0 FilePages: 200000 kB\nNode 0 SReclaimable: 3000 kB\nNode 0 Shmem: 1000 kB\n")
    assert W.numa0_available_estimate(path)["available_estimate_bytes"]==302000*1024
    assert W.extra_CPU_reserve("baseline",14)==2<<30 and W.extra_CPU_reserve("fused",14)==0
    assert W.extra_CPU_reserve("combined",14)==4*48*14*265*4*128
    path.write_text("Node 0 MemFree: 100000 kB\n")
    with pytest.raises(ValueError):W.numa0_available_estimate(path)
