import copy
import importlib.util
import json
import os
from pathlib import Path
import pytest

def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

M=load(Path(__file__).with_name("source017_large_cpu_control033.py"),"largeCPU033")
SOURCE=Path(os.environ.get("XM_FROZEN_SOURCE_ROOT","D:/skyler/mpu-h800-validation/2026-11-27-xm-sparse-qwen-001/nsp017-base-001/raw/source-017"))
C=load(SOURCE/"benchmark/mpu_stages/comparison.py","strict_frozen_comparison033")

def command(R=18,eager=False):
    config={"backing_store":"cpu","host_to_device_ratio":8,"xm_prefetch_protect":False}
    cmd=["python","-m","sglang.launch_server","--max-running-requests",str(R),"--context-length","16898","--max-total-tokens","98304","--xm-correctness-cohort-timeout-seconds","30.0","--xm-correctness-cohort-barrier","--hisparse-config",json.dumps(config)]
    if eager:cmd.append("--disable-cuda-graph")
    return cmd+["--cuda-graph-bs",*map(str,range(1,R+1))]

def round_payload(B=2):
    return {"input_ids":[[1,2],[3,4]][:B],"responses":[{"meta_info":{"id":f"RID{i}","prompt_tokens":2,"completion_tokens":512,"output_token_logprobs":[[-0.5,token] for token in range(512)]}} for i in range(B)]}

def test_distinct_R18_B16_is_preserved():
    M.assert_layout(command(),18,16,eager=False)
    with pytest.raises(ValueError):M.assert_layout(command(16),18,16,eager=False)

@pytest.mark.parametrize("flag,bad",[("--context-length","16514"),("--max-total-tokens","86720"),("--xm-correctness-cohort-timeout-seconds","60.0")])
def test_context_pool_timeout_changes_rejected(flag,bad):
    cmd=command();cmd[cmd.index(flag)+1]=bad
    with pytest.raises(ValueError):M.assert_layout(cmd,18,16,eager=False)

def test_missing_B17_capture_and_wrong_mode_rejected():
    cmd=command();cmd.remove("17")
    with pytest.raises(ValueError):M.assert_layout(cmd,18,16,eager=False)
    with pytest.raises(ValueError):M.assert_layout(command(eager=True),18,16,eager=False)

@pytest.mark.parametrize("change",[{"xm_prefetch_protect":True},{"xm_cache_hbm_budget_bytes":8589934592},{"backing_store":"mpu"},{"host_to_device_ratio":4}])
def test_reference_mechanism_budget_mutations_rejected(change):
    cmd=command();i=cmd.index("--hisparse-config")+1
    config=json.loads(cmd[i]);config.update(change);cmd[i]=json.dumps(config)
    with pytest.raises(ValueError):M.assert_layout(cmd,18,16,eager=False)

def test_complete512_exact_comparison():
    payload=round_payload()
    result=M.compare_raw_round(payload,copy.deepcopy(payload),batch=2,compare=C.compare)
    assert result["exact_greedy_token_match"] and result["max_abs_logprob_error"]==0 and result["output_tokens_per_request"]==512

@pytest.mark.parametrize("case",["input_order","lastID","lastLP","missingLP","nanLP","boolLP","RIDduplicate"])
def test_strict_numeric_response_rejection(case):
    baseline=round_payload();other=copy.deepcopy(baseline)
    meta=other["responses"][1]["meta_info"]
    if case=="input_order":other["input_ids"].reverse()
    if case=="lastID":meta["output_token_logprobs"][-1][1]+=1
    if case=="lastLP":meta["output_token_logprobs"][-1][0]+=0.02001
    if case=="missingLP":meta["output_token_logprobs"].pop()
    if case=="nanLP":meta["output_token_logprobs"][-1][0]=float("nan")
    if case=="boolLP":meta["output_token_logprobs"][-1][0]=True
    if case=="RIDduplicate":meta["id"]="RID0"
    with pytest.raises(ValueError):M.compare_raw_round(baseline,other,batch=2,compare=C.compare)

def test_beforeHTTP_full_payload_exists_at_transport_call(tmp_path):
    payload={"input_ids":[[1,2],[3,4]],"return_logprob":True,"sampling_params":{"max_new_tokens":512}}
    def transport(port,endpoint,actual,**kwargs):
        files=list(tmp_path.glob("*-beforeHTTP.json"))
        assert len(files)==1 and json.loads(files[0].read_text())["original_payload"]==actual
        return round_payload()["responses"]
    wrapped,receipts=M.input_witness(transport,tmp_path,{"R":18,"B":16})
    result=wrapped(30000,"generate",payload,timeout=1)
    assert result==round_payload()["responses"] and len(receipts)==1
    assert receipts[0]["native_response_ids_in_original_order"]==["RID0","RID1"]

def test_transport_failure_keeps_original_beforeHTTP(tmp_path):
    def fail(*args,**kwargs):raise OSError("transportfailed")
    wrapped,receipts=M.input_witness(fail,tmp_path,{})
    with pytest.raises(OSError):wrapped(30000,"generate",{"input_ids":[[1,2]]})
    assert len(list(tmp_path.glob("*-beforeHTTP.json")))==1 and not receipts
    assert not list(tmp_path.glob("*-response-binding.json"))

def test_local_runtime_patches_restore_after_error():
    class Fake:ARMS=("old",)
    original=Fake.ARMS
    with pytest.raises(RuntimeError):
        with M.replaced(Fake,ARMS=M.ARMS):
            assert Fake.ARMS==M.ARMS
            raise RuntimeError("expected")
    assert Fake.ARMS is original

def test_real_archived_B4_serverinfo_schema():
    path=Path(os.environ.get("XM_FROZEN_B4_SERVER_INFO","D:/skyler/mpu-h800-validation/2026-11-27-xm-sparse-qwen-001/nsp017-base-001/raw/results/correctness-mma-017-b4-full16k/baseline/evidence/cpu-graph-ratio8-server-info.json"))
    info=json.loads(path.read_text())
    result=M.validate_server_info(info,4,context=16514,capture_shapes=[1,2,4])
    assert result["top_level_request_slots_R"]==result["internal_request_slots_R"]==4
    with pytest.raises(ValueError):M.validate_server_info(info,14,capture_shapes=list(range(1,15)))
    changed=copy.deepcopy(info);changed["internal_states"][0]["context_length"]+=1
    with pytest.raises(ValueError):M.validate_server_info(changed,4,context=16514,capture_shapes=[1,2,4])
