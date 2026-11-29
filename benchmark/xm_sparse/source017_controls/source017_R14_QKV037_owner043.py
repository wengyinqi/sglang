"""New043 owner: unchanged R14/B14 recipe plus bounded owned-PGID teardown.
Derived from frozen039; original failed039 evidence remains unchanged.

`prepare` and `preflight` never request GPU devices. `start` requires a separate
root authorization JSON binding the final preflight and exact argv identities.
This helper does not authorize R15+, pressure, capacity or local-HBM replay.
"""
import argparse
import datetime
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path('/home/user/Workspace/mpu/xm-sparse-qwen-20261127-001')
SOURCE = ROOT / 'source-017'
MODEL = Path('/home/user/Workspace/mpu/models/Qwen3-30B-A3B-Thinking-2507-144afc2f')
DATA = Path('/home/user/Workspace/mpu/data/longbench-qwen-20261119')
WORKLOAD = DATA / 'frozen-xm-qwen-20261127/workload.json'
PROOF = ROOT / 'results/correctness-mma-017-b4-full16k/campaign.json'
IMAGE = 'sha256:2e5dc318b02a18a16579bb6a9a25119db101108603bbe9a4074ac6e0b6090425'
PYTHON = '/opt/mpu/ci-stage01/runtime/bin/python'
MARKER = {'source_commit':'3ca21f0089b30e13b254491f2b086f073ad11f10', 'source_archive_sha256':'0398ab41b5220aa08fc083a3668541483bd967638270cea31e06cd45a9368e84', 'provenance':'git_archive'}
CORE = {'files':1973, 'sha256':'d763476a8bc735c8197a9c0208a49493e0c4a66eb9c34974b46ccd5615fcade0'}
TOOLS = {
 'source017_large_cpu_control033.py':'aba39e3e61f561c3f4d178c86f07411d9c6c463dca451b3124ffcc431c9c108d',
 'source017_large_cpu_qkv_control036.py':'5380992c0ae3ddcfb807bbdb3948a661779303b028d79e1862caa1d8e4f6f4fc',
 'source017_local_qkv_replay035.py':'c80027f7ac7a1641f50112330aaba1010fe3b8f82143645d495c0ef07479de62',
 'local_qkv034/xm_local_qkv034.py':'da05ab3ff7d372a067706de8ec391e0b90f6251f5251a8d4a1eb9dc7db9631bf',
 'local_qkv037/xm_local_qkv034.py':'da05ab3ff7d372a067706de8ec391e0b90f6251f5251a8d4a1eb9dc7db9631bf',
 'local_qkv037/sitecustomize.py':'d50aeffad66eb71e52a597882827631d1f74b5f242e0e7eb8283cc7816a05bee',
 'local_qkv037/identity.json':'190601a269342553033ce5f6a924323fa2340b0c282076220e1baae177943586',
 'graph_observer031/xm_graph_observer031.py':'39242b18e373a3efee7bf19d68ad78df17e08932a95df607e2137ff636b28956',
 'graph_observer031/sitecustomize.py':'e714e2ea0a2323df444c2a866252b63d7990b1edaab1259acd81110b0c958f85',
 'graph_observer031/identity.json':'87e5ee5c28ee6e97aa21b5c906c6326cd8dfb9fe4fedc2fd1fb8a0e16a5d3bb3',
}
PARENT039_SHA = '56a29328fb977ba9579ac4d851a3ef2e23bf5d0316d6e5cdeab58fbfccc69299'
TEARDOWN043_SHA = 'a78b85a9a5abdf40a1570c7be3269df706c99fe4b228adcc50810cb89c2916fc'
BENCHMARK = {'files':174,'sha256':'3564e58dcd85ffbf8d787f7531442a42559cea5ff87a3c9f1d29d1c6295508d2'}
ARMS = ('baseline','fused','bounds-on-demand','bounds-prefetch','combined','combined-protected')
STEM = 'source017-localQKV037-R14-B14-control043-001'
PENDING = ROOT / 'tools' / (STEM+'-owner-pending.json')
ARGV = ROOT / 'tools' / (STEM+'-argv.json')
OUTPUT = ROOT / 'results/localQKV037-R14-B14-control043-001'
PLAN_OUTPUT = ROOT / 'results/localQKV037-R14-B14-LinuxCPU-plan043-001'
PREFLIGHT = ROOT / (STEM+'-preflight.json')
CONTAINER_RECEIPT = ROOT / (STEM+'-CPU-plan-NUMA.json')
ROOT_AUTHORIZATION = ROOT / 'tools' / (STEM+'-root-authorized.json')
JOB = ROOT / (STEM+'-job.json')
EXEC_LOG = ROOT / (STEM+'-execution.log')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(path):
    data = Path(path).read_bytes()
    return {'path':str(path), 'bytes':len(data), 'sha256':hashlib.sha256(data).hexdigest()}


def digest(value):
    return hashlib.sha256(json.dumps(value,separators=(',',':'),sort_keys=True,allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x',encoding='utf-8') as stream:
        json.dump(value,stream,indent=2,allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())


def load(path, name):
    spec = importlib.util.spec_from_file_location(name,path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def execute_args(output):
    return ['/results/tools/source017_large_cpu_qkv_control036.py',
      '--qkv-bootstrap-dir','/results/tools/local_qkv037',
      '--source','/opt/mpu/ci-stage01/source','--model','/models/qwen',
      '--workload','/data/frozen-xm-qwen-20261127/workload.json',
      '--correctness-campaign','/results/results/correctness-mma-017-b4-full16k/campaign.json',
      '--request-slots','14','--actual-batch','14',
      '--observer-dir','/results/tools/graph_observer031',
      '--output-dir',output,'--port','30000','--execute']


def exact_entry():
    return ['env','XM_TASK_ROOT='+str(ROOT),'XM_SOURCE_ROOT='+str(SOURCE),
      'bash',str(SOURCE/'benchmark/xm_sparse/run_h800.sh'),
      '/results/tools/'+Path(__file__).name,'container-execute']


def benchmark_fingerprint(source):
    files=sorted([p for p in (Path(source)/'benchmark').rglob('*') if p.is_file() and p.suffix in ('.py','.json')],key=lambda p:p.relative_to(source).as_posix())
    h=hashlib.sha256()
    for path in files:
        h.update(path.relative_to(source).as_posix().encode()+b'\0')
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return {'files':len(files),'sha256':h.hexdigest()}


def verify_static():
    bench=benchmark_fingerprint(SOURCE)
    require(bench==BENCHMARK,'New043 frozen174 benchmark identity changed')
    parent039=identity(ROOT/'tools/source017_R14_QKV037_owner039.py')
    require(parent039['sha256']==PARENT039_SHA,'Frozen039 ancestor changed')
    teardown=identity(Path(__file__).with_name('source017_owned_teardown043.py'))
    require(teardown['sha256']==TEARDOWN043_SHA,'Reviewed043 teardown helper changed')
    teardown_CPU_path=ROOT/'source017-owned-teardown043-Linux-CPU-custody044.json'
    teardown_CPU=read(teardown_CPU_path)
    require(teardown_CPU.get('status')=='passed_CPU_only' and teardown_CPU.get('new_GPU_or_model_execution') is False and teardown_CPU.get('container_exitcode')==0 and teardown_CPU.get('actual_owned_PGID_smoke_passed') is True and teardown_CPU.get('actual_leader_exit_leaf_survival_smoke_passed') is True and teardown_CPU.get('tests')==31 and teardown_CPU.get('actual_GPU_query_proven') is False and teardown_CPU.get('real_model_RAM_gate_proven') is False,'Required043 LinuxCPU29mock+2realPGID smoke gate failed')
    require(teardown_CPU.get('teardown_helper_sha256')==TEARDOWN043_SHA and teardown_CPU.get('owner_helper_sha256')==identity(Path(__file__))['sha256'],'Required043 LinuxCPUreceipt does not bind the current reviewed helper/owner bytes')
    require(teardown_CPU.get('actual_owned_PGID_smoke_cases')==['live_leader','leader_exit_leaf_survival'] and teardown_CPU.get('smoke_each_explicit_child_allocation_bytes')==32<<20 and teardown_CPU.get('smoke_total_explicit_child_allocation_bytes')==64<<20 and teardown_CPU.get('smoke_NUMA_minimum_required_bytes')==128<<20 and teardown_CPU.get('smoke_effective_allowed_nodes')==[1] and teardown_CPU.get('original_stop_sha256')=='646a48646d296363d5b5859e044f38667530677d3bd3dbae0d8db7116dfe28aa','Required043 LinuxCPUreceipt lacks the exact two smallNUMA1/originalstop smoke scopes')
    require(read(SOURCE/'.mpu-source.json')==MARKER,'Deployed source marker changed')
    tools = {name:identity(ROOT/'tools'/name) for name in TOOLS}
    require(all(tools[name]['sha256']==sha for name,sha in TOOLS.items()),'Frozen external tools changed')
    control = load(ROOT/'tools/source017_large_cpu_control033.py','xm_host039_source033')
    require(control.posix_source_fingerprint(SOURCE)==CORE,'Source017 core fingerprint changed')
    require(identity(SOURCE/'benchmark/xm_sparse/run_h800.sh')['sha256']=='c1299d0c10b57342c20e855663d9abfcb33ee82e87ef279482fbe67810ff8620','Runtime launch script changed')
    require(subprocess.check_output(['docker','image','inspect','--format','{{.Id}}',IMAGE],text=True).strip()==IMAGE,'Runtime image differs')
    require(MODEL.resolve()==MODEL,'Model directory resolves to another revision')
    config = read(MODEL/'config.json')
    require(identity(MODEL/'config.json')['sha256']=='a1ee086a68d0cbfc87316da00ba4b8507bd1292978108e2496201a30a450f438','Model config bytes changed')
    require((config['num_hidden_layers'],config['num_attention_heads'],config['num_key_value_heads'],config['head_dim'])==(48,32,4,128),'Actual model shape differs')
    shards = sorted(MODEL.glob('model-*.safetensors'))
    require(len(shards)==16 and all(path.stat().st_size>0 for path in shards),'Missing real model weight shards')
    require(identity(WORKLOAD)['sha256']=='cd87935d5e7be86e999a2b98eae48c6bb73da104ee4fa93c51219faaa99e7b7b','Frozen workload manifest changed')
    require(identity(WORKLOAD.parent/'input-16384.json')['sha256']=='868559735e958776c93e9d9627148581c39084a694748f2015753d8e031091b5','Frozen16K input file changed')
    workload = load(SOURCE/'benchmark/mpu_stages/workload.py','xm_host039_frozen_inputs')
    prompts = workload.inputs(WORKLOAD,16384,14)
    require(len({workload.token_sha256(p) for p in prompts})==14,'Repeated first14 input rows')
    require(identity(PROOF)['sha256']=='3e5a9b1dd9337949d153f25903463b5b4dd39e40dc8e69a072a0b95fbb05d4ca','Small native24 campaign changed')
    proof = read(PROOF)
    require(proof.get('status')=='success' and len(proof['cases'])==6 and {case['arm'] for case in proof['cases']}==set(ARMS) and all(case.get('returncode')==0 for case in proof['cases']),'Small24 campaign incomplete')
    receipts = {}
    for filename,tests in [('source017-largeCPU033-Linux-CPU-custody025.json',21),('source017-QKV037-038-Linux-CPU-custody027.json',47)]:
        path = ROOT/filename
        receipt = read(path)
        require(receipt.get('status')=='passed_CPU_only' and receipt.get('tests')==tests and receipt.get('container_exitcode')==0 and receipt.get('new_GPU_or_model_execution') is False,'Required actual Linux CPU gate failed: '+filename)
        receipts[filename] = identity(path)
    return {'benchmark_fingerprint':bench,'parent_frozen039':parent039,'owned_teardown043_helper':teardown,'owned_teardown043_actual_Linux_CPU':identity(teardown_CPU_path),'source_marker':MARKER,'source_core_fingerprint':CORE,'tools':tools,'required_actual_Linux_CPU_receipts':receipts,'small24_campaign':identity(PROOF),'model':{'realpath':str(MODEL.resolve()),'config':identity(MODEL/'config.json'),'shards':len(shards),'total_weight_shard_bytes':sum(p.stat().st_size for p in shards),'weight_shards_rehashed':False},'workload':identity(WORKLOAD),'input16K_file':identity(WORKLOAD.parent/'input-16384.json'),'first14_inputs_sha256':digest(prompts),'first14_token_sha256':[workload.token_sha256(p) for p in prompts],'runtime_image_id':IMAGE,'runtime_script':identity(SOURCE/'benchmark/xm_sparse/run_h800.sh'),'NUMA_preflight_tool':identity(ROOT/'tools/source017_numa_preflight.py')}


def idle():
    containers = subprocess.check_output(['docker','ps','--format','{{.Names}}'],text=True).splitlines()
    gpu = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True).splitlines()
    require(containers==[] and gpu==[],'Another container or GPU producer is active')
    return {'docker_ps':containers,'GPU_compute_processes':gpu}


def prepare():
    frozen = verify_static()
    require(not OUTPUT.exists() and not PLAN_OUTPUT.exists(),'Control or plan output must be fresh')
    entry = {'kind':'single_R14_B14_QKV037_exact_external_entry','actual_execution':False,'argv':exact_entry(),'argv_canonical_sha256':digest(exact_entry()),'inner_frozen036_argv':[PYTHON,*execute_args('/results/results/localQKV037-R14-B14-control043-001')],'source_marker':MARKER,'scope':'Frozen036+037 wraps frozen033; additional pre-start freshNUMA0/GPUidle and start-time ownership/boundedteardown gates; originalnumeric/control/comparison functions unchanged. No pressure/capacity/localHBM replay'}
    save_new(ARGV,entry)
    owner = {'kind':'single_R14_B14_QKV037_GPU_owner_pending','owner':'/root/xm_cohort_protocol','gpu_execution_allowed':False,'GPU_or_model_executed':False,'fresh_NUMA0_passed':False,'sole_GPU_owner_verified':False,'entry':identity(ARGV),'helper':identity(Path(__file__)),'frozen':frozen,'R':14,'B':14,'I':16384,'O':512,'context':16898,'summary_P':265,'physical_compute_slots':98304,'CPU_capacity_ratio':8,'compute_GPUs':1,'backing':'CPU_pinned_DDR','arms':['baseline','fused','combined'],'modes':['eager','Graph'],'exact_Graph_shapes':list(range(1,15)),'seed':1729,'logprob_atol':0.02,'long_and_reuse_round_inputs':'Originalnative rounds0/2 use frozenfirst14×16K; round1 retains originalsynthetic65/4097 alternating inputs and original lifecycle fixtures','required_control_comparisons':12,'QKV_capture':{'mode':'baselineeageronly','layers':[0,23,38,47],'ordinals':[1,65],'required_snapshots':8,'core_identical_in_034_and037':True,'bootstrap_directory':'/results/tools/local_qkv037','new_bootstrap_fail_closed_exitcode':78,'instrumentation_performance_sample':False},'next_localHBM_replay_authorized':False,'R15_or_larger_authorized':False,'capacity_or_pressure_authorized':False,'MPU_or_P2P_proof':False,'actual_output_dir':str(OUTPUT),'required_root_review':'Rootmustbindthispendingcontract/exactargv/freshCPUplanNUMApreflightina separateauthorizationbeforestart'}
    save_new(PENDING,owner)
    print(json.dumps({'status':'prepared_CPU_only','pending_contract':identity(PENDING),'entry':identity(ARGV),'GPU_started':False},indent=2))


def container_plan():
    """Called only inside the explicitly inspected runc/noGPU/NUMA0 container."""
    source = Path('/opt/mpu/ci-stage01/source')
    summary = load(source/'benchmark/xm_sparse/summary_batch_correctness.py','xm_container039_small24')
    # The frozen native helper defaults to two arms. This independent CPU replay
    # explicitly checks every six-arm manifest, retaining each original recipe.
    summary.ARMS = ARMS
    small = summary.small_hbm_gate(SimpleNamespace(model='/models/qwen',workload=Path('/data/frozen-xm-qwen-20261127/workload.json'),correctness_campaign=Path('/results/results/correctness-mma-017-b4-full16k/campaign.json'),input_len=16384,logprob_atol=0.02))
    require(len(small['native_reports'])==6,'Allsix native manifests must replay CPUgates')
    wrapped = load(Path('/results/tools/source017_large_cpu_qkv_control036.py'),'xm_container039_QKV036')
    args = execute_args('/results/results/localQKV037-R14-B14-LinuxCPU-plan043-001')[1:-1]
    require(wrapped.main(args)==0,'Exact R14/B14 CPU plan failed')
    plan = read('/results/results/localQKV037-R14-B14-LinuxCPU-plan043-001/largeCPU-control033.json')
    require(plan['status']=='planned' and len(plan['cases'])==3,'Wrong native plan status/arms')
    require(plan['request_slots_R']==plan['actual_B_target']==14,'Native plan R/B differ')
    numa_path = Path('/results/'+STEM+'-NUMA0.json')
    argv = [PYTHON,'/results/tools/source017_numa_preflight.py','--model-config','/models/qwen/config.json','--max-total-tokens','98304','--cpu-capacity-ratio','8','--max-running-requests','14','--context-length','16898','--page-size','64','--reserve-bytes',str(12<<30),'--expected-allowed-nodes','0','--output',str(numa_path)]
    result = subprocess.run(argv,text=True,capture_output=True)
    numa = read(numa_path)
    require(result.returncode==0 and numa['status']=='passed_preflight' and numa['gpu_used'] is False and numa['effective_allowed_nodes']==[0] and numa['host_reserve_bytes']==12<<30 and numa['planned_cpu_backing_bytes_upper_bound']==77315702784,'FreshactualNUMA0 gate failed')
    save_new('/results/'+CONTAINER_RECEIPT.name,{'kind':'R14_B14_QKV037_Linux_CPU_actualplan_and_NUMA0_gate','status':'passed_CPU_only','GPU_requested':False,'source_marker':MARKER,'small24_all_six_native_gate_replay':small,'NUMA0':identity(numa_path),'numa_exact_argv':argv,'numa_stdout':result.stdout,'numa_stderr':result.stderr,'native_plan':identity('/results/results/localQKV037-R14-B14-LinuxCPU-plan043-001/largeCPU-control033.json'),'QKV037_config':identity('/results/results/localQKV037-R14-B14-LinuxCPU-plan043-001-QKV-config034.json'),'QKV036_plan_suite':identity('/results/results/localQKV037-R14-B14-LinuxCPU-plan043-001-QKV-suite036.json'),'planned_server_commands':[{'arm':c['arm'],'eager':g['eager'],'command':g['server_command']} for c in plan['cases'] for g in c['groups']],'scope':'CPUonly replay and placement estimate; actualpin/pool/admission/Graph/model/numeric remain GPUgates'})


def per_start_gate(command, output_root):
    """Extra guards only; they do not alter a frozen server command or result."""
    config = json.loads(command[command.index('--hisparse-config')+1])
    arm = 'combined' if config['xm_quest_bounds_offload'] else 'fused' if config['xm_fused_retrieval_attention'] else 'baseline'
    eager = '--disable-cuda-graph' in command
    path = Path(output_root)/('prestart-'+arm+('-eager' if eager else '-graph')+'.json')
    record = {'kind':'external_before_original_server_start_fresh_NUMA0_GPUidle','status':'failed_prestart','arm':arm,'eager':eager,'exact_server_command':command,'CPU_only_prestart_observation':True,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    try:
        numa = load('/results/tools/source017_numa_preflight.py','xm_perstart039_NUMA')
        allowed,nodes,cgroup,remaining,global_info = numa.observe_linux()
        require(allowed==[0],'Actual server launch placement must remainNUMA0')
        planned_KV = 77315702784
        summary_upper = 14*266*98304
        capacity = numa.check_capacity(nodes,planned_KV+summary_upper,12<<30,remaining)
        record.update(effective_allowed_nodes=allowed,capacity=capacity,nodes=nodes,cgroup=cgroup,global_meminfo_context_only=global_info)
        require(capacity['status']=='passed_preflight','FreshperstartNUMA0 availability gate failed')
        query = ['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader']
        result = subprocess.run(query,text=True,capture_output=True)
        record.update(GPU_query_argv=query,GPU_query_returncode=result.returncode,GPU_query_stdout=result.stdout,GPU_query_stderr=result.stderr)
        require(result.returncode==0 and result.stdout.splitlines()==[],'GPUbusybeforeoriginalserverstart')
        record['status'] = 'passed_prestart'
    except BaseException as error:
        record['failure'] = type(error).__name__+': '+str(error)
        raise
    finally:
        save_new(path,record)
    return record


def teardown_capacity_observer():
    numa=load('/results/tools/source017_numa_preflight.py','xm_teardown043_NUMA')
    allowed,nodes,cgroup,remaining,global_info=numa.observe_linux()
    require(allowed==[0],'Teardown must retain actualNUMA0 placement')
    capacity=numa.check_capacity(nodes,77315702784+14*266*98304,12<<30,remaining)
    return {**capacity,'effective_allowed_nodes':allowed,'nodes':nodes,'cgroup':cgroup,'global_meminfo_context_only':global_info}


def observe_created_owned_identity(teardown,process):
    require(type(process.pid) is int and process.pid>1 and process.poll() is None,'Just-created original Popen must still be live')
    observed=teardown.observe_process_identity(process.pid)
    require(isinstance(observed,dict) and observed.get('pid')==process.pid and observed.get('pgid')==process.pid and observed.get('session_id')==process.pid and type(observed.get('starttime_clock_ticks')) is int and observed['starttime_clock_ticks']>0 and observed.get('state')!='Z' and os.getpgid(process.pid)==process.pid,'Just-created original Popen/session identity is not verified')
    return {'pid':process.pid,'pgid':process.pid,'session_id':process.pid,'starttime_clock_ticks':observed['starttime_clock_ticks'],'python_process_object_id':id(process),'raw_proc_identity':observed}


def container_execute():
    """Run frozen036/033; augment pre-start/owned boundedteardown observations, retaining native commands/results."""
    wrapper = load('/results/tools/source017_large_cpu_qkv_control036.py','xm_gpu039_QKV036')
    original_load = wrapper.load
    patches = []
    owned_finalizers = []
    def guarded_load(path,name):
        module = original_load(path,name)
        if name=='xm_qkv036_frozen033':
            original_control_load = module.load
            def guarded_control_load(path,name):
                native = original_control_load(path,name)
                if name=='xm_frozen017_large_cpu033':
                    common = native.RUN.COMMON
                    original_start = common.start_server
                    original_stop = common.stop_server
                    teardown = load(Path(__file__).with_name('source017_owned_teardown043.py'),'xm_owned_teardown043')
                    starts = {}
                    def observed_start(*args,**kwargs):
                        record=per_start_gate(args[1],'/results/results/localQKV037-R14-B14-control043-001-prestart')
                        process=original_start(*args,**kwargs)
                        require(type(process.pid) is int and process.pid not in starts,'Fresh owned server PID required')
                        ownership_path=Path('/results/results/localQKV037-R14-B14-control043-001-ownership')/(record['arm']+('-eager' if record['eager'] else '-graph')+'.json')
                        created_identity=None
                        try:
                            created_identity=observe_created_owned_identity(teardown,process)
                            proof=teardown.capture_owned_identity(process)
                            require(proof['owned_leader_starttime_clock_ticks']==created_identity['starttime_clock_ticks'],'Created Popen identity changed during full ownership capture')
                        except BaseException as capture_error:
                            failure={'kind':'immediately_after_original_start_owned_identity043','status':'failed_ownership_capture','arm':record['arm'],'eager':record['eager'],'failure':type(capture_error).__name__+': '+str(capture_error),'created_owned_identity':created_identity,'original_cleanup_stop_called':False,'helper_sent_new_signals':False}
                            if created_identity is not None:
                                try:
                                    fresh=observe_created_owned_identity(teardown,process)
                                    require({k:v for k,v in fresh.items() if k!='raw_proc_identity'}=={k:v for k,v in created_identity.items() if k!='raw_proc_identity'},'Created owned Popen/PID/session/starttime changed before original capture-failure cleanup')
                                    failure['original_cleanup_stop_called']=True
                                    original_stop(process)
                                except BaseException as cleanup_error:
                                    failure['cleanup_observation_or_original_stop_error']=type(cleanup_error).__name__+': '+str(cleanup_error)
                            save_new(ownership_path,failure)
                            raise
                        starts[process.pid]={'record':record,'process':process,'proof':proof,'stop_attempted':False}
                        save_new(ownership_path,{'kind':'immediately_after_original_start_owned_identity043','arm':record['arm'],'eager':record['eager'],'ownership_proof':proof})
                        return process
                    def observed_stop(process):
                        require(process.pid in starts and starts[process.pid]['process'] is process,'Never stop an untracked/nonowned Popen object')
                        tracked=starts[process.pid]
                        require(tracked['stop_attempted'] is False,'Never repeat an owned original stop attempt')
                        tracked['stop_attempted']=True
                        record=tracked['record']
                        path=Path('/results/results/localQKV037-R14-B14-control043-001-teardown')/(record['arm']+('-eager' if record['eager'] else '-graph')+'.json')
                        return teardown.stop_and_wait_owned(original_stop,process,receipt_path=path,capacity_observer=teardown_capacity_observer,capacity_contract={'minimum_required_bytes':90566688768,'effective_allowed_nodes':[0],'full_CPU_KV_bytes':77315702784,'conservative_summary_bytes':14*266*98304,'host_reserve_bytes':12<<30},ownership_proof=tracked['proof'],timeout_seconds=60)
                    def cleanup_pending_owned():
                        for tracked in starts.values():
                            if not tracked['stop_attempted']:observed_stop(tracked['process'])
                    owned_finalizers.append(cleanup_pending_owned)
                    common.start_server = observed_start
                    common.stop_server = observed_stop
                    patches.append((common,'start_server',original_start))
                    patches.append((common,'stop_server',original_stop))
                return native
            module.load = guarded_control_load
            patches.append((module,'load',original_control_load))
        return module
    wrapper.load = guarded_load
    try:
        returncode = wrapper.main(execute_args('/results/results/localQKV037-R14-B14-control043-001')[1:])
        require(returncode==0,'Frozen036 model/QKV control failed; subsequent experiments remain stopped')
    finally:
        try:
            for cleanup in reversed(owned_finalizers):cleanup()
        finally:
            wrapper.load = original_load
            for module,name,value in reversed(patches):setattr(module,name,value)


def preflight():
    pending = read(PENDING)
    require(pending['gpu_execution_allowed'] is False and pending['entry']==identity(ARGV) and pending['helper']==identity(Path(__file__)),'Pending contract or helper changed')
    frozen = verify_static(); require(frozen==pending['frozen'],'Frozen dependencies changed sinceprepare')
    before = idle()
    require(not any(path.exists() for path in (PREFLIGHT,CONTAINER_RECEIPT,OUTPUT,PLAN_OUTPUT,JOB,EXEC_LOG)),'Fresh preflight/control identities required')
    name = 'source017-R14-QKV037-CPU-preflight043'
    argv = ['docker','create','--name',name,'--pull','never','--runtime','runc','--network','none','--cpuset-cpus','0-31,64-95','--cpuset-mems','0','-e','CUDA_VISIBLE_DEVICES=-1','-e','PYTHONDONTWRITEBYTECODE=1','-e','SGLANG_XM_GRAPH_OBSERVER_ENABLED=0','-e','PYTHONPATH=/opt/mpu/ci-stage01/source/python','--mount',f'type=bind,src={SOURCE},dst=/opt/mpu/ci-stage01/source,readonly','--mount',f'type=bind,src={MODEL},dst=/models/qwen,readonly','--mount',f'type=bind,src={DATA},dst=/data,readonly','--mount',f'type=bind,src={ROOT},dst=/results','--mount',f'type=bind,src={ROOT}/tools,dst=/results/tools,readonly','-w','/opt/mpu/ci-stage01/source','--entrypoint',PYTHON,IMAGE,'/results/tools/'+Path(__file__).name,'container-plan']
    created = subprocess.run(argv,text=True,capture_output=True)
    require(created.returncode==0,created.stderr)
    inspect = json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0]
    hc = inspect['HostConfig']
    require(hc['Runtime']=='runc' and not hc['DeviceRequests'] and not hc['Devices'] and hc['NetworkMode']=='none' and hc['CpusetCpus']=='0-31,64-95' and hc['CpusetMems']=='0','CPUplacement/noGPU inspection failed')
    mounts = {m['Destination']:m for m in inspect['Mounts']}
    require(all(mounts[p]['RW'] is False for p in ('/opt/mpu/ci-stage01/source','/models/qwen','/data','/results/tools')),'Requiredreadonlymounts differ')
    started = time.monotonic()
    result = subprocess.run(['docker','start','-a',name],text=True,capture_output=True)
    terminal = json.loads(subprocess.check_output(['docker','inspect',name],text=True))[0]
    removed = subprocess.run(['docker','rm',name],text=True,capture_output=True)
    require(removed.returncode==0,removed.stderr)
    log = ROOT/(STEM+'-CPU-preflight.log')
    with log.open('x',encoding='utf-8') as stream:stream.write(result.stdout);stream.write(result.stderr)
    after = idle(); frozen_after = verify_static()
    passed = result.returncode==0 and terminal['State']['ExitCode']==0 and CONTAINER_RECEIPT.is_file() and read(CONTAINER_RECEIPT).get('status')=='passed_CPU_only' and frozen_after==frozen
    report = {'kind':'single_R14_B14_QKV037_fresh_sole_owner_CPU_preflight','status':'passed_ready_for_root_review' if passed else 'failed_preflight','GPU_or_model_executed':False,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'elapsed_seconds':time.monotonic()-started,'owner':'/root/xm_cohort_protocol','pending_contract':identity(PENDING),'exact_entry':identity(ARGV),'helper':identity(Path(__file__)),'frozen_before_after_identical':frozen_after==frozen,'initial_idle':before,'final_idle':after,'exact_CPU_create_argv':argv,'docker_inspect_before':inspect,'docker_inspect_terminal':terminal,'container_removed':True,'CPU_start_returncode':result.returncode,'CPU_exitcode':terminal['State']['ExitCode'],'CPU_log':identity(log),'CPU_plan_NUMA_receipt':identity(CONTAINER_RECEIPT) if CONTAINER_RECEIPT.is_file() else None,'root_authorization_still_required':True,'gpu_execution_allowed':False,'scope':'NUMA0 availableestimate plus source/model/24smallgate/03321+03747CPU identities; no newGPU/model/capacity/P2P evidence'}
    save_new(PREFLIGHT,report)
    print(json.dumps({'status':report['status'],'preflight':identity(PREFLIGHT),'entry':identity(ARGV),'pending_contract':identity(PENDING),'GPU_started':False},indent=2))
    require(passed,'CPUpreflightfailed; rawfailedreceiptretained')


def authorize_check():
    frozen = verify_static(); pending = read(PENDING)
    require(frozen==pending['frozen'],'Frozen contract changed beforeGPUstart')
    preflight = read(PREFLIGHT)
    require(preflight['status']=='passed_ready_for_root_review' and preflight['GPU_or_model_executed'] is False and preflight['pending_contract']==identity(PENDING) and preflight['exact_entry']==identity(ARGV),'Freshpreflightidentitieschanged')
    auth = read(ROOT_AUTHORIZATION)
    require(auth.get('authorized_by')=='/root' and auth.get('gpu_execution_allowed') is True and auth.get('only_R14_B14_control') is True and auth.get('localHBM_replay_authorized') is False and auth.get('pressure_authorized') is False and auth.get('larger_R_authorized') is False,'Rootsinglepointauthorizationrequired')
    require(auth.get('preflight')==identity(PREFLIGHT) and auth.get('pending_contract')==identity(PENDING) and auth.get('exact_entry')==identity(ARGV) and auth.get('helper')==identity(Path(__file__)),'Rootauthorizationhashbindingschanged')
    entry = read(ARGV)
    require(entry['argv']==exact_entry() and entry['argv_canonical_sha256']==digest(exact_entry()) and entry['actual_execution'] is False,'Approvedexactargvchanged')
    require(not OUTPUT.exists() and not JOB.exists() and not EXEC_LOG.exists(),'FreshGPUevidencerequired')
    idle()
    return entry,auth


def start():
    entry,auth = authorize_check()
    log = ROOT/(STEM+'-detached-worker.log')
    with log.open('x',encoding='utf-8') as stream:
        worker = subprocess.Popen([sys.executable,str(Path(__file__)),'worker'],stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
    print(json.dumps({'status':'root_authorized_singlepoint_started','worker_pid':worker.pid,'job_path':str(JOB),'scope':'R14B14modelcontrolonly;noautomaticreplayorpressure'}))


def worker():
    entry,auth = authorize_check()
    report = {'kind':'single_R14_B14_QKV037_owned_GPU_control','status':'running','worker_pid':os.getpid(),'started_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source_marker':MARKER,'source_core_fingerprint':CORE,'root_authorization':identity(ROOT_AUTHORIZATION),'preflight':identity(PREFLIGHT),'pending_contract':identity(PENDING),'exact_entry':identity(ARGV),'exact_argv':entry['argv'],'scope':'ThreeCPU-DDRarms×eager/Graph original033 fullO512 control+baselineQKV capture; no largefullmodelHBM/capacity/pressure/MPUproof'}
    report['benchmark_fingerprint_before']=benchmark_fingerprint(SOURCE)
    require(report['benchmark_fingerprint_before']==BENCHMARK,'Frozen174 benchmark changed before worker execution')
    save_new(JOB,report); started = time.monotonic()
    try:
        with EXEC_LOG.open('x',encoding='utf-8') as stream:
            result = subprocess.run(entry['argv'],cwd=SOURCE,stdout=stream,stderr=subprocess.STDOUT)
        report.update(status='finished' if result.returncode==0 else 'failed',returncode=result.returncode)
    except BaseException as error:
        report.update(status='failed',error=type(error).__name__+': '+str(error))
        raise
    finally:
        report.update(elapsed_seconds=time.monotonic()-started,ended_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_core_after=load(ROOT/'tools/source017_large_cpu_control033.py','xm_host039_sourceafter').posix_source_fingerprint(SOURCE),benchmark_fingerprint_after=benchmark_fingerprint(SOURCE))
        report['benchmark_before_after_identical']=report['benchmark_fingerprint_before']==report['benchmark_fingerprint_after']
        if not report['benchmark_before_after_identical']:report.update(status='failed',benchmark_identity_failure='Frozen174 benchmark changed during worker execution')
        temporary = JOB.with_suffix('.tmp'); temporary.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8'); temporary.replace(JOB)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('prepare','container-plan','container-execute','preflight','start','worker'))
    mode = parser.parse_args().mode
    {'prepare':prepare,'container-plan':container_plan,'container-execute':container_execute,'preflight':preflight,'start':start,'worker':worker}[mode]()
