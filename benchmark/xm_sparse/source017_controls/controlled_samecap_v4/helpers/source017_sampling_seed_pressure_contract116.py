"""Independent116 retains072 gates and requires actual112 API CPU evidence."""
from pathlib import Path
import json
import sys
import xml.etree.ElementTree as ET

import source017_frontier_contract072 as BASE
from source017_frontier_contract072 import *

HOST_ROOT='/home/user/Workspace/mpu/xm-sparse-qwen-20261127-001'
BASE_CONTRACT_SHA='f7b7b9c984992cc7c1390ecb3efef595efff8c798b6d7c7d0dacf126fea46573'
SAMPLING_FREEZE_SHA='0685af49b18cdf12032de50484d36638da8e9994bb4851ac759479e89c7f9eaf'
SAMPLING_CPU_SHA='32c200826c363f3087bf79256f4a685dd647ea11b512e63f91fc0b34a7c3181f'
SAMPLING_PINS={
    'source017_sampling_api112.py':'0257d24f790dd1b045c22ebae6c5c76a5675b3ba397ff2dd3aeb641b5feb72a2',
    'pressure_stream_sampling112.py':'2111bc90aa7987311a5300c4bca17499acea9ce0bca977fd32c10ce0b837d80a',
    'pressure_native_sampling_entry112.py':'56bdbeb5443967663b48fad371f2dddc716ec6beb1f000ae605311887addc0d3',
}

def same_bytes(a,b):
    return all(a[k]==b[k] for k in ('bytes','sha256'))

def origin_path(path, *, resolver=None):
    if resolver is not None:return Path(resolver(path))
    if path.startswith(HOST_ROOT+'/'):
        return Path('/results')/path[len(HOST_ROOT)+1:]
    if path=='/home/user/Workspace/mpu/models/Qwen3-30B-A3B-Thinking-2507-144afc2f/config.json':
        return Path('/models/qwen/config.json')
    require(path.startswith(('/results/','/data/','/opt/','/models/')),'Unsupported actual112 raw origin')
    return Path(path)

def validate_sampling_cpu(freeze, cpu, *, resolver=None):
    require(cpu.get('kind')=='source017_sampling112_actual_Linux_CPU_custody_v1' and cpu.get('status')=='passed_CPU_only' and cpu.get('GPU_execution') is False and cpu.get('model_execution') is False and type(cpu.get('container_exitcode')) is int and cpu['container_exitcode']==0 and cpu.get('container_removed') is True,'Actual112 noGPU CPU completion missing')
    require(cpu.get('source_before')==cpu.get('source_after') and isinstance(cpu.get('source_before'),dict) and set(cpu['source_before'])==set(freeze['tools']),'Actual112 toolbefore/after coverage changed')
    for name,row in freeze['tools'].items():
        require(same_bytes(cpu['source_before'][name],row),'Actual112 frozen CPU tool changed: '+name)
    require(cpu.get('fixture_before')==cpu.get('fixture_after') and isinstance(cpu.get('fixture_before'),dict) and len(cpu['fixture_before'])==10,'Actual112 tool/input/failed108 fixture changed duringCPU')
    require(cpu.get('actual_source_inputs_before')==cpu.get('actual_source_inputs_after') and set(cpu.get('actual_source_inputs_before',{}))=={'source_marker','sampling_api','native_benchmark','actual_model_config'},'Actual112 source/model-config input scope changed')
    for row in [*cpu['fixture_before'].values(),*cpu['actual_source_inputs_before'].values()]:
        require(same_bytes(identity(origin_path(row['path'],resolver=resolver)),row),'Original112 source/config/fixture bytes changed after CPU')
    require(cpu.get('test_names')==freeze['expected_test_names'] and cpu.get('test_methods')==freeze['expected_test_methods']==18,'Actual112 all18 API/seed/native payload guards missing')
    raw=cpu.get('raw_files')
    require(isinstance(raw,list) and raw,'Actual112 original raw identities missing')
    by_name={}
    for row in raw:
        path=origin_path(row['path'],resolver=resolver)
        require(same_bytes(identity(path),row),'Actual112 raw changed: '+row['path'])
        name=Path(row['path']).name
        require(name not in by_name,'Duplicate actual112 raw basename')
        by_name[name]=path
    for required in ('before-inspect.json','after-inspect.json','tests.xml','source017-sampling-API-proof.json','gone-inspect.json'):
        require(required in by_name,'Missing actual112 raw '+required)
    before=read(by_name['before-inspect.json'])
    require(before.get('returncode')==0 and isinstance(before.get('stdout'),str),'Actual112 raw Docker inspect failed')
    before=json.loads(before['stdout'])
    if isinstance(before,list):
        require(len(before)==1,'Actual112 must have one CPU container')
        before=before[0]
    hc=before['HostConfig']
    require(hc['Runtime']=='runc' and not hc['DeviceRequests'] and not hc['Devices'] and hc['NetworkMode']=='none' and hc['CpusetCpus']=='32-33' and hc['CpusetMems']=='1' and hc['Memory']==hc['MemorySwap']==4<<30,'Actual112 CPU isolation differs')
    after=read(by_name['after-inspect.json'])
    require(after.get('returncode')==0 and isinstance(after.get('stdout'),str),'Actual112 raw terminal Docker inspect failed')
    after=json.loads(after['stdout'])
    if isinstance(after,list):
        require(len(after)==1,'Actual112 terminal has wrong containercount')
        after=after[0]
    require(after['State']['Status']=='exited' and after['State']['ExitCode']==0 and before['Image']==after['Image']=='sha256:2e5dc318b02a18a16579bb6a9a25119db101108603bbe9a4074ac6e0b6090425','Original112 actual image/terminal changed')
    xml=ET.parse(by_name['tests.xml']).getroot()
    cases=list(xml.iter('testcase'))
    require([x.get('name') for x in cases]==freeze['expected_test_names'] and len(cases)==18 and not any(list(x.iter(tag)) for x in cases for tag in ('failure','error','skipped')),'Actual112 XML does not prove all18 guards')
    gone=read(by_name['gone-inspect.json'])
    require(gone.get('returncode')==1,'Actual112 CPU container is not absent')
    require(same_bytes(identity(by_name['source017-sampling-API-proof.json']),cpu['source_sampling_API_proof']),'Actual112 proof identity differs from raw')
    return {'APIproof':by_name['source017-sampling-API-proof.json'],'raw_origins':raw}

def verify_sampling_adapter(args, *, resolver=None):
    require(identity(BASE.__file__)['sha256']==BASE_CONTRACT_SHA,'Original072 source changed')
    require(isinstance(SAMPLING_CPU_SHA,str) and len(SAMPLING_CPU_SHA)==64,'Final actual112 CPU proof is not frozen yet')
    freeze_id=identity(args.sampling_freeze)
    cpu_id=identity(args.sampling_linux_receipt)
    require(freeze_id['sha256']==SAMPLING_FREEZE_SHA and cpu_id['sha256']==SAMPLING_CPU_SHA,'Only final independently reviewed sampling112 freeze and actualCPU receipt accepted')
    freeze=read(args.sampling_freeze);cpu=read(args.sampling_linux_receipt)
    require(freeze.get('kind')=='source017_sampling112_actual_API_CPU_tool_freeze_v1' and freeze.get('GPU_execution') is False and freeze.get('model_execution') is False and freeze.get('sampling_field')=='sampling_seed' and freeze.get('all_input_native_server_request_seed_values')==1729 and freeze.get('old034_029_017_or_failed108_modified') is False,'Incorrect112 CPU API freeze contract')
    require(same_bytes(cpu['expected_freeze'],freeze_id),'Actual112 CPU receipt binds different freeze')
    tools={}
    for name,row in freeze['tools'].items():
        actual=identity(args.sampling_tools/name)
        require(same_bytes(actual,row),'Frozen112 tool changed: '+name)
        tools[name]=actual
    require(set(SAMPLING_PINS)<=set(tools) and all(tools[n]['sha256']==s for n,s in SAMPLING_PINS.items()),'New112 runtime tool pins changed')
    checked=validate_sampling_cpu(freeze,cpu,resolver=resolver)
    sys.path.insert(0,str(args.sampling_tools))
    api=load(args.sampling_tools/'source017_sampling_api112.py','sampling_pressure_actual_api112')
    numeric=load(args.sampling_tools/'pressure_stream_sampling112.py','sampling_pressure_contract_numeric112')
    proof=api.probe(args.source,args.model_config,api.expected_sampling_params(numeric.Contract(args.R)))
    previous=read(checked['APIproof'])
    for key in ('kind','status','source_marker','actual_sampling_signature_parameters','actual_sampling_params','normalized_greedy','legacy_seed_actual_TypeError','seed_scope','GPU_execution','model_execution'):
        require(previous.get(key)==proof.get(key),'Actual112 API semantics differ from reviewedCPU: '+key)
    for key in ('sampling_source','model_config','helper'):
        require(same_bytes(previous[key],proof[key]),'Actual112 API/config/tool bytes differ from reviewedCPU')
    return {'dependencies':{'freeze':freeze_id,'Linux_CPU':cpu_id,'tools':tools},'probe':proof}

def check_actual_server_seed(info):
    require(type(info) is dict and type(info.get('random_seed')) is int and info['random_seed']==1729,'Actual server global random_seed must remain1729')
    return {'random_seed':1729,'source':'actual_native_server_info'}

def validate_authorization(auth, plan_path, runner_path, R, phase):
    BASE.validate_authorization(auth,plan_path,runner_path,R,phase)
    plan=read(plan_path)
    require(R==14 and phase=='pressure' and plan.get('kind')=='source017_sampling_seed_pressure_plan_v1','Only separately authorized independent115 R14 pressure accepted')
    for key in ('sampling_dependencies','sampling_API_probe','model_config','model_config_copy'):
        require(auth.get(key)==plan.get(key) and plan.get(key) is not None,'Root authorization does not bind exact112 API/config dependency: '+key)
    return auth
