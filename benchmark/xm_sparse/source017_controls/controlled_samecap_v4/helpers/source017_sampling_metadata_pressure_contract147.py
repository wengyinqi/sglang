"""Retain original112/116 gates; bind source-pinned native metadata134 CPU proof."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import source017_sampling_seed_pressure_contract116 as PRIOR
from source017_sampling_seed_pressure_contract116 import *

METADATA_FREEZE_SHA = '62fc98bdef418c362e2fdbf7ad869a28f1dbfe952709e1689f8595f25ffc1d99'
METADATA_CPU_SHA = '681bd33bd6e6ec4f62704ea7307d878b49b6352cf9c91a47b02d4f5a341f691d'
METADATA_PINS = {
    'pressure_native_output_binding134.py': '1b462f36fcdc385623c446a7696ecd287f2dd51ac25838d6b4c1c4c483e86202',
    'pressure_stream_sampling135.py': '792501a87f0bd7b80981183b93a7a2a7a2ae1f69414e8417e8ccd34918b700ca',
    'pressure_native_sampling_entry136.py': '6046d350a292e1dac3f1461ebe702bcd8bb1c6daa1b9f2c1428b13bd9aadcc59',
}


def metadata_origin(path, tools, *, resolver=None):
    if resolver is not None:
        return Path(resolver(path))
    if path.startswith('/evidence/helpers/'):
        return Path(tools) / path[len('/evidence/helpers/'):]
    if path.startswith('/evidence/failed126/'):
        return Path(tools).parent / 'failed126' / path[len('/evidence/failed126/'):]
    return PRIOR.origin_path(path)


def validate_metadata_cpu(freeze, cpu, tools, *, resolver=None):
    require(cpu.get('kind') == 'native_metadata134_actual_Linux_CPU_custody139_v1' and cpu.get('status') == 'passed_CPU_only' and cpu.get('GPU_execution') is False and cpu.get('model_execution') is False and cpu.get('new_pressure_execution') is False and cpu.get('originalfailed126_or_old029_112_113_115_modified') is False, 'Exact139 noGPU CPU scope missing')
    require(type(cpu.get('container_exitcode')) is int and cpu['container_exitcode'] == 0 and cpu.get('container_removed') is True, 'Actual139 completion/removal missing')
    require(cpu.get('source_before') == cpu.get('source_after') and set(cpu.get('source_before', {})) == set(freeze['tools']), 'Actual139 complete source pre/post differs')
    for name, row in freeze['tools'].items():
        require(same_bytes(cpu['source_before'][name], row), 'Exact139 frozen source differs')
        require(same_bytes(identity(metadata_origin(cpu['source_before'][name]['path'], tools, resolver=resolver)), row), 'Exact139 source bytes no longer match')
    require(cpu.get('fixture_before') == cpu.get('fixture_after') and len(cpu.get('fixture_before', {})) == len(freeze['fixtures']) == 7, 'Actual139 original failed126 fixture scope differs')
    for row in freeze['fixtures']:
        require(row['relative_path'] in cpu['fixture_before'], 'Original139 fixture missing')
        expected = cpu['fixture_before'][row['relative_path']]
        require(same_bytes(expected, row) and same_bytes(identity(metadata_origin(expected['path'], tools, resolver=resolver)), row), 'Original139 failed126 bytes differ')
    require(cpu.get('test_methods') == freeze.get('expected_test_methods') == 28 and cpu.get('test_names') == freeze.get('expected_test_names'), 'Actual139 all28 negative/numeric gates missing')
    raw = cpu.get('raw_files')
    require(isinstance(raw, list) and len(raw) == 9, 'Actual139 complete raw scope missing')
    raw_paths = {}
    for row in raw:
        path = metadata_origin(row['path'], tools, resolver=resolver)
        require(same_bytes(identity(path), row), 'Original139 raw changed')
        require(path.name not in raw_paths, 'Duplicate139 original raw basename')
        raw_paths[path.name] = path
    before = read(raw_paths['before-inspect.json'])
    after = read(raw_paths['after-inspect.json'])
    require(before.get('returncode') == after.get('returncode') == 0, 'Original139 actual Docker inspection failed')
    before, after = json.loads(before['stdout']), json.loads(after['stdout'])
    if isinstance(before, list):
        require(len(before) == 1, 'Original139 wrong CPU container count')
        before = before[0]
    if isinstance(after, list):
        require(len(after) == 1, 'Original139 wrong terminal CPU container count')
        after = after[0]
    host_config = before['HostConfig']
    require(host_config['Runtime'] == 'runc' and not host_config['DeviceRequests'] and not host_config['Devices'] and host_config['NetworkMode'] == 'none' and host_config['CpusetCpus'] == '32-33' and host_config['CpusetMems'] == '1' and host_config['Memory'] == host_config['MemorySwap'] == 4 << 30, 'Actual139 CPU isolation differs')
    require(before['Image'] == after['Image'] == 'sha256:2e5dc318b02a18a16579bb6a9a25119db101108603bbe9a4074ac6e0b6090425' and after['State']['Status'] == 'exited' and after['State']['ExitCode'] == 0, 'Actual139 image/terminal differs')
    require(read(raw_paths['gone-inspect.json']).get('returncode') == 1, 'Actual139 CPU container still exists')
    cases = list(ET.parse(raw_paths['tests.xml']).getroot().iter('testcase'))
    require(len(cases) == 28 and [case.get('name') for case in cases] == freeze['expected_test_names'] and not any(list(case.iter(tag)) for case in cases for tag in ('failure', 'error', 'skipped')), 'Original139 actual XML missing complete28 guards')
    report = read(raw_paths['CPU-tests139.json'])
    require(report.get('kind') == 'native_metadata134_actual_CPU_admission139_v1' and report.get('status') == 'passed_CPU_only' and report.get('test_methods') == 28 and report.get('test_names') == freeze['expected_test_names'], 'Original139 actual CPU report differs')
    return {'raw_origins': raw, 'source_origins': cpu['source_before'], 'fixture_origins': cpu['fixture_before'], 'actual_CPU_report': identity(raw_paths['CPU-tests139.json'])}


def verify_native_metadata_adapter(args, *, resolver=None):
    require(identity(PRIOR.__file__)['sha256'] == '76ebd2cff2feb24ab8453aa98477170597a449a09c5e874e81c8d3ad65880d12', 'Original116 contract changed')
    freeze_id, cpu_id = identity(args.metadata_freeze), identity(args.metadata_linux_receipt)
    require(freeze_id['sha256'] == METADATA_FREEZE_SHA and cpu_id['sha256'] == METADATA_CPU_SHA, 'Only independently reviewed138/139 metadata CPU evidence accepted')
    freeze, cpu = read(args.metadata_freeze), read(args.metadata_linux_receipt)
    require(freeze.get('kind') == 'native_metadata134_CPU_tool_freeze138_v1' and freeze.get('GPU_execution') is False and freeze.get('model_execution') is False and freeze.get('source017_API112_adapter_and_old029_112_115_113_or_raw_modified') is False, 'Invalid metadata138 frozen scope')
    require(same_bytes(cpu['expected_freeze'], freeze_id), 'Actual139 binds another freeze')
    tools = {}
    for name, expected in freeze['tools'].items():
        actual = identity(args.metadata_tools / name)
        require(same_bytes(actual, expected), 'Frozen134/135/136 dependency bytes changed')
        tools[name] = actual
    require(set(METADATA_PINS) <= set(tools) and all(tools[name]['sha256'] == sha for name, sha in METADATA_PINS.items()), 'Metadata runtime pins differ')
    validate_metadata_cpu(freeze, cpu, args.metadata_tools, resolver=resolver)
    return {'freeze': freeze_id, 'Linux_CPU': cpu_id, 'tools': tools}


def validate_authorization(auth, plan_path, runner_path, R, phase):
    BASE.validate_authorization(auth, plan_path, runner_path, R, phase)
    plan = read(plan_path)
    require(R == 14 and phase == 'pressure' and plan.get('kind') == 'source017_sampling_seed_native_metadata_pressure_plan_v2', 'Only separately authorized146 R14 pressure accepted')
    for key in ('sampling_dependencies', 'native_metadata_dependencies', 'sampling_API_probe', 'model_config', 'model_config_copy'):
        require(auth.get(key) == plan.get(key) and plan.get(key) is not None, 'Exact root authorization dependency missing: ' + key)
    return auth
