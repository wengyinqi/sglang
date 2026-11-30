"""CPU-only exact single-point contract and preservation of original gates."""
import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
import source017_sampling_metadata_pressure_runner146 as OLD
import source017_barrier_samecap_diagnostic_runner152 as RUN
import source017_barrier_samecap_diagnostic_contract153 as C


def function(module, name):
    tree = ast.parse(Path(module.__file__).read_text(encoding='utf-8'))
    return next(row for row in tree.body if isinstance(row, ast.FunctionDef) and row.name == name)


def test_original_numeric_budget_Graph_NUMA_startup_and_owned_calls_are_exact146():
    selected = {'ctx.legacy.fresh_prestart', 'ctx.legacy.start_owned_point052', 'ctx.summary.RUN.COMMON.wait_ready', 'ctx.legacy.validate_source_startup_policy060', 'ctx.control.validate_server_info', 'ctx.summary.RUN.wait_capacities', 'ctx.legacy.verify_budget', 'native_binding.validate_native_output_binding', 'ctx.legacy.validate_pressure_trace', 'observer.validate_join', 'ctx.raw.review_observations', 'numeric.compare_reference', 'ctx.legacy.stop_owned_point'}
    def calls(module):
        node = function(module, 'execute')
        result = {}
        for name in selected:
            result[name] = []
            for row in ast.walk(node):
                if isinstance(row, ast.Call) and ast.unparse(row.func) == name:
                    cloned = copy.deepcopy(row)
                    if name == 'ctx.legacy.start_owned_point052':
                        cloned.keywords = [value for value in cloned.keywords if value.arg != 'env_updates']
                    result[name].append(ast.dump(cloned, include_attributes=False))
        return result
    original = calls(OLD)
    assert all(len(rows) == 1 for rows in original.values())
    assert calls(RUN) == original


def test_original_Graph_environment_retained_with_staging_first_in_import_path():
    def environment(module):
        node = next(row for row in ast.walk(function(module, 'execute')) if isinstance(row, ast.Call) and ast.unparse(row.func) == 'ctx.legacy.start_owned_point052')
        value = next(row.value for row in node.keywords if row.arg == 'env_updates')
        return {key.value: ast.dump(row, include_attributes=False) for key, row in zip(value.keys, value.values)}
    old, new = environment(OLD), environment(RUN)
    assert {key: new[key] for key in old if key != 'PYTHONPATH'} == {key: old[key] for key in old if key != 'PYTHONPATH'}
    assert set(new) == set(old) | {'SGLANG_XM_STAGING_OBSERVER_ENABLED', 'SGLANG_XM_STAGING_OBSERVER_IDENTITY'}
    assert 'staging_observer_dir' in new['PYTHONPATH'] and 'observer_dir' in new['PYTHONPATH'] and 'source' in new['PYTHONPATH']


def test_original_samecap_stage_server_and_stream_settings_are_retained():
    node = function(RUN, 'settings')
    text = ast.unparse(node)
    assert 'cohort_barrier=False' in text
    assert 'stage[\'server_options\']' in text and 'xm_correctness_cohort_timeout_seconds' in text
    assert '79104' in text and '8187281408' in text
    for value in ('16384', '512', '4096', '1729', '0.9'):
        assert value in text
    assert 'pressure_native_sampling_entry136.py' in text
    assert 'references/Graph-baseline-full512.json' in text
    assert '--cuda-graph-bs' in text


def test_onepoint_loop_and_actual_staging_proof_are_explicit():
    prepare = ast.unparse(function(RUN, 'prepare'))
    execute = ast.unparse(function(RUN, 'execute'))
    assert "orders = (('baseline',),)" in prepare
    assert "trajectory['actual_decode_B_histogram'] == {'14': 511}" in execute
    assert 'staging_tool.validate_join' in execute
    assert 'input_row_index' in execute and 'list(range(14))' in execute
    assert 'args.staging_observer_dir' in execute and 'SGLANG_XM_STAGING_OBSERVER_ENABLED' in execute


@pytest.fixture
def authorized(tmp_path):
    point = {'arm': 'baseline', 'R': 14, 'client_C': 14, 'repeat': 0, 'max_total_tokens_cap': 79104, 'cache_budget_bytes': 8187281408, 'calibrated_backend_bytes': 402653184, 'cohort_barrier': True, 'cohort_timeout_seconds': 30.0, 'requested_Graph': True}
    keys = ('sampling_dependencies', 'native_metadata_dependencies', 'staging_observer_dependencies', 'sampling_API_probe', 'model_config', 'model_config_copy', 'reference_identity')
    plan = {'kind': 'source017_samecap_barrier_diagnostic_plan_v1', 'points': [point], **{key: {'CPU_fixture_only': key} for key in keys}}
    path = tmp_path / 'plan.json'
    path.write_text(json.dumps(plan), encoding='utf-8')
    auth = {'authorized_by': '/root', 'gpu_execution_allowed': True, 'R': 14, 'phase': 'pressure', 'only_this_R_and_phase': True, 'larger_R_or_other_phase_authorized': False, 'plan': C.identity(path), 'runner': C.identity(RUN.__file__), 'RAM_contract': C.RAM_contract(14), 'diagnostic_mode': 'samecap_baseline_barrier_ON', 'one_baseline_point_only': True, 'old115_or_ninepoint_pressure_retry_allowed': False, 'capacity_or_performance_acceptance_allowed': False, **{key: plan[key] for key in keys}}
    return auth, path, plan


def test_fresh_exact_singlecase_authorization_only_is_accepted(authorized):
    auth, path, _ = authorized
    assert C.validate_authorization(auth, path, RUN.__file__, 14, 'pressure') is auth


@pytest.mark.parametrize('field', ['runner', 'plan', 'RAM_contract', 'R', 'phase', 'diagnostic_mode', 'one_baseline_point_only', 'old115_or_ninepoint_pressure_retry_allowed', 'capacity_or_performance_acceptance_allowed', 'sampling_dependencies', 'native_metadata_dependencies', 'staging_observer_dependencies', 'sampling_API_probe', 'model_config', 'model_config_copy', 'reference_identity'])
def test_old_or_changed_authorization_is_rejected(authorized, field):
    original, path, _ = authorized
    auth = copy.deepcopy(original)
    auth[field] = None
    with pytest.raises(ValueError):
        C.validate_authorization(auth, path, RUN.__file__, 14, 'pressure')


@pytest.mark.parametrize('field', ['arm', 'R', 'client_C', 'repeat', 'max_total_tokens_cap', 'cache_budget_bytes', 'calibrated_backend_bytes', 'cohort_barrier', 'cohort_timeout_seconds', 'requested_Graph', 'secondpoint'])
def test_changed_plan_scope_cannot_be_authorized(authorized, field):
    auth, path, plan = authorized
    if field == 'secondpoint':
        plan['points'].append(copy.deepcopy(plan['points'][0]))
    else:
        plan['points'][0][field] = None
    path.write_text(json.dumps(plan), encoding='utf-8')
    auth['plan'] = C.identity(path)
    with pytest.raises(ValueError):
        C.validate_authorization(auth, path, RUN.__file__, 14, 'pressure')


def argv(tmp_path):
    result = ['--R', '14', '--phase', 'pressure', '--model', '/models/qwen']
    for name in ('source', 'tools', 'pressure-tools', 'review-tools', 'workload', 'input-json', 'observer-dir', 'numeric-tools', 'numeric-freeze', 'numeric-linux-receipt', 'output-dir', 'sampling-tools', 'sampling-freeze', 'sampling-linux-receipt', 'model-config', 'metadata-tools', 'metadata-freeze', 'metadata-linux-receipt', 'staging-observer-dir'):
        result += ['--' + name, str(tmp_path / name)]
    return result


def test_default_parse_only_prepares_CPU_singlepoint(tmp_path):
    parsed = RUN.parse(argv(tmp_path))
    assert parsed.R == 14 and parsed.phase == 'pressure' and not parsed.execute


@pytest.mark.parametrize('change', ['R15', 'R16', 'R17', 'calibration'])
def test_unrequested_phase_or_larger_R_rejected_before_context(tmp_path, change):
    values = argv(tmp_path)
    values[1 if change != 'calibration' else 3] = change[1:] if change != 'calibration' else change
    with pytest.raises(ValueError):
        RUN.parse(values)


def test_final147_contract_bytes_are_pinned_before_staging_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(C, 'METADATA147_SHA', '0' * 64)
    with pytest.raises(ValueError, match='Final147 metadata contract changed'):
        C.verify_staging_observer(NS(staging_observer_dir=tmp_path))
