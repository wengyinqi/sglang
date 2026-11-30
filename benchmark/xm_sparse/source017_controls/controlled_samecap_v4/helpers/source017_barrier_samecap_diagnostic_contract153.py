"""Only one source017 baseline/samecap/barrierON diagnostic may be authorized."""
from pathlib import Path

import source017_sampling_metadata_pressure_contract147 as METADATA
from source017_sampling_metadata_pressure_contract147 import *

STAGING_IDENTITY_SHA = 'fc72dc342c77e488e4e6ef64d453ebb0090408da98285836af2b6816e0b84acb'
METADATA147_SHA = 'e4ba54fc5fe317e91c14bb4c94644f325c1b23c542d2def583823ff01ca05141'


def verify_staging_observer(args):
    require(identity(METADATA.__file__)['sha256'] == METADATA147_SHA, 'Final147 metadata contract changed')
    directory = Path(args.staging_observer_dir)
    identity_path = directory / 'identity.json'
    source_id = identity(identity_path)
    require(source_id['sha256'] == STAGING_IDENTITY_SHA, 'Only reviewed diagnostic staging observer identity accepted')
    value = read(identity_path)
    require(value.get('kind') == 'source017_diagnostic_actual_staging_return_observer157_v1' and Path(value['source_root']).resolve() == args.source.resolve() and value['source_marker'] == MARKER, 'Staging observer source scope differs')
    require(identity(args.observer_dir / 'identity.json')['sha256'] == value['original_Graph031_identity_sha256'], 'Original Graph031 observer changed')
    observer = identity(directory / 'xm_staging_observer157.py')
    site = identity(directory / 'sitecustomize.py')
    require(observer['sha256'] == value['observer_sha256'] and site['sha256'] == value['sitecustomize_sha256'], 'Diagnostic observer/site bytes changed')
    for module, sha in value['module_sha256'].items():
        path = args.source / 'python' / Path(module.replace('.', '/') + '.py')
        require(identity(path)['sha256'] == sha, 'Original staging/event-gate module changed')
    return {'identity': source_id, 'observer': observer, 'sitecustomize': site, 'original_Graph031_identity': identity(args.observer_dir / 'identity.json')}


def validate_authorization(auth, plan_path, runner_path, R, phase):
    BASE.validate_authorization(auth, plan_path, runner_path, R, phase)
    plan = read(plan_path)
    require(R == 14 and phase == 'pressure' and plan.get('kind') == 'source017_samecap_barrier_diagnostic_plan_v1', 'Only separately authorized samecap baseline diagnostic accepted')
    require(auth.get('diagnostic_mode') == 'samecap_baseline_barrier_ON' and auth.get('one_baseline_point_only') is True and auth.get('old115_or_ninepoint_pressure_retry_allowed') is False and auth.get('capacity_or_performance_acceptance_allowed') is False, 'Fresh onepoint diagnostic authorization missing')
    require(isinstance(plan.get('points'), list) and len(plan['points']) == 1, 'Only one baseline diagnostic point may execute')
    point = plan['points'][0]
    require(point['arm'] == 'baseline' and point['R'] == point['client_C'] == 14 and point['repeat'] == 0 and point['max_total_tokens_cap'] == 79104 and point['cache_budget_bytes'] == 8187281408 and point['calibrated_backend_bytes'] == 402653184 and point['cohort_barrier'] is True and point['cohort_timeout_seconds'] == 30.0 and point['requested_Graph'] is True, 'Original126 baseline cap/budget/strict cohort diagnostic scope changed')
    for key in ('sampling_dependencies', 'native_metadata_dependencies', 'staging_observer_dependencies', 'sampling_API_probe', 'model_config', 'model_config_copy', 'reference_identity'):
        require(auth.get(key) == plan.get(key) and plan.get(key) is not None, 'Exact root diagnostic binding missing: ' + key)
    return auth
