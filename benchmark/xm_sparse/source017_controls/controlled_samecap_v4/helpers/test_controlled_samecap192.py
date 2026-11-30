"""CPU-only controlled campaign admission, immutable old gates and fail-stop."""
import ast
import copy
import json
from pathlib import Path, PurePosixPath
from types import SimpleNamespace as NS

import pytest
import source017_controlled_samecap_campaign190 as RUN
import source017_controlled_samecap_contract191 as C
import source017_barrier_samecap_diagnostic_runner152 as OLD

D = Path(__file__).resolve().parent


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj), encoding="utf-8")


def build_plan(root="/out/new-controlled"):
    old = C.read(D / "controlled190-fixtures/original-single152-plan.json")
    previous = old["points"][0]
    plan = {key: old[key] for key in ("source_marker", "source_core", "source_benchmark")}
    plan.update(kind=C.PLAN_KIND, experiment_scope=C.SCOPE, phase="pressure", R=14, client_C=14, NoPD=True, NoPD_dynamic_pressure=False, capacity_result=False, performance_result=False, samecap79104_all_arms=True, points=[], status="ready_pending_exact_R_phase_root_authorization", RAM_contract=C.RAM_contract(14))
    plan.update({key: {"CPU_fixture_only": key} for key in C.BINDINGS})
    for repeat, order in enumerate(C.ORDERS):
        for arm in order:
            point = copy.deepcopy(previous)
            destination = root + f"/repeat{repeat}-{arm}"
            point.update(arm=arm, repeat=repeat, destination=destination, case_id=f"CPU-only-{repeat}-{arm}", experiment_scope=C.SCOPE, NoPD_dynamic_pressure=False, required_actual_and_captured_B=14, required_decode_forwards=511, cache_budget_bytes=C.BUDGET-C.BACKENDS[arm], calibrated_backend_bytes=C.BACKENDS[arm], owner_shape_contract=C.owner_shapes(14, arm))
            server = point["server_command"]
            index = server.index("--hisparse-config") + 1
            config = json.loads(server[index])
            config.update(xm_fused_retrieval_attention=arm!="baseline", xm_quest_bounds_offload=arm=="combined", xm_quest_prefetch_mode="lookahead" if arm=="combined" else "none", xm_cache_hbm_budget_bytes=point["cache_budget_bytes"])
            server[index] = json.dumps(config)
            point["numeric_client_command"] = [value.replace(previous["destination"], destination).replace(str(PurePosixPath(previous["destination"]).parent), root) for value in point["numeric_client_command"]]
            plan["points"].append(point)
    return plan


@pytest.fixture
def authorized(tmp_path):
    plan = build_plan()
    path = tmp_path / "plan.json"
    write(path, plan)
    auth = {"authorized_by": "/root", "gpu_execution_allowed": True, "R": 14, "phase": "pressure", "only_this_R_and_phase": True, "larger_R_or_other_phase_authorized": False, "plan": C.identity(path), "runner": C.identity(RUN.__file__), "RAM_contract": C.RAM_contract(14), "experiment_scope": C.SCOPE, "controlled_samecap_nine_points_only": True, "old115_or_ninepoint_pressure_retry_allowed": False, "dynamic_NoPD_pressure_allowed": False, "capacity_or_performance_acceptance_allowed": False, "stop_on_failure": True, "accept_without_final_independent_raw_review": False, "contract_tool": C.identity(C.__file__), "exact_point_order": [[row["repeat"], row["arm"]] for row in plan["points"]], **{key: plan[key] for key in C.BINDINGS}}
    return auth, path, plan


def test_controlled_all_nine_rotating_points_accept_only_new_scope(authorized):
    auth, path, plan = authorized
    assert C.validate_plan(plan) is plan
    assert C.validate_authorization(auth, path, RUN.__file__, 14, "pressure") is auth
    assert {row["max_total_tokens_cap"] for row in plan["points"]} == {79104}
    assert all(row["cache_budget_bytes"] + row["calibrated_backend_bytes"] == 8 << 30 for row in plan["points"])


@pytest.mark.parametrize("field", ["kind", "experiment_scope", "phase", "R", "client_C", "NoPD", "NoPD_dynamic_pressure", "source_marker", "source_core", "source_benchmark", "capacity_result", "performance_result", "samecap79104_all_arms", "reference_identity", "samecap_reference_identity", "samecap_reference_dependencies", "controlled_cohort_dependencies"])
def test_changed_or_dynamic_plan_rejected(field):
    plan = build_plan()
    plan[field] = None
    with pytest.raises((ValueError, TypeError)):
        C.validate_plan(plan)


@pytest.mark.parametrize("field", ["arm", "repeat", "R", "client_C", "max_total_tokens_cap", "cache_budget_bytes", "calibrated_backend_bytes", "cohort_barrier", "cohort_timeout_seconds", "requested_Graph", "actual_B", "required_actual_and_captured_B", "required_decode_forwards", "phase", "experiment_scope", "NoPD_dynamic_pressure", "owner_shape_contract", "destination"])
def test_changed_point_scope_rejected(field):
    plan = build_plan()
    plan["points"][0][field] = 1 if field == "actual_B" else None
    with pytest.raises((ValueError, TypeError, KeyError)):
        C.validate_plan(plan)


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "reordered", "extra"])
def test_no_partial_or_old_nine_point_plan_can_enter(mutation):
    plan = build_plan()
    if mutation == "missing": plan["points"].pop()
    if mutation == "duplicate": plan["points"][1] = copy.deepcopy(plan["points"][0])
    if mutation == "reordered": plan["points"].reverse()
    if mutation == "extra": plan["points"].append(copy.deepcopy(plan["points"][0]))
    with pytest.raises(ValueError): C.validate_plan(plan)


@pytest.mark.parametrize("field", ["authorized_by", "gpu_execution_allowed", "R", "phase", "only_this_R_and_phase", "larger_R_or_other_phase_authorized", "plan", "runner", "RAM_contract", "experiment_scope", "controlled_samecap_nine_points_only", "old115_or_ninepoint_pressure_retry_allowed", "dynamic_NoPD_pressure_allowed", "capacity_or_performance_acceptance_allowed", "stop_on_failure", "accept_without_final_independent_raw_review", "contract_tool", "exact_point_order", *C.BINDINGS])
def test_old_or_changed_root_authorization_rejected(authorized, field):
    auth, path, _ = authorized
    auth = copy.deepcopy(auth)
    auth[field] = None
    with pytest.raises(ValueError): C.validate_authorization(auth, path, RUN.__file__, 14, "pressure")


@pytest.mark.parametrize("flag,value", [("--max-total-tokens", "83136"), ("--max-running-requests", "15"), ("--chunked-prefill-size", "8192"), ("--prefill-max-requests", "2"), ("--random-seed", "1730"), ("--tp-size", "4"), ("--dp-size", "4"), ("--xm-correctness-cohort-timeout-seconds", "120.0")])
def test_modified_server_geometry_is_rejected(flag, value):
    plan = build_plan()
    argv = plan["points"][0]["server_command"]
    argv[argv.index(flag)+1] = value
    with pytest.raises(ValueError): C.validate_plan(plan)


@pytest.mark.parametrize("flag", ["--disable-cuda-graph", "--enable-hierarchical-cache", "--enable-dp-attention", "--enable-mixed-chunk", "--disaggregation-mode"])
def test_unreviewed_server_modes_rejected(flag):
    plan = build_plan()
    plan["points"][0]["server_command"].insert(3, flag)
    with pytest.raises(ValueError): C.validate_plan(plan)


def function(module, name):
    return next(node for node in ast.parse(Path(module.__file__).read_text(encoding="utf-8")).body if isinstance(node, ast.FunctionDef) and node.name == name)


def test_immutable152153_are_reopened_and_pinned():
    C.verify_shared()
    assert C.identity(D / "controlled190-fixtures/original-single152-plan.json")["sha256"] == "b789ef4d069b25707dda95da45c0c093c1b807a84c6dc75611f45d044b323418"


def test_original_source_budget_NUMA_Graph_native_owned_calls_retained():
    selected = {"ctx.legacy.fresh_prestart", "ctx.legacy.start_owned_point052", "ctx.summary.RUN.COMMON.wait_ready", "ctx.legacy.validate_source_startup_policy060", "ctx.control.validate_server_info", "ctx.summary.RUN.wait_capacities", "ctx.legacy.verify_budget", "native_binding.validate_native_output_binding", "ctx.legacy.validate_pressure_trace", "observer.validate_join", "ctx.raw.review_observations", "ctx.legacy.stop_owned_point"}
    def calls(module):
        return {name: [ast.dump(node, include_attributes=False) for node in ast.walk(function(module, "execute")) if isinstance(node, ast.Call) and ast.unparse(node.func) == name] for name in selected}
    assert all(len(rows)==1 for rows in calls(OLD).values())
    assert calls(RUN) == calls(OLD)


def test_dual_reference_and_all511_staging_gate_are_not_relaxed():
    node = function(RUN, "execute")
    text = ast.unparse(node)
    assert "trajectory['actual_decode_B_histogram'] == {'14': 511}" in text
    assert "staging_tool.validate_join" in text and "list(range(14))" in text
    assert "Graph-baseline-samecap79104-full512.json" in text and "Graph-baseline-full512.json" in text
    comparisons = [row for row in ast.walk(node) if isinstance(row, ast.Call) and ast.unparse(row.func)=="numeric.compare_reference"]
    assert len(comparisons) == 1 and not comparisons[0].keywords
    assert "except BaseException" in text and "if failure:" in text and "break" in text


def test_prepare_native135_import_has_original134_dependency_directory_first():
    statements = function(RUN, "prepare").body
    path_index = next(index for index, row in enumerate(statements) if isinstance(row, ast.Expr) and isinstance(row.value, ast.Call) and ast.unparse(row.value.func) == "sys.path.insert")
    load_index = next(index for index, row in enumerate(statements) if isinstance(row, ast.Assign) and isinstance(row.value, ast.Call) and ast.unparse(row.value.func) == "C.load")
    assert path_index < load_index and "args.metadata_tools" in ast.unparse(statements[path_index])


@pytest.mark.parametrize("mutation", ["wrongbytes", "wronghash"])
def test_changed_original173_reference_bytes_rejected(tmp_path, mutation):
    path = tmp_path / "CPU-fixture.json"
    path.write_bytes(b"cpu_fixture_only")
    row = C.identity(path)
    expected = (row["bytes"]+1, row["sha256"]) if mutation=="wrongbytes" else (row["bytes"], "0"*64)
    with pytest.raises(ValueError): C.pin(path, expected)


def test_failure_stops_queue_before_any_model_launch(tmp_path, monkeypatch):
    root = tmp_path / "prepared"
    plan = build_plan(root.as_posix())
    model, probe, allocation = tmp_path / "config.json", tmp_path / "API.json", tmp_path / "allocation.json"
    for path in (model, probe, allocation): write(path, {"CPU_fixture_only": True})
    reference = {"CPU_fixture_only": "reference"}
    write(root / "references/Graph-baseline-full512.json", reference)
    write(root / "references/Graph-baseline-samecap79104-full512.json", reference)
    for point in plan["points"]:
        stage = Path(point["destination"]) / "stage.json"
        write(stage, {"CPU_fixture_only": "stage"})
        point["stage_identity"] = C.identity(stage)
    plan.update(model_config=C.identity(model), model_config_copy=C.identity(model), sampling_API_probe=C.identity(probe), reference_identity=C.identity(root / "references/Graph-baseline-full512.json"), samecap_reference_identity=C.identity(root / "references/Graph-baseline-samecap79104-full512.json"), same_R_allocation_review=C.identity(allocation), R14_prerequisite=C.identity(model))
    write(root / "controlled-samecap-campaign-plan190.json", plan)
    events = []
    def fail_before_launch(*args):
        events.append("prestart")
        raise RuntimeError("CPU_fixture_deliberate_prestart_failure")
    legacy = NS(fresh_prestart=fail_before_launch, benchmark_fingerprint=lambda source:C.BENCHMARK)
    ctx = NS(**{key: plan[key] for key in ("sampling_dependencies", "native_metadata_dependencies", "staging_observer_dependencies", "numeric_dependencies", "campaign_CPU_dependencies")}, sampling_probe={"CPU_fixture_only":True}, prerequisite=True, owned_dependency=plan.get("owned_teardown_dependency"), legacy=legacy, control=NS(posix_source_fingerprint=lambda source:C.CORE))
    plan["owned_teardown_dependency"] = {"CPU_fixture_only":"owned"}
    ctx.owned_dependency = plan["owned_teardown_dependency"]
    write(root / "controlled-samecap-campaign-plan190.json", plan)
    args = NS(output_dir=root, root_authorization=model, R=14, phase="pressure", model_config=model, prerequisite=model, allocation_review=allocation, observer_dir=tmp_path, tools=tmp_path, numeric_tools=tmp_path, sampling_tools=tmp_path, metadata_tools=tmp_path, source=tmp_path)
    write(tmp_path / "identity.json", {"CPU_fixture_only":True})
    monkeypatch.setattr(RUN, "context", lambda args:ctx)
    monkeypatch.setattr(C, "validate_authorization", lambda *args:True)
    monkeypatch.setattr(RUN.CAP, "validate_frozen_allocation_review", lambda *args, **kw: {})
    monkeypatch.setattr(RUN.ORIGINAL, "verify_review_origins", lambda *args: None)
    monkeypatch.setattr(C, "load", lambda *args: NS())
    monkeypatch.setattr(C, "samecap_reference", lambda *args: (reference, plan["samecap_reference_dependencies"]))
    monkeypatch.setattr(RUN, "sys", NS(platform="linux", path=[]))
    assert RUN.execute(args) == 2
    terminal = C.read(root / "controlled-samecap-campaign-execution-terminal190.json")
    assert events == ["prestart"] and terminal["status"] == "failed" and terminal["completed_points"] == 1 and terminal["planned_points"] == 9
    raw = C.read(Path(plan["points"][0]["destination"]) / "controlled-samecap-campaign-rawpoint190.json")
    assert raw["status"] == "failed" and "deliberate_prestart_failure" in raw["failure"] and raw["NoPD_dynamic_pressure"] is False and raw["performance_result"] is raw["capacity_result"] is False
    assert not any((Path(point["destination"]) / "controlled-samecap-campaign-rawpoint190.json").exists() for point in plan["points"][1:])
