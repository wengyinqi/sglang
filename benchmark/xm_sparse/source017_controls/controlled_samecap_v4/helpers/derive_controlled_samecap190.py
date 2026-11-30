"""Derive only reviewed152 settings/execution; original152 bytes stay unchanged."""
import ast
import hashlib
from pathlib import Path

D = Path(__file__).resolve().parent
original = D / "source017_barrier_samecap_diagnostic_runner152.py"
raw = original.read_bytes()
assert hashlib.sha256(raw).hexdigest() == "35d6f04beac5b9fec529aa714e67472c965404925f806bd88eff5a6af0bbfe11"
source = raw.decode("utf-8")
tree = ast.parse(source)


def function(name):
    return ast.get_source_segment(source, next(row for row in tree.body if isinstance(row, ast.FunctionDef) and row.name == name))


def replace(text, old, new, count=1):
    assert text.count(old) == count, (old, text.count(old))
    return text.replace(old, new)


header = '''"""New controlled samecap three-arm/three-repeat campaign; prepare by default.
Source017 and all old runners/raw remain unchanged. Dynamic NoPD and capacity
are never accepted by this collector. Every GPU execution needs fresh exact auth.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import source017_controlled_samecap_contract191 as C
import source017_barrier_samecap_diagnostic_runner152 as ORIGINAL
import source017_physical_cap_contract082 as CAP


def context(args):
    C.verify_shared()
    ctx = ORIGINAL.context(args)
    ctx.campaign_CPU_dependencies = C.verify_campaign_CPU(args)
    return ctx


'''
settings = function("settings")
settings = replace(settings, 'C.require(arm == "baseline" and phase == "pressure" and physical_cap == 79104 and budget == 8187281408, "Only original126 baseline cap/cache budget diagnostic allowed")', 'C.require(arm in C.ARMS and phase == "pressure" and physical_cap == C.CAP and budget == C.BUDGET - C.BACKENDS[arm], "Only controlled uniform79104/same8GiB three-arm scope allowed")')
settings = replace(settings, '"Calibration must be unbudgeted; pressure must use same-R calibrated budget"', '"Controlled cache budget must use original same-R backend envelope"')

prepare = '''def prepare(args):
    C.require(not args.output_dir.exists(), "Fresh controlled9 namespace required; never retry")
    ctx = context(args)
    C.require(args.control_root is not None and args.prerequisite is not None and args.allocation_review is not None, "Original R14 mechanism/allocation controls required")
    allocation = CAP.validate_frozen_allocation_review(C.read(args.allocation_review), R=14)
    ORIGINAL.verify_review_origins(allocation)
    original = ctx.legacy.original_control(args, ctx.summary, ctx.control)
    for arm in C.ARMS:
        backend = max(row["memory"]["backend_unique_bytes"] for row in original["inventories"][arm])
        C.require(backend == allocation["arms"][arm]["calibrated_backend_bytes"] == C.BACKENDS[arm] and allocation["arms"][arm]["configured_cache_budget_bytes"] == C.BUDGET - backend, "Original same-R backend calibration changed")
    sys.path.insert(0, str(args.metadata_tools))
    numeric = C.load(args.metadata_tools / "pressure_stream_sampling135.py", "controlled190_native135_prepare")
    samecap, samecap_dependencies = C.samecap_reference(args, ctx, numeric)
    numeric.compare_reference(C.read(args.samecap_reference_root / "numeric/numeric-stream-capture.json"), original["references"]["Graph"]["input_ids"], original["references"]["Graph"]["responses"], restored_before_HTTP_path=args.samecap_reference_root / "numeric/actual-inputs-before-HTTP.json", restored_native_trace_path=args.samecap_reference_root / "trace/forward-tp0-pp0-dpNone-pid143.jsonl", restored_native_output_path=args.samecap_reference_root / "native.jsonl", restored_native_configuration_path=args.samecap_reference_root / "numeric/external-native-configuration.json", restored_native_benchmark_path=args.source / "python/sglang/bench_serving.py")
    args.output_dir.mkdir(parents=True)
    probe = args.output_dir / "sampling-API-preflight-probe190.json"
    C.write_new(probe, ctx.sampling_probe)
    model = args.output_dir / "model-config-used190.json"
    with model.open("xb") as stream:
        stream.write(args.model_config.read_bytes())
    C.require(C.same_bytes(C.identity(model), C.identity(args.model_config)), "Actual model config copy changed")
    old_reference = args.output_dir / "references/Graph-baseline-full512.json"
    new_reference = args.output_dir / "references/Graph-baseline-samecap79104-full512.json"
    C.write_new(old_reference, original["references"]["Graph"])
    C.write_new(new_reference, samecap)
    plan = {
        "kind": C.PLAN_KIND, "status": "ready_pending_exact_R_phase_root_authorization",
        "experiment_scope": C.SCOPE, "R": 14, "client_C": 14, "phase": "pressure",
        "source_marker": C.MARKER, "source_core": C.CORE, "source_benchmark": C.BENCHMARK,
        "runner": C.identity(__file__), "contract_tool": C.identity(C.__file__),
        "RAM_contract": C.RAM_contract(14), "input_json": C.identity(args.input_json),
        "numeric_dependencies": ctx.numeric_dependencies, "sampling_dependencies": ctx.sampling_dependencies,
        "native_metadata_dependencies": ctx.native_metadata_dependencies,
        "staging_observer_dependencies": ctx.staging_observer_dependencies,
        "sampling_API_probe": C.identity(probe), "model_config": C.identity(args.model_config),
        "model_config_copy": C.identity(model), "owned_teardown_dependency": ctx.owned_dependency,
        "campaign_CPU_dependencies": ctx.campaign_CPU_dependencies,
        "controlled_cohort_dependencies": ctx.campaign_CPU_dependencies,
        "same_R_allocation_review": C.identity(args.allocation_review),
        "R14_prerequisite": C.identity(args.prerequisite),
        "original_R14_control": {key: value for key, value in original.items() if key not in ("references", "inventories")},
        "reference_identity": C.identity(old_reference), "samecap_reference_identity": C.identity(new_reference),
        "samecap_reference_dependencies": samecap_dependencies,
        "points": [], "GPU_execution": False, "capacity_result": False, "performance_result": False,
        "NoPD": True, "NoPD_dynamic_pressure": False, "samecap79104_all_arms": True,
        "allocation103_arm_caps_are_historical_origins_only": True,
        "stop_on_failure": True,
        "scope": "Controlled fixed-cohort R14 all3 arms/3 rotating repeats, uniform79104 physical slots and same8GiB named owner ceiling. Every target has14 independent16K/O512 requests, all511 actual/capturedB14, originalstaging157 and dual original067/samecap173 full512 reference. No dynamicNoPD, capacity, fullHBM, sustainedQPS, MPU or economic acceptance."
    }
    for repeat, order in enumerate(C.ORDERS):
        for arm in order:
            destination = args.output_dir / f"repeat{repeat}-{arm}"
            config = settings(ctx, args, arm, "pressure", C.BUDGET - C.BACKENDS[arm], destination, physical_cap=C.CAP)
            plan["points"].append({
                "case_id": f"R14-Graph-controlled-samecap79104-repeat{repeat}-{arm}",
                "R": 14, "client_C": 14, "arm": arm, "repeat": repeat, "phase": "pressure",
                "experiment_scope": C.SCOPE, "NoPD_dynamic_pressure": False,
                "cohort_barrier": True, "cohort_timeout_seconds": 30.0,
                "requested_Graph": True, "actual_B": None,
                "required_actual_and_captured_B": 14, "required_decode_forwards": 511,
                "cache_budget_bytes": C.BUDGET - C.BACKENDS[arm], "calibrated_backend_bytes": C.BACKENDS[arm],
                "max_total_tokens_cap": C.CAP, "owner_shape_contract": C.owner_shapes(14, arm),
                "destination": str(destination), **config
            })
    C.validate_plan(plan)
    path = args.output_dir / "controlled-samecap-campaign-plan190.json"
    C.write_new(path, plan)
    print(json.dumps({"plan": C.identity(path), "points": 9, "status": plan["status"], "GPU_started": False}))
    return 0


'''

execute = function("execute")
execute = replace(execute, '"barrier-samecap-diagnostic-plan152.json"', '"controlled-samecap-campaign-plan190.json"')
execute = replace(execute, 'plan = C.read(plan_path)', 'plan = C.validate_plan(C.read(plan_path))')
execute = replace(execute, '"Same-R pressure reference changed",', '"Original067 reference changed",\n        )\n        C.require(\n            C.identity(args.output_dir / "references/Graph-baseline-samecap79104-full512.json") == plan["samecap_reference_identity"],\n            "Samecap173 reference changed",')
execute = replace(execute, 'ctx.numeric_dependencies == plan["numeric_dependencies"]', 'ctx.campaign_CPU_dependencies == plan["campaign_CPU_dependencies"]\n        and ctx.numeric_dependencies == plan["numeric_dependencies"]')
execute = replace(execute, 'verify_review_origins(allocation)', 'ORIGINAL.verify_review_origins(allocation)')
execute = replace(execute, 'verify_review_origins(review)', 'ORIGINAL.verify_review_origins(review)')
execute = replace(execute, 'validate_calibration_review(', 'ORIGINAL.validate_calibration_review(')
execute = replace(execute, '"kind": "source017_samecap_barrier_diagnostic_execution_v1",', '"kind": C.EXECUTION_KIND,\n        "experiment_scope": C.SCOPE, "NoPD_dynamic_pressure": False,\n        "performance_result": False, "samecap_reference_dependencies": plan["samecap_reference_dependencies"],\n        "controlled_cohort_dependencies": plan["controlled_cohort_dependencies"],')
execute = replace(execute, '"barrier-samecap-diagnostic-execution-start152.json"', '"controlled-samecap-campaign-execution-start190.json"')
execute = replace(execute, '"kind": "source017_samecap_barrier_diagnostic_raw_point_v1",', '"kind": C.RAW_KIND,\n            "experiment_scope": C.SCOPE, "NoPD_dynamic_pressure": False,\n            "performance_result": False, "samecap_reference_dependencies": plan["samecap_reference_dependencies"],\n            "controlled_cohort_dependencies": plan["controlled_cohort_dependencies"],')
execute = replace(execute, '"Single samecap barrier diagnostic requires actualB14 for every511 decode forward"', '"Controlled samecap campaign requires actualB14 for every511 decode forward"')
start = execute.index('                if not (args.phase == "calibration" and point["arm"] == "baseline"):\n')
end = execute.index('                attempt.update(', start)
execute = execute[:start] + '''                comparisons = {}
                for name in ("Graph-baseline-full512.json", "Graph-baseline-samecap79104-full512.json"):
                    reference = C.read(args.output_dir / "references" / name)
                    comparisons[name] = numeric.compare_reference(
                        capture, reference["input_ids"], reference["responses"]
                    )
                attempt["dual_full512_reference_comparisons"] = comparisons
''' + execute[end:]
execute = replace(execute, 'status="passed_single_baseline_cohort_diagnostic_pending_independent_review"', 'status="passed_controlled_samecap_cohort_point_pending_independent_review"')
execute = replace(execute, 'except Exception as error:', 'except BaseException as error:')
execute = replace(execute, '"barrier-samecap-diagnostic-rawpoint152.json"', '"controlled-samecap-campaign-rawpoint190.json"')
execute = replace(execute, '"barrier-samecap-diagnostic-execution-terminal152.json"', '"controlled-samecap-campaign-execution-terminal190.json"')
execute = replace(execute, 'terminal.update(\n        status=', 'terminal.update(\n        planned_points=9, completed_points=len(terminal["points"]),\n        status=')
needle = '    native_binding = C.load('
start = execute.index(needle)
end = execute.index('    terminal = {', start)
execute = execute[:end] + '''    samecap, dependencies = C.samecap_reference(args, ctx, numeric)
    C.require(dependencies == plan["samecap_reference_dependencies"] and samecap == C.read(args.output_dir / "references/Graph-baseline-samecap79104-full512.json"), "Original173/reference dependencies changed after prepare")
''' + execute[end:]

parse = function("parse")
parse = replace(parse, '        "staging-observer-dir",', '        "staging-observer-dir",\n        "campaign-cpu-freeze",\n        "campaign-linux-receipt",\n        "samecap-reference-root",\n        "samecap-review184",')
parse = replace(parse, '"Independent152 only prepares or executes separately authorized R14 pressure; no original calibration or R15+ replay"', '"Controlled190 only prepares/executes exact R14 samecap controlled cohort; no calibration, dynamic pressure or R15+"')
footer = '''

if __name__ == "__main__":
    selected = parse()
    raise SystemExit(execute(selected) if selected.execute else prepare(selected))
'''
result = header + settings + "\n\n\n" + prepare + execute + "\n\n\n" + parse + footer
ast.parse(result)
target = D / "source017_controlled_samecap_campaign190.py"
with target.open("x", encoding="utf-8", newline="\n") as stream:
    stream.write(result)
assert original.read_bytes() == raw
print(target)
