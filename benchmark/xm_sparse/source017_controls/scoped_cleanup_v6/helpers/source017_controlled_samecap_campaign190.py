"""New controlled samecap three-arm/three-repeat campaign; prepare by default.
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


def settings(ctx, args, arm, phase, budget, destination, physical_cap=98304):
    CAP.validate_cap(physical_cap)
    C.require(arm in C.ARMS and phase == "pressure" and physical_cap == C.CAP and budget == C.BUDGET - C.BACKENDS[arm], "Only controlled uniform79104/same8GiB three-arm scope allowed")
    cohort = True
    stage = ctx.summary.CAMPAIGN.recipe(arm, budget=budget, cohort_barrier=False)
    C.require("server_options" not in stage, "Original126 stage must not carry changed server options")
    stage["server_options"] = {"xm_correctness_cohort_barrier": True, "xm_correctness_cohort_timeout_seconds": 30.0}
    C.require(
        stage.get("server_options", {}).get("xm_correctness_cohort_timeout_seconds")
        == 30.0
        or not cohort,
        "Calibration must keep original30s cohort timeout",
    )
    stage_path = destination / "stage.json"
    C.write_new(stage_path, stage)
    _, native = ctx.summary.RUN.STAGE.parse_args(
        [
            "--stage",
            str(stage_path),
            "--model",
            args.model,
            "--workload",
            str(args.workload),
            "--input-lens",
            "16384",
            "--concurrencies",
            str(args.R),
            "--num-prompts",
            str(args.R),
            "--output-len",
            "512",
            "--max-total-tokens",
            str(physical_cap),
            "--capacity-ratios",
            "8",
            "--cpu-capacity-ratio",
            "8",
            "--chunked-prefill-size",
            "4096",
            "--prefill-max-requests",
            "1",
            "--mem-fraction-static",
            "0.9",
            "--seed",
            "1729",
            "--port",
            str(args.port),
            "--warmup-requests",
            "1",
            "--repeats",
            "1",
            "--output-dir",
            str(destination),
        ]
    )
    native.warmup_requests = 0
    server = ctx.summary.RUN.STAGE.server_command(
        stage, native, "cpu", 16384, 8, eager=False
    )
    server += ["--cuda-graph-bs", *map(str, range(1, args.R + 1))]
    C.require(
        server.count("--xm-correctness-cohort-barrier") == int(cohort),
        "Calibration/pressure cohort flags differ",
    )
    if cohort:
        C.require(
            server[server.index("--xm-correctness-cohort-timeout-seconds") + 1]
            == "30.0",
            "Do not extend calibration cohort timeout",
        )
    config = json.loads(server[server.index("--hisparse-config") + 1])
    C.require(
        config.get("xm_cache_hbm_budget_bytes") == budget,
        "Controlled cache budget must use original same-R backend envelope",
    )
    client = ctx.summary.RUN.COMMON.benchmark_command(
        native, 16384, args.R, 0, destination / "native.jsonl"
    )
    C.require(
        client[:3] == [sys.executable, "-m", "sglang.bench_serving"],
        "Unexpected native client entry",
    )
    wrapped = [
        sys.executable,
        str(args.metadata_tools / "pressure_native_sampling_entry136.py"),
        "--xm-source-root",
        str(args.source),
        "--xm-model-config",
        str(args.model_config),
        "--xm-input-json",
        str(args.input_json),
        "--xm-input-sha256",
        C.INPUT_SHA,
        "--xm-request-slots",
        str(args.R),
        "--xm-native-trace-dir",
        str(destination / "trace"),
        "--xm-numeric-output-dir",
        str(destination / "numeric"),
    ]
    if args.phase == "pressure":
        wrapped += [
            "--xm-reference-json",
            str(args.output_dir / "references/Graph-baseline-full512.json"),
        ]
    wrapped += ["--", *client[3:]]
    return {
        "stage_identity": C.identity(stage_path),
        "server_command": server,
        "numeric_client_command": wrapped,
    }


def prepare(args):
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


def execute(args):
    C.require(sys.platform == "linux", "Actual frontier execution requires Linux")
    plan_path = args.output_dir / "controlled-samecap-campaign-plan190.json"
    plan = C.validate_plan(C.read(plan_path))
    C.require(
        args.root_authorization is not None
        and plan.get("status") == "ready_pending_exact_R_phase_root_authorization",
        "Prepared/prerequisite-pending plan cannot execute",
    )
    C.validate_authorization(
        C.read(args.root_authorization), plan_path, __file__, args.R, args.phase
    )
    C.require(
        plan["phase"] == args.phase
        and plan["R"] == args.R
        and plan["RAM_contract"] == C.RAM_contract(args.R),
        "Plan/new-R phase/RAM changed",
    )
    ctx = context(args)
    C.require(
        ctx.sampling_dependencies == plan["sampling_dependencies"]
        and ctx.native_metadata_dependencies == plan["native_metadata_dependencies"]
        and ctx.staging_observer_dependencies == plan["staging_observer_dependencies"]
        and C.identity(args.model_config) == plan["model_config"]
        and C.identity(plan["model_config_copy"]["path"]) == plan["model_config_copy"]
        and all(plan["model_config_copy"][key] == plan["model_config"][key]
                for key in ("bytes", "sha256"))
        and C.identity(plan["sampling_API_probe"]["path"]) == plan["sampling_API_probe"]
        and C.read(plan["sampling_API_probe"]["path"]) == ctx.sampling_probe,
        "Exact112 dependencies or actual source/model-config API probe changed",
    )
    C.require(
        ctx.prerequisite is not None
        and C.identity(args.prerequisite) == plan["R14_prerequisite"],
        "R14 original mechanism prerequisite changed",
    )
    C.require(
        ctx.campaign_CPU_dependencies == plan["campaign_CPU_dependencies"]
        and ctx.numeric_dependencies == plan["numeric_dependencies"]
        and ctx.owned_dependency == plan["owned_teardown_dependency"],
        "Frozen generic dependencies changed",
    )
    if args.phase == "pressure":
        allocation = CAP.validate_frozen_allocation_review(
            C.read(args.allocation_review), R=args.R
        )
        C.require(
            C.identity(args.allocation_review) == plan["same_R_allocation_review"],
            "Same-R actual physical-cap review changed",
        )
        ORIGINAL.verify_review_origins(allocation)
        if args.R != 14:
            review = ORIGINAL.validate_calibration_review(
                C.read(args.calibration_review), args.R
            )
            C.require(
                C.identity(args.calibration_review)
                == plan["same_R_calibration_review"],
                "Same-R calibration review changed",
            )
            ORIGINAL.verify_review_origins(review)
        C.require(
            C.identity(args.output_dir / "references/Graph-baseline-full512.json")
            == plan["reference_identity"],
            "Original067 reference changed",
        )
        C.require(
            C.identity(args.output_dir / "references/Graph-baseline-samecap79104-full512.json") == plan["samecap_reference_identity"],
            "Samecap173 reference changed",
        )
    observer = C.load(
        args.observer_dir / "xm_graph_observer031.py", "frontier_v1_graph031"
    )
    graph_identity = C.read(args.observer_dir / "identity.json")
    teardown = C.load(
        args.tools / "source017_owned_teardown043.py", "frontier_v1_owned043"
    )
    sys.path.insert(0, str(args.numeric_tools))
    sys.path.insert(0, str(args.sampling_tools))
    sys.path.insert(0, str(args.metadata_tools))
    numeric = C.load(
        args.metadata_tools / "pressure_stream_sampling135.py", "sampling_metadata_pressure_numeric135"
    )
    native_binding = C.load(
        args.metadata_tools / "pressure_native_output_binding134.py",
        "sampling_metadata_pressure_native_binding134",
    )
    samecap, dependencies = C.samecap_reference(args, ctx, numeric)
    C.require(dependencies == plan["samecap_reference_dependencies"] and samecap == C.read(args.output_dir / "references/Graph-baseline-samecap79104-full512.json"), "Original173/reference dependencies changed after prepare")
    terminal = {
        "kind": C.EXECUTION_KIND,
        "experiment_scope": C.SCOPE, "NoPD_dynamic_pressure": False,
        "performance_result": False, "samecap_reference_dependencies": plan["samecap_reference_dependencies"],
        "controlled_cohort_dependencies": plan["controlled_cohort_dependencies"],
        "status": "running",
        "plan": C.identity(plan_path),
        "root_authorization": C.identity(args.root_authorization),
        "sampling_dependencies": ctx.sampling_dependencies,
        "native_metadata_dependencies": ctx.native_metadata_dependencies,
        "staging_observer_dependencies": ctx.staging_observer_dependencies,
        "sampling_API_probe": plan["sampling_API_probe"],
        "model_config": plan["model_config"],
        "R": args.R,
        "phase": args.phase,
        "points": [],
        "GPU_execution": True,
        "capacity_result": False,
    }
    C.write_new(args.output_dir / "controlled-samecap-campaign-execution-start190.json", terminal)
    failure = None
    for point in plan["points"]:
        destination = Path(point["destination"])
        process = proof = None
        attempt = {
            "kind": C.RAW_KIND,
            "experiment_scope": C.SCOPE, "NoPD_dynamic_pressure": False,
            "performance_result": False, "samecap_reference_dependencies": plan["samecap_reference_dependencies"],
            "controlled_cohort_dependencies": plan["controlled_cohort_dependencies"],
            "status": "failed",
            "source_marker": C.MARKER,
            "R": args.R,
            "client_C": args.R,
            "phase": args.phase,
            "arm": point["arm"],
            "repeat": point["repeat"],
            "case_id": point["case_id"],
            "plan_point": point,
            "plan_identity": C.identity(plan_path),
            "root_authorization": C.identity(args.root_authorization),
            "numeric_dependencies": ctx.numeric_dependencies,
            "sampling_dependencies": ctx.sampling_dependencies,
            "native_metadata_dependencies": ctx.native_metadata_dependencies,
            "staging_observer_dependencies": ctx.staging_observer_dependencies,
            "sampling_API_probe": plan["sampling_API_probe"],
            "model_config": plan["model_config"],
            "R14_prerequisite": plan["R14_prerequisite"],
            "capacity_result": False,
        }
        try:
            C.require(
                C.identity(destination / "stage.json") == point["stage_identity"],
                "New-R stage changed",
            )
            ctx.legacy.fresh_prestart(args, point)
            native = NS(
                stage=destination / "stage.json",
                port=args.port,
                trace_timeout=120,
                startup_timeout=600,
                max_total_tokens=point["max_total_tokens_cap"],
            )
            with (destination / "server.log").open("x", encoding="utf-8") as log:
                process, proof = ctx.legacy.start_owned_point052(
                    ctx.summary.RUN.COMMON,
                    native,
                    point,
                    attempt,
                    teardown,
                    log,
                    env_updates={
                        "PYTHONPATH": str(args.staging_observer_dir)
                        + os.pathsep
                        + str(args.observer_dir)
                        + os.pathsep
                        + str(args.source / "python"),
                        "SGLANG_XM_GRAPH_OBSERVER_ENABLED": "1",
                        "SGLANG_XM_GRAPH_OBSERVER_IDENTITY": str(
                            args.observer_dir / "identity.json"
                        ),
                        "SGLANG_XM_LOCAL_QKV_CONFIG": "",
                        "SGLANG_XM_STAGING_OBSERVER_ENABLED": "1",
                        "SGLANG_XM_STAGING_OBSERVER_IDENTITY": str(
                            args.staging_observer_dir / "identity.json"
                        ),
                    },
                )
                ctx.summary.RUN.COMMON.wait_ready(process, args.port, 600)
                info = ctx.summary.RUN.COMMON.request_json(args.port, "get_server_info")
                C.write_new(destination / "actual-server-info.json", info)
                C.check_actual_server_seed(info)
                attempt["actual_server_info"] = C.identity(
                    destination / "actual-server-info.json"
                )
                import source017_physical_cap_raw_review086 as REVIEW

                REVIEW.review_configuration(
                    info,
                    point["server_command"],
                    arm=point["arm"],
                    R=args.R,
                    cap=point["max_total_tokens_cap"],
                    configured=point["cache_budget_bytes"],
                    cohort=True,
                )
                ctx.legacy.validate_source_startup_policy060(
                    info, point["server_command"]
                )
                ctx.control.validate_server_info(
                    info, args.R, capture_shapes=list(range(1, args.R + 1))
                )
                capacities = ctx.summary.RUN.wait_capacities(
                    destination / "trace",
                    C.read(destination / "stage.json"),
                    native,
                    "cpu",
                    8,
                )
                attempt["initial_registered_owner_inventory"] = [
                    ctx.legacy.named_memory(capacity) for capacity in capacities
                ]
                if args.phase == "pressure":
                    ctx.legacy.verify_budget(
                        capacities, point["calibrated_backend_bytes"]
                    )
                    C.require(
                        all(
                            capacity["physical_compute_slots"]
                            == point["max_total_tokens_cap"]
                            for capacity in capacities
                        ),
                        "Initial actual pool differs from frozen physical cap",
                    )
                else:
                    C.require(
                        all(
                            ctx.legacy.named_memory(capacity)["backend_unique_bytes"]
                            < C.BUDGET
                            for capacity in capacities
                        ),
                        "Calibration backend exhausts8GiB; preserve and stop",
                    )
                C.require(
                    not (destination / "native.jsonl").exists()
                    and not (destination / "numeric").exists(),
                    "Fresh complete numeric output namespace required",
                )
                env = ctx.summary.RUN.COMMON.subprocess_env()
                env["PYTHONPATH"] = (
                    str(args.metadata_tools) + os.pathsep
                    + str(args.sampling_tools) + os.pathsep
                    + str(args.numeric_tools) + os.pathsep + env.get("PYTHONPATH", "")
                )
                client = subprocess.run(
                    point["numeric_client_command"],
                    cwd=args.source,
                    env=env,
                    text=True,
                    capture_output=True,
                )
                C.write_new(
                    destination / "client-terminal-v1.json",
                    {
                        "returncode": client.returncode,
                        "stdout": client.stdout,
                        "stderr": client.stderr,
                        "exact_argv": point["numeric_client_command"],
                    },
                )
                attempt["client_terminal"] = C.identity(
                    destination / "client-terminal-v1.json"
                )
                C.require(
                    client.returncode == 0,
                    "Full512 numeric client failed; preserve and stop",
                )
                capture_path = destination / "numeric/numeric-stream-capture.json"
                capture = C.read(capture_path)
                native_binding.validate_native_output_binding(
                    capture, restored_path=destination / "native.jsonl"
                )
                trace_path = Path(capture["native_idle"]["native_trace"]["path"])
                trace = ctx.legacy.rows(trace_path)
                rids = [request["request_id"] for request in capture["requests"]]
                trajectory = ctx.legacy.validate_pressure_trace(
                    trace, rids, require_startup=True
                )
                C.require(
                    trajectory["actual_decode_B_histogram"] == {"14": 511},
                    "Controlled samecap campaign requires actualB14 for every511 decode forward",
                )
                if args.phase == "calibration":
                    C.require(
                        trajectory["actual_decode_B_histogram"] == {str(args.R): 511},
                        "Calibration must have actualB=R for all511 forwards",
                    )
                sidecar = trace_path.with_name(
                    "graphmode-" + trace_path.stem + ".ndjson"
                )
                observer.validate_join(
                    trace,
                    ctx.legacy.rows(sidecar),
                    expected_graph=True,
                    required_sequences=trajectory["required_decode_sequences"],
                    request_slots_R=args.R,
                    expected_identity=graph_identity,
                )
                staging_path = trace_path.with_name(
                    "staging157-" + trace_path.stem + ".ndjson"
                )
                staging_tool = C.load(
                    args.staging_observer_dir / "xm_staging_observer157.py",
                    "samecap_diagnostic_staging157",
                )
                ordered_requests = sorted(
                    capture["requests"], key=lambda request: request["input_row_index"]
                )
                C.require(
                    [request["input_row_index"] for request in ordered_requests]
                    == list(range(14)),
                    "Original input row/RID mapping must be complete and ordered",
                )
                staging_proof = staging_tool.validate_join(
                    trace,
                    ctx.legacy.rows(sidecar),
                    ctx.legacy.rows(staging_path),
                    request_ids_in_input_order=[
                        request["request_id"] for request in ordered_requests
                    ],
                    expected_identity=C.read(args.staging_observer_dir / "identity.json"),
                )
                inventories = ctx.raw.review_observations(
                    trace,
                    arm=point["arm"],
                    R=args.R,
                    configured=point["cache_budget_bytes"],
                    calibrated=point["calibrated_backend_bytes"],
                )
                C.require(
                    all(
                        item["physical_KV_slots"] == point["max_total_tokens_cap"]
                        for item in inventories
                    ),
                    "Actual all-observation physical pool differs from explicit cap",
                )
                comparisons = {}
                for name in ("Graph-baseline-full512.json", "Graph-baseline-samecap79104-full512.json"):
                    reference = C.read(args.output_dir / "references" / name)
                    comparisons[name] = numeric.compare_reference(
                        capture, reference["input_ids"], reference["responses"]
                    )
                attempt["dual_full512_reference_comparisons"] = comparisons
                attempt.update(
                    status="passed_controlled_samecap_cohort_point_pending_independent_review",
                    native_trace=C.identity(trace_path),
                    Graph_sidecar=C.identity(sidecar),
                    numeric_capture=C.identity(capture_path),
                    before_HTTP=capture["before_HTTP"],
                    native_output=C.identity(destination / "native.jsonl"),
                    actual_trajectory=trajectory,
                    observed_owner_inventories=inventories,
                    actual_B_is_from_trace=True,
                    staging_observer=C.identity(staging_path),
                    actual_staging_ready_full_cohort_proof=staging_proof,
                )
                if args.phase == "calibration" and point["arm"] == "baseline":
                    reference = captured_reference(
                        capture, ctx.prompts, args.R, ctx.raw
                    )
                    reference.update(
                        capture_identity=C.identity(capture_path),
                        baseline_case_id=point["case_id"],
                        original_native_trace=C.identity(trace_path),
                        original_Graph_sidecar=C.identity(sidecar),
                    )
                    C.write_new(
                        args.output_dir / "references/Graph-baseline-full512.json",
                        reference,
                    )
                    attempt["same_R_baseline_reference"] = C.identity(
                        args.output_dir / "references/Graph-baseline-full512.json"
                    )
        except BaseException as error:
            failure = type(error).__name__ + ": " + str(error)
            attempt["status"] = "failed"
            attempt["failure"] = failure
            attempt["next_action"] = (
                "Preserve failure and stop queue; no automatic recalibration, budget/tolerance/startup/cohort timeout change"
            )
        finally:
            if process is not None:
                try:
                    ctx.legacy.stop_owned_point(
                        args,
                        ctx.summary.RUN.COMMON,
                        process,
                        point,
                        attempt,
                        teardown,
                        proof,
                    )
                except BaseException as error:
                    attempt["status"] = "failed"
                    attempt["owned_teardown_failure"] = (
                        type(error).__name__ + ": " + str(error)
                    )
                    failure = failure or attempt["owned_teardown_failure"]
            raw_path = destination / "controlled-samecap-campaign-rawpoint190.json"
            C.write_new(raw_path, attempt)
            terminal["points"].append(C.identity(raw_path))
        if failure:
            break
    terminal.update(
        planned_points=9, completed_points=len(terminal["points"]),
        status="failed" if failure else "completed_pending_independent_raw_review",
        failure=failure,
        source_core_after=ctx.control.posix_source_fingerprint(args.source),
        source_benchmark_after=ctx.legacy.benchmark_fingerprint(args.source),
    )
    if (
        terminal["source_core_after"] != C.CORE
        or terminal["source_benchmark_after"] != C.BENCHMARK
    ):
        terminal["status"] = "failed"
        terminal["failure"] = terminal["failure"] or "Frozen source changed; stop"
    C.write_new(args.output_dir / "controlled-samecap-campaign-execution-terminal190.json", terminal)
    return 2 if terminal["status"] == "failed" else 0


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--R", type=int, required=True)
    parser.add_argument("--phase", choices=("calibration", "pressure"), required=True)
    for key in (
        "source",
        "tools",
        "pressure-tools",
        "review-tools",
        "workload",
        "input-json",
        "observer-dir",
        "numeric-tools",
        "numeric-freeze",
        "numeric-linux-receipt",
        "output-dir",
        "sampling-tools",
        "sampling-freeze",
        "sampling-linux-receipt",
        "model-config",
        "metadata-tools",
        "metadata-freeze",
        "metadata-linux-receipt",
        "staging-observer-dir",
        "campaign-cpu-freeze",
        "campaign-linux-receipt",
        "samecap-reference-root",
        "samecap-review184",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prerequisite", type=Path)
    parser.add_argument("--calibration-review", type=Path)
    parser.add_argument("--allocation-review", type=Path)
    parser.add_argument("--control-root", type=Path)
    parser.add_argument("--root-authorization", type=Path)
    parser.add_argument("--port", type=int, default=30000)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    C.validate_R(args.R)
    C.require(args.R == 14 and args.phase == "pressure", "Controlled190 only prepares/executes exact R14 samecap controlled cohort; no calibration, dynamic pressure or R15+")
    C.require(0 < args.port < 65536, "Invalid frontier port")
    return args

if __name__ == "__main__":
    selected = parse()
    raise SystemExit(execute(selected) if selected.execute else prepare(selected))
