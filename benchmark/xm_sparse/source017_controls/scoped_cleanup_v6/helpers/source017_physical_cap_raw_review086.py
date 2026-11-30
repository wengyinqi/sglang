"""CPU-only pure gates for independent physical-cap v1 raw reviews.

Frozen042 stays unchanged. This handles its original043 compact leader probe
according to the saved raw schema and checks explicit-cap actual commands.
No reconstructed fields, synthetic measurements or GPU launches are allowed.
"""

import hashlib
import argparse
import importlib.util
import json
import math
from pathlib import Path
import re

import source017_capacity_raw_review042 as RAW
import source017_frontier_contract072 as C
import source017_physical_cap_contract082 as CAP

require = C.require


def review_allocation_startup(trace):
    require(
        trace
        and trace[0].get("type") == "session"
        and sum(row.get("type") == "session" for row in trace) == 1
        and all(
            row.get("type") in ("session", "forward", "capacity", "idle_flush")
            for row in trace
        ),
        "Complete source017 allocation-only global session required",
    )
    session = trace[0]
    require(
        all(session.get(key) == 1 for key in ("tp_size", "dp_size", "pp_size"))
        and session.get("disaggregation_mode") == "null"
        and session.get("disable_radix_cache") is True
        and session.get("disable_overlap_schedule") is True
        and session.get("enable_mixed_chunk") is False
        and session.get("speculative_algorithm") is None,
        "Actual allocation-only session parallelism/NoPD/scheduling differs",
    )
    forwards = [row for row in trace if row.get("type") == "forward"]
    require(
        len(forwards) == 9
        and [row.get("sequence") for row in forwards] == list(range(9)),
        "Allocation-only startup must keep all actual9 forwards without workload",
    )
    warmup_id = forwards[0].get("request_ids")
    require(
        isinstance(warmup_id, list)
        and len(warmup_id) == 1
        and isinstance(warmup_id[0], str)
        and warmup_id[0]
        and not warmup_id[0].startswith("HEALTH_CHECK_")
        and forwards[0].get("forward_mode") == "extend"
        and forwards[0].get("extend_lens") == [6]
        and all(
            row.get("request_ids") == warmup_id and row.get("forward_mode") == "decode"
            for row in forwards[1:8]
        ),
        "Default source warmup must be one actualI6/O8 request",
    )
    health = forwards[8]
    require(
        health.get("forward_mode") == "extend"
        and health.get("extend_lens") == [1]
        and isinstance(health.get("request_ids"), list)
        and len(health["request_ids"]) == 1
        and health["request_ids"][0].startswith("HEALTH_CHECK_")
        and health["request_ids"] != warmup_id,
        "Actual separate readiness healthI1/O1 missing",
    )
    stamp = float(health["request_ids"][0][len("HEALTH_CHECK_") :])
    require(
        math.isfinite(stamp) and stamp > 0, "Malformed actual health request timestamp"
    )
    previous = None
    for row in forwards:
        require(
            row.get("success") is True
            and type(row.get("launch_monotonic_ns")) is int
            and row["launch_monotonic_ns"] > 0
            and (previous is None or row["launch_monotonic_ns"] > previous)
            and RAW.number(
                row.get("cuda_seconds"), "startup actual CUDA duration", 1e-15
            )
            > 0,
            "Failed/malformed/reordered actual startup forward",
        )
        previous = row["launch_monotonic_ns"]
    require(
        trace[-1].get("type") == "idle_flush" and trace[-1].get("last_sequence") == 8,
        "Allocation-only complete original trace must end after readiness health",
    )
    return {
        "status": "passed_actual_default_allocation_startup_only",
        "warmup_request_id": warmup_id[0],
        "warmup_input_tokens": 6,
        "warmup_output_tokens": 8,
        "health_request_id": health["request_ids"][0],
        "health_input_tokens": 1,
        "health_output_tokens": 1,
        "required_Graph_decode_sequences": list(range(1, 8)),
        "actual_measured_workload_forwards": 0,
        "complete_original_global_trace_retained": True,
    }


def review_configuration(info, command, *, R, arm, cap, configured, cohort):
    CAP.validate_R(R)
    CAP.validate_cap(cap)
    require(arm in CAP.ARMS, "Unknown arm")
    config = RAW.config_object(RAW.single_flag(command, "--hisparse-config"))
    fused, offload, prefetch = RAW.ARMS[arm]
    require(
        config.get("algorithm") == "quest"
        and config.get("backing_store") == "cpu"
        and type(config.get("host_to_device_ratio")) in (int, float)
        and config["host_to_device_ratio"] == 8
        and config.get("xm_fused_retrieval_attention") is fused
        and config.get("xm_quest_bounds_offload") is offload
        and config.get("xm_quest_prefetch_mode") == prefetch
        and config.get("xm_prefetch_protect") is False
        and config.get("top_k") == 2048
        and type(config.get("top_k")) is int
        and config.get("device_buffer_size") == 4096
        and config.get("quest_page_size") == 64,
        "Actual mechanism/backing/hot/topK changed",
    )
    if configured is None:
        require(
            "xm_cache_hbm_budget_bytes" not in config and cap == 98304,
            "Uncapped calibration must keep original98304/no-budget",
        )
    else:
        require(
            type(config.get("xm_cache_hbm_budget_bytes")) is int
            and config["xm_cache_hbm_budget_bytes"] == configured,
            "Actual cache budget differs from same-R calibration",
        )
    for flag, value in (
        ("--max-running-requests", R),
        ("--context-length", 16898),
        ("--max-total-tokens", cap),
        ("--chunked-prefill-size", 4096),
        ("--prefill-max-requests", 1),
        ("--tp-size", 1),
        ("--dp-size", 1),
        ("--pp-size", 1),
    ):
        require(
            RAW.single_flag(command, flag) == str(value),
            "Actual explicit cap/R/prefill/single-GPU flag changed: " + flag,
        )
    require(
        command.count("--xm-correctness-cohort-barrier") == int(cohort)
        and "--disable-cuda-graph" not in command
        and command.count("--cuda-graph-bs") == 1,
        "Actual cohort/Graph flags changed",
    )
    values = []
    for value in command[command.index("--cuda-graph-bs") + 1 :]:
        if value.startswith("--"):
            break
        values.append(value)
    require(
        values == [str(n) for n in range(1, R + 1)],
        "Actual captured Graph shapes must be1..R",
    )
    require(
        info.get("max_running_requests") == R
        and type(info.get("max_running_requests")) is int
        and info.get("context_length") == 16898
        and info.get("xm_correctness_cohort_barrier") is cohort
        and info.get("disable_cuda_graph") is False
        and info.get("incremental_streaming_output") is False,
        "Actual top-level R/context/cohort/Graph/stream mode differs",
    )
    state = info.get("internal_states")
    require(
        isinstance(state, list) and len(state) == 1 and isinstance(state[0], dict),
        "One real single-GPU internal state required",
    )
    for observed in (info, state[0]):
        require(
            observed.get("max_running_requests") == R
            and observed.get("context_length") == 16898
            and RAW.typed_digest(RAW.config_object(observed.get("hisparse_config")))
            == RAW.typed_digest(config),
            "Actual top/internal HiSparse configuration changed",
        )
        require(
            observed.get("skip_server_warmup") is False
            and "warmups" in observed
            and observed["warmups"] is None
            and observed.get("skip_tokenizer_init") is False
            and observed.get("enable_hierarchical_cache") is False
            and observed.get("disable_radix_cache") is True
            and observed.get("disable_overlap_schedule") is True,
            "Original default warmup/HiCache/prefix/overlap policy changed",
        )
        for key, expected in (
            ("dtype", "bfloat16"),
            ("kv_cache_dtype", "bfloat16"),
            ("page_size", 64),
            ("tp_size", 1),
            ("dp_size", 1),
            ("pp_size", 1),
            ("ep_size", 1),
            ("disaggregation_mode", "null"),
            ("cuda_graph_bs", list(range(1, R + 1))),
            ("cuda_graph_max_bs", R),
            ("enable_dp_attention", False),
            ("max_total_tokens", cap),
            ("max_total_num_tokens", cap),
        ):
            require(
                observed.get(key) == expected
                and (type(expected) is not int or type(observed.get(key)) is int),
                "Actual top/internal cap/parallelism/dtype/Graph/NoPD differs: " + key,
            )
    require(
        not any(
            flag in command
            for flag in (
                "--skip-server-warmup",
                "--warmups",
                "--skip-tokenizer-init",
                "--enable-hierarchical-cache",
            )
        ),
        "Command changed original startup/cache policy",
    )
    require(
        type(info.get("max_total_num_tokens")) is int
        and info["max_total_num_tokens"] == cap,
        "Actual resolved physical pool differs from exact max-total cap",
    )
    return {
        "status": "passed_actual_explicit_cap_configuration",
        "R": R,
        "arm": arm,
        "max_total_tokens_cap": cap,
        "actual_resolved_physical_tokens": info["max_total_num_tokens"],
        "configured_cache_budget_bytes": configured,
        "actual_server_config_matches_command_and_calibration": True,
    }


def compact_probe(compact, group, pid, start):
    require(
        set(compact)
        == {
            "pid",
            "state",
            "ppid",
            "pgid",
            "session_id",
            "starttime_clock_ticks",
            "comm",
            "raw_stat",
        },
        "Original043 compact probe schema changed",
    )
    match = re.fullmatch(r"(\d+) \((.*)\) (.+)", compact["raw_stat"].strip())
    require(match is not None, "Malformed actual compact /proc/stat")
    fields = match.group(3).split()
    require(
        len(fields) >= 20
        and int(match.group(1)) == compact["pid"] == pid
        and fields[0] == compact["state"]
        and int(fields[1]) == compact["ppid"]
        and int(fields[2]) == compact["pgid"] == pid
        and int(fields[3]) == compact["session_id"] == pid
        and int(fields[19]) == compact["starttime_clock_ticks"] == start
        and match.group(2) == compact["comm"],
        "Compact raw stat identity differs",
    )
    full = [member for member in group["members"] if member["pid"] == pid]
    require(
        len(full) == 1
        and all(
            compact[k] == full[0][k]
            for k in ("pid", "pgid", "session_id", "starttime_clock_ticks", "comm")
        ),
        "Compact stat does not join same full owned leader",
    )
    RAW.review_owned_member(full[0], pid, pid, start)
    return True


def review_owned(raw, reader, point, *, R):
    CAP.validate_R(R)
    for key in ("owned_startproof", "owned_teardown", "owned_teardown_observations"):
        reader.name(raw.get(key))
    proof, teardown = reader.json(raw["owned_startproof"]), reader.json(
        raw["owned_teardown"]
    )
    polls = reader.rows(raw["owned_teardown_observations"])
    RAW.same_artifact(reader, teardown["poll_log"], raw["owned_teardown_observations"])
    digest = hashlib.sha256(
        json.dumps(
            {k: v for k, v in proof.items() if k != "identity_sha256"},
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode()
    ).hexdigest()
    require(
        proof.get("kind") == "start_time_live_owned_Popen_PGID_identity043"
        and proof.get("identity_sha256") == digest
        and teardown.get("kind") == "bounded_owned_PGID_after_unchanged_native_stop043"
        and teardown.get("status") == "passed_owned_teardown"
        and RAW.typed_digest(teardown.get("start_time_ownership_proof"))
        == RAW.typed_digest(proof),
        "Saved ownership/teardown identity changed",
    )
    pid, start = RAW.integer(proof.get("owned_pid"), "owned PID", 2), RAW.integer(
        proof.get("owned_leader_starttime_clock_ticks"), "owned starttime", 1
    )
    require(
        proof.get("owned_pgid")
        == proof.get("owned_session_id")
        == teardown.get("owned_pid")
        == teardown.get("owned_pgid")
        == pid
        and type(proof.get("python_process_object_id")) is int
        and proof["python_process_object_id"] > 0,
        "Actual saved PID/PGID/session/process-object differs",
    )
    group = proof["owned_group_at_start"]
    require(
        group.get("pgid") == pid
        and group.get("proc_census_complete") is True
        and group.get("proc_read_errors") == []
        and len({m.get("pid") for m in group["members"]}) == len(group["members"]),
        "Owned start census incomplete",
    )
    leaders = [m for m in group["members"] if m["pid"] == pid]
    require(
        len(leaders) == 1
        and leaders[0]["state"] != "Z"
        and leaders[0]["starttime_clock_ticks"] == start,
        "Missing exact actual live owned leader",
    )
    command = RAW.review_owned_member(leaders[0], pid, pid, start)
    require(
        command.endswith("\0") and command[:-1].split("\0") == point["server_command"],
        "Actual owned command is not this exact cap server",
    )
    for member in group["members"]:
        RAW.review_owned_member(member, pid, pid, start)
    require(
        teardown.get("original_stop_called") is True
        and all(
            teardown.get(k) is False
            for k in (
                "new_kill_signals_sent_by_helper",
                "nonowned_processes_signalled_by_helper",
                "drop_cache_called",
                "budget_changed",
            )
        ),
        "Changed original native stop/ownership/budget policy",
    )
    contract = teardown["frozen_capacity_contract"]
    expected_minimum = 77315702784 + R * 266 * 98304 + (12 << 30)
    require(
        contract.get("minimum_required_bytes") == expected_minimum
        and contract.get("effective_allowed_nodes") == [0]
        and contract.get("planned_backing_and_summary_bytes")
        == 77315702784 + R * 266 * 98304
        and contract.get("host_reserve_bytes") == (12 << 30)
        and teardown.get("capacity_contract_sha256")
        == hashlib.sha256(
            json.dumps(
                contract, sort_keys=True, separators=(",", ":"), allow_nan=False
            ).encode()
        ).hexdigest(),
        "Original exact-R NUMA minimum/placement/contract changed",
    )
    require(
        type(teardown.get("observations")) is int
        and teardown["observations"] == len(polls)
        and polls
        and polls[0].get("phase") == "before_unchanged_original_stop"
        and 0 < RAW.number(teardown.get("timeout_seconds"), "owned timeout") <= 60
        and RAW.number(teardown.get("teardown_wait_seconds"), "owned actual wait")
        <= teardown["timeout_seconds"],
        "Incomplete or late actual teardown poll ledger",
    )
    known = {
        member["pid"]: member["starttime_clock_ticks"] for member in group["members"]
    }
    previous, compact_count = None, 0
    for poll in polls:
        when = RAW.number(
            poll.get("observed_monotonic_seconds"), "owned monotonic observation"
        )
        require(
            previous is None or when >= previous, "Owned actual poll clocks reordered"
        )
        previous = when
        require(
            poll.get("phase")
            in ("before_unchanged_original_stop", "after_unchanged_original_stop")
            and "observation_error" not in poll
            and poll.get("capacity_contract_sha256")
            == teardown["capacity_contract_sha256"],
            "Owned poll error or changed contract",
        )
        group = poll["owned_group"]
        require(
            group.get("pgid") == pid
            and group.get("proc_census_complete") is True
            and group.get("proc_read_errors") == []
            and len({m.get("pid") for m in group["members"]}) == len(group["members"]),
            "Owned actual census incomplete/duplicate",
        )
        for member in group["members"]:
            RAW.review_owned_member(member, pid, pid, start)
            require(
                member["pid"] not in known
                or member["starttime_clock_ticks"] == known[member["pid"]],
                "Owned PID reused",
            )
            known[member["pid"]] = member["starttime_clock_ticks"]
        compact = poll.get("independent_leader_PID_identity")
        if compact is not None:
            compact_probe(compact, group, pid, start)
            compact_count += 1
        require(
            poll.get("non_zombie_owned_pids")
            == [m["pid"] for m in group["members"] if m["state"] != "Z"],
            "Owned non-zombie list differs",
        )
        capacity = poll["NUMA_capacity"]
        require(
            capacity.get("minimum_required_bytes") == expected_minimum
            and capacity.get("effective_allowed_nodes") == [0],
            "NUMA observed minimum/placement changed",
        )
        RAW.review_NUMA_capacity_values(capacity, expected_minimum)
        gpu = poll["GPU"]
        require(
            gpu.get("kind") == "actual_readonly_GPU_compute_process_query"
            and gpu.get("returncode") == 0
            and gpu.get("argv")
            == [
                "nvidia-smi",
                "--query-compute-apps=pid,process_name",
                "--format=csv,noheader",
            ]
            and isinstance(gpu.get("processes"), list),
            "Failed/mocked/changed actual GPU query",
        )
    trace_path = reader.path(raw["native_trace"])
    match = re.search(r"-pid(\d+)\.jsonl$", trace_path.name)
    require(
        match is not None
        and any(
            member["pid"] == int(match.group(1))
            for member in polls[0]["owned_group"]["members"]
        ),
        "Exact native worker is outside saved owned server group",
    )
    last = polls[-1]
    require(
        RAW.typed_digest(teardown.get("terminal_observation")) == RAW.typed_digest(last)
        and last.get("phase") == "after_unchanged_original_stop"
        and last["non_zombie_owned_pids"] == []
        and last["GPU"]["processes"] == []
        and not last["GPU"].get("stdout", "").strip()
        and last["NUMA_capacity"].get("status") == "passed_preflight"
        and compact_count >= 1,
        "Actual owned exit/GPUempty/original NUMA terminal not proven",
    )
    return {
        "status": "passed_independent_original043_owned_raw_v1",
        "owned_pid": pid,
        "native_worker_pid": int(match.group(1)),
        "observations": len(polls),
        "compact_probes": compact_count,
        "compact_joined_to_original_full_group_leader": True,
        "raw_fields_reconstructed": False,
        "exact_R_original_NUMA_and_actual_GPU_queries": True,
    }


def recompute_R14_candidates(reader):
    control = reader.json("original_control")
    require(
        control.get("status") == "success"
        and control.get("source_marker") == C.MARKER
        and control.get("source_fingerprint") == C.CORE
        and control.get("request_slots_R") == 14,
        "Original complete source-pinned R14 control required",
    )
    snapshots = {arm: [] for arm in C.ARMS}
    for case in control["cases"]:
        for group in case["groups"]:
            trace = reader.rows(group["large_batch_trace_equivalence"]["trace"])
            inventories = RAW.review_observations(
                trace, arm=case["arm"], R=14, configured=None, calibrated=None
            )
            capacities = [
                row["capacity"] for row in trace if row.get("type") == "capacity"
            ]
            require(
                len(inventories) == len(capacities),
                "Original calibration snapshot count differs",
            )
            snapshots[case["arm"]].extend(capacities)
    require(
        [len(snapshots[arm]) for arm in C.ARMS] == [29, 28, 28],
        "All original85 inventory snapshots must be reopened",
    )
    computed = CAP.derive_candidates(snapshots, R=14)
    original = reader.json("candidate_scan")
    require(
        original.get("kind") == computed["kind"]
        and original.get("R") == 14
        and all(
            RAW.typed_digest(original["arms"][arm])
            == RAW.typed_digest(computed["arms"][arm])
            for arm in C.ARMS
        ),
        "CPU candidate page scan does not match independently reopened actual owner function",
    )
    return computed


def allocation_review(request, *, cpu_fixture=False):
    require(
        request.get("kind") == "source017_physical_cap_allocation_review_request_v1"
        and request.get("R") == 14
        and type(request.get("R")) is int
        and (cpu_fixture or request.get("GPU_model_measurement") is True)
        and (cpu_fixture or request.get("synthetic_CPU_fixture") is not True),
        "Formal R14 actual allocation request required; new-R must use its same-R protocol",
    )
    source = Path(request["source_tree"])
    require(
        cpu_fixture or source.drive.lower() == "d:",
        "Formal restored source must stay on D",
    )
    require(
        RAW.source_fingerprint(source) == C.CORE
        and RAW.benchmark_fingerprint(source) == C.BENCHMARK
        and RAW.decode_json((source / ".mpu-source.json").read_text()) == C.MARKER,
        "Exact source017/core1973/benchmark174 required",
    )
    reader = RAW.RawReader(request, cpu_fixture=cpu_fixture)
    require(
        reader.record("review_tool")["sha256"] == RAW.identity(__file__)["sha256"]
        and reader.record("contract_tool")["sha256"]
        == RAW.identity(CAP.__file__)["sha256"]
        and reader.record("frozen_pressure_runner")["sha256"]
        == C.PINS["source017_named8g_pressure060.py"]
        and reader.record("frozen_raw042")["sha256"]
        == C.PINS["source017_capacity_raw_review042.py"],
        "New review/contract or frozen original tools differ",
    )
    dependencies = {
        "review_tool": Path(__file__),
        "contract_tool": Path(CAP.__file__),
        "frontier_contract_tool": Path(C.__file__),
        "frozen_raw042": Path(RAW.__file__),
        "frozen_report043": Path(RAW.REPORT.__file__),
    }
    for name, path in dependencies.items():
        require(
            reader.record(name)["sha256"] == RAW.identity(path)["sha256"],
            "Loaded independent-review dependency differs: " + name,
        )
    before_dependencies = {
        name: RAW.identity(path) for name, path in dependencies.items()
    }
    C.validate_prerequisite(reader.json("R14_prerequisite"), resolver=reader.path)
    candidates = recompute_R14_candidates(reader)
    plan, terminal, auth = [
        reader.json(name)
        for name in ("allocation_plan", "allocation_terminal", "root_authorization")
    ]
    helper_path = reader.path("allocation_runner")
    spec = importlib.util.spec_from_file_location(
        "strict086_allocation_producer_schema", helper_path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.validate_plan(plan)
    module.authorize(
        True,
        auth,
        plan,
        reader.record("allocation_plan"),
        reader.record("allocation_runner"),
    )
    RAW.same_artifact(reader, plan["helper"], "allocation_runner")
    RAW.same_artifact(reader, plan["candidate_CPU_proof"], "candidate_scan")
    RAW.same_artifact(reader, plan["original_pressure_plan"], "original_pressure_plan")
    RAW.same_artifact(reader, plan["frozen_pressure_runner"], "frozen_pressure_runner")
    original_plan = reader.json("original_pressure_plan")
    require(
        reader.record("allocation_runner")["sha256"]
        == "5965741fb5a1b553b67cef0feabb8eb1ad1051c19e3caa201febe2e59792b389"
        and reader.record("allocation_plan")["sha256"]
        == "d7221c252caacf28ff44ee440cd78a7f549f552079467503243f1dff4ddec779",
        "Only exact final083-v3 independently accepted helper/plan may yield this allocation review",
    )
    RAW.same_artifact(
        reader, plan["original_CPU_parse_receipt"], "original_CPU_parse_receipt"
    )
    require(
        reader.record("original_CPU_parse_receipt")["sha256"]
        == "5eb8fae46d098f846231ebd469354fad99a95fa0d9c731cd0492c4ee7a44bdf1",
        "Original070 CPU preparation/parse receipt changed",
    )
    module.validate_parent_links(
        plan, original_plan, reader.json("original_CPU_parse_receipt")
    )
    require(
        original_plan.get("kind") == "source017_named8GiB_R14_direct_pressure_plan041"
        and original_plan.get("source_marker") == C.MARKER
        and original_plan.get("source_core") == C.CORE
        and original_plan.get("R") == original_plan.get("client_C") == 14
        and original_plan.get("named_total_ceiling_bytes") == C.BUDGET,
        "Original070 source/R/8GiB plan differs",
    )
    RAW.same_artifact(
        reader, original_plan["original_control"]["control"], "original_control"
    )
    require(
        terminal.get("kind") == "source017_budget_allocation_only_R14_execution083"
        and terminal.get("status")
        == "completed_allocation_only_pending_independent_raw_review"
        and terminal.get("failure") is None
        and terminal.get("source_core_after") == C.CORE
        and terminal.get("source_benchmark_after") == C.BENCHMARK
        and terminal.get("benchmark_client_started") is False
        and terminal.get("capacity_result") is False
        and terminal.get("performance_result") is False
        and len(terminal.get("points", [])) == 3,
        "Complete allocation-only terminal/source/no-client scope missing",
    )
    RAW.same_artifact(reader, terminal["plan"], "allocation_plan")
    RAW.same_artifact(reader, terminal["root_authorization"], "root_authorization")
    require(
        reader.record("Graph_observer_identity")["sha256"]
        == "87e5ee5c28ee6e97aa21b5c906c6326cd8dfb9fe4fedc2fd1fb8a0e16a5d3bb3"
        and reader.record("Graph_observer_tool")["sha256"]
        == RAW.TOOLS["Graph_observer_tool"],
        "Exact original031 Graph observer required",
    )
    observer_identity = reader.json("Graph_observer_identity")
    arms = {}
    raw_names = request.get("raw_points")
    require(
        isinstance(raw_names, list)
        and len(raw_names) == 3
        and len(set(raw_names)) == 3,
        "Three separately bound actual raw allocations required",
    )
    require(
        [reader.name(row) for row in terminal["points"]] == raw_names,
        "Original terminal point order differs",
    )
    for raw_name, point in zip(raw_names, plan["points"]):
        raw = reader.json(raw_name)
        arm, cap = point["arm"], point["physical_cap"]
        parent_points = [
            p
            for p in original_plan["points"]
            if p.get("repeat") == 0 and p.get("arm") == arm
        ]
        require(
            len(parent_points) == 1
            and point.get("original070_server_command")
            == parent_points[0]["server_command"],
            "Allocation embedded original command differs from exact original070 arm",
        )
        require(
            point.get("original070_stage_identity")
            == parent_points[0]["stage_identity"],
            "Allocation embedded original stage identity differs from original070",
        )
        require(
            all(
                reader.record(point["stage_identity"])[key]
                == reader.record(point["original070_stage_identity"])[key]
                for key in ("bytes", "sha256")
            ),
            "Fresh allocation stage bytes differ from exact original070 stage",
        )
        expected_command = list(parent_points[0]["server_command"])
        expected_command[expected_command.index("--max-total-tokens") + 1] = str(cap)
        require(
            point["server_command"] == expected_command,
            "Only physical cap can differ from exact original070 server command",
        )
        require(
            raw.get("kind") == "source017_budget_allocation_only_R14_rawpoint083"
            and raw.get("status")
            == "passed_allocation_only_pending_independent_raw_review"
            and raw.get("benchmark_client_started") is False
            and raw.get("capacity_result") is False
            and raw.get("performance_result") is False
            and RAW.typed_digest(raw.get("plan_point")) == RAW.typed_digest(point),
            "Only complete actual allocation-only raw points are eligible",
        )
        RAW.same_artifact(reader, raw["plan_identity"], "allocation_plan")
        require(
            cap == candidates["arms"][arm]["max_total_tokens_cap"]
            and point["calibrated_backend_bytes"]
            == candidates["arms"][arm]["calibrated_backend_bytes"]
            and point["cache_budget_bytes"]
            == candidates["arms"][arm]["configured_cache_budget_bytes"],
            "Actual candidate cap/backend/configuration changed",
        )
        info = reader.json(raw["actual_server_info"])
        configuration = review_configuration(
            info,
            point["server_command"],
            R=14,
            arm=arm,
            cap=cap,
            configured=point["cache_budget_bytes"],
            cohort=False,
        )
        trace = reader.rows(raw["native_trace"])
        startup = review_allocation_startup(trace)
        graph = RAW.review_Graph(
            trace,
            reader.rows(raw["Graph_sidecar"]),
            observer_identity,
            R=14,
            requested_Graph=True,
            decode_sequences=startup["required_Graph_decode_sequences"],
        )
        inventory = CAP.review_actual_allocation_observations(
            trace, R=14, arm=arm, cap=cap, backend=point["calibrated_backend_bytes"]
        )
        prestart = reader.json(raw["prestart"])
        require(
            prestart.get("status") == "passed_fresh_prestart"
            and prestart.get("allowed_nodes") == [0]
            and prestart.get("GPU_query_returncode") == 0
            and not prestart.get("GPU_query_stdout", "").strip(),
            "Original fresh NUMA/GPUempty launch gate missing",
        )
        RAW.review_NUMA_capacity_values(prestart["NUMA0"], 90566688768)
        owned = review_owned(raw, reader, point, R=14)
        require(arm not in arms, "Duplicate actual allocation arm")
        arms[arm] = {
            "max_total_tokens_cap": cap,
            "actual_physical_KV_slots": cap,
            "calibrated_backend_bytes": point["calibrated_backend_bytes"],
            "configured_cache_budget_bytes": point["cache_budget_bytes"],
            "all_observation_cache_backend_total_pass": True,
            "configuration": configuration,
            "startup": startup,
            "actual_Graph": graph,
            "inventory": inventory,
            "owned_teardown": owned,
            "raw_point": reader.record(raw_name),
        }
    require(set(arms) == set(C.ARMS), "All three actual fresh allocation arms required")
    reader.unchanged()
    require(
        all(
            RAW.identity(path) == before_dependencies[name]
            for name, path in dependencies.items()
        ),
        "Independent-review dependencies changed during raw replay",
    )
    require(
        RAW.source_fingerprint(source) == C.CORE
        and RAW.benchmark_fingerprint(source) == C.BENCHMARK,
        "Source changed during raw allocation review",
    )
    origins = [
        {
            "origin_path": row["origin_path"],
            "bytes": row["bytes"],
            "sha256": row["sha256"],
        }
        for row in request["artifact_bindings"]
    ]
    return {
        "kind": (
            "source017_physical_cap_allocation_CPU_fixture_review_v1"
            if cpu_fixture
            else "source017_same_R_physical_cap_allocation_strict_review_v1"
        ),
        "status": "passed",
        "GPU_model_measurement": not cpu_fixture,
        "synthetic_CPU_fixture": cpu_fixture,
        "R": 14,
        "source_marker": C.MARKER,
        "source_core": C.CORE,
        "source_benchmark": C.BENCHMARK,
        "arms": arms,
        "all3_fresh_Graph_allocation_health": True,
        "original_NUMA_and_owned_teardown_independently_replayed": True,
        "candidate_scan_independently_recomputed_from85_original_snapshots": True,
        "origin_artifacts": origins,
        "artifact_identities": list(reader.records.values()),
        "capacity_result": False,
        "performance_result": False,
        "full512_correctness_result": False,
        "raw_or_source_modified": False,
        "scope": "Actual per-arm init/default warmup/health idle allocation under unchanged8GiB only. Frozen caps authorize a fresh hash-bound ninepoint pressure plan; all pressure snapshots still require complete512 numerical/Graph/budget/owned review. No active peak, total-HBM, MPU or throughput result.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocation-request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = allocation_review(C.read(args.allocation_request))
    C.write_new(args.output, result)
    print(
        json.dumps(
            {
                "review": C.identity(args.output),
                "status": result["status"],
                "GPU_started": False,
                "capacity_result": False,
                "performance_result": False,
            }
        )
    )


if __name__ == "__main__":
    main()
