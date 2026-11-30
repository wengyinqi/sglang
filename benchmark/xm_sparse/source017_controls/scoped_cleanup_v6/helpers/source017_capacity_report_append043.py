"""V2 append-only ingestion of independently reviewed calibrated capacity.

This is an append-only report interface, not a GPU experiment or a substitute
for the upstream strict raw review. A planned/partial/failed point is refused.
The original024 interface and evidence remain unchanged. V2 keeps configured
cache budget, original measured backend calibration, each observed inventory
and observed headroom separate; no snapshot budget is relabeled as configured.
The original baseline full-O512 reference validates the measured point's own
mixed-B trajectory; this interface does not demand a separate control for B.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COMMIT = "3ca21f0089b30e13b254491f2b086f073ad11f10"
ARCHIVE = "0398ab41b5220aa08fc083a3668541483bd967638270cea31e06cd45a9368e84"
CORE = "d763476a8bc735c8197a9c0208a49493e0c4a66eb9c34974b46ccd5615fcade0"
BASE_SHA = "908c278c41704c9e7c7bf4650b9d5a78801f2ce34e72e8d8f1df9c691c76790a"
ARMS = ("baseline", "fused", "combined")
BUDGET = 8 * 2**30
GATES = (
    "full_inputs_saved_before_HTTP",
    "all_requests_completed",
    "full512_tokens_and_logprobs",
    "original_baseline_reference",
    "full_native_sequence_and_request_ordinal",
    "actual_Graph_sidecar_join",
    "measured_alias_deduplicated_budget_ledger",
    "actual_server_layout_R",
    "complete_singleton_HTTP_streams",
    "same_source_and_workload",
    "original_native_output_details_binding",
    "owned_PGID_teardown_original_RAM_gate",
    "original_control_calibration_all_raw",
)
ROLES = (
    "before_HTTP_inputs",
    "native_trace",
    "actual_Graph_sidecar",
    "full_HTTP_streams",
    "original_baseline_full512_reference",
    "budget_inventory",
    "actual_server_info",
    "native_manifest",
    "independent_review_tool",
)


def require(value, message):
    if not value:
        raise ValueError(message)


def integer(value, message, minimum=0):
    require(type(value) is int and value >= minimum, message)
    return value


def number(value, message, minimum=0):
    require(
        type(value) in (int, float) and math.isfinite(value) and value >= minimum,
        message,
    )
    return value


def identity(path):
    path = Path(path).resolve(strict=True)
    data = path.read_bytes()
    return {
        "path": str(path),
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def bound_artifact(value):
    require(isinstance(value, dict), "Missing bound artifact identity")
    path = Path(value.get("path", ""))
    require(
        path.is_absolute() and path.drive.lower() == "d:",
        "Restored evidence must be on D:",
    )
    require(
        identity(path) == {key: value.get(key) for key in ("path", "bytes", "sha256")},
        "Artifact size/hash changed",
    )
    return value


def source(value):
    require(
        value
        == {
            "commit": COMMIT,
            "archive_sha256": ARCHIVE,
            "core_files": 1973,
            "core_sha256": CORE,
        },
        "Frozen source017 identity changed",
    )


def validate_review(path):
    value = read(path)
    require(
        value.get("kind") == "source017_capacity_strict_raw_review_v2",
        "Use independent strict capacity raw review, not a plan/control summary",
    )
    require(
        value.get("status") == "passed"
        and value.get("all_required_gates_passed") is True,
        "Only complete strict-pass point can enter the report",
    )
    require(
        value.get("GPU_model_measurement") is True
        and value.get("raw_modified") is False,
        "No planned/CPU-only/rewritten evidence may enter measured results",
    )
    require(
        value.get("synthetic_CPU_fixture") is not True,
        "Synthetic CPU fixture cannot enter formal measured report",
    )
    require(
        isinstance(value.get("reviewer"), str) and value["reviewer"],
        "Missing independent reviewer",
    )
    source(value.get("source"))
    gates = value.get("gates")
    require(
        isinstance(gates, dict)
        and set(gates) == set(GATES)
        and all(gates[key] is True for key in GATES),
        "Incomplete required raw/Graph/LP/budget gates",
    )
    artifacts = value.get("artifact_identities")
    require(isinstance(artifacts, list), "Missing raw/reference/inventory bindings")
    require(
        {row.get("role") for row in artifacts} == set(ROLES),
        "Incomplete or unknown artifact roles",
    )
    for artifact in artifacts:
        bound_artifact(artifact)

    point = value.get("point", {})
    arm = point.get("arm")
    require(
        arm in ARMS, "Current capacity campaign contains baseline/fused/combined only"
    )
    R = integer(point.get("request_slots_R"), "Missing actual allocated R", 14)
    require(
        R <= 18 and point.get("quest_rows_R") == R, "Request/Quest layout R mismatch"
    )
    C = integer(point.get("client_concurrency_C"), "Missing client concurrency C", 1)
    require(C == R, "This finite single-burst protocol requires C=R")
    require(
        point.get("load_protocol") == "finite_single_burst_first_R_16K_O512",
        "Do not relabel a finite burst as sustained-arrival QPS",
    )
    require(
        point.get("requests_submitted") == point.get("requests_completed") == C,
        "Incomplete C-request pressure case",
    )
    integer(point.get("repeat"), "Missing repeat identifier")
    require(
        isinstance(point.get("case_id"), str) and point["case_id"],
        "Missing unique native case ID",
    )
    require(
        point.get("input_tokens") == 16384 and point.get("output_tokens") == 512,
        "Use actual16K/O512, not the O128 precursor",
    )
    require(
        point.get("context_tokens") == 16898
        and point.get("metadata_context_tokens") == 16902
        and point.get("summary_pages_P") == 265,
        "O512 layout/context/P changed",
    )
    require(
        point.get("NoPD") is True and point.get("cohort_barrier") is False,
        "Capacity pressure is NoPD/cohortOFF",
    )
    require(
        point.get("backing") == "cpu_pinned_DDR" and point.get("backing_ratio") == 8,
        "CPU DDR ratio8 scope required",
    )
    require(
        point.get("hot_tokens") == 4096
        and point.get("topK_tokens") == 2048
        and point.get("seed") == 1729,
        "Frozen attention/seed settings changed",
    )
    require(
        type(point.get("requested_Graph")) is bool,
        "Record requested Graph separately from actual outcomes",
    )
    integer(
        point.get("physical_KV_slots"), "Missing measured resolved physical KV slots", 1
    )
    require(
        isinstance(point.get("workload_input_sha256"), str)
        and len(point["workload_input_sha256"]) == 64,
        "Missing full actual input-set identity",
    )

    reference = value.get("numeric_reference", {})
    require(
        reference.get("status") == "passed"
        and reference.get("reference_arm") == "original_FlashInfer_baseline",
        "Original FI baseline full512 reference required",
    )
    require(
        reference.get("reference_source_commit") == COMMIT
        and reference.get("reference_request_slots_R") == R
        and reference.get("same_R_layout") is True,
        "Reference does not cover this actual R layout",
    )
    require(
        reference.get("full_output_tokens_verified") == 512
        and reference.get("full_actual_inputs_equal") is True
        and reference.get("exact_greedy_token_match") is True,
        "Full512 input/ID/LP reference missing",
    )
    atol = number(reference.get("logprob_atol"), "Nonfinite/bool LP tolerance")
    require(atol <= 0.02, "Do not relax the original .02 selected-token LP gate")
    error = number(
        reference.get("max_abs_logprob_error"), "Missing finite full512 LP error"
    )
    require(error <= atol, "Selected-token LP reference failed")
    require(
        reference.get("validated_pressure_trajectory") is True
        and reference.get("per_B_control_required") is False,
        "Reference must cover this measured mixed-B trajectory, without an invented per-B proof",
    )
    require(
        reference.get("full_large_HBM_model_proof") is False,
        "CPU reference is not a large full-HBM proof",
    )
    ref_hash = reference.get("reference_artifact_sha256")
    require(
        ref_hash
        in {
            row["sha256"]
            for row in artifacts
            if row["role"] == "original_baseline_full512_reference"
        },
        "Numeric reference artifact is not bound",
    )

    trajectory = value.get("trajectory", {})
    forwards = integer(
        trajectory.get("decode_forward_count"),
        "Missing actual complete decode forwards",
        1,
    )
    occurrences = integer(
        trajectory.get("decode_request_occurrences"),
        "Missing request/ordinal occurrences",
        1,
    )
    require(
        occurrences == C * 511,
        "Full512 requires all C*511 sparse decode request ordinals",
    )
    histogram = trajectory.get("actual_batch_histogram")
    require(
        isinstance(histogram, dict) and histogram,
        "Actual B is measured from complete trace, not C/R",
    )
    parsed = {}
    for key, count in histogram.items():
        require(
            type(key) is str and key.isdigit() and str(int(key)) == key,
            "Invalid actual-B histogram key",
        )
        batch = int(key)
        require(1 <= batch <= min(R, C), "Actual B exceeds allocated R/submitted C")
        parsed[batch] = integer(count, "Invalid actual-B count", 1)
    require(
        sum(parsed.values()) == forwards
        and sum(B * count for B, count in parsed.items()) == occurrences,
        "Incomplete or fabricated actual-B trajectory",
    )
    outcomes = trajectory.get("actual_Graph_outcomes")
    require(
        isinstance(outcomes, list) and outcomes,
        "Configured Graph flag is not an actual forward outcome",
    )
    joined = {}
    graph_count = 0
    signatures = set()
    for outcome in outcomes:
        B, flag, graph_B = (
            outcome.get("actual_B"),
            outcome.get("can_run_graph"),
            outcome.get("cuda_graph_batch"),
        )
        require(
            type(B) is int and B in parsed and type(flag) is bool,
            "Missing joined actual B/ModelRunner Graph flag",
        )
        require(
            (type(graph_B) is int and B <= graph_B <= R) if flag else graph_B is None,
            "Invalid actual replay Graph shape",
        )
        signature = (B, flag, graph_B)
        require(signature not in signatures, "Duplicate Graph distribution group")
        signatures.add(signature)
        count = integer(outcome.get("forwards"), "Missing Graph outcome count", 1)
        joined[B] = joined.get(B, 0) + count
        graph_count += count if flag else 0
    require(
        joined == parsed, "Actual Graph outcomes do not cover every decoded B forward"
    )
    require(
        point["requested_Graph"] or graph_count == 0,
        "An eager-requested point unexpectedly ran Graph",
    )

    ledger = value.get("budget_ledger", {})
    require(
        ledger.get("status") == "passed"
        and ledger.get("scope")
        == "calibrated_configured_cache_and_per_observation_unique_named_backend",
        "Use measured named cache+backend, not total HBM or forecast",
    )
    require(
        ledger.get("target_bytes") == BUDGET
        and ledger.get("aliases_deduplicated") is True,
        "Same8GiB and alias-dedup ledger required",
    )
    groups = ledger.get("allocation_groups")
    require(
        isinstance(groups, list) and groups, "Missing measured allocation-group ledger"
    )
    seen, totals = set(), {"cache": 0, "backend": 0}
    for group in groups:
        group_id, category = group.get("allocation_group"), group.get("category")
        require(
            type(group_id) in (str, int)
            and not isinstance(group_id, bool)
            and group_id not in seen,
            "Alias allocation group counted more than once",
        )
        require(category in totals, "Unknown measured cache/backend category")
        seen.add(group_id)
        totals[category] += integer(
            group.get("bytes"), "Missing actual allocation bytes", 1
        )
    require(
        totals["cache"] == ledger.get("measured_cache_bytes")
        and totals["backend"] == ledger.get("measured_unique_backend_bytes"),
        "Named allocation totals do not match measured ledger",
    )
    calibrated = integer(
        ledger.get("calibrated_backend_max_bytes"),
        "Missing actual original-control backend calibration",
    )
    require(calibrated < BUDGET, "Measured backend exhausts common budget")
    configured = integer(
        ledger.get("configured_cache_budget_bytes"),
        "Missing configured cache budget",
        1,
    )
    require(
        configured == BUDGET - calibrated,
        "Configured cache budget differs from original backend calibration",
    )
    require(
        point.get("configured_cache_budget_bytes") == configured,
        "Point/ledger configured cache budget differs",
    )
    allocator_budget = ledger.get("allocator_budget_observation")
    require(
        isinstance(allocator_budget, dict),
        "Missing actual allocator budget observation boundary",
    )
    require(
        allocator_budget.get("actual_server_config_matches_command_and_calibration")
        is True,
        "Actual server/command/calibration cache budgets differ",
    )
    if allocator_budget.get("status") == "observed_control_plane_value":
        require(
            type(allocator_budget.get("bytes")) is int
            and allocator_budget["bytes"] == configured,
            "Observed allocator budget differs from command config",
        )
    else:
        require(
            allocator_budget.get("status") == "not_exposed_in_frozen_source"
            and allocator_budget.get("bytes") is None
            and allocator_budget.get("runtime_resolved_budget_proven") is False,
            "Do not invent unavailable resolved allocator budget bytes",
        )
    require(
        ledger.get("original_control_calibration_independently_recomputed") is True,
        "Producer calibration pass is not independent raw observation review",
    )
    calibration_artifacts = ledger.get("calibration_trace_sha256s")
    bound_budget = {
        row["sha256"] for row in artifacts if row["role"] == "budget_inventory"
    }
    require(
        isinstance(calibration_artifacts, list)
        and calibration_artifacts
        and len(set(calibration_artifacts)) == len(calibration_artifacts)
        and set(calibration_artifacts) <= bound_budget,
        "Original-control calibration raw trace identities are not bound",
    )
    require(
        totals["cache"] <= configured
        and totals["backend"] <= calibrated
        and sum(totals.values()) <= BUDGET,
        "Observed cache/backend exceeds configured/calibrated/common limits",
    )
    require(
        ledger.get("selected_observation_total_bytes") == sum(totals.values())
        and ledger.get("selected_observation_headroom_bytes")
        == BUDGET - sum(totals.values()),
        "Selected actual observation/headroom arithmetic mismatch",
    )
    observations = ledger.get("observations")
    require(
        isinstance(observations, list) and observations,
        "Missing each actual pressure inventory observation",
    )
    observed_indices = set()
    observed_max = 0
    for observed in observations:
        index = integer(
            observed.get("observation_index"), "Invalid observed inventory index"
        )
        require(index not in observed_indices, "Repeated inventory observation")
        observed_indices.add(index)
        integer(
            observed.get("after_sequence"),
            "Missing actual idle observation boundary",
            -1,
        )
        owner_groups = observed.get("allocation_groups")
        require(
            isinstance(owner_groups, list) and owner_groups,
            "Missing actual observed allocation groups",
        )
        owner_ids, actual = set(), {"cache": 0, "backend": 0}
        for owner in owner_groups:
            group_id, category = owner.get("allocation_group"), owner.get("category")
            require(
                type(group_id) in (str, int)
                and not isinstance(group_id, bool)
                and group_id not in owner_ids
                and category in actual,
                "Invalid/duplicate observation allocation group",
            )
            owner_ids.add(group_id)
            actual[category] += integer(
                owner.get("bytes"), "Invalid actual owner bytes", 1
            )
        require(
            actual["cache"] == observed.get("measured_cache_bytes")
            and actual["backend"] == observed.get("measured_unique_backend_bytes"),
            "Observed inventory owner totals differ",
        )
        total = sum(actual.values())
        require(
            actual["cache"] <= configured
            and actual["backend"] <= calibrated
            and total <= BUDGET,
            "Pressure observation exceeded configured/calibrated/common limits; new calibration cannot rewrite this attempt",
        )
        require(
            observed.get("measured_total_bytes") == total
            and observed.get("observed_headroom_bytes") == BUDGET - total,
            "Observed headroom is not actual same-observation arithmetic",
        )
        require(
            arm == "baseline" or observed.get("fused_plan_counted_once") is True,
            "Plan alias must be counted once at every observation",
        )
        observed_max = max(observed_max, total)
    require(
        [row["observation_index"] for row in observations]
        == list(range(len(observations))),
        "Missing/reordered inventory observation",
    )
    require(
        type(ledger.get("selected_observation_index")) is int
        and ledger.get("selected_observation_index") in observed_indices
        and ledger.get("selected_observation_total_bytes") == observed_max,
        "Selected inventory is not an actual maximum total observation",
    )
    selected = observations[ledger["selected_observation_index"]]
    require(
        selected["allocation_groups"] == groups,
        "Top-level owner groups do not come from selected actual observation",
    )
    unknown = ledger.get("unobserved_memory")
    require(
        isinstance(unknown, dict)
        and set(unknown)
        == {
            "active_prefill_peak",
            "stable_decode_peak",
            "weights",
            "private_Graph_pools",
            "temporary_workspace_peak",
            "NVML_peak",
        }
        and all(value is None for value in unknown.values()),
        "Unobserved phase/total memory must remain unknown",
    )
    require(
        arm == "baseline" or ledger.get("fused_plan_counted_once") is True,
        "Fused plan must be counted once across aliases",
    )

    metrics = value.get("complete_HTTP", {})
    require(
        metrics.get("strict_singleton_intervals") == C * 511
        and metrics.get("output_tokens_completed") == C * 512,
        "Partial/coalesced HTTP cannot enter strict full-request metrics",
    )
    require(
        metrics.get("scope")
        == "complete_NoPD_cohortOFF_requests_including_prefill_admission_completion",
        "Do not relabel complete HTTP throughput as decode-only",
    )
    for key in (
        "mean_TBT_ms",
        "request_TPOT_ms",
        "mean_TTFT_ms",
        "complete_output_tokens_per_second",
        "case_p99_TBT_ms",
    ):
        number(metrics.get(key), "Missing/nonfinite complete HTTP " + key, 1e-15)
    require(
        metrics.get("p99_scope") == "one_case_all_C_singleton_intervals",
        "Do not pool independent cases or average request P99 without declaring it",
    )
    require(
        metrics.get("request_TPOT_label") == "HTTP-close TPOT"
        and metrics.get("clock_scope")
        == "raw_HTTP_POST_start_frame_receipt_HTTP_close_monotonic_ns",
        "Preserve independent HTTP-close TPOT and monotonic clock scope",
    )
    return {
        "strict_review": identity(path),
        "point": point,
        "trajectory": trajectory,
        "numeric_reference": reference,
        "budget_ledger": ledger,
        "complete_HTTP": metrics,
        "native_original_metrics": value.get("native_original_metrics"),
        "actual_Graph_label": (
            "all_Graph"
            if graph_count == forwards
            else ("all_eager" if graph_count == 0 else "mixed_Graph_eager")
        ),
        "scope": "Measured point only; B is its complete trace distribution, C/R are independent; original CPU baseline validates full512 actual trajectory, not a large-HBM or per-B control",
    }


def write_new(path, value):
    path = Path(path)
    require(
        path.is_absolute() and path.drive.lower() == "d:",
        "Report output must stay on D:",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def template(base):
    require(
        identity(base)["sha256"] == BASE_SHA, "Sealed ready022 base assembly changed"
    )
    return {
        "kind": "source017_capacity_append_only_report_manifest_v2",
        "schema_version": 2,
        "schema_changes_from_024": "Configured cache budget is8GiB minus original measured backend calibration; each observed pressure cache/backend/total/headroom is separate. Unexposed allocator resolved bytes and active-phase/total-memory peaks remain unknown.",
        "status": "pending_GPU_strict_results",
        "base_assembly": identity(base),
        "source": {
            "commit": COMMIT,
            "archive_sha256": ARCHIVE,
            "core_files": 1973,
            "core_sha256": CORE,
        },
        "accepted_points": [],
        "new_GPU_execution": False,
        "required_input_kind": "source017_capacity_strict_raw_review_v2",
        "required_raw_gates": list(GATES),
        "required_artifact_roles": list(ROLES),
        "pending_results": {
            "R_C_actual_B": None,
            "full512_numeric_reference": None,
            "same8GiB_measured_ledger": None,
            "latency_and_throughput": None,
        },
        "claims": {
            "capacity_benefit_established": False,
            "maximum_concurrency_established": False,
            "MPU_fabric_validated": False,
            "full_large_HBM_model_proof": False,
        },
        "scope": "Qwen Quest min/max summary adaptation on H800/CPU DDR. Current capacity arm set baseline/fused/combined;finite one-burst first-R16K/O512,R14..18,C=R by protocol,NoPD/cohortOFF; actual B observed independently. No measured data or empty plots are created by this template. No sustained-arrival QPS or hardware maximum concurrency is inferred.",
        "metric_contract": {
            "primary": "Independent raw HTTP monotonic mean/P99 singleton TBT, TTFT, HTTP-close TPOT and completeNoPD output throughput",
            "native": "Unchanged native perf_counter JSONL metrics separately sourced; not declared equal to HTTP-close metrics",
            "repeat_unit": "One case is C*511 intervals; three paired cases per arm are the independent repeats, not individual gaps",
            "decode_proxy": "Only measured pressure-RID prefill CUDA time is subtracted; queue/admission/host/tail effects remain",
            "pressure_streaming": "All three pressure arms explicitly use return_logprob=True and full cumulative SSE. Their HTTP metrics compare only within this identical numeric pressure configuration; do not merge them with the prior B4 text-only timing curve or label them pure GPU decode.",
        },
        "attribution_limits": {
            "fusion_memory": "The observed HBM saving in this implementation primarily replaces the 384MiB FlashInfer backend workspace. It is not Quest metadata storage and is not a universal inherent benefit of fused retrieval/attention.",
            "summary_adaptation": "Qwen uses 64-token page min/max summaries, substantially smaller than the paper's trained K-index. Capacity results are within an artificial common 8GiB registered cache+backend ceiling, not maximum concurrency of the full H800 card.",
            "prior_B4_prefetch": "The previously reported +6.28% B4 prefetch result is relative to on-demand summary loading, not the resident-summary baseline. Preserve all absolute values and original timing scopes.",
        },
    }


def build(base, reviews, previous=None):
    result = template(base)
    if previous:
        old = read(previous)
        require(
            old.get("kind") == result["kind"]
            and old.get("base_assembly") == result["base_assembly"],
            "Previous append lineage differs",
        )
        old_paths = []
        for point in old.get("accepted_points", []):
            bound_artifact(point["strict_review"])
            old_paths.append(point["strict_review"]["path"])
        result["accepted_points"] = [validate_review(path) for path in old_paths]
        result["previous_manifest"] = identity(previous)
    result["accepted_points"] += [validate_review(path) for path in reviews]
    keys = [
        (
            item["point"]["arm"],
            item["point"]["request_slots_R"],
            item["point"]["client_concurrency_C"],
            item["point"]["repeat"],
        )
        for item in result["accepted_points"]
    ]
    require(
        len(keys) == len(set(keys)),
        "Duplicate arm/R/C/repeat point would double count results",
    )
    require(
        result["accepted_points"],
        "No strict-pass measured point; use --template for preparation",
    )
    result["status"] = "accepted_scoped_capacity_points_frontier_not_inferred"
    result["pending_results"] = None
    result["review_gate_scope"] = (
        "Only consume independently passed complete raw reviews; this report interface is not a new model acceptance or a GPU launcher"
    )
    result["interface_tool"] = identity(Path(__file__))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--base-spec",
        type=Path,
        default=ROOT / "report-assembly-source017-current-ready022.json",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--template", action="store_true")
    parser.add_argument("--review", type=Path, action="append", default=[])
    parser.add_argument("--previous-manifest", type=Path)
    args = parser.parse_args(argv)
    require(
        not args.template or (not args.review and args.previous_manifest is None),
        "Template cannot contain measured points",
    )
    result = (
        template(args.base_spec)
        if args.template
        else build(args.base_spec, args.review, args.previous_manifest)
    )
    write_new(args.output, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "manifest": identity(args.output),
                "accepted_points": len(result["accepted_points"]),
                "GPU_execution": False,
                "sealed_base_modified": False,
            }
        )
    )


if __name__ == "__main__":
    main()
