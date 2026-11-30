"""Independent controlled R14/samecap79104/GraphB14 replay, never GPU execution.

The complete HTTP metrics include cohort holding. A separately named stable
window excludes only each request's first y0->y1 interval. Neither is a pure
kernel or true decode-only measurement. Dynamic NoPD/capacity acceptance is0.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import pressure_native_output_binding134 as NATIVE
import pressure_stream_sampling135 as STREAM
import pressure_native_sampling_entry136 as ENTRY
import source017_capacity_raw_review042 as RAW
import source017_frontier_contract072 as C
import source017_physical_cap_contract082 as CAP
import source017_physical_cap_raw_review086 as ALLOCATION
import source017_sampling_api112 as API
import source017_samecap_barrier152_independent184 as STAGING
import source017_controlled_samecap_contract191 as PRODUCER

REQUEST_KIND = "source017_controlled_cohort_samecap_physical_cap_pressure_review_request_v3"
REVIEW_KIND = "source017_controlled_cohort_samecap_physical_cap_pressure_strict_review_v3"
MANIFEST_KIND = "source017_controlled_cohort_samecap_physical_cap_pressure_append_manifest_v3"
PLAN_KIND = "source017_samecap_controlled_cohort_R14_plan_v1"
RAW_KIND = "source017_samecap_controlled_cohort_R14_raw_point_v1"
EXECUTION_KIND = "source017_samecap_controlled_cohort_R14_execution_v1"
RAW_STATUS = "passed_controlled_samecap_cohort_point_pending_independent_review"
EXPERIMENT_SCOPE = "controlled_fixed_cohort_samecap"
CAP_TOKENS, R = 79104, 14
ORDER = [(repeat, arm) for repeat, arms in enumerate(C.ORDERS) for arm in arms]
REFERENCE184_SHA = "511f66b07ccd15be95a217d7fa9b46e17a893d6de7cc0e7ae87d51c23540f1e9"
METADATA_FREEZE_SHA = "62fc98bdef418c362e2fdbf7ad869a28f1dbfe952709e1689f8595f25ffc1d99"
METADATA_CPU_SHA = "681bd33bd6e6ec4f62704ea7307d878b49b6352cf9c91a47b02d4f5a341f691d"
DEPENDENCIES = {
    "controlled_cohort_review_tool": Path(__file__), "native_metadata_binding_tool": Path(NATIVE.__file__),
    "sampling_capture_tool": Path(STREAM.__file__), "sampling_entrypoint_tool": Path(ENTRY.__file__),
    "sampling_API_tool": Path(API.__file__), "frontier_contract_tool": Path(C.__file__),
    "physical_cap_contract_tool": Path(CAP.__file__), "allocation_review_tool": Path(ALLOCATION.__file__),
    "frozen_raw042": Path(RAW.__file__), "frozen_report043": Path(RAW.REPORT.__file__),
    "independent_staging_replay184_tool": Path(STAGING.__file__),
    "controlled_cohort_contract": Path(PRODUCER.__file__),
}
REFERENCE_KEYS = {
    "independent_review": "samecap_independent184", "raw_point": "samecap_reference_rawpoint",
    "capture": "samecap_reference_capture", "before_HTTP": "samecap_reference_before_HTTP",
    "native_trace": "samecap_reference_trace", "Graph_sidecar": "samecap_reference_Graph",
    "staging_sidecar": "samecap_reference_staging", "native_output": "samecap_reference_native_output",
    "native_configuration": "samecap_reference_config", "server_info": "samecap_reference_server_info",
}
REQUIRED = {
    *DEPENDENCIES, *RAW.TOOLS, *REFERENCE_KEYS.values(),
    "raw_point", "plan", "execution_terminal", "root_authorization", "allocation_review", "R14_prerequisite",
    "input_dataset", "old_reference", "samecap_reference", "stage", "server_info", "prestart", "client_terminal",
    "numeric_capture", "native_output", "native_trace", "Graph_sidecar", "staging_sidecar", "before_HTTP",
    "numeric_external_config", "actual_stream_mode", "Graph_observer_identity", "staging_observer_identity",
    "staging_observer_tool", "owned_startproof", "owned_teardown", "owned_teardown_observations",
    "native_metadata_freeze", "native_metadata_Linux_CPU_custody", "sampling_freeze", "sampling_Linux_CPU_custody",
    "plan_sampling_API_probe", "client_sampling_API_probe", "model_config", "model_config_copy",
    "controlled_cohort_runner", "controlled_cohort_contract", "controlled_cohort_CPU_freeze", "controlled_cohort_Linux_CPU_custody",
    "old_reference_original_round", "old_reference_before_HTTP", "old_reference_response_binding",
}


def require(value, message):
    if not value:
        raise ValueError(message)


def finite(value, label, minimum=0):
    require(type(value) in (int, float) and math.isfinite(value) and value >= minimum, "Invalid finite " + label)
    return value


def evidence_path(value):
    path = Path(value)
    require(path.is_absolute() and (path.drive.lower() == "d:" or not path.drive and str(path).startswith("/")), "Evidence must use an absolute D or Linux path")
    return path


class RawReader(RAW.RawReader):
    """Portable explicit origin custody; the original042 reader is unchanged."""
    def __init__(self, request):
        self.records, self.aliases, self.raw, self.cpu_fixture = {}, {}, {}, False
        bindings = request.get("artifact_bindings")
        require(isinstance(bindings, list) and bindings, "Missing explicit artifact custody")
        for row in bindings:
            require(isinstance(row, dict) and isinstance(row.get("name"), str) and row["name"] and row["name"] not in self.records, "Invalid/duplicate logical artifact")
            path = evidence_path(row.get("path", ""))
            actual = RAW.identity(path)
            require(type(row.get("bytes")) is int and all(actual[key] == row.get(key) for key in ("path", "bytes", "sha256")) and row.get("role") in RAW.REPORT.ROLES, "Artifact bytes/SHA/role differs")
            self.records[row["name"]] = {**actual, "role": row["role"]}
            self.raw[row["name"]] = path.read_bytes()
            for alias in (row["name"], row.get("origin_path"), str(path), *row.get("origin_aliases", [])):
                require(isinstance(alias, str) and alias, "Missing explicit origin alias")
                previous = self.aliases.get(alias)
                require(previous is None or all(self.records[previous][key] == actual[key] for key in ("path", "bytes", "sha256")), "Ambiguous canonical artifact origin")
                self.aliases[alias] = row["name"]


def stable_decode_HTTP(checked):
    require(isinstance(checked, list) and len(checked) == R, "Exactly14 complete requests required for stable decode window")
    require(all(isinstance(row, dict) and isinstance(row.get("request_id"), str) and row["request_id"] for row in checked), "Missing stable-window RID")
    require(len({row.get("request_id") for row in checked}) == R, "Repeated stable-window RID")
    pooled, boundary = [], []
    for row in checked:
        gaps = row.get("strict_HTTP_TBT_ms")
        require(isinstance(gaps, list) and len(gaps) == 511, "Missing original511 singleton intervals")
        for value in gaps:
            finite(value, "original singleton HTTP interval")
        boundary.append(gaps[0])
        pooled.extend(gaps[1:])
    require(len(pooled) == R * 510, "Stable510-per-request window is incomplete")
    return {
        "scope": "finite_controlled_HTTP_window_excluding_only_each_request_first_y0_to_y1_interval",
        "strict_singleton_intervals": R * 510, "intervals_per_request": 510,
        "mean_TBT_ms": sum(pooled) / len(pooled), "case_p99_TBT_ms": RAW.percentile(pooled, 0.99),
        "first_boundary_mean_ms": sum(boundary) / R, "first_boundary_max_ms": max(boundary),
        "first_boundary_intervals": R,
        "definitions": {
            "stable_window": "Original raw receipt gaps[1:], zero-based output positions1->2 through510->511; y0 is final prefill output and y1 is first decode output.",
            "p99": "RAW.percentile linear interpolation on all14x510 intervals within this case; no pooling across repeats.",
            "first_boundary": "Original gap[0] y0->y1 retained separately; can include cohort prefill/staging holding.",
        },
        "pure_kernel_latency": False, "true_decode_only_measurement": False,
    }


def validate_request(request):
    require(set(request) == {"kind", "GPU_model_measurement", "synthetic_CPU_fixture", "R", "source_tree", "artifact_bindings"}, "Unexpected controlled review request fields")
    require(request["kind"] == REQUEST_KIND and request["GPU_model_measurement"] is True and request["synthetic_CPU_fixture"] is False and type(request["R"]) is int and request["R"] == R, "Only actual controlled R14 evidence can enter140")
    evidence_path(request["source_tree"])
    require(isinstance(request["artifact_bindings"], list), "Explicit binding list required")
    names = [row.get("name") for row in request["artifact_bindings"]]
    require(len(names) == len(set(names)) and REQUIRED <= set(names), "Missing/duplicate explicit controlled raw bindings")


def check_source(source):
    require(RAW.source_fingerprint(source) == C.CORE and RAW.benchmark_fingerprint(source) == C.BENCHMARK and RAW.decode_json((source / ".mpu-source.json").read_text(encoding="utf-8")) == C.MARKER, "Complete unchanged source017 required")


def validate_controlled_point(point):
    require(point.get("arm") in C.ARMS and type(point.get("repeat")) is int and (point["repeat"], point["arm"]) in ORDER, "Unknown controlled repeat/arm")
    require(point.get("R") == point.get("client_C") == R and type(point.get("R")) is type(point.get("client_C")) is int and point.get("phase") == "pressure" and point.get("cohort_barrier") is True and type(point.get("cohort_timeout_seconds")) is float and point.get("cohort_timeout_seconds") == 30.0 and point.get("requested_Graph") is True and type(point.get("max_total_tokens_cap")) is int and point.get("max_total_tokens_cap") == CAP_TOKENS, "Controlled samecap/B14/barrier/Graph scope changed")
    backend = point.get("calibrated_backend_bytes")
    require(type(backend) is int and 0 <= backend < C.BUDGET and point.get("cache_budget_bytes") == C.BUDGET - backend, "Controlled cache plus same-R backend budget differs")
    PRODUCER.validate_commands(point)
    return point


def review_producer_CPU(reader, plan):
    deps = plan["controlled_cohort_dependencies"]
    for key, logical in (("freeze", "controlled_cohort_CPU_freeze"), ("Linux_CPU", "controlled_cohort_Linux_CPU_custody")):
        RAW.same_artifact(reader, deps[key], logical)
    freeze, cpu = reader.json("controlled_cohort_CPU_freeze"), reader.json("controlled_cohort_Linux_CPU_custody")
    require(cpu.get("status") == "passed_CPU_only" and cpu.get("GPU_execution") is False and cpu.get("model_execution") is False and cpu.get("container_exitcode") == 0 and cpu.get("container_removed") is True and cpu.get("source_before") == cpu.get("source_after") and cpu.get("test_methods") == freeze.get("expected_test_methods") and cpu.get("test_names") == freeze.get("expected_test_names"), "Actual new190/191 CPU freeze/custody incomplete")
    require(freeze.get("kind") == "source017_controlled_samecap_campaign_CPU_freeze196_v1" and freeze.get("GPU_execution") is False and freeze.get("model_execution") is False and cpu.get("kind") == "source017_controlled_samecap_actual_Linux_CPU198_v1", "Wrong producer CPU namespace")
    RAW.same_artifact(reader, cpu["expected_freeze"], "controlled_cohort_CPU_freeze")
    require(isinstance(freeze.get("files"), dict) and freeze["files"] and set(cpu["source_before"]) == set(freeze["files"]) == set(deps["tools"]), "Missing controlled producer complete CPU import closure")
    for name, reference in freeze["files"].items():
        require(all(cpu["source_before"][name][key] == reference[key] == reader.record(deps["tools"][name])[key] for key in ("bytes", "sha256")), "Controlled CPU input bytes differ")
    for key, logical in (("runner", "controlled_cohort_runner"), ("contract_tool", "controlled_cohort_contract")):
        RAW.same_artifact(reader, plan[key], logical)
        require(any(all(row.get(field) == reader.record(logical)[field] for field in ("bytes", "sha256")) for row in freeze["files"].values()), "Producer/contract not in actual CPU closure")
    host = cpu["actual_host_config"]
    require(host["Runtime"] == "runc" and not host["DeviceRequests"] and not host["Devices"] and host["NetworkMode"] == "none" and host["CpusetCpus"] == "32-33" and host["CpusetMems"] == "1" and host["Memory"] == host["MemorySwap"] == 4 << 30, "Actual producer CPU isolation differs")
    raw = {Path(row["path"]).name: reader.path(row) for row in cpu["raw_files"]}
    require(len(raw) == len(cpu["raw_files"]) and {"tests.xml", "before-inspect.json", "after-inspect.json", "gone-inspect.json", "CPU-tests197.json"} <= set(raw), "Missing original producer CPU raw")
    tests = list(ET.parse(raw["tests.xml"]).getroot().iter("testcase"))
    require([row.get("name") for row in tests] == freeze["expected_test_names"] and not any(list(row.iter(tag)) for row in tests for tag in ("failure", "error", "skipped")), "Original CPU XML incomplete")
    before, after = [RAW.decode_json(path.read_text(encoding="utf-8")) for path in (raw["before-inspect.json"], raw["after-inspect.json"])]
    require(before["returncode"] == after["returncode"] == 0, "Actual CPU Docker inspect failed")
    before, after = json.loads(before["stdout"])[0], json.loads(after["stdout"])[0]
    require(before["Id"] == after["Id"] and before["Image"] == after["Image"] == "sha256:2e5dc318b02a18a16579bb6a9a25119db101108603bbe9a4074ac6e0b6090425" and before["HostConfig"] == host and after["State"]["Running"] is False and after["State"]["ExitCode"] == 0 and after["State"]["OOMKilled"] is False and RAW.decode_json(raw["gone-inspect.json"].read_text(encoding="utf-8"))["returncode"] == 1, "Actual producer CPU image/terminal/removal differs")
    require(reader.record("native_metadata_freeze")["sha256"] == METADATA_FREEZE_SHA and reader.record("native_metadata_Linux_CPU_custody")["sha256"] == METADATA_CPU_SHA, "Original134/139 freeze changed")
    return {"producer": reader.record("controlled_cohort_runner"), "contract": reader.record("controlled_cohort_contract"), "CPU_custody": reader.record("controlled_cohort_Linux_CPU_custody"), "CPU_freeze": reader.record("controlled_cohort_CPU_freeze")}


def validate_plan(plan, terminal, auth, raw, reader):
    PRODUCER.validate_plan(plan)
    require(plan.get("kind") == PLAN_KIND and raw.get("kind") == RAW_KIND and terminal.get("kind") == EXECUTION_KIND and plan.get("experiment_scope") == raw.get("experiment_scope") == EXPERIMENT_SCOPE, "Old diagnostic/dynamic/raw namespace cannot become controlled190 evidence")
    require(raw.get("status") == RAW_STATUS and raw.get("failure") is None and terminal.get("status") == "completed_pending_independent_raw_review" and terminal.get("source_core_after") == C.CORE and terminal.get("source_benchmark_after") == C.BENCHMARK and len(terminal.get("points", [])) == 9 and terminal.get("failure") is None, "Incomplete/source-changed controlled terminal")
    require(plan.get("source_marker") == raw.get("source_marker") == C.MARKER and plan.get("source_core") == C.CORE and plan.get("source_benchmark") == C.BENCHMARK, "Controlled source marker differs")
    points = plan.get("points")
    require(isinstance(points, list) and [(row.get("repeat"), row.get("arm")) for row in points] == ORDER, "Exactly rotated9 controlled points required")
    for point in points:
        validate_controlled_point(point)
    point = validate_controlled_point(raw["plan_point"])
    require(all(raw.get(key) == point[key] for key in ("R", "client_C", "phase", "arm", "repeat", "case_id")) and raw.get("NoPD_dynamic_pressure") is False and raw.get("capacity_result") is False and raw.get("performance_result") is False, "Raw controlled point/source scope differs from exact plan")
    require(sum(point == candidate for candidate in points) == 1 and any(row["sha256"] == reader.record("raw_point")["sha256"] for row in terminal["points"]), "Actual point is not unique planned/executed point")
    RAW.same_artifact(reader, raw["plan_identity"], "plan")
    RAW.same_artifact(reader, terminal["root_authorization"], "root_authorization")
    RAW.same_artifact(reader, auth["plan"], "plan")
    RAW.same_artifact(reader, auth["runner"], "controlled_cohort_runner")
    RAW.same_artifact(reader, auth["contract_tool"], "controlled_cohort_contract")
    RAW.same_artifact(reader, raw["root_authorization"], "root_authorization")
    require(auth.get("authorized_by") == "/root" and auth.get("gpu_execution_allowed") is True and auth.get("R") == R and auth.get("phase") == "pressure" and auth.get("only_this_R_and_phase") is True and auth.get("larger_R_or_other_phase_authorized") is False, "Exact fresh root controlled authorization required")
    require(auth.get("experiment_scope") == EXPERIMENT_SCOPE and auth.get("controlled_samecap_nine_points_only") is True and auth.get("dynamic_NoPD_pressure_allowed") is False and auth.get("old115_or_ninepoint_pressure_retry_allowed") is False and auth.get("capacity_or_performance_acceptance_allowed") is False and auth.get("stop_on_failure") is True and auth.get("accept_without_final_independent_raw_review") is False and auth.get("exact_point_order") == [[row["repeat"], row["arm"]] for row in points], "Fresh root controlled ninepoint boundary differs")
    for key in PRODUCER.BINDINGS:
        require(RAW.typed_digest(plan[key]) == RAW.typed_digest(auth.get(key)), "Fresh root original complete dependency differs: " + key)
    for key in ("sampling_dependencies", "native_metadata_dependencies", "staging_observer_dependencies", "controlled_cohort_dependencies", "samecap_reference_dependencies"):
        require(RAW.typed_digest(raw.get(key)) == RAW.typed_digest(plan[key]) == RAW.typed_digest(auth[key]), "Controlled dependency binding changed: " + key)
    require(plan["RAM_contract"] == C.RAM_contract(R), "Original conservative NUMA RAM gate differs")
    for key, logical in (("reference_identity", "old_reference"), ("samecap_reference_identity", "samecap_reference"), ("same_R_allocation_review", "allocation_review"), ("R14_prerequisite", "R14_prerequisite"), ("input_json", "input_dataset")):
        RAW.same_artifact(reader, plan[key], logical)
    for key, logical in REFERENCE_KEYS.items():
        RAW.same_artifact(reader, plan["samecap_reference_dependencies"][key], logical)
    for key, logical in (("sampling_API_probe", "plan_sampling_API_probe"), ("model_config", "model_config"), ("model_config_copy", "model_config_copy")):
        RAW.same_artifact(reader, plan[key], logical)
    require(all(reader.record("model_config")[key] == reader.record("model_config_copy")[key] for key in ("bytes", "sha256")), "Actual readonly model config differs from copied config")
    for field, logical in (("freeze", "sampling_freeze"), ("Linux_CPU", "sampling_Linux_CPU_custody")):
        RAW.same_artifact(reader, plan["sampling_dependencies"][field], logical)
    for field, logical in (("freeze", "native_metadata_freeze"), ("Linux_CPU", "native_metadata_Linux_CPU_custody")):
        RAW.same_artifact(reader, plan["native_metadata_dependencies"][field], logical)
    for field, logical in (("identity", "staging_observer_identity"), ("observer", "staging_observer_tool"), ("original_Graph031_identity", "Graph_observer_identity")):
        RAW.same_artifact(reader, plan["staging_observer_dependencies"][field], logical)
    for name, ref in (("stage", point["stage_identity"]), ("server_info", raw["actual_server_info"]), ("client_terminal", raw["client_terminal"]), ("numeric_capture", raw["numeric_capture"]), ("before_HTTP", raw["before_HTTP"]), ("native_output", raw["native_output"]), ("native_trace", raw["native_trace"]), ("Graph_sidecar", raw["Graph_sidecar"]), ("staging_sidecar", raw["staging_observer"])):
        RAW.same_artifact(reader, ref, name)
    return point


def native11_replay(capture, reader, source, *, prefix=""):
    output_name, config_name = prefix + "native_output", prefix + "config"
    if not prefix:
        output_name, config_name = "native_output", "numeric_external_config"
    binding = capture["native_output_binding"]
    output, identity = NATIVE.read_native_result(reader.path(output_name), native_configuration_path=reader.path(config_name), native_output_origin_path=binding["native_output_origin_path"], restored_native_benchmark_path=source / "python/sglang/bench_serving.py")
    proof = NATIVE.validate_native_output_binding(capture, restored_path=reader.path(output_name), restored_native_configuration_path=reader.path(config_name), restored_native_benchmark_path=source / "python/sglang/bench_serving.py")
    RAW.same_artifact(reader, binding["native_output"], output_name)
    RAW.same_artifact(reader, binding["native_configuration"], config_name)
    for field, captured_field in RAW.DETAIL_FIELDS.items():
        require(RAW.typed_digest(output[field]) == RAW.typed_digest([row["native_request_metrics"][captured_field] for row in capture["requests"]]), "Independent original native11 field/order differs: " + field)
    require(output["completed"] == R and output["total_input_tokens"] == R * 16384 and output["total_output_tokens"] == R * 512, "Native complete totals differ")
    return {"native_binding134_crosscheck": proof, "independent11_details_exact": True, "native_output": identity, "config_special_value_scope": "Only original request_rate Infinity configuration; all actual measurements finite"}


def compare_full512(checked, reference, prompts):
    require(reference["input_ids"] == prompts and len(reference["responses"]) == R, "Dual reference actual inputs/count/order differs")
    errors = []
    for actual, expected in zip(checked, reference["responses"]):
        ids, logprobs = STREAM.numeric_arrays(expected, 512)
        require(actual["ids"] == ids and len(ids) == len(logprobs) == 512, "Dual reference full512 IDs differ")
        error = max(abs(a - b) for a, b in zip(actual["logprobs"], logprobs))
        require(math.isfinite(error) and error <= 0.02, "Dual reference original .02 LP tolerance failed")
        errors.append(error)
    return max(errors)


def phase_CUDA_metrics(trace, rids):
    members = set(rids)
    require(len(rids) == len(members) == R and all(isinstance(rid, str) and rid for rid in rids), "Distinct14 CUDA target RIDs required")
    values = {mode: [finite(row["cuda_seconds"], "native CUDA forward") * 1000 for row in trace if row.get("type") == "forward" and row["forward_mode"] == mode and members.intersection(row["request_ids"])] for mode in ("extend", "decode")}
    require(len(values["decode"]) == 511 and len(values["extend"]) == R * 4, "Controlled complete CUDA phase ledger differs")
    return {"scope": "Original CUDA event forward timings for only target RIDs; full model forward, not individual kernels", **{label: {"forward_count": len(values[mode]), "sum_ms": sum(values[mode]), "mean_ms": sum(values[mode]) / len(values[mode]), "median_ms": RAW.percentile(values[mode], 0.5), "p99_ms": RAW.percentile(values[mode], 0.99)} for mode, label in (("extend", "prefill"), ("decode", "decode"))}}


def decode_row_history(trace, checked):
    """Reopen actual row membership; previous IDs are implied, not captured tensors."""
    require(len(checked) == R and len({row["request_id"] for row in checked}) == R, "Distinct complete input-row RIDs required")
    index = {row["request_id"]: ordinal for ordinal, row in enumerate(checked)}
    result = []
    for row in trace:
        if row.get("type") != "forward" or row.get("forward_mode") != "decode" or not set(index).intersection(row["request_ids"]):
            continue
        ordinal = len(result) + 1
        require(len(row["request_ids"]) == R and set(row["request_ids"]) == set(index) and ordinal <= 511, "Full controlled row membership/ordinal differs")
        order = [index[rid] for rid in row["request_ids"]]
        result.append({"decode_ordinal": ordinal, "ordered_input_row_indices": order, "implied_previous_greedy_output_ids": [checked[i]["ids"][ordinal - 1] for i in order]})
    require(len(result) == 511, "All511 actual ordered row-history forwards required")
    return result


def sampling_probe(reader, logical, source):
    actual = API.probe(source, reader.path("model_config"), API.expected_sampling_params(STREAM.Contract(R)))
    observed = reader.json(logical)
    for key in ("sampling_source", "model_config", "helper"):
        require(all(actual[key][field] == observed[key][field] for field in ("bytes", "sha256")), "Original sampling API source/config/helper differs")
        actual[key] = {**actual[key], "path": observed[key]["path"]}
    require(RAW.typed_digest(actual) == RAW.typed_digest(observed), "Full original constructor/normalization/legacyseed API probe differs")
    return observed


def recheck_old_reference(reader, reference, prompts):
    require(reference.get("source_marker") == C.MARKER and reference.get("mode") == "Graph" and reference.get("arm") == "baseline" and reference.get("request_slots_R") == R and reference.get("input_ids") == prompts, "Original067 reference source/layout differs")
    RAW.same_artifact(reader, reference["original_raw_round"], "old_reference_original_round")
    binding = reference["original_before_HTTP_binding"]
    RAW.same_artifact(reader, binding["before_HTTP"], "old_reference_before_HTTP")
    RAW.same_artifact(reader, binding["binding"], "old_reference_response_binding")
    original = reader.json("old_reference_original_round")
    require(reference["responses"] == original["responses"] and binding["native_response_ids_in_original_order"] == [row["meta_info"]["id"] for row in original["responses"]] and binding["transport_return_modified"] is False, "Original067 normalized responses differ from untouched raw round")
    original_before, original_binding = reader.json("old_reference_before_HTTP"), reader.json("old_reference_response_binding")
    require(original_before.get("kind") == "full_actual_payload_saved_before_original_HTTP" and original_before.get("source_marker") == C.MARKER and original_before.get("arm") == "baseline" and original_before.get("request_slots_R") == original_before.get("target_actual_B") == R and original_before.get("transport_changed") is False and original_before["original_payload"]["input_ids"] == prompts and original_binding == {key: binding[key] for key in ("before_HTTP", "native_response_ids_in_original_order", "transport_return_modified")}, "Original067 beforeHTTP/response binding differs")
    return {"original_raw_round": reader.record("old_reference_original_round"), "original_before_HTTP": reader.record("old_reference_before_HTTP"), "original_response_binding": reader.record("old_reference_response_binding"), "exact_response_order": True}


def review(request, *, request_path):
    validate_request(request)
    request_identity = RAW.identity(request_path)
    before_deps = {name: RAW.identity(path) for name, path in DEPENDENCIES.items()}
    reader = RawReader(request)
    for name, path in DEPENDENCIES.items():
        require(all(reader.record(name)[key] == RAW.identity(path)[key] for key in ("bytes", "sha256")), "Independent reviewer dependency changed: " + name)
    source = Path(request["source_tree"])
    check_source(source)
    plan, terminal, auth, raw = [reader.json(name) for name in ("plan", "execution_terminal", "root_authorization", "raw_point")]
    point = validate_plan(plan, terminal, auth, raw, reader)
    cpu = review_producer_CPU(reader, plan)
    C.validate_prerequisite(reader.json("R14_prerequisite"), resolver=reader.path)
    allocation = CAP.validate_frozen_allocation_review(reader.json("allocation_review"), R=R)
    original_arm = allocation["arms"][point["arm"]]
    require(original_arm["calibrated_backend_bytes"] == point["calibrated_backend_bytes"], "Same-R actual historical backend differs")
    config = ALLOCATION.review_configuration(reader.json("server_info"), point["server_command"], R=R, arm=point["arm"], cap=CAP_TOKENS, configured=point["cache_budget_bytes"], cohort=True)
    prestart = reader.json("prestart")
    require(prestart["status"] == "passed_fresh_prestart" and prestart["allowed_nodes"] == [0] and prestart["GPU_query_returncode"] == 0 and not prestart["GPU_query_stdout"].strip(), "Fresh original NUMA/GPU prestart missing")
    RAW.review_NUMA_capacity_values(prestart["NUMA0"], C.RAM_contract(R)["minimum_required_bytes"])
    client = reader.json("client_terminal")
    require(type(client["returncode"]) is int and client["returncode"] == 0 and client["exact_argv"] == point["numeric_client_command"], "Client command/return differs")
    external = reader.json("numeric_external_config")
    require(external["kind"] == "explicit_source017_sampling_seed_native_config_rate_infinity_instrumentation_v2" and external["source_marker"] == C.MARKER and RAW.typed_digest(external["sampling_params"]) == RAW.typed_digest(API.expected_sampling_params(STREAM.Contract(R))) and external["actual_server_global_seed"] == {"random_seed": 1729, "source": "actual_native_server_info"}, "Actual source/API/global request seed differs")
    for key, logical in (("adapter", "sampling_capture_tool"), ("entrypoint", "sampling_entrypoint_tool"), ("native_output_binding_tool", "native_metadata_binding_tool"), ("source_sampling_API_probe", "client_sampling_API_probe"), ("input_source", "input_dataset"), ("actual_stream_mode", "actual_stream_mode")):
        RAW.same_artifact(reader, external[key], logical)
    command = point["numeric_client_command"]
    require(external["native_argv"] == command[command.index("--") + 1:] and all(external["benchmark"][key] == RAW.identity(source / "python/sglang/bench_serving.py")[key] for key in ("bytes", "sha256")) and RAW.typed_digest(external["seed_scope"]) == RAW.typed_digest(API.SEED_SCOPE), "Original benchmark argv/source/full seed scope differs")
    contract = {"request_slots_R": R, "input_len": 16384, "output_len": 512, "seed": 1729}
    require(RAW.typed_digest(external["contract"]) == RAW.typed_digest(contract) and external["external_changes"] == {"seed": 1729, "return_logprob": True, "logprob_start_len": -1, "output_details": True, "warmup_requests": 0}, "Original numeric instrumentation contract differs")
    probe = sampling_probe(reader, "plan_sampling_API_probe", source)
    sampling_probe(reader, "client_sampling_API_probe", source)
    mode = reader.json("actual_stream_mode")
    require(mode.get("status") == "passed_actual_cumulative_stream_mode" and mode.get("incremental_streaming_output") is False and type(mode.get("queried_monotonic_ns")) is int and mode["queried_monotonic_ns"] > 0, "Original cumulative stream query missing")
    capture, before = reader.json("numeric_capture"), reader.json("before_HTTP")
    require(capture.get("kind") == "source017_native_pressure_full_output_numeric_capture" and capture["status"] == "passed_complete_capture" and capture.get("failure") is None and capture["source_marker"] == C.MARKER and RAW.typed_digest(capture["contract"]) == RAW.typed_digest(contract), "Incomplete original capture")
    prompts = before["input_ids"]
    RAW.validate_inputs(prompts, R, lengths=[16384] * R)
    require(before.get("kind") == "first_R_fixed_numeric_pressure_before_HTTP" and before.get("source_marker") == C.MARKER and RAW.typed_digest(before["contract"]) == RAW.typed_digest(contract) and before["exact_HTTP_payloads"] == [STREAM.expected_body(prompt, STREAM.Contract(R)) for prompt in prompts] and before["payloads_canonical_sha256"] == RAW.input_digest(before["exact_HTTP_payloads"]), "Complete original input/payload differs")
    RAW.same_artifact(reader, capture["before_HTTP"], "before_HTTP")
    checked = [RAW.review_SSE_record(row, prompt, index, R) for index, (row, prompt) in enumerate(zip(capture["requests"], prompts))]
    require(len(checked) == R and len(capture["requests"]) == R, "Full14 requests missing")
    rids = [row["request_id"] for row in checked]
    require(len(set(rids)) == R and capture["native_idle"]["status"] == "passed_native_idle" and capture["native_idle"]["request_ids"] == rids, "Original complete idle RID order differs")
    RAW.same_artifact(reader, capture["native_idle"]["native_trace"], "native_trace")
    native = native11_replay(capture, reader, source)
    trace, graph_rows, staging_rows = reader.rows("native_trace"), reader.rows("Graph_sidecar"), reader.rows("staging_sidecar")
    startup = RAW.review_startup_auxiliary(trace, rids)
    trajectory = RAW.review_trace(trace, rids, cohort=True, extra_request_ids=startup["extra_request_ids"])
    require(trajectory["actual_batch_histogram"] == {"14": 511}, "All511 actual controlled forwards mustB14")
    graph = RAW.review_Graph(trace, graph_rows, reader.json("Graph_observer_identity"), R=R, requested_Graph=True, decode_sequences=trajectory["decode_sequences"])
    staging = STAGING.staging_replay(trace, graph_rows, staging_rows, rids, reader.json("staging_observer_identity"))
    observations = RAW.review_observations(trace, arm=point["arm"], R=R, configured=point["cache_budget_bytes"], calibrated=point["calibrated_backend_bytes"])
    require(all(row["physical_KV_slots"] == CAP_TOKENS for row in observations), "All actual owners must use uniform79104 cap")
    ref184 = reader.json("samecap_independent184")
    require(reader.record("samecap_independent184")["sha256"] == REFERENCE184_SHA and ref184["status"] == "passed_single_baseline_samecap_fixed_cohort_full512_diagnostic" and ref184["all14x512_greedy_IDs_exact"] is True, "Independent original samecap reference184 missing")
    for reference, logical in ((ref184["single_original152_rawpoint"], "samecap_reference_rawpoint"), (ref184["original_native_capture"], "samecap_reference_capture"), (ref184["original_before_HTTP"], "samecap_reference_before_HTTP"), (ref184["native_output"], "samecap_reference_native_output"), (ref184["untouched_reference"], "old_reference")):
        RAW.same_artifact(reader, reference, logical)
    same_raw, same_capture, same_before = [reader.json(name) for name in ("samecap_reference_rawpoint", "samecap_reference_capture", "samecap_reference_before_HTTP")]
    require(same_raw["plan_point"]["max_total_tokens_cap"] == CAP_TOKENS and same_raw["plan_point"]["cohort_barrier"] is True and same_raw["arm"] == "baseline" and same_before["input_ids"] == prompts, "Original173 samecap/input cohort differs")
    native11_replay(same_capture, reader, source, prefix="samecap_reference_")
    same_checked = [RAW.review_SSE_record(row, prompt, index, R) for index, (row, prompt) in enumerate(zip(same_capture["requests"], prompts))]
    same_rids = [row["request_id"] for row in same_checked]
    same_trace, same_graph, same_stage = [reader.rows(name) for name in ("samecap_reference_trace", "samecap_reference_Graph", "samecap_reference_staging")]
    same_ledger = STAGING.staging_replay(same_trace, same_graph, same_stage, same_rids, reader.json("staging_observer_identity"))
    require(len(same_ledger["decode_sequences"]) == 511, "Original samecap complete trajectory missing")
    same_ref, old_ref = reader.json("samecap_reference"), reader.json("old_reference")
    require(same_ref["physical_cap"] == CAP_TOKENS and same_ref["input_ids"] == prompts, "Samecap reference normalization/layout differs")
    RAW.same_artifact(reader, same_ref["original_rawpoint"], "samecap_reference_rawpoint")
    RAW.same_artifact(reader, same_ref["capture_identity"], "samecap_reference_capture")
    require(reader.record("input_dataset")["sha256"] == C.INPUT_SHA, "Original frozen workload input source differs")
    for actual, expected in zip(same_checked, same_ref["responses"]):
        ids, lps = STREAM.numeric_arrays(expected, 512)
        require(actual["ids"] == ids and actual["logprobs"] == lps, "Samecap normalizer differs from original173 raw SSE")
    old_reference_proof = recheck_old_reference(reader, old_ref, prompts)
    actual_history, samecap_history = decode_row_history(trace, checked), decode_row_history(same_trace, same_checked)
    require(RAW.typed_digest(actual_history) == RAW.typed_digest(samecap_history), "Actual ordered input-row/previous-output history differs from original173")
    explicit = {}
    for label, ref in (("samecap173", same_ref), ("original067", old_ref)):
        explicit[label] = STREAM.compare_reference(capture, ref["input_ids"], ref["responses"], restored_before_HTTP_path=reader.path("before_HTTP"), restored_native_trace_path=reader.path("native_trace"), restored_native_output_path=reader.path("native_output"), restored_native_configuration_path=reader.path("numeric_external_config"), restored_native_benchmark_path=source / "python/sglang/bench_serving.py")
    same_error, old_error = compare_full512(checked, same_ref, prompts), compare_full512(checked, old_ref, prompts)
    owned = ALLOCATION.review_owned(raw, reader, point, R=R)
    selected = max(observations, key=lambda row: row["measured_total_bytes"])
    budget = {**selected, "status": "passed", "scope": "actual_samecap_per_observation_unique_named_cache_and_sameR_backend", "target_bytes": C.BUDGET, "aliases_deduplicated": True, "configured_cache_budget_bytes": point["cache_budget_bytes"], "calibrated_backend_max_bytes": point["calibrated_backend_bytes"], "same_R_actual_allocation_reopened": True, "uniform_cap_verified_in_every_actual_observation": True, "selected_observation_index": selected["observation_index"], "observations": observations, "unobserved_memory": RAW.UNKNOWN_MEMORY}
    complete = RAW.complete_HTTP_metrics(checked, trajectory)
    complete["scope"] = "complete_controlled_samecap_cohortON_requests_including_prefill_staging_and_barrier_holding"
    complete["stable_decode_HTTP"] = stable_decode_HTTP(checked)
    complete["prefill_subtraction_proxy"]["scope"] = "Only original target-prefill CUDA forward time is subtracted; cohort holding, staging, admission and client overhead remain. Not ordinary dynamic NoPD or true decode-only."
    cuda = phase_CUDA_metrics(trace, rids)
    reader.unchanged(); check_source(source)
    require(RAW.identity(request_path) == request_identity and all(RAW.identity(path) == before_deps[name] for name, path in DEPENDENCIES.items()), "Request/reviewer/source changed during replay")
    value = {
        "kind": REVIEW_KIND, "status": "passed", "GPU_model_measurement": True, "synthetic_CPU_fixture": False, "all_required_gates_passed": True, "raw_modified": False,
        "review_request_identity": request_identity, "independent_reviewer_identity": RAW.identity(__file__), "source": {"marker": C.MARKER, "core": C.CORE, "benchmark": C.BENCHMARK},
        "point": {"arm": point["arm"], "repeat": point["repeat"], "case_id": point["case_id"], "request_slots_R": R, "quest_rows_R": R, "client_concurrency_C": R, "requests_submitted": R, "requests_completed": R, "load_protocol": "controlled_fixed_cohort_samecap_first_R_16K_O512", "input_tokens": 16384, "output_tokens": 512, "NoPD": True, "NoPD_dynamic_pressure": False, "cohort_barrier": True, "cohort_timeout_seconds": 30.0, "backing": "cpu_pinned_DDR", "backing_ratio": 8, "hot_tokens": 4096, "topK_tokens": 2048, "seed": 1729, "requested_Graph": True, "physical_KV_slots": CAP_TOKENS, "configured_cache_budget_bytes": point["cache_budget_bytes"], "workload_input_sha256": C.INPUT_SHA},
        "numeric_reference": {"status": "passed", "same_R_layout": True, "same_physical_cap": True, "full_output_tokens_verified": 512, "full_actual_inputs_equal": True, "exact_greedy_token_match": True, "logprob_atol": 0.02, "max_abs_logprob_error": max(same_error, old_error), "samecap_reference_max_abs_logprob_error": same_error, "original067_reference_max_abs_logprob_error": old_error, "samecap_reference_artifact_sha256": reader.record("samecap_reference")["sha256"], "reference_artifact_sha256": reader.record("old_reference")["sha256"], "actual_ordered_forward_input_row_history_matches_samecap173": True},
        "trajectory": {**trajectory, "actual_Graph_outcomes": graph, "controlled_staging_return_join": staging, "CUDA_forward_metrics": cuda, "ordered_input_row_history": {"forward_count": 511, "actual_history_sha256": RAW.typed_digest(actual_history), "samecap173_history_sha256": RAW.typed_digest(samecap_history), "history": actual_history, "actual_input_tensor_capture": False, "scope": "Actual native ordered RID membership normalized to original beforeHTTP input rows; previous greedy IDs inferred from reopened exact output sequence, not captured input tensor contents"}}, "budget_ledger": budget, "complete_HTTP": complete,
        "explicit135_dual_full512_comparison": explicit, "original067_reference_raw_binding": old_reference_proof,
        "native_result_binding": native, "owned_teardown": owned, "actual_configuration": config, "producer_CPU_binding": cpu,
        "sampling_seed_API_proof": {"status": "passed_independent_actual_sampling_seed_API_replay", "actual_sampling_params": probe["actual_sampling_params"], "normalized_greedy": probe["normalized_greedy"], "seed_scope": API.SEED_SCOPE},
        "plan_identity": reader.record("plan"), "raw_point_identity": reader.record("raw_point"), "allocation_review_identity": reader.record("allocation_review"), "paired_repeat_order": [list(arms) for arms in C.ORDERS],
        "artifact_identities": list(reader.records.values()), "experiment_scope": EXPERIMENT_SCOPE, "controlled_mechanism_cost_result": True,
        "accepted_dynamic_NoPD_points": 0, "capacity_result": False, "MPU_P2P_proof": False,
        "scope": "Actual singleH800/CPU DDR Quest controlled samecap79104/B14 mechanism-cost and observed named-memory comparison. Full HTTP includes cohort holding; stable510-per-request window excludes only y0->y1. CUDA data are full forwards. No dynamic NoPD throughput, allocation-cap frontier, true decode-only, totalHBM capacity, MPU, SLO or cost proof.",
    }
    return validate_pressure_review(value)


def validate_pressure_review(value):
    require(value.get("kind") == REVIEW_KIND and value.get("status") == "passed" and value.get("GPU_model_measurement") is True and value.get("synthetic_CPU_fixture") is False and value.get("all_required_gates_passed") is True and value.get("raw_modified") is False and value.get("experiment_scope") == EXPERIMENT_SCOPE, "Formal actual controlled140 review required")
    p, t, b, h, n = [value[key] for key in ("point", "trajectory", "budget_ledger", "complete_HTTP", "numeric_reference")]
    require(p["physical_KV_slots"] == CAP_TOKENS and p["cohort_barrier"] is True and p["NoPD_dynamic_pressure"] is False and p["request_slots_R"] == p["client_concurrency_C"] == R and (p["repeat"], p["arm"]) in ORDER, "Wrong accepted controlled point")
    require(t["actual_batch_histogram"] == {"14": 511} and t["decode_forward_count"] == 511 and t["decode_request_occurrences"] == R * 511, "Accepted controlled trace incomplete")
    require(b["status"] == "passed" and b["physical_KV_slots"] == CAP_TOKENS and b["target_bytes"] == C.BUDGET and b["measured_total_bytes"] <= C.BUDGET and b["uniform_cap_verified_in_every_actual_observation"] is True, "Accepted samecap budget differs")
    require(n["status"] == "passed" and n["same_physical_cap"] is True and n["exact_greedy_token_match"] is True and n["logprob_atol"] == 0.02 and finite(n["max_abs_logprob_error"], "LP error") <= 0.02, "Accepted dual-reference numerical proof incomplete")
    require(h["strict_singleton_intervals"] == R * 511 and h["output_tokens_completed"] == R * 512 and "cohortON" in h["scope"], "Complete controlled HTTP metric scope differs")
    s = h["stable_decode_HTTP"]
    require(s["strict_singleton_intervals"] == R * 510 and s["intervals_per_request"] == 510 and s["first_boundary_intervals"] == R and s["pure_kernel_latency"] is False and s["true_decode_only_measurement"] is False, "Accepted stable window count/scope differs")
    for key in ("mean_TBT_ms", "case_p99_TBT_ms", "first_boundary_mean_ms", "first_boundary_max_ms"):
        finite(s[key], "stable HTTP " + key)
    require(value["accepted_dynamic_NoPD_points"] == 0 and value["capacity_result"] is False and value["MPU_P2P_proof"] is False, "Controlled result promoted into dynamic/capacity/MPU proof")
    return value


def validate_manifest(value, *, open_reviews=True, replay_raw=True):
    require(value.get("kind") == MANIFEST_KIND and value.get("status") == "passed_complete_ninepoint_independent_replay" and value.get("experiment_scope") == EXPERIMENT_SCOPE and type(value.get("accepted_dynamic_NoPD_points")) is int and value.get("accepted_dynamic_NoPD_points") == 0 and value.get("capacity_result") is False and value.get("GPU_model_measurement") is True and value.get("synthetic_CPU_fixture") is False and value.get("MPU_P2P_proof") is False and value.get("raw_modified") is False and type(value.get("accepted_controlled_points_count")) is int and value.get("accepted_controlled_points_count") == 9, "Controlled9 manifest required")
    points = value.get("accepted_points")
    require(isinstance(points, list) and len(points) == 9, "Exactly9 actual controlled reviews required")
    reviews = []
    for row in points:
        checked = validate_pressure_review(row["strict_review"])
        for key in ("point", "trajectory", "budget_ledger", "complete_HTTP"):
            require(row[key] == checked[key], "Manifest projection differs from strict raw review")
        if open_reviews:
            ident = row["strict_review_identity"]
            require(RAW.identity(ident["path"]) == ident and RAW.decode_json(Path(ident["path"]).read_text(encoding="utf-8")) == checked and RAW.identity(checked["review_request_identity"]["path"]) == checked["review_request_identity"] and RAW.identity(__file__) == checked["independent_reviewer_identity"], "Strict review/request/reviewer bytes changed")
            if replay_raw:
                request_path = evidence_path(checked["review_request_identity"]["path"])
                recomputed = review(RAW.decode_json(request_path.read_text(encoding="utf-8")), request_path=request_path)
                require(RAW.typed_digest(recomputed) == RAW.typed_digest(checked), "Strict review aggregate differs from fresh full raw recomputation")
        else:
            require(replay_raw is False, "Raw replay cannot be disabled through unopened formal reviews")
        reviews.append(checked)
    require([(row["point"]["repeat"], row["point"]["arm"]) for row in reviews] == ORDER and value["paired_repeat_order"] == [list(arms) for arms in C.ORDERS], "Explicit rotated repeat order differs")
    require(len({row["plan_identity"]["sha256"] for row in reviews}) == len({row["allocation_review_identity"]["sha256"] for row in reviews}) == 1, "Different plans/calibration cannot be paired")
    for arm in C.ARMS:
        group = [row for row in reviews if row["point"]["arm"] == arm]
        require(len({RAW.typed_digest({"point": {key: row["point"][key] for key in ("arm", "physical_KV_slots", "configured_cache_budget_bytes", "seed", "load_protocol")}, "refs": {key: row["numeric_reference"][key] for key in ("samecap_reference_artifact_sha256", "reference_artifact_sha256")}}) for row in group}) == 1, "Different cap/budget/reference/source windows cannot aggregate as repeats")
    return value


def build_manifest(paths):
    require(len(paths) == 9, "Exactly9 actual strict review files required")
    accepted = []
    for path in paths:
        view = validate_pressure_review(RAW.decode_json(Path(path).read_text(encoding="utf-8")))
        accepted.append({"strict_review_identity": RAW.identity(path), "strict_review": view, **{key: view[key] for key in ("point", "trajectory", "budget_ledger", "complete_HTTP")}})
    return validate_manifest({"kind": MANIFEST_KIND, "status": "passed_complete_ninepoint_independent_replay", "GPU_model_measurement": True, "synthetic_CPU_fixture": False, "raw_modified": False, "accepted_points": accepted, "accepted_controlled_points_count": 9, "paired_repeat_order": [list(arms) for arms in C.ORDERS], "experiment_scope": EXPERIMENT_SCOPE, "accepted_dynamic_NoPD_points": 0, "capacity_result": False, "MPU_P2P_proof": False, "summary_scope": "Controlled samecap/B14 only. Stable P99 is within-case14x510; complete P99 within-case14x511 includes boundary holding. Repeats remain distinct; paired stable mean effects do not prove dynamic NoPD/capacity/MPU."}, open_reviews=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--request", type=Path)
    choice.add_argument("--manifest-reviews", type=Path, nargs=9)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    value = review(RAW.decode_json(args.request.read_text(encoding="utf-8")), request_path=args.request) if args.request else build_manifest(args.manifest_reviews)
    C.write_new(args.output, value)
    print(json.dumps({"output": RAW.identity(args.output), "status": value["status"], "GPU_started": False}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
