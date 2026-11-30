"""Independent full-custody and original SSE/staging replay of single152.

This is a read-only diagnostic review. It never accepts a NoPD pressure point,
changes an old failed status, imports CUDA, or starts a model/GPU/container.
"""
import collections
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import tarfile

import pressure_native_output_binding029 as OLD
import pressure_native_output_binding134 as NATIVE
import pressure_stream_sampling135 as STREAM
import source017_capacity_raw_review042 as RAW
import source017_frontier_contract072 as C
import source017_physical_cap_raw_review086 as ALLOCATION
import source017_sampling_api112 as API

E = Path(__file__).resolve().parent.parent
CUSTODY = E / "barrier-samecap152-173-custody180"
ROOT = CUSTODY / "raw"
PREP = ROOT / "results/barrier-samecap152-R14-prepare168-001/prepared"
POINT = PREP / "repeat0-baseline"


def read(path):
    return RAW.decode_json(Path(path).read_text(encoding="utf-8"))


def rows(path):
    return [RAW.decode_json(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def exact(path, reference):
    actual = RAW.identity(path)
    C.require(all(actual[key] == reference[key] for key in ("bytes", "sha256")), "Original bytes changed: " + str(path))
    return actual


def origin(reference):
    path = reference["path"]
    mappings = (
        ("/results/", ROOT),
        ("/home/user/Workspace/mpu/xm-sparse-qwen-20261127-001/", ROOT),
        ("/opt/mpu/ci-stage01/source/", ROOT / "source-017"),
        ("/data/", ROOT / "data"), ("/models/", ROOT / "models"),
    )
    for prefix, directory in mappings:
        if path.startswith(prefix):
            relative = Path(path[len(prefix):])
            C.require(not relative.is_absolute() and ".." not in relative.parts, "Unsafe original artifact path")
            resolved = directory / relative
            if not resolved.is_file() and directory == ROOT and relative.as_posix().startswith("results/localQKV037-R14-B14-control043-001/"):
                # These untouched original control payloads have a separate
                # existing D custody; they are not relabeled as179 members.
                resolved = E / "r14q043-custody001/raw" / relative
            exact(resolved, reference)
            return resolved
    raise ValueError("Unregistered original artifact origin: " + path)


def staging_replay(native, graph, staging, rids, identity):
    C.require(staging[0].get("type") == "staging_observer_session" and RAW.typed_digest(staging[0]["observer"]) == RAW.typed_digest(identity), "Original staging session identity differs")
    valid = {"staging_observer_session", "staging_forward_start", "original_admit_return", "original_collect_ready_return", "staging_observer_idle_flush"}
    C.require(all(row.get("type") in valid for row in staging), "Invalid/error staging observer evidence")
    C.require(staging[-1].get("type") == "staging_observer_idle_flush", "Missing staging final idle")
    forwards = [row for row in native if row.get("type") == "forward"]
    starts = [row for row in staging if row.get("type") == "staging_forward_start"]
    outcomes = [row for row in graph if row.get("type") == "forward_graph_outcome"]
    expected_sequences = list(range(len(forwards)))
    C.require(all([row["sequence"] for row in group] == expected_sequences for group in (forwards, starts, outcomes)), "Original complete forward sequence differs")
    C.require(all(group[-1].get("last_sequence") == len(forwards) - 1 for group in (native, graph, staging)), "Original final idle sequence differs")
    members = set(rids)
    admitted, ready = {}, {}
    for row in staging:
        if row["type"] not in ("staging_observer_session", "staging_observer_idle_flush"):
            C.require(type(row.get("monotonic_ns")) is int and row["monotonic_ns"] > 0, "Invalid staging observation clock")
        if row["type"] == "original_admit_return" and row.get("request_id") in members:
            rid = row["request_id"]
            C.require(rid not in admitted and row["hisparse_staging"] is True and type(row["req_pool_idx"]) is int and row["prefill_fill_len"] >= 16384, "Original admit return incomplete/duplicate")
            admitted[rid] = row
        if row["type"] == "original_collect_ready_return":
            for request in row["ready_requests"]:
                rid = request["request_id"]
                if rid in members:
                    C.require(rid not in ready and request["hisparse_staging"] is False and type(request["req_pool_idx"]) is int, "Original ready return incomplete/duplicate")
                    ready[rid] = {**request, "monotonic_ns": row["monotonic_ns"]}
    C.require(set(admitted) == set(ready) == members and len({request["req_pool_idx"] for request in ready.values()}) == 14, "Original full14 ready/admit ownership differs")
    prefills, decodes = dict.fromkeys(rids, 0), dict.fromkeys(rids, 0)
    selected = []
    first_decode_ns = None
    for forward, start, outcome in zip(forwards, starts, outcomes):
        C.require(forward["request_ids"] == start["request_ids"] == outcome["request_ids"] and forward["forward_mode"] == start["forward_mode"] == outcome["forward_mode"], "Original staging/native/Graph membership differs")
        ids = forward["request_ids"]
        if not members.intersection(ids):
            continue
        C.require(set(ids) <= members and forward["success"] is True, "Foreign/failed target forward")
        if forward["forward_mode"] == "extend":
            counts = forward["extend_lens"]
            C.require(len(counts) == len(ids) and all(type(value) is int and value > 0 for value in counts), "Invalid actual prefill increments")
            for rid, count in zip(ids, counts):
                prefills[rid] += count
        else:
            C.require(forward["forward_mode"] == "decode" and ids == rids and prefills == dict.fromkeys(rids, 16384), "Decode precedes original complete ordered14 prefill")
            C.require(len(set(decodes.values())) == 1, "Request decode ordinals diverged")
            C.require(all(admitted[rid]["monotonic_ns"] <= ready[rid]["monotonic_ns"] < start["monotonic_ns"] and admitted[rid]["req_pool_idx"] == ready[rid]["req_pool_idx"] for rid in rids), "Decode precedes actual ready return or pool ownership differs")
            state = start["request_state"]
            C.require(len(state) == 14 and [item["request_id"] for item in state] == rids and all(item["hisparse_staging"] is False and item["req_pool_idx"] == ready[item["request_id"]]["req_pool_idx"] for item in state), "Actual decode still staging or request ownership differs")
            calls = outcome["model_runner_calls"]
            C.require(len(calls) == 1 and calls[0]["can_run_graph"] is True and calls[0]["actual_batch_size"] == calls[0]["cuda_graph_batch"] == 14, "Actual/captured GraphB14 differs")
            for rid in rids:
                decodes[rid] += 1
            selected.append(forward["sequence"])
            first_decode_ns = first_decode_ns or start["monotonic_ns"]
    C.require(prefills == dict.fromkeys(rids, 16384) and decodes == dict.fromkeys(rids, 511) and len(selected) == 511, "Full target prefill/decode ledger incomplete")
    return {"status": "passed_independent_original_return_prefill_decode_Graph_join", "prefill_tokens_per_RID": prefills, "decode_ordinals_per_RID": decodes, "decode_sequences": selected, "actual_and_captured_B": 14, "first_decode_monotonic_ns": first_decode_ns, "original_admit_returns": admitted, "original_collect_ready_returns": ready, "ordinal_scope": "zero-based output0 is prefill; decode ordinal1..511 produces zero-based output1..511", "independent_DMA_completion_query": False}


def main():
    dpath = E / "barrier-samecap152-173-D-custody180.json"
    C.require(RAW.identity(dpath)["sha256"] == "3dfab6f3931821e262728584a827fed976449633d44a3912b59d9aabbe064116", "D180 custody changed")
    d = read(dpath)
    sealpath = ROOT / "barrier-samecap152-R14-execution173-001-seal179.json"
    C.require(RAW.identity(sealpath)["sha256"] == "07fda95066a60fde3febda2672f18025902063c0eaff565f4f7bdc3d2c938250", "Original179 seal changed")
    seal = read(sealpath)
    archivepath = CUSTODY / "evidence-barrier-samecap152-R14-execution173-001-179.tar.gz"
    C.require(RAW.identity(archivepath)["sha256"] == "5e64905892b2d482ed5699ad8f0a4b4d8606d7400cbc82c9d2bd8eed73e241a5", "Original179 archive changed")
    all_records = [*seal["files"], *seal["canonical_parent_files"]]
    C.require(len(seal["files"]) == 184 and len(seal["canonical_parent_files"]) == 2176 and len({row["path"] for row in all_records}) == 2360, "Payload/canonical coverage differs")
    reopened = [exact(ROOT / row["path"], row) for row in all_records]
    C.require(len([path for path in ROOT.rglob("*") if path.is_file()]) == 2361, "Extra/missing original raw file")
    with tarfile.open(archivepath) as archive:
        original_members = [member for member in archive if member.isfile()]
        C.require(len(original_members) == 185, "New archive payload coverage differs")
        for member in original_members:
            relative = member.name.removeprefix("./")
            C.require(".." not in Path(relative).parts and not Path(relative).is_absolute(), "Unsafe archive member")
            data = archive.extractfile(member).read()
            actual = RAW.identity(ROOT / relative)
            import hashlib
            C.require(actual["bytes"] == len(data) and actual["sha256"] == hashlib.sha256(data).hexdigest(), "Archive versus restored original bytes differ")
    source = ROOT / "source-017"
    C.require(RAW.source_fingerprint(source) == C.CORE and RAW.benchmark_fingerprint(source) == C.BENCHMARK, "Complete source1973/benchmark174 pin differs")
    plan = read(PREP / "barrier-samecap-diagnostic-plan152.json")
    terminal = read(PREP / "barrier-samecap-diagnostic-execution-terminal152.json")
    raw = read(POINT / "barrier-samecap-diagnostic-rawpoint152.json")
    point = raw["plan_point"]
    C.require(plan["kind"] == "source017_samecap_barrier_diagnostic_plan_v1" and terminal["kind"] == "source017_samecap_barrier_diagnostic_execution_v1" and raw["kind"] == "source017_samecap_barrier_diagnostic_raw_point_v1", "Wrong independent diagnostic namespace")
    C.require(raw["status"] == "passed_single_baseline_cohort_diagnostic_pending_independent_review" and terminal["status"] == "completed_pending_independent_raw_review" and raw.get("failure") is None and terminal.get("failure") is None and len(terminal["points"]) == len(plan["points"]) == 1 and point == plan["points"][0], "Original singlepoint terminal changed")
    C.require(point["arm"] == "baseline" and point["cohort_barrier"] is True and point["cohort_timeout_seconds"] == 30.0 and point["max_total_tokens_cap"] == 79104 and point["cache_budget_bytes"] == 8187281408 and point["calibrated_backend_bytes"] == 402653184 and point["R"] == point["client_C"] == 14, "Single original126-cap diagnostic parameters differ")
    exact(POINT / "barrier-samecap-diagnostic-rawpoint152.json", terminal["points"][0])
    outerpath = ROOT / "barrier-samecap152-R14-execution173-001.json"
    outer = read(outerpath)
    C.require(outer["kind"] == "source017_exact_rootauthorized_single_samecap_barrier152_external_supervisor173_v1" and outer["status"] == "completed_single_baseline_diagnostic_pending_independent_review" and outer["returncode"] == 0 and outer["native_point_count"] == 1 and outer["native_failure"] is None and not outer["inspect_errors"], "Original outer supervisor terminal differs")
    for field in ("fresh_GPU", "fresh_docker", "terminal_GPU", "terminal_docker"):
        C.require(outer[field]["returncode"] == 0 and outer[field]["stdout"].strip() == "", "Original GPU/Docker ownership boundary is not empty")
    authpath = origin(outer["authorization"])
    C.require(RAW.identity(authpath)["sha256"] == "05ae8515b1dd1794d2adfca20ec6161f07d9cc6da5761adef04943f253988bd4", "Exact fresh root authorization changed")
    auth = read(authpath)
    C.require(auth["authorized_by"] == "/root" and auth["gpu_execution_allowed"] is True and auth["only_this_R_and_phase"] is True and auth["larger_R_or_other_phase_authorized"] is False and auth["one_baseline_point_only"] is True and auth["old115_or_ninepoint_pressure_retry_allowed"] is False and auth["capacity_or_performance_acceptance_allowed"] is False, "Exact one-case root scope differs")
    exact(PREP / "barrier-samecap-diagnostic-plan152.json", auth["plan"])
    origin(auth["runner"])
    for field in ("sampling_dependencies", "native_metadata_dependencies", "staging_observer_dependencies", "sampling_API_probe", "model_config", "model_config_copy", "reference_identity", "RAM_contract"):
        C.require(auth[field] == plan[field], "Authorization versus actual plan binding differs: " + field)
    entrypath = origin(outer["exact_entry169"])
    entry = read(entrypath)
    exact(E / "samecap-barrier-final-entry-independent170.json", auth["root_final_independent_review"])
    C.require(outer["exact_argv"] == auth["exact_argv"] == entry["exact_future_GPU_argv"] and hashlib.sha256(json.dumps(outer["exact_argv"], separators=(",", ":")).encode()).hexdigest() == outer["exact_argv_sha256"] == auth["exact_argv_sha256"], "Actual outer command differs from exact root entry")
    containerpath = origin(outer["actual_running_container"])
    container = read(containerpath)
    C.require(container["State"]["Running"] is True and container["Image"] == "sha256:2e5dc318b02a18a16579bb6a9a25119db101108603bbe9a4074ac6e0b6090425" and container["HostConfig"]["CpusetMems"] == "0" and container["Args"] == outer["exact_argv"][5:], "Actual running image/NUMA/native command differs")
    C.require(any(mount["Destination"] == "/opt/mpu/ci-stage01/source" and mount["RW"] is False for mount in container["Mounts"]), "Actual source mount is not read-only")
    metadata = plan["native_metadata_dependencies"]
    C.require(metadata["freeze"]["sha256"] == "62fc98bdef418c362e2fdbf7ad869a28f1dbfe952709e1689f8595f25ffc1d99" and metadata["Linux_CPU"]["sha256"] == "681bd33bd6e6ec4f62704ea7307d878b49b6352cf9c91a47b02d4f5a341f691d", "Frozen134 CPU provenance differs")
    origin(metadata["freeze"]); origin(metadata["Linux_CPU"])
    for name, reference in metadata["tools"].items():
        restored = origin(reference)
        if name in ("pressure_native_output_binding134.py", "pressure_stream_sampling135.py", "pressure_native_output_binding029.py", "source017_sampling_api112.py"):
            exact(E / "helpers" / name, reference)
    client = read(POINT / "client-terminal-v1.json")
    C.require(client["returncode"] == 0 and client["exact_argv"] == point["numeric_client_command"], "Actual client return/command differs")
    capturepath = POINT / "numeric/numeric-stream-capture.json"
    capture = read(capturepath)
    beforepath = POINT / "numeric/actual-inputs-before-HTTP.json"
    before = read(beforepath)
    configpath = POINT / "numeric/external-native-configuration.json"
    config = read(configpath)
    C.require(capture["status"] == "passed_complete_capture" and capture.get("failure") is None and capture["source_marker"] == C.MARKER and len(capture["requests"]) == 14, "Original capture incomplete")
    prompts = before["input_ids"]
    C.require(len(prompts) == 14 and all(len(prompt) == 16384 for prompt in prompts) and RAW.typed_digest(before["exact_HTTP_payloads"]) == RAW.typed_digest([STREAM.expected_body(prompt, STREAM.Contract(14)) for prompt in prompts]), "Actual source sampling_seed/input payload differs")
    C.require(RAW.typed_digest(config["sampling_params"]) == RAW.typed_digest(API.expected_sampling_params(STREAM.Contract(14))) and config["actual_server_global_seed"] == {"random_seed": 1729, "source": "actual_native_server_info"}, "Actual greedy/source/global seed scope differs")
    checked = [RAW.review_SSE_record(request, prompt, index, 14) for index, (request, prompt) in enumerate(zip(capture["requests"], prompts))]
    rids = [row["request_id"] for row in checked]
    C.require(len(set(rids)) == 14, "Repeated target RID")
    nativepath = POINT / "native.jsonl"
    native_bytes = nativepath.read_bytes()
    binding = capture["native_output_binding"]
    native, native_identity = NATIVE.read_native_result(nativepath, native_configuration_path=configpath, native_output_origin_path=binding["native_output_origin_path"], restored_native_benchmark_path=source / "python/sglang/bench_serving.py")
    native_proof = NATIVE.validate_native_output_binding(capture, restored_path=nativepath, restored_native_configuration_path=configpath, restored_native_benchmark_path=source / "python/sglang/bench_serving.py")
    OLD._check_output(native, 14)
    detail_hashes = []
    for index, request in enumerate(capture["requests"]):
        native_details, captured_details = OLD._native_details(native, index), OLD._captured_details(request, index)
        C.require(OLD.typed_digest(native_details) == OLD.typed_digest(captured_details), "Independent native11 original details differ")
        detail_hashes.append(OLD.typed_digest(native_details))
    C.require(native["completed"] == 14 and native["total_input_tokens"] == 14 * 16384 and native["total_output_tokens"] == 14 * 512, "Native complete input/output totals differ")
    referencepath = PREP / "references/Graph-baseline-full512.json"
    reference = read(referencepath)
    C.require(RAW.typed_digest(reference["input_ids"]) == RAW.typed_digest(prompts) and reference["request_slots_R"] == 14 and reference["source_marker"] == C.MARKER, "Original source/input-order reference differs")
    reference_source_round = read(origin(reference["original_raw_round"]))
    C.require(RAW.typed_digest(reference["responses"]) == RAW.typed_digest(reference_source_round["responses"]), "Reference is not untouched original source round")
    comparisons = []
    for index, (actual, expected) in enumerate(zip(checked, reference["responses"])):
        expected_ids, expected_lp = STREAM.numeric_arrays(expected, 512)
        C.require(actual["ids"] == expected_ids and len(expected_ids) == len(expected_lp) == 512, "Full512 greedy sequence differs")
        errors = [abs(a - b) for a, b in zip(actual["logprobs"], expected_lp)]
        C.require(all(math.isfinite(error) for error in errors) and max(errors) <= 0.02, "Original selected logprob tolerance fails")
        comparisons.append({"input_row_index": index, "all512_greedy_IDs_exact": True, "maximum_selected_token_LP_absolute_error": max(errors), "all511_HTTP_singleton_intervals_replayed": len(actual["strict_HTTP_TBT_ms"]) == 511})
    explicit_comparison = STREAM.compare_reference(capture, reference["input_ids"], reference["responses"], restored_before_HTTP_path=beforepath, restored_native_trace_path=POINT / "trace/forward-tp0-pp0-dpNone-pid143.jsonl", restored_native_output_path=nativepath, restored_native_configuration_path=configpath, restored_native_benchmark_path=source / "python/sglang/bench_serving.py")
    tracepath = POINT / "trace/forward-tp0-pp0-dpNone-pid143.jsonl"
    graphpath = POINT / "trace/graphmode-forward-tp0-pp0-dpNone-pid143.ndjson"
    stagepath = POINT / "trace/staging157-forward-tp0-pp0-dpNone-pid143.ndjson"
    trace, graph_rows, stage_rows = rows(tracepath), rows(graphpath), rows(stagepath)
    startup = RAW.review_startup_auxiliary(trace, rids)
    trajectory = RAW.review_trace(trace, rids, cohort=True, extra_request_ids=startup["extra_request_ids"])
    graph_identity = read(origin(plan["staging_observer_dependencies"]["original_Graph031_identity"]))
    graph = RAW.review_Graph(trace, graph_rows, graph_identity, R=14, requested_Graph=True, decode_sequences=trajectory["decode_sequences"])
    observer_identity = read(origin(plan["staging_observer_dependencies"]["identity"]))
    manual_stage = staging_replay(trace, graph_rows, stage_rows, rids, observer_identity)
    observed_tool_path = origin(plan["staging_observer_dependencies"]["observer"])
    spec = importlib.util.spec_from_file_location("independent184_pinned_staging157", observed_tool_path)
    observed_module = importlib.util.module_from_spec(spec); spec.loader.exec_module(observed_module)
    cross_stage = observed_module.validate_join(trace, graph_rows, stage_rows, request_ids_in_input_order=rids, expected_identity=observer_identity)
    C.require(cross_stage["prefill_tokens_per_RID"] == manual_stage["prefill_tokens_per_RID"] and cross_stage["decode_ordinals_per_RID"] == manual_stage["decode_ordinals_per_RID"] and cross_stage["decode_sequences"] == manual_stage["decode_sequences"], "Independent versus frozen157 staging replay differs")
    observations = RAW.review_observations(trace, arm="baseline", R=14, configured=8187281408, calibrated=402653184)
    C.require(all(row["physical_KV_slots"] == 79104 for row in observations), "Actual active/idle cap differs")
    configuration = ALLOCATION.review_configuration(read(POINT / "actual-server-info.json"), point["server_command"], R=14, arm="baseline", cap=79104, configured=8187281408, cohort=True)
    bindings, descriptor = [], {}
    for name, filename in (("owned_startproof", "owned-startproof043.json"), ("owned_teardown", "owned-teardown043.json"), ("owned_teardown_observations", "owned-teardown043.ndjson"), ("native_trace", tracepath.name)):
        path = tracepath if name == "native_trace" else POINT / filename
        descriptor[name] = RAW.identity(path)
        bindings.append({"name": name, "role": "native_trace" if name == "native_trace" else "native_manifest", **RAW.identity(path), "origin_path": "/results/" + path.relative_to(ROOT).as_posix()})
    reader = RAW.RawReader({"artifact_bindings": bindings})
    owned = ALLOCATION.review_owned(descriptor, reader, point, R=14)
    reader.unchanged()
    C.require(nativepath.read_bytes() == native_bytes, "Original native JSONL changed during review")
    result = {
        "kind": "source017_single_samecap_barrier152_independent_fullraw_diagnostic184_v1",
        "status": "passed_single_baseline_samecap_fixed_cohort_full512_diagnostic",
        "original_D180": RAW.identity(dpath), "original179_seal": RAW.identity(sealpath), "original179_archive": RAW.identity(archivepath),
        "source_marker": C.MARKER, "complete_source1973": C.CORE, "complete_benchmark174": C.BENCHMARK,
        "all2360_original_payload_and_canonical_refs_reopened": reopened,
        "all2361_regular_raw_files_exact": True, "all185_archive_payloads_exact": True,
        "single_original152_rawpoint": RAW.identity(POINT / "barrier-samecap-diagnostic-rawpoint152.json"),
        "outer173_original_terminal_and_empty_GPU_Docker": RAW.identity(outerpath),
        "exact_root_authorization": RAW.identity(authpath), "actual_running_image_NUMA0_RO_source": RAW.identity(containerpath),
        "exact_original_entry169_and_final170_reopened": [RAW.identity(entrypath), RAW.identity(E / "samecap-barrier-final-entry-independent170.json")],
        "original_rawpoint_status_preserved": raw["status"], "original_terminal_status_preserved": terminal["status"],
        "actual_parameter_scope": {"R": 14, "client_C": 14, "physical_cap": 79104, "cache_budget_bytes": 8187281408, "calibrated_backend_bytes": 402653184, "barrier_ON": True, "original_timeout_seconds": 30.0},
        "original_native_capture": RAW.identity(capturepath), "original_before_HTTP": RAW.identity(beforepath),
        "native_output": native_identity, "new134_explicit_config_binding": native_proof,
        "independent11_fields_and_row_order_exact": True, "native_per_request_detail_hashes": detail_hashes,
        "full14x512_original_SSE_replayed": True, "all14_EOF_and_DONE": True,
        "strict511_HTTP_singleton_intervals_per_request": True,
        "untouched_reference": RAW.identity(referencepath), "untouched_original_reference_round": RAW.identity(origin(reference["original_raw_round"])),
        "all14x512_greedy_IDs_exact": True, "selected_token_LP_max_absolute_error": max(row["maximum_selected_token_LP_absolute_error"] for row in comparisons),
        "unchanged_LP_tolerance": 0.02, "all14_reference_comparisons": comparisons, "frozen135_reference_crosscheck": explicit_comparison,
        "actual_trajectory": trajectory, "actual_Graph": graph,
        "independent_original_staging_return_join": manual_stage, "frozen157_join_crosscheck": cross_stage,
        "actual_named_budget_observations": observations, "actual_configuration": configuration,
        "original_owned_NUMA_teardown": owned,
        "accepted_NoPD_pressure_points": 0, "capacity_result": False, "performance_result": False,
        "new_GPU_execution_by_reviewer": False, "MPU_P2P_proof": False,
        "old_failed126_status_modified": False, "original_raw_or_frozen_source_modified": False,
        "scope": "One baseline original126-cap case with barrierON now completes its actual original14-request prefill/ready/511GraphB14 cohort and matches the untouched old fixed-cohort98304 reference at exact full512 IDs/LP<=.02. This establishes this matched-cohort baseline diagnostic, not batch as the sole cause of old dynamic126 mismatch; dynamic NoPD, cross-arm mechanism, capacity frontier and throughput acceptance still require separate corresponding evidence.",
    }
    output = E / "barrier-samecap152-single173-independent184.json"
    C.write_new(output, result)
    print(json.dumps({"status": result["status"], "receipt": RAW.identity(output), "maximum_LP_error": result["selected_token_LP_max_absolute_error"], "accepted_NoPD_pressure_points": 0}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
