"""External060 R14 pressure runner; strict source bootstrap attribution plus052 cleanup.

Default prepares a plan only. Missing complete original control or frozen
numeric/Linux CPU evidence writes a blocked plan, never an invented budget.
Execution additionally requires a root authorization binding the exact plan.
Derived from immutable041; native041 raw schema and budgets remain unchanged.
No source017 code, original control or failed attempt is modified.
"""
import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

BUDGET = 8589934592
R = 14
ARMS = ("baseline", "fused", "combined")
ORDERS = (("fused", "baseline", "combined"), ("combined", "fused", "baseline"), ("combined", "baseline", "fused"))
MARKER = {"source_commit": "3ca21f0089b30e13b254491f2b086f073ad11f10", "source_archive_sha256": "0398ab41b5220aa08fc083a3668541483bd967638270cea31e06cd45a9368e84", "provenance": "git_archive"}
CORE = {"files": 1973, "sha256": "d763476a8bc735c8197a9c0208a49493e0c4a66eb9c34974b46ccd5615fcade0"}
BENCHMARK_CORE = {"files": 174, "sha256": "3564e58dcd85ffbf8d787f7531442a42559cea5ff87a3c9f1d29d1c6295508d2"}
INPUT_SHA = "868559735e958776c93e9d9627148581c39084a694748f2015753d8e031091b5"
TOOLS_SHA = {
    "source017_large_cpu_control033.py": "aba39e3e61f561c3f4d178c86f07411d9c6c463dca451b3124ffcc431c9c108d",
    "source017_large_cpu_qkv_control036.py": "5380992c0ae3ddcfb807bbdb3948a661779303b028d79e1862caa1d8e4f6f4fc",
}
GRAPH_SHA = "87e5ee5c28ee6e97aa21b5c906c6326cd8dfb9fe4fedc2fd1fb8a0e16a5d3bb3"
NUMERIC_NAMES = {"pressure_native_bench_entry034.py", "pressure_stream_numeric034.py", "pressure_native_output_binding029.py"}
# Final043 frozen ownership helper. Root authorization remains separately
# required after the full original control and pressure CPU/Linux review.
TEARDOWN_SHA = "a78b85a9a5abdf40a1570c7be3269df706c99fe4b228adcc50810cb89c2916fc"
NUMA_SHA = "748d39984d7a2e5e16b944475bd33cb9ebc4f8ef57fe847f2208f1f0fadbb5fa"
PRESSURE_PLANNED_BACKING_SUMMARY_BYTES = 77315702784 + R * 266 * 98304
PRESSURE_HOST_RESERVE_BYTES = 12 << 30


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def rows(path):
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def identity(path):
    path = Path(path)
    data = path.read_bytes()
    return {"path": str(path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def same_identity(actual, expected):
    return all(actual[k] == expected[k] for k in ("bytes", "sha256"))


def benchmark_fingerprint(source):
    source = Path(source)
    files = sorted([p for p in (source / "benchmark").rglob("*") if p.is_file() and p.suffix in (".py", ".json")], key=lambda p: p.relative_to(source).as_posix())
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.relative_to(source).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return {"files": len(files), "sha256": digest.hexdigest()}


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n"); stream.flush(); os.fsync(stream.fileno())


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def unique_groups(shapes, reported_bytes):
    require(isinstance(shapes, dict) and shapes, "Missing named owner inventory")
    groups = {}
    for name, value in shapes.items():
        require(isinstance(name, str) and name and isinstance(value, dict), "Malformed named owner")
        group, size = value.get("allocation_group"), value.get("storage_bytes")
        require(type(group) is int and group >= 0 and type(size) is int and size >= 0, "Invalid named allocation group/size")
        entry = groups.setdefault(group, {"allocation_group": group, "storage_bytes": size, "alias_names": []})
        require(entry["storage_bytes"] == size, "Alias storage sizes disagree")
        entry["alias_names"].append(name)
    records = [groups[k] for k in sorted(groups)]
    require(type(reported_bytes) is int and sum(x["storage_bytes"] for x in records) == reported_bytes, "Unique named owner total differs from ledger")
    return records


def named_memory(capacity):
    ledger = capacity.get("gpu_memory_ledger", {})
    require(ledger.get("contract") == "qwen_quest_v1", "Missing Qwen named-cache ledger")
    cache_shapes = ledger.get("named_compute_shapes")
    cache = unique_groups(cache_shapes, ledger.get("named_compute_bytes"))
    backend = capacity.get("xm_fused_backend_memory", capacity.get("xm_attention_backend_memory"))
    require(isinstance(backend, dict), "Backend owner inventory was not observed")
    backend_shapes = backend.get("retained_gpu_pool_shapes")
    owners = unique_groups(backend_shapes, backend.get("retained_gpu_pool_bytes"))
    excluded = []
    for owner in owners:
        plan_names = [name for name in owner["alias_names"] if name.startswith("plan.")]
        if not plan_names:
            continue
        require(len(plan_names) == len(owner["alias_names"]), "Backend storage mixes registered plan and nonplan owners")
        for name in plan_names:
            cache_name = "fixed.coordinator.xm_fused_plan." + name.split(".", 1)[1]
            require(cache_name in cache_shapes, "Backend plan alias is absent from named cache")
            for key in ("shape", "dtype", "stride", "storage_offset", "storage_bytes"):
                require(cache_shapes[cache_name].get(key) == backend_shapes[name].get(key), "Backend/cache registered plan alias metadata differs")
        excluded.append(owner)
    extra = [owner for owner in owners if owner not in excluded]
    backend_bytes = sum(owner["storage_bytes"] for owner in extra)
    return {"cache_named_bytes": ledger["named_compute_bytes"], "backend_unique_bytes": backend_bytes,
            "named_total_bytes": ledger["named_compute_bytes"] + backend_bytes,
            "cache_groups": cache, "backend_groups": extra, "plan_groups_already_in_cache": excluded,
            "allocator_snapshot": copy.deepcopy(capacity.get("xm_allocator_snapshot")),
            "actual_pool_fields": {k: copy.deepcopy(capacity.get(k)) for k in ("physical_compute_slots", "compute_kv_bytes", "allocated_compute_kv_bytes", "backing_slots", "backing_kv_bytes", "allocated_backing_kv_bytes", "allocated_backing_quest_summary_bytes", "requested_capacity_ratio", "effective_capacity_ratio", "used_slots", "reserved_slots")},
            "other_observed_memory_fields": {k: copy.deepcopy(v) for k, v in capacity.items() if any(t in k.lower() for t in ("nvml", "torch", "graph_pool", "allocated_bytes", "reserved_bytes"))},
            "coverage": "Actual idle/control-plane registered persistent owners; active prefill/decode peak, weights, private Graph pools and absent torch/NVML fields are not inferred."}


def verify_budget(capacities, calibrated_backend):
    require(type(calibrated_backend) is int and 0 <= calibrated_backend < BUDGET, "Invalid measured backend calibration")
    require(capacities, "No actual capacity snapshots")
    observed = [named_memory(c) for c in capacities]
    maximum = max(x["backend_unique_bytes"] for x in observed)
    require(maximum <= calibrated_backend, "Backend grew beyond calibration; fail this attempt and create a separately authorized recalibration")
    require(all(x["cache_named_bytes"] <= BUDGET - calibrated_backend for x in observed), "Actual named cache exceeded configured cache budget; retain failed attempt")
    require(all(x["named_total_bytes"] <= BUDGET for x in observed), "Actual named cache+backend exceeded fixed8GiB; retain failed attempt")
    for snapshot in observed:
        snapshot["configured_cache_budget_bytes"] = BUDGET - calibrated_backend
        snapshot["same_snapshot_headroom_bytes"] = BUDGET - snapshot["named_total_bytes"]
    return {"status": "passed_observed_named8GiB", "fixed_named_total_ceiling_bytes": BUDGET,
            "measured_backend_calibration_bytes": calibrated_backend, "actual_backend_max_bytes": maximum,
            "actual_named_total_max_bytes": max(x["named_total_bytes"] for x in observed), "snapshots": observed,
            "coverage": observed[0]["coverage"]}



def validate_source_startup_policy060(info, command):
    require(not any(flag in command for flag in ("--skip-server-warmup", "--warmups", "--skip-tokenizer-init")),
            "Pressure060 must keep frozen default server warmup/tokenizer policy")
    states = info.get("internal_states")
    require(isinstance(states, list) and len(states) == 1, "Actual one-compute startup policy state required")
    for state in (info, *states):
        require(state.get("skip_server_warmup") is False and state.get("warmups") is None
                and state.get("skip_tokenizer_init") is False,
                "Actual default I6/O8 startup policy differs from frozen source")
    return {"skip_server_warmup": False, "warmups": None, "skip_tokenizer_init": False,
            "server_readiness": "Unique source I6/O8 at sequences0..7",
            "health": "Default /health separately observed I1/O1 before pressure",
            "source_scope": "Frozen source017 single Qwen compute, original policy unchanged"}


def pressure_startup_auxiliary060(forwards, pressure_ids, *, required):
    members = set(pressure_ids)
    extras = {rid for row in forwards for rid in row.get("request_ids", [])} - members
    if not extras:
        require(not required, "Production060 missing frozen default readiness/health trajectories")
        return {"warmup_request_id": None, "health_request_ids": [], "auxiliary_sequences": [],
                "scope": "No auxiliary rows in CPU fixtures; production requires default bootstrap"}
    health = sorted(rid for rid in extras if isinstance(rid, str) and rid.startswith("HEALTH_CHECK_"))
    warmup = extras - set(health)
    require(len(warmup) == 1 and len(health) <= 1,
            "Only one frozen readiness RID and one bootstrap health RID may be auxiliary")
    warmup_id = next(iter(warmup))
    require(isinstance(warmup_id, str) and warmup_id, "Invalid readiness RID")
    warm = [row for row in forwards if warmup_id in row.get("request_ids", [])]
    require(len(warm) == 8 and [row.get("sequence") for row in warm] == list(range(8))
            and all(row.get("request_ids") == [warmup_id] and row.get("success") is True for row in warm)
            and warm[0].get("forward_mode") == "extend" and warm[0].get("extend_lens") == [6]
            and all(row.get("forward_mode") == "decode" and row.get("extend_lens") is None for row in warm[1:]),
            "Frozen readiness must be unique successful I6/O8 sequences0..7")
    pressure_sequences = [row["sequence"] for row in forwards if members.intersection(row.get("request_ids", []))]
    require(pressure_sequences and min(pressure_sequences) > 7, "Readiness must finish before every pressure forward")
    auxiliary_sequences = list(range(8))
    for rid in health:
        try:
            stamp = float(rid.removeprefix("HEALTH_CHECK_"))
        except (ValueError, OverflowError):
            raise ValueError("Invalid source health timestamp")
        require(math.isfinite(stamp) and stamp > 0, "Invalid source health timestamp")
        selected = [row for row in forwards if rid in row.get("request_ids", [])]
        require(len(selected) == 1 and selected[0].get("request_ids") == [rid]
                and selected[0].get("success") is True
                and selected[0].get("forward_mode") == "extend"
                and selected[0].get("extend_lens") == [1]
                and 7 < selected[0]["sequence"] < min(pressure_sequences),
                "Health must be one successful I1/O1 extend before all pressure; no decode/mixing/late health")
        auxiliary_sequences.append(selected[0]["sequence"])
    require(not required or len(health) == 1, "Production060 missing its default bootstrap /health I1/O1")
    return {"warmup_request_id": warmup_id, "health_request_ids": health,
            "auxiliary_sequences": auxiliary_sequences,
            "all_before_first_pressure_sequence": min(pressure_sequences),
            "scope": "Default server readiness and /health are separately source-bound bootstrap. Their original native/Graph/inventory rows remain; they never enter Cx511 pressure/latency accounting."}


def validate_pressure_trace(native, request_ids, *, require_startup=False):
    require(native and native[0].get("type") == "session" and native[-1].get("type") == "idle_flush", "Incomplete pressure trace")
    session = native[0]
    require(all(session.get(k) == 1 for k in ("tp_size", "dp_size", "pp_size")) and session.get("disaggregation_mode") == "null", "Pressure must be singlecompute NoPD")
    require(session.get("disable_radix_cache") is True and session.get("disable_overlap_schedule") is True and session.get("speculative_algorithm") is None and session.get("enable_mixed_chunk") is False, "Unreviewed pressure scheduling path")
    require(len(request_ids) == R and len(set(request_ids)) == R, "Missing complete unique pressure RIDs")
    forwards = [row for row in native if row.get("type") == "forward"]
    require(forwards and [x.get("sequence") for x in forwards] == list(range(len(forwards))) and native[-1].get("last_sequence") == len(forwards) - 1, "Incomplete pressure forward sequence")
    startup = pressure_startup_auxiliary060(forwards, request_ids, required=require_startup)
    prefill = dict.fromkeys(request_ids, 0); decode = dict.fromkeys(request_ids, 0)
    members = set(request_ids); histogram = {}; sequences = []
    for row in forwards:
        ids = row.get("request_ids", [])
        require(ids and len(ids) == len(set(ids)) and row.get("success") is True, "Foreign, repeated or failed pressure forward")
        if row["sequence"] in startup["auxiliary_sequences"]:
            continue  # Original rows remain in full native/Graph/owner ledgers.
        require(set(ids) <= members, "Foreign, repeated or failed pressure forward")
        if row.get("forward_mode") == "extend":
            chunks = row.get("extend_lens")
            require(len(ids) <= 1 and isinstance(chunks, list) and len(chunks) == len(ids) and all(type(n) is int and 0 < n <= 4096 for n in chunks), "Pressure prefill violates one-request4096-chunk policy")
            for rid, count in zip(ids, chunks):
                prefill[rid] += count
                require(prefill[rid] <= 16384, "Pressure prefill exceeded complete frozen input")
        elif row.get("forward_mode") == "decode":
            require(all(prefill[rid] == 16384 for rid in ids), "Decode precedes complete request prefill")
            for rid in ids:
                decode[rid] += 1
            histogram[str(len(ids))] = histogram.get(str(len(ids)), 0) + 1
            sequences.append(row["sequence"])
        else:
            raise ValueError("Unknown pressure forward mode")
    require(prefill == dict.fromkeys(request_ids, 16384) and decode == dict.fromkeys(request_ids, 511), "Pressure missing complete perrequest16384/511 forward accounting")
    return {"status": "passed_complete_mixedB_pressure_trace", "request_slots_R": R, "client_concurrency_C": R,
            "actual_decode_B_histogram": histogram, "required_decode_sequences": sequences,
            "actual_B_is_not_inferred_from_C": True, "source_startup_auxiliary060": startup}


def verify_numeric_freeze(args):
    receipt = read(args.numeric_freeze)
    require(identity(args.numeric_freeze)["sha256"] == "c22768658d3e98ed9712636f7ef1d7693d721261a0a85eef0465c8d981181598", "Numeric034/029 freeze differs from independently checked final032")
    records = receipt.get("tool_files", receipt.get("files", receipt.get("identities", [])))
    require(isinstance(records, list), "Frozen numeric receipt must contain file identities")
    selected = {}
    for item in records:
        name = str(item.get("path", "")).replace("\\", "/").split("/")[-1]
        if name in NUMERIC_NAMES:
            require(name not in selected, "Duplicate numeric frozen member")
            actual = identity(args.numeric_tools / name)
            require(same_identity(actual, item), "Frozen pressure numeric/output adapter changed")
            selected[name] = actual
    require(set(selected) == NUMERIC_NAMES, "Complete034+029 frozen dependency identities required")
    require(identity(args.numeric_linux_receipt)["sha256"] == "8cc1a10fbf5cf952cb13f8160c830c9034456da22dce167203579f7d7bf4aa33", "Numeric actual Linux43 acceptance differs")
    linux = read(args.numeric_linux_receipt)
    require(linux.get("status") == "passed_CPU_only" and linux.get("container_exitcode") == 0 and linux.get("GPU_execution") is False and linux.get("model_execution") is False and linux.get("test_methods") == 43, "Actual Linux CPU numeric/output acceptance required")
    return {"freeze": identity(args.numeric_freeze), "Linux_CPU": identity(args.numeric_linux_receipt), "tools": selected}


def verify_teardown_dependency(args):
    require(isinstance(TEARDOWN_SHA, str) and len(TEARDOWN_SHA) == 64, "Final owned teardown043 freeze is pending")
    path = args.tools / "source017_owned_teardown043.py"
    actual = identity(path)
    require(actual["sha256"] == TEARDOWN_SHA, "Frozen owned teardown043 helper changed")
    return actual


def original_control(args, summary, control):
    root = args.control_root.resolve()
    result = read(root / "largeCPU-control033.json")
    require(result.get("status") == "success" and result.get("source_marker") == MARKER and result.get("source_fingerprint") == CORE, "Complete frozen R14 control has not passed")
    require(str(Path(result.get("actual_model_path", "")).resolve()) == str(Path(args.model).resolve()), "Pressure model path differs from complete original control")
    require(same_identity(identity(Path(args.model) / "config.json"), result.get("actual_model_config", {})), "Model config changed since complete original control")
    suite = read(root.parent / (root.name + "-QKV-suite036.json"))
    require(result.get("request_slots_R") == result.get("actual_B_target") == R and result.get("numeric_output_tokens_verified") == 512 and len(result.get("comparisons", [])) == 12, "Control R14/full512/twelve comparisons missing")
    require(suite.get("status") == "passed_original033_and_eager_baseline_QKV_capture" and suite.get("frozen033_unchanged") is True and same_identity(identity(root / "largeCPU-control033.json"), suite["original_control_manifest"]), "Complete036/QKV control identity missing")
    require(len(suite.get("snapshots", [])) == 8 and suite.get("capture_gate", {}).get("status") == "passed_eager_baseline_sameQKV_capture_metadata" and suite.get("native_binding", {}).get("status") == "passed_complete_native_QKV_sequence_RID_ordinal_binding", "Eight QKV/native binding gates missing")
    for item in suite["snapshots"]:
        require(same_identity(identity(item["path"]), item), "QKV snapshot changed")
    cases = result.get("cases", [])
    require(len(cases) == 3 and {x["arm"] for x in cases} == set(ARMS), "Incomplete three-arm original control")
    observer_identity = read(args.observer_dir / "identity.json")
    observer = load(args.observer_dir / "xm_graph_observer031.py", "xm_pressure041_graph")
    references = {}; inventories = {}; saved_rounds = {}; manifests = []
    for case in cases:
        require(case.get("status") == "success", "Failed original control arm")
        manifest_path = Path(case["native_manifest"])
        native_manifest = read(manifest_path)
        require(native_manifest.get("status") == "success", "Original native control manifest did not pass")
        manifests.append(identity(manifest_path))
        groups = native_manifest.get("groups", [])
        require(len(groups) == 2 and {g.get("eager") for g in groups} == {True, False}, "Both original eager/Graph controls required")
        arm = case["arm"]; inventories[arm] = []; saved_rounds[arm] = {}
        for group in groups:
            require(group.get("status") == "success", "Original native mode did not pass")
            native_args = NS(output_dir=manifest_path.parent, output_len=512, prefill_max_requests=1, chunked_prefill_size=4096)
            witnesses = case["all_generate_preHTTP_witnesses"]
            proof, _ = control.strict_trace_wrapper(summary, summary.verify_round_trace, observer, observer_identity, R, witnesses)(group, native_args, R)
            require(proof["actual_graph_perforward_join"]["status"] == "passed", "Actual original Graph sidecar gate missing")
            trace = rows(proof["trace"]["path"])
            caps = [x["capacity"] for x in trace if x.get("type") == "capacity"]
            require(caps, "No original actual backend inventory")
            for cap in caps:
                require(cap.get("physical_compute_slots") == 98304 and cap.get("backing_store") == "cpu", "Control physical pool/backend changed")
                inventories[arm].append({"mode": "eager" if group["eager"] else "Graph", "trace": identity(proof["trace"]["path"]), "memory": named_memory(cap)})
            records = [read(manifest_path.parent / (group["id"] + f"-round{n}.json")) for n in range(3)]
            for record in records:
                control.strict_raw_round(record, batch=R)
            saved_rounds[arm][group["eager"]] = records
            if arm == "baseline":
                references["eager" if group["eager"] else "Graph"] = {"source_marker": MARKER, "arm": "baseline", "request_slots_R": R, **records[0], "original_control_manifest": identity(manifest_path),
                    "original_raw_round": identity(manifest_path.parent / (group["id"] + "-round0.json")), "original_before_HTTP_binding": proof["before_HTTP_witness"]["full_round_payloads_before_HTTP"][0],
                    "original_native_trace": proof["trace"], "original_Graph_sidecar": proof["actual_graph_sidecar"],
                    "mode": "eager" if group["eager"] else "Graph", "scope": "Original FI CPU-DDR resident Quest fullcohort full512 reference"}
    for arm in ARMS[1:]:
        for eager in (True, False):
            for index in range(3):
                control.compare_raw_round(saved_rounds["baseline"][eager][index], saved_rounds[arm][eager][index], batch=R, compare=summary.CORRECTNESS.COMPARE.compare)
    return {"control": identity(root / "largeCPU-control033.json"), "QKV_suite": identity(root.parent / (root.name + "-QKV-suite036.json")), "native_manifests": manifests, "references": references, "inventories": inventories}


def frozen_source(args):
    for name, sha in TOOLS_SHA.items():
        require(identity(args.tools / name)["sha256"] == sha, "Frozen033/036 tool changed")
    control = load(args.tools / "source017_large_cpu_control033.py", "xm_pressure041_original033")
    require(read(args.source / ".mpu-source.json") == MARKER and control.posix_source_fingerprint(args.source) == CORE, "Frozen source017 marker/core changed")
    require(benchmark_fingerprint(args.source) == BENCHMARK_CORE, "Frozen source017 native benchmark code/config changed")
    require(identity(args.observer_dir / "identity.json")["sha256"] == GRAPH_SHA, "Frozen Graph031 identity changed")
    graph = read(args.observer_dir / "identity.json")
    require(Path(graph["source_root"]).resolve() == args.source.resolve(), "Graph observer source root differs")
    require(identity(args.observer_dir / "sitecustomize.py")["sha256"] == graph["sitecustomize_sha256"] and identity(args.observer_dir / "xm_graph_observer031.py")["sha256"] == graph["observer_sha256"], "Frozen Graph031 package changed")
    require(identity(args.input_json)["sha256"] == INPUT_SHA, "Frozen16K inputs changed")
    data = read(args.input_json)
    prompts = [x["input_ids"] for x in data["rows"][:R]]
    require(data.get("kind") == "mpu_frozen_token_ids" and len(prompts) == R and all(len(p) == 16384 and all(type(t) is int and t >= 0 for t in p) for p in prompts), "Completefirst14×16K inputs required")
    require(len({hashlib.sha256(json.dumps(p).encode()).hexdigest() for p in prompts}) == R, "Repeated first14 inputs")
    summary = load(args.source / "benchmark/xm_sparse/summary_batch_correctness.py", "xm_pressure041_frozen_summary")
    return control, summary, prompts


def native_configuration(summary, args, arm, cache_budget, destination):
    stage = summary.CAMPAIGN.recipe(arm, budget=cache_budget, cohort_barrier=False)
    stage_path = destination / "stage.json"
    write_new(stage_path, stage)
    _, parsed = summary.RUN.STAGE.parse_args(["--stage", str(stage_path), "--model", args.model, "--workload", str(args.workload),
        "--input-lens", "16384", "--concurrencies", str(R), "--num-prompts", str(R), "--output-len", "512", "--max-total-tokens", "98304",
        "--capacity-ratios", "8", "--cpu-capacity-ratio", "8", "--chunked-prefill-size", "4096", "--prefill-max-requests", "1",
        "--mem-fraction-static", "0.9", "--seed", "1729", "--port", str(args.port), "--warmup-requests", "1", "--repeats", "1", "--output-dir", str(destination)])
    # The frozen generic stage parser requires a positive client warmup count.
    # This standalone numeric adapter explicitly disables client warmup after
    # parsing;034 also enforces zero before invoking the original benchmark.
    parsed.warmup_requests = 0
    server = summary.RUN.STAGE.server_command(stage, parsed, "cpu", 16384, 8, eager=False)
    server += ["--cuda-graph-bs", *map(str, range(1, R + 1))]
    require("--xm-correctness-cohort-barrier" not in server, "Pressure must keep cohort barrier off")
    config = json.loads(server[server.index("--hisparse-config") + 1])
    require(config["xm_cache_hbm_budget_bytes"] == cache_budget and config["host_to_device_ratio"] == 8 and config["xm_prefetch_protect"] is False, "Pressure named budget/recipe differs")
    output = destination / "native.jsonl"
    client = summary.RUN.COMMON.benchmark_command(parsed, 16384, R, 0, output)
    require(client[:3] == [sys.executable, "-m", "sglang.bench_serving"], "Unexpected native client entry")
    reference = args.output_dir / "references/Graph-baseline-full512.json"
    wrapped = [sys.executable, str(args.numeric_tools / "pressure_native_bench_entry034.py"), "--xm-source-root", str(args.source),
        "--xm-input-json", str(args.input_json), "--xm-input-sha256", INPUT_SHA, "--xm-request-slots", str(R),
        "--xm-native-trace-dir", str(destination / "trace"), "--xm-numeric-output-dir", str(destination / "numeric"),
        "--xm-reference-json", str(reference), "--", *client[3:]]
    return {"stage": stage, "args": parsed, "server_command": server, "numeric_client_command": wrapped}


def prepare(args):
    require(not args.output_dir.exists(), "Every pressure/calibration plan requires a fresh output directory")
    report = {"kind": "source017_named8GiB_R14_direct_pressure_plan041", "status": "blocked_waiting_original_control_and_numeric_freeze", "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "source_marker": MARKER, "source_core": CORE, "named_total_ceiling_bytes": BUDGET, "R": R, "client_C": R,
        "actual_B": None, "mode": "Graph", "repeats": 3, "points": [], "backend_calibration": None,
        "GPU_execution": False, "capacity_result": False, "root_authorization_required": True,
        "scope": "Registered persistent cache/backend owners at actual idle observation points. No totalHBM limit, activephase peak, trainedKindex, MPU/P2P, SLO/cost or theoreticalmaximum claim.", "runner": identity(__file__)}
    args.output_dir.mkdir(parents=True, exist_ok=False)
    try:
        control, summary, prompts = frozen_source(args)
        numeric = verify_numeric_freeze(args)
        teardown_dependency = verify_teardown_dependency(args)
        original = original_control(args, summary, control)
        require(original["references"]["Graph"]["input_ids"] == original["references"]["eager"]["input_ids"] == prompts, "Reference first14 input values/order differ")
        report["numeric_dependencies"] = numeric
        report["owned_teardown_dependency"] = teardown_dependency
        report["original_control"] = {k: v for k, v in original.items() if k not in ("references", "inventories")}
        calibration = {arm: {"max_backend_unique_bytes": max(x["memory"]["backend_unique_bytes"] for x in original["inventories"][arm]), "observed_inventory": original["inventories"][arm]} for arm in ARMS}
        for arm in ARMS:
            measured = calibration[arm]["max_backend_unique_bytes"]
            require(0 <= measured < BUDGET, "Original measured backend exhausts8GiB")
            calibration[arm]["cache_budget_bytes"] = BUDGET - measured
        report["backend_calibration"] = calibration
        write_new(args.output_dir / "calibration.json", calibration)
        for mode, reference in original["references"].items():
            write_new(args.output_dir / "references" / (mode + "-baseline-full512.json"), reference)
        report["reference_identities"] = {mode: identity(args.output_dir / "references" / (mode + "-baseline-full512.json")) for mode in ("Graph", "eager")}
        for repeat, order in enumerate(ORDERS):
            for arm in order:
                destination = args.output_dir / f"repeat{repeat}-{arm}"
                settings = native_configuration(summary, args, arm, calibration[arm]["cache_budget_bytes"], destination)
                report["points"].append({"arm": arm, "repeat": repeat, "R": R, "client_C": R, "actual_B": None, "mode": "Graph", "status": "planned",
                    "destination": str(destination), "cache_budget_bytes": calibration[arm]["cache_budget_bytes"], "calibrated_backend_bytes": calibration[arm]["max_backend_unique_bytes"],
                    "stage_identity": identity(destination / "stage.json"), "server_command": settings["server_command"], "numeric_client_command": settings["numeric_client_command"]})
        report["calibration_identity"] = identity(args.output_dir / "calibration.json")
        report["status"] = "ready_pending_explicit_root_authorization"
    except (ValueError, OSError, ImportError, KeyError, TypeError) as error:
        report["failure"] = type(error).__name__ + ": " + str(error)
    write_new(args.output_dir / "pressure-plan041.json", report)
    print(json.dumps({"status": report["status"], "plan": identity(args.output_dir / "pressure-plan041.json"), "GPU_started": False}, indent=2))
    return 0 if report["status"] == "ready_pending_explicit_root_authorization" else 2


def authorize(args, report):
    require(sys.platform == "linux", "Execution requires Linux; default preparation never requests a GPU")
    require(report.get("status") == "ready_pending_explicit_root_authorization", "Unready pressure plan cannot execute")
    require(args.root_authorization is not None, "Explicit future root pressure authorization required")
    auth = read(args.root_authorization)
    require(auth.get("authorized_by") == "/root" and auth.get("gpu_execution_allowed") is True and auth.get("only_R14_named8GiB_pressure") is True and auth.get("larger_R_authorized") is False, "ExactR14-only root authorization required")
    require(same_identity(identity(args.output_dir / "pressure-plan041.json"), auth.get("plan", {})) and same_identity(identity(__file__), auth.get("runner", {})), "Root pressure plan/runner authorization hashes differ")
    require(same_identity(identity(args.output_dir / "calibration.json"), report["calibration_identity"]), "Calibration changed")
    require(len(report["points"]) == 9 and [(p["repeat"], p["arm"]) for p in report["points"]] == [(i, arm) for i, order in enumerate(ORDERS) for arm in order], "Unreviewed pressure point schedule")
    require(all(p.get("R") == p.get("client_C") == R and p.get("mode") == "Graph" and p.get("actual_B") is None for p in report["points"]), "Pressure scope must remain R14/C14 with observed actualB and requestedGraph")
    return auth


def pressure_capacity_contract():
    return {"minimum_required_bytes": PRESSURE_PLANNED_BACKING_SUMMARY_BYTES + PRESSURE_HOST_RESERVE_BYTES,
            "effective_allowed_nodes": [0], "planned_backing_and_summary_bytes": PRESSURE_PLANNED_BACKING_SUMMARY_BYTES,
            "host_reserve_bytes": PRESSURE_HOST_RESERVE_BYTES,
            "scope": "Original041 conservative physical98304/r8/R14/P266 summary plus12GiB host reserve; unchanged before launch and after native stop"}


def pressure_capacity_observation(args):
    path = args.tools / "source017_numa_preflight.py"
    require(identity(path)["sha256"] == NUMA_SHA, "Frozen NUMA tool changed")
    numa = load(path, "xm_pressure041_NUMA")
    allowed, nodes, cgroup, remaining, global_info = numa.observe_linux()
    require(allowed == [0], "Pressure must run in the original NUMA0 cpuset")
    gate = numa.check_capacity(nodes, PRESSURE_PLANNED_BACKING_SUMMARY_BYTES, PRESSURE_HOST_RESERVE_BYTES, remaining)
    contract = pressure_capacity_contract()
    require(gate.get("minimum_required_bytes") == contract["minimum_required_bytes"], "Pressure NUMA minimum budget changed")
    return {**gate, "effective_allowed_nodes": allowed, "raw_nodes": nodes, "raw_cgroup": cgroup, "global_context_only": global_info,
            "frozen_capacity_contract": contract}



def observe_created_owned_identity052(teardown, process):
    """Bind a just-created Popen before full capture; never grant stale ownership."""
    require(type(process.pid) is int and process.pid > 1 and process.poll() is None,
            "Just-created original Popen must still be live")
    observed = teardown.observe_process_identity(process.pid)
    require(isinstance(observed, dict) and observed.get("pid") == process.pid
            and observed.get("pgid") == process.pid and observed.get("session_id") == process.pid
            and type(observed.get("starttime_clock_ticks")) is int
            and observed["starttime_clock_ticks"] > 0 and observed.get("state") != "Z"
            and os.getpgid(process.pid) == process.pid,
            "Just-created original Popen/session identity is not verified")
    return {"pid": process.pid, "pgid": process.pid, "session_id": process.pid,
            "starttime_clock_ticks": observed["starttime_clock_ticks"],
            "python_process_object_id": id(process), "raw_proc_identity": observed}


def start_owned_point052(common, native_args, point, attempt, teardown, log, *, env_updates):
    """Return only a captured owner; capture failure gets original stop once if verified."""
    process = common.start_server(native_args, point["server_command"], log,
                                  trace_dir=Path(point["destination"]) / "trace",
                                  env_updates=env_updates)
    created_identity = None
    try:
        created_identity = observe_created_owned_identity052(teardown, process)
        proof = capture_owned_point(process, point, attempt, teardown)
        require(proof.get("owned_leader_starttime_clock_ticks")
                == created_identity["starttime_clock_ticks"],
                "Created Popen identity changed during full ownership capture")
        return process, proof
    except BaseException as capture_error:
        failure = {"kind": "pressure052_immediate_owned_start_capture_failure",
                   "status": "failed_ownership_capture", "arm": point.get("arm"),
                   "repeat": point.get("repeat"),
                   "failure": type(capture_error).__name__ + ": " + str(capture_error),
                   "created_owned_identity": created_identity,
                   "original_cleanup_stop_called": False, "helper_sent_new_signals": False,
                   "next_server_allowed": False, "owned_release_or_RAM_pass": False}
        if created_identity is not None:
            try:
                fresh = observe_created_owned_identity052(teardown, process)
                failure["fresh_identity_before_cleanup"] = fresh
                require({k: v for k, v in fresh.items() if k != "raw_proc_identity"}
                        == {k: v for k, v in created_identity.items() if k != "raw_proc_identity"},
                        "Created owned Popen/PID/session/starttime changed before capture-failure cleanup")
                failure["original_cleanup_stop_called"] = True
                common.stop_server(process)
            except BaseException as cleanup_error:
                failure["cleanup_observation_or_original_stop_error"] = (
                    type(cleanup_error).__name__ + ": " + str(cleanup_error))
        attempt["ownership_capture_failure052"] = failure
        receipt = Path(point["destination"]) / "owned-startcapture-failure052.json"
        try:
            write_new(receipt, failure)
            attempt["ownership_capture_failure_receipt052"] = identity(receipt)
        except BaseException as receipt_error:
            attempt["ownership_capture_failure_receipt_error052"] = (
                type(receipt_error).__name__ + ": " + str(receipt_error))
        # The caller never receives this Popen, so its finally cannot repeat stop.
        # Retain capture/cleanup details, stop the point queue and write its terminal.
        raise RuntimeError("Owned start capture failed052: " + failure["failure"]) from capture_error


def capture_owned_point(process, point, attempt, teardown):
    proof = teardown.capture_owned_identity(process)
    require(isinstance(proof, dict) and proof.get("python_process_object_id") == id(process), "Start proof must bind the actual unchanged Popen object")
    path = Path(point["destination"]) / "owned-startproof043.json"
    write_new(path, proof)
    attempt["owned_startproof"] = identity(path)
    return proof


def stop_owned_point(args, common, process, point, attempt, teardown, ownership_proof):
    require(isinstance(ownership_proof, dict), "Start-time ownership proof is required for production teardown")
    receipt = Path(point["destination"]) / "owned-teardown043.json"
    try:
        return teardown.stop_and_wait_owned(common.stop_server, process, receipt_path=receipt,
            capacity_observer=lambda: pressure_capacity_observation(args), capacity_contract=pressure_capacity_contract(), timeout_seconds=60,
            ownership_proof=ownership_proof)
    finally:
        if receipt.is_file():
            attempt["owned_teardown"] = identity(receipt)
        poll = receipt.with_suffix(".ndjson")
        if poll.is_file():
            attempt["owned_teardown_observations"] = identity(poll)


def fresh_prestart(args, point):
    record = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), "status": "failed_fresh_prestart", "arm": point["arm"], "repeat": point["repeat"]}
    try:
        gate = pressure_capacity_observation(args)
        record.update(allowed_nodes=gate["effective_allowed_nodes"], nodes=gate["raw_nodes"], cgroup=gate["raw_cgroup"], global_context_only=gate["global_context_only"])
        record["NUMA0"] = gate
        require(gate["status"] == "passed_preflight", "Fresh pressure NUMA0 gate failed")
        query = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True, text=True)
        record.update(GPU_query_returncode=query.returncode, GPU_query_stdout=query.stdout, GPU_query_stderr=query.stderr)
        require(query.returncode == 0 and not query.stdout.splitlines(), "GPU must be idle before each pressure server")
        record["status"] = "passed_fresh_prestart"
    except (ValueError, OSError, ImportError) as error:
        record["failure"] = type(error).__name__ + ": " + str(error)
        raise
    finally:
        write_new(Path(point["destination"]) / "prestart041.json", record)
    return record


def execute(args):
    plan = read(args.output_dir / "pressure-plan041.json")
    auth = authorize(args, plan)
    control, summary, prompts = frozen_source(args)
    require(verify_numeric_freeze(args) == plan["numeric_dependencies"], "Pressure numeric dependencies drifted")
    require(verify_teardown_dependency(args) == plan["owned_teardown_dependency"], "Pressure owned teardown dependency drifted")
    teardown = load(args.tools / "source017_owned_teardown043.py", "xm_pressure041_teardown043")
    original = original_control(args, summary, control)
    require({k: v for k, v in original.items() if k not in ("references", "inventories")} == plan["original_control"], "Original full512 control changed after calibration")
    observer = load(args.observer_dir / "xm_graph_observer031.py", "xm_pressure041_observer")
    graph_identity = read(args.observer_dir / "identity.json")
    for mode, item in plan["reference_identities"].items():
        require(same_identity(identity(args.output_dir / "references" / (mode + "-baseline-full512.json")), item), "Full512 reference changed after pressure plan")
    sys.path.insert(0, str(args.numeric_tools))
    numeric = load(args.numeric_tools / "pressure_stream_numeric034.py", "xm_pressure041_numeric")
    execution = {"kind": "source017_named8GiB_R14_pressure_execution041", "status": "running", "plan": identity(args.output_dir / "pressure-plan041.json"), "root_authorization": identity(args.root_authorization), "points": [], "capacity_result": False}
    write_new(args.output_dir / "execution-start041.json", execution)
    failure = None
    for point in plan["points"]:
        destination = Path(point["destination"]); process = None; ownership_proof = None
        attempt = {"kind": "source017_named8GiB_direct_pressure_raw_point041", "status": "failed", "source_marker": MARKER,
            "case_id": f"R14-Graph-repeat{point['repeat']}-{point['arm']}", "arm": point["arm"], "repeat": point["repeat"], "R": R, "client_C": R,
            "actual_B": None, "plan_point": point, "plan_identity": identity(args.output_dir / "pressure-plan041.json"), "stage_identity": point["stage_identity"],
            "calibration_identity": plan["calibration_identity"], "reference_identity": plan["reference_identities"]["Graph"], "original_control": plan["original_control"],
            "numeric_dependencies": plan["numeric_dependencies"], "capacity_result": False}
        try:
            require(same_identity(identity(destination / "stage.json"), point["stage_identity"]), "Pressure recipe changed")
            stage = read(destination / "stage.json")
            require(stage == summary.CAMPAIGN.recipe(point["arm"], budget=point["cache_budget_bytes"], cohort_barrier=False), "Pressure stage differs from frozen recipe")
            prestart = fresh_prestart(args, point)
            native_args = NS(stage=destination / "stage.json", port=args.port, trace_timeout=120, startup_timeout=600, max_total_tokens=98304)
            with (destination / "server.log").open("x", encoding="utf-8") as log:
                process, ownership_proof = start_owned_point052(summary.RUN.COMMON, native_args, point, attempt, teardown, log, env_updates={"PYTHONPATH": str(args.observer_dir) + os.pathsep + str(args.source / "python"), "SGLANG_XM_GRAPH_OBSERVER_ENABLED": "1", "SGLANG_XM_GRAPH_OBSERVER_IDENTITY": str(args.observer_dir / "identity.json"), "SGLANG_XM_LOCAL_QKV_CONFIG": ""})
                summary.RUN.COMMON.wait_ready(process, args.port, 600)
                info = summary.RUN.COMMON.request_json(args.port, "get_server_info")
                write_new(destination / "actual-server-info.json", info)
                attempt["actual_server_info"] = identity(destination / "actual-server-info.json")
                require(info.get("xm_correctness_cohort_barrier", False) is False and summary.RUN.decode_graph_enabled(info) is True, "Pressure actual cohort/Graph mode differs")
                attempt["actual_default_startup_policy060"] = validate_source_startup_policy060(info, point["server_command"])
                control.validate_server_info(info, R, capture_shapes=list(range(1, R + 1)))
                configured = json.loads(point["server_command"][point["server_command"].index("--hisparse-config") + 1])
                for actual_state in (info, *info["internal_states"]):
                    actual_config = actual_state.get("hisparse_config")
                    if isinstance(actual_config, str): actual_config = json.loads(actual_config)
                    require(actual_config == configured, "Top/internal actual HiSparse budget/recipe differs from exact command")
                capacity_rows = summary.RUN.wait_capacities(destination / "trace", stage, native_args, "cpu", 8)
                attempt["initial_registered_owner_inventory"] = [named_memory(c) for c in capacity_rows]
                verify_budget(capacity_rows, point["calibrated_backend_bytes"])
                require(not (destination / "native.jsonl").exists() and not (destination / "numeric").exists(), "Fresh pressure output identities required")
                env = summary.RUN.COMMON.subprocess_env(); env["PYTHONPATH"] = str(args.numeric_tools) + os.pathsep + env.get("PYTHONPATH", "")
                client = subprocess.run(point["numeric_client_command"], cwd=args.source, env=env, text=True, capture_output=True)
                write_new(destination / "client-terminal041.json", {"returncode": client.returncode, "stdout": client.stdout, "stderr": client.stderr, "exact_argv": point["numeric_client_command"]})
                attempt["client_terminal"] = identity(destination / "client-terminal041.json")
                require(client.returncode == 0, "Native numeric pressure failed; keep original terminal/capture and stop")
                capture = read(destination / "numeric/numeric-stream-capture.json")
                reference = read(args.output_dir / "references/Graph-baseline-full512.json")
                proof = numeric.compare_reference(capture, reference["input_ids"], reference["responses"])
                trace_path = Path(capture["native_idle"]["native_trace"]["path"])
                native = rows(trace_path)
                rids = [x["request_id"] for x in capture["requests"]]
                trace_proof = validate_pressure_trace(native, rids, require_startup=True)
                sidecar = trace_path.with_name("graphmode-" + trace_path.stem + ".ndjson")
                graph_proof = observer.validate_join(native, rows(sidecar), expected_graph=True, required_sequences=trace_proof["required_decode_sequences"], request_slots_R=R, expected_identity=graph_identity)
                all_caps = [x["capacity"] for x in native if x.get("type") == "capacity"]
                attempt["all_registered_owner_inventory"] = [named_memory(c) for c in all_caps]
                budget_proof = verify_budget(all_caps, point["calibrated_backend_bytes"])
                attempt.update(status="passed_direct_numeric_trace_observed_budget", full512_numeric=proof, actual_trace=trace_proof, actual_Graph=graph_proof, observed_budget=budget_proof,
                    native_trace=identity(trace_path), Graph_sidecar=identity(sidecar), original_native_output=identity(destination / "native.jsonl"), numeric_capture=identity(destination / "numeric/numeric-stream-capture.json"),
                    numeric_before_HTTP=capture["before_HTTP"], HTTP_numeric_frame_timing=identity(destination / "numeric/HTTP-numeric-frame-timing.json"),
                    actual_B_histogram=trace_proof["actual_decode_B_histogram"], capacity_result=False,
                    scope="Raw eligible point only. Separate strict independent raw review and stable-window/SLO analysis are required before capacity/report acceptance.")
        except (ValueError, RuntimeError, OSError, ImportError, KeyError) as error:
            failure = type(error).__name__ + ": " + str(error); attempt["failure"] = failure
            attempt["next_action"] = "Retain failed attempt; no automatic budget/tolerance/timeout change or recalibration. New calibration/authorization requires fresh identities."
        finally:
            if process is not None:
                try:
                    stop_owned_point(args, summary.RUN.COMMON, process, point, attempt, teardown, ownership_proof)
                except BaseException as error:
                    teardown_failure = type(error).__name__ + ": " + str(error)
                    attempt.update(status="failed", owned_teardown_failure=teardown_failure)
                    failure = failure or teardown_failure
                    attempt["next_action"] = "Retain original failure and teardown evidence; no next server, extra kill, cache drop, NUMA placement/budget change, or automatic retry."
            write_new(destination / "raw-point041.json", attempt)
            execution["points"].append(identity(destination / "raw-point041.json"))
        if failure:
            break
    execution.update(source_core_after=control.posix_source_fingerprint(args.source), source_benchmark_after=benchmark_fingerprint(args.source))
    if execution["source_core_after"] != CORE or execution["source_benchmark_after"] != BENCHMARK_CORE:
        failure = failure or "Frozen source/benchmark changed during pressure; retained failed terminal"
    execution.update(status="failed" if failure else "completed_pending_independent_raw_review", failure=failure)
    write_new(args.output_dir / "execution-terminal041.json", execution)
    return 2 if failure else 0


def parse(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True); p.add_argument("--tools", type=Path, required=True)
    p.add_argument("--model", required=True); p.add_argument("--workload", type=Path, required=True)
    p.add_argument("--input-json", type=Path, required=True); p.add_argument("--control-root", type=Path, required=True)
    p.add_argument("--observer-dir", type=Path, required=True); p.add_argument("--numeric-freeze", type=Path, required=True)
    p.add_argument("--numeric-tools", type=Path, required=True)
    p.add_argument("--numeric-linux-receipt", type=Path, required=True); p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--port", type=int, default=30000); p.add_argument("--root-authorization", type=Path)
    p.add_argument("--execute", action="store_true")
    args = p.parse_args(argv)
    require(type(args.port) is int and 0 < args.port < 65536, "Invalid server port")
    return args


if __name__ == "__main__":
    selected = parse()
    raise SystemExit(execute(selected) if selected.execute else prepare(selected))
