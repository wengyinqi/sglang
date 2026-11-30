"""Fresh controlled R14 samecap campaign; never authorizes dynamic pressure."""
import json
from pathlib import Path, PurePosixPath
import xml.etree.ElementTree as ET

import source017_barrier_samecap_diagnostic_contract153 as ORIGINAL_CONTRACT
import source017_barrier_samecap_diagnostic_runner152 as ORIGINAL_RUNNER
from source017_barrier_samecap_diagnostic_contract153 import *

PLAN_KIND = "source017_samecap_controlled_cohort_R14_plan_v1"
RAW_KIND = "source017_samecap_controlled_cohort_R14_raw_point_v1"
EXECUTION_KIND = "source017_samecap_controlled_cohort_R14_execution_v1"
SCOPE = "controlled_fixed_cohort_samecap"
CAP = 79104
BACKENDS = {"baseline": 402653184, "fused": 3842048, "combined": 3842048}
SHARED_PINS = {
    "source017_barrier_samecap_diagnostic_runner152.py": "35d6f04beac5b9fec529aa714e67472c965404925f806bd88eff5a6af0bbfe11",
    "source017_barrier_samecap_diagnostic_contract153.py": "27e0c0bcf283f30371dcc91153636b121fc33d90ee5020da0bf0d909ce108b4f",
}
SAMECAP_PINS = {
    "numeric/numeric-stream-capture.json": (129318926, "88004309da47eb6b70104c589b1b55162926c23f9e448171482c5dca7ba79e93"),
    "numeric/actual-inputs-before-HTTP.json": (2479001, "d6c51b298aeb1925a186685ac2f378e70e53571be50c5763ab6da4c4e306e6e8"),
    "numeric/external-native-configuration.json": (3842, "015ef2d7043644ad96eea64fada108d64301c0291c8d07f76abbca1f6f10bdf4"),
    "native.jsonl": (1084847, "3d408c9cb6d24c3fbb0a00cbe7bd27cc08c19bdde4931caef88904cfd17d422d"),
    "trace/forward-tp0-pp0-dpNone-pid143.jsonl": (637338, "fa917cbd8a6fd6eccdf42b29a1c6aa756a48afe248a2cef519fd0b8474afc191"),
    "trace/graphmode-forward-tp0-pp0-dpNone-pid143.ndjson": (411212, "3ff5453dacec38f172f9ad8143576848d5a8e2a231b90c6cfb3af6808e3a13fa"),
    "trace/staging157-forward-tp0-pp0-dpNone-pid143.ndjson": (1061399, "462e6d02db0bbf68be3f2b4935feb5c0fc002a8b199d61b663eef649a97e701d"),
    "barrier-samecap-diagnostic-rawpoint152.json": (186448, "8cd47c3eaa17f7a8ff3a68823dc55102d1f764c5ee2d900f4ddf5732b816153c"),
    "actual-server-info.json": (30014, "c38a4072061f26dd7f2575d4165b1ccbe495b651c1f27c71c4a0044a5d23ff47"),
}
SAMECAP_ROLES = {
    "capture": "numeric/numeric-stream-capture.json", "before_HTTP": "numeric/actual-inputs-before-HTTP.json",
    "native_configuration": "numeric/external-native-configuration.json", "native_output": "native.jsonl",
    "native_trace": "trace/forward-tp0-pp0-dpNone-pid143.jsonl",
    "Graph_sidecar": "trace/graphmode-forward-tp0-pp0-dpNone-pid143.ndjson",
    "staging_sidecar": "trace/staging157-forward-tp0-pp0-dpNone-pid143.ndjson",
    "raw_point": "barrier-samecap-diagnostic-rawpoint152.json", "server_info": "actual-server-info.json",
}
REVIEW184_PIN = (927164, "511f66b07ccd15be95a217d7fa9b46e17a893d6de7cc0e7ae87d51c23540f1e9")
BINDINGS = ("numeric_dependencies", "sampling_dependencies", "native_metadata_dependencies", "staging_observer_dependencies", "sampling_API_probe", "model_config", "model_config_copy", "reference_identity", "samecap_reference_identity", "samecap_reference_dependencies", "campaign_CPU_dependencies", "controlled_cohort_dependencies", "same_R_allocation_review", "R14_prerequisite", "original_R14_control")


def pin(path, expected):
    actual = identity(path)
    require((actual["bytes"], actual["sha256"]) == expected, "Original controlled reference bytes changed: " + str(path))
    return actual


def verify_shared():
    for module in (ORIGINAL_RUNNER, ORIGINAL_CONTRACT):
        require(identity(module.__file__)["sha256"] == SHARED_PINS[Path(module.__file__).name], "Reviewed152/153 changed")


def campaign_origin(path, args):
    if path.startswith("/evidence/"):
        return args.campaign_cpu_freeze.parent / path[len("/evidence/"):]
    if path.startswith("/out/"):
        return args.campaign_linux_receipt.parent / path[len("/out/"):]
    prefix = "/home/user/Workspace/mpu/xm-sparse-qwen-20261127-001/"
    if path.startswith(prefix):
        return Path("/results") / path[len(prefix):]
    return Path(path)


def verify_campaign_CPU(args):
    freeze, cpu = read(args.campaign_cpu_freeze), read(args.campaign_linux_receipt)
    require(freeze.get("kind") == "source017_controlled_samecap_campaign_CPU_freeze196_v1" and freeze.get("GPU_execution") is False and freeze.get("model_execution") is False, "New controlled CPU freeze required")
    require(cpu.get("kind") == "source017_controlled_samecap_actual_Linux_CPU198_v1" and cpu.get("status") == "passed_CPU_only" and cpu.get("GPU_execution") is False and cpu.get("model_execution") is False and cpu.get("container_removed") is True and cpu.get("container_exitcode") == 0, "Actual controlled Linux CPU completion required")
    require(same_bytes(cpu["expected_freeze"], identity(args.campaign_cpu_freeze)), "New CPU custody binds different freeze")
    require(cpu["source_before"] == cpu["source_after"] and set(cpu["source_before"]) == set(freeze["files"]), "Controlled CPU full closure changed")
    for name, row in freeze["files"].items():
        require(same_bytes(identity(args.campaign_cpu_freeze.parent / name), row) and same_bytes(cpu["source_before"][name], row), "Controlled CPU file changed: " + name)
    require(cpu["test_methods"] == freeze["expected_test_methods"] and cpu["test_names"] == freeze["expected_test_names"], "Controlled CPU test coverage changed")
    hc = cpu["actual_host_config"]
    require(hc["Runtime"] == "runc" and not hc["DeviceRequests"] and not hc["Devices"] and hc["NetworkMode"] == "none" and hc["CpusetCpus"] == "32-33" and hc["CpusetMems"] == "1" and hc["Memory"] == hc["MemorySwap"] == 4 << 30, "Controlled CPU isolation differs")
    raw = {}
    for row in cpu["raw_files"]:
        path = campaign_origin(row["path"], args)
        require(same_bytes(identity(path), row) and path.name not in raw, "Controlled CPU original raw differs")
        raw[path.name] = path
    for name in ("tests.xml", "before-inspect.json", "after-inspect.json", "gone-inspect.json", "CPU-tests197.json"):
        require(name in raw, "Missing controlled CPU raw: " + name)
    cases = list(ET.parse(raw["tests.xml"]).getroot().iter("testcase"))
    require([case.get("name") for case in cases] == freeze["expected_test_names"] and not any(list(case.iter(tag)) for case in cases for tag in ("error", "failure", "skipped")), "Controlled Linux XML missing complete tests")
    before, after = [read(raw[name]) for name in ("before-inspect.json", "after-inspect.json")]
    require(before["returncode"] == after["returncode"] == 0, "Actual controlled Docker inspect failed")
    before, after = json.loads(before["stdout"])[0], json.loads(after["stdout"])[0]
    require(before["Id"] == after["Id"] and before["Image"] == after["Image"] == "sha256:2e5dc318b02a18a16579bb6a9a25119db101108603bbe9a4074ac6e0b6090425" and before["HostConfig"] == hc, "Controlled CPU container/image identity differs")
    require(after["State"]["ExitCode"] == 0 and after["State"]["Running"] is False and after["State"]["OOMKilled"] is False and read(raw["gone-inspect.json"])["returncode"] == 1, "Controlled CPU terminal/removal differs")
    return {"freeze": identity(args.campaign_cpu_freeze), "Linux_CPU": identity(args.campaign_linux_receipt), "tools": {name: identity(args.campaign_cpu_freeze.parent / name) for name in freeze["files"]}}


def samecap_reference(args, ctx, numeric):
    root = args.samecap_reference_root
    dependencies = {role: pin(root / name, SAMECAP_PINS[name]) for role, name in SAMECAP_ROLES.items()}
    dependencies["independent_review"] = pin(args.samecap_review184, REVIEW184_PIN)
    review = read(args.samecap_review184)
    require(review.get("status") == "passed_single_baseline_samecap_fixed_cohort_full512_diagnostic", "Samecap173 needs original184 controlled review")
    capture = read(root / "numeric/numeric-stream-capture.json")
    native = root / "native.jsonl"
    trace = root / "trace/forward-tp0-pp0-dpNone-pid143.jsonl"
    config = root / "numeric/external-native-configuration.json"
    before = root / "numeric/actual-inputs-before-HTTP.json"
    raw = read(root / "barrier-samecap-diagnostic-rawpoint152.json")
    require(raw.get("status") == "passed_single_baseline_cohort_diagnostic_pending_independent_review" and raw.get("arm") == "baseline" and raw.get("R") == 14 and raw.get("source_marker") == MARKER and raw.get("capacity_result") is False, "Samecap original152 raw scope changed")
    require(raw["actual_trajectory"]["actual_decode_B_histogram"] == {"14": 511}, "Samecap reference does not cover all511 B14")
    reference = ORIGINAL_RUNNER.captured_reference(capture, ctx.prompts, 14, ctx.raw)
    numeric.compare_reference(capture, reference["input_ids"], reference["responses"], restored_before_HTTP_path=before, restored_native_trace_path=trace, restored_native_output_path=native, restored_native_configuration_path=config, restored_native_benchmark_path=args.source / "python/sglang/bench_serving.py")
    reference.update(reference_origin="original_samecap173_final_raw_SSE", physical_cap=CAP, controlled_fixed_cohort=True, origin_dependencies=dependencies, original_rawpoint=dependencies["raw_point"], capture_identity=dependencies["capture"], original_native_trace=dependencies["native_trace"], original_Graph_sidecar=dependencies["Graph_sidecar"], original_staging_sidecar=dependencies["staging_sidecar"], strict_original173_status_preserved=True, performance_result=False, capacity_result=False)
    return reference, dependencies


def validate_plan(plan):
    require(plan.get("kind") == PLAN_KIND and plan.get("experiment_scope") == SCOPE and plan.get("phase") == "pressure", "Only fresh controlled samecap kind accepted")
    require(type(plan.get("R")) is int and plan["R"] == plan.get("client_C") == 14 and plan.get("NoPD") is True and plan.get("NoPD_dynamic_pressure") is False, "Only controlled R14, no dynamic pressure")
    require(plan.get("source_marker") == MARKER and plan.get("source_core") == CORE and plan.get("source_benchmark") == BENCHMARK, "Controlled frozen runtime differs")
    require(plan.get("capacity_result") is False and plan.get("performance_result") is False and plan.get("samecap79104_all_arms") is True, "Controlled point cannot auto-accept performance/capacity")
    points = plan.get("points")
    expected = [(repeat, arm) for repeat, order in enumerate(ORDERS) for arm in order]
    require(isinstance(points, list) and [(row.get("repeat"), row.get("arm")) for row in points] == expected, "Exactly three rotating repeats/all three arms required")
    destinations = set()
    for point in points:
        arm = point["arm"]
        require(point.get("R") == point.get("client_C") == 14 and type(point.get("repeat")) is int, "Point R/repeat changed")
        require(type(point.get("max_total_tokens_cap")) is int and point["max_total_tokens_cap"] == CAP and point.get("calibrated_backend_bytes") == BACKENDS[arm] and point.get("cache_budget_bytes") == BUDGET - BACKENDS[arm], "Samecap/8GiB calibrated backend envelope changed")
        require(point.get("cohort_barrier") is True and type(point.get("cohort_timeout_seconds")) is float and point["cohort_timeout_seconds"] == 30.0 and point.get("requested_Graph") is True and point.get("actual_B") is None and point.get("required_actual_and_captured_B") == 14 and point.get("required_decode_forwards") == 511, "Controlled B14 Graph/staging/barrier scope changed")
        require(point.get("phase") == "pressure" and point.get("experiment_scope") == SCOPE and point.get("NoPD_dynamic_pressure") is False, "Point scope changed")
        require(point.get("owner_shape_contract") == owner_shapes(14, arm), "Same-R registered owner shape contract changed")
        validate_commands(point)
        require(isinstance(point.get("destination"), str) and point["destination"] not in destinations, "Fresh unique destination required")
        destinations.add(point["destination"])
    for key in BINDINGS:
        require(plan.get(key) is not None, "Missing fresh controlled binding: " + key)
    return plan


def option(argv, name):
    require(isinstance(argv, list) and argv.count(name) == 1 and argv.index(name) + 1 < len(argv), "Unique required command option missing: " + name)
    return argv[argv.index(name) + 1]


def validate_commands(point):
    server, client = point.get("server_command"), point.get("numeric_client_command")
    expected = {"--max-total-tokens": "79104", "--max-running-requests": "14", "--chunked-prefill-size": "4096", "--prefill-max-requests": "1", "--random-seed": "1729", "--tp-size": "1", "--dp-size": "1", "--pp-size": "1", "--dtype": "bfloat16", "--kv-cache-dtype": "bfloat16", "--decode-attention-backend": "flashinfer_hisparse", "--prefill-attention-backend": "flashinfer", "--xm-correctness-cohort-timeout-seconds": "30.0"}
    for name, value in expected.items():
        require(option(server, name) == value, "Controlled server option changed: " + name)
    for name in ("--xm-correctness-cohort-barrier", "--disable-radix-cache", "--disable-overlap-schedule"):
        require(server.count(name) == 1, "Controlled server required flag missing: " + name)
    require(not any(name in server for name in ("--disable-cuda-graph", "--enable-hierarchical-cache", "--enable-dp-attention", "--enable-mixed-chunk", "--disaggregation-mode")), "Unreviewed server mode is not controlled NoPD Graph")
    require(server[server.index("--cuda-graph-bs") + 1:] == [str(n) for n in range(1, 15)], "Exact Graph1..14 required")
    config = json.loads(option(server, "--hisparse-config"))
    arm = point["arm"]
    require(config == {"algorithm": "quest", "top_k": 2048, "device_buffer_size": 4096, "quest_page_size": 64, "backing_store": "cpu", "xm_fused_retrieval_attention": arm != "baseline", "xm_quest_bounds_offload": arm == "combined", "xm_quest_prefetch_mode": "lookahead" if arm == "combined" else "none", "xm_prefetch_protect": False, "xm_cache_hbm_budget_bytes": BUDGET - BACKENDS[arm], "host_to_device_ratio": 8}, "Controlled Quest arm/layout/budget changed")
    for name, value in {"--xm-request-slots": "14", "--xm-input-sha256": INPUT_SHA, "--random-input-len": "16384", "--random-output-len": "512", "--num-prompts": "14", "--max-concurrency": "14", "--request-rate": "inf", "--seed": "1729", "--warmup-requests": "0", "--dataset-name": "frozen-ids"}.items():
        require(option(client, name) == value, "Controlled native client option changed: " + name)
    require(Path(client[1]).name == "pressure_native_sampling_entry136.py" and client.count("--") == 1 and client.count("--output-details") == 1 and client.count("--flush-cache") == 1, "Original136 native full512 entry required")
    require(option(client, "--xm-native-trace-dir") == point["destination"] + "/trace" and option(client, "--xm-numeric-output-dir") == point["destination"] + "/numeric" and option(client, "--output-file") == point["destination"] + "/native.jsonl", "Native output namespace differs")
    require(option(client, "--xm-reference-json") == str(PurePosixPath(point["destination"]).parent / "references/Graph-baseline-full512.json") and option(client, "--frozen-ids-sha256") == INPUT_SHA, "Original067/client frozen IDs binding missing")
    return True


def validate_authorization(auth, plan_path, runner_path, R, phase):
    BASE.validate_authorization(auth, plan_path, runner_path, R, phase)
    plan = validate_plan(read(plan_path))
    require(R == 14 and phase == "pressure" and auth.get("experiment_scope") == SCOPE and auth.get("controlled_samecap_nine_points_only") is True, "New controlled9 root authorization required")
    require(auth.get("old115_or_ninepoint_pressure_retry_allowed") is False and auth.get("dynamic_NoPD_pressure_allowed") is False and auth.get("capacity_or_performance_acceptance_allowed") is False and auth.get("stop_on_failure") is True and auth.get("accept_without_final_independent_raw_review") is False, "Controlled stop/acceptance boundary missing")
    require(auth.get("contract_tool") == identity(__file__) and auth.get("exact_point_order") == [[row["repeat"], row["arm"]] for row in plan["points"]], "Controlled exact contract/order binding missing")
    for key in BINDINGS:
        require(auth.get(key) == plan[key], "Fresh controlled root binding missing: " + key)
    return auth
