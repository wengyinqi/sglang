"""Calibrate and plan Qwen native-DMA capacity under one named HBM budget.

Default operation writes plans only. Calibration uses real same-R owner
snapshots; cache, attention workspace, Torch allocator and NVML have distinct
ledgers. Native RM control bytes already belong to the cache ledger.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARMS = (
    "baseline",
    "fused-resident-full",
    "gpucommand-combined-resident-full-protected",
)
CONCURRENCIES = (8, 16, 24)
INPUT_LEN, OUTPUT_LEN, NUM_PROMPTS, BACKING_RATIO = 32768, 512, 32, 8
SERVER_CONTEXT_LEN = INPUT_LEN + OUTPUT_LEN + 2
REQUEST_MAP_CONTEXT_LEN = SERVER_CONTEXT_LEN + 4
PAGE, KV_ROW_BYTES, NAMED_BUDGET = 64, 98304, 8 << 30
CALIBRATION_KIND = "xm_phase1_capacity_calibration_v1"
CAPACITY_KIND = "xm_phase1_named_capacity_plan_v1"


def load(name):
    spec = importlib.util.spec_from_file_location(
        "phase1_capacity_" + name, HERE / (name + ".py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BATCH = load("batched_dma_campaign").load_campaign()
ANALYZE = load("analyze")
PHASE1 = load("phase1_campaign")


def require(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    BATCH.write(path, value)


def identity(path):
    return {"path": str(Path(path).resolve()), **BATCH.identity(path)}


class EvidenceRestore:
    """Resolve explicit restored locations without weakening content identities."""

    def __init__(self, path_maps=(), *, source_binding=None):
        self.path_maps = []
        self.bindings = []
        self.source_binding = source_binding
        for declaration in path_maps:
            old, separator, new = declaration.partition("=")
            require(separator and old and new, "Path maps must be OLD=NEW")
            self.path_maps.append((old.replace("\\", "/").rstrip("/"), Path(new)))
        self.path_maps.sort(key=lambda item: len(item[0]), reverse=True)

    def resolve(self, declared, local=None):
        candidates = []
        if local is not None:
            candidates.append((Path(local), "restored_campaign_relative"))
        normalized = str(declared).replace("\\", "/")
        for old, new in self.path_maps:
            if normalized == old or normalized.startswith(old + "/"):
                candidates.append(
                    (new / normalized[len(old) :].lstrip("/"), "explicit_path_map")
                )
        candidates.append((Path(declared), "declared_path"))
        for path, method in candidates:
            if path.is_file():
                return path.resolve(), method
        raise ValueError("Missing restored evidence: " + str(declared))

    def bind(self, expected, *, declared=None, local=None, label="Evidence"):
        require(
            isinstance(expected, dict)
            and isinstance(expected.get("sha256"), str)
            and len(expected["sha256"]) == 64
            and type(expected.get("bytes")) is int
            and expected["bytes"] >= 0,
            label + " requires SHA256 and byte count",
        )
        declared = declared or expected.get("path")
        require(isinstance(declared, str) and declared, label + " has no declared path")
        path, method = self.resolve(declared, local)
        actual = BATCH.identity(path)
        require(
            all(actual[key] == expected[key] for key in ("sha256", "bytes")),
            label + " changed after restoration",
        )
        binding = {
            "declared_path": declared,
            "resolved_path": str(path),
            "resolution": method,
            **actual,
        }
        self.bindings.append(binding)
        return path, {"path": str(path), **binding}


def restored_source_binding(path):
    """Hash the frozen archive itself; never canonicalize current runtime bytes."""
    archive = identity(path)
    require(
        archive["sha256"] == PHASE1.SOURCE_ARCHIVE_SHA256,
        "Restored source archive differs from the frozen phase1 archive",
    )
    suffixes = (".py", ".cu", ".cuh", ".h", ".hpp", ".cpp", ".cc")
    members = {}
    with tarfile.open(path, "r:*") as source:
        for member in source:
            if (
                member.isfile()
                and member.name.startswith("python/sglang/")
                and Path(member.name).suffix in suffixes
            ):
                require(member.name not in members, "Duplicate archived core file")
                members[member.name] = hashlib.sha256(
                    source.extractfile(member).read()
                ).digest()
    digest = hashlib.sha256()
    for name, value in sorted(members.items()):
        digest.update(name.encode() + b"\0")
        digest.update(value)
    fingerprint = {"files": len(members), "sha256": digest.hexdigest()}
    require(
        fingerprint == PHASE1.CORE_FINGERPRINT,
        "Restored source archive has a different model core",
    )
    return {
        "binding_method": "frozen_archive_bytes_offline_review",
        "core_commit": PHASE1.CORE_COMMIT,
        "source_archive": {
            **archive,
            "declared_path": str(path),
            "resolved_path": str(Path(path).resolve()),
        },
        "core_fingerprint": fingerprint,
        "GPU_execution": False,
        "linux_execution_requires_actual_fingerprint": PHASE1.CORE_FINGERPRINT,
    }


def positive(value, name):
    require(type(value) is int and value > 0, name + " must be a positive integer")
    return value


def _command(stage_path, evidence_dir, settings, concurrency, token_cap):
    return [
        sys.executable,
        str(BATCH.TOOLS / "run.py"),
        "--stage",
        str(stage_path),
        "--model",
        settings["model"],
        "--workload",
        settings["workload"],
        "--output-dir",
        str(evidence_dir),
        "--input-lens",
        str(INPUT_LEN),
        "--output-len",
        str(OUTPUT_LEN),
        "--concurrencies",
        str(concurrency),
        "--num-prompts",
        str(NUM_PROMPTS),
        "--repeats",
        "1",
        "--max-total-tokens",
        str(token_cap),
        "--capacity-ratios",
        str(BACKING_RATIO),
        "--cpu-capacity-ratio",
        str(BACKING_RATIO),
        "--chunked-prefill-size",
        "4096",
        "--prefill-max-requests",
        "1",
        "--mem-fraction-static",
        "0.9",
        "--warmup-requests",
        "1",
        "--seed",
        "1729",
        "--port",
        str(settings["port"]),
    ]


def _case(root, settings, arm, concurrency, repeat, *, budget=None, cap=98304):
    case_id = f"{arm}-c{concurrency}-r{repeat}"
    destination = root / case_id
    stage = BATCH.recipe(arm, budget=budget, cohort_barrier=False)
    # Bootstrap is a cap, not an assertion that profiling must allocate it all.
    stage["physical_budget_exact"] = False
    require("server_options" not in stage, "Capacity must keep the cohort barrier off")
    config = stage["variants"]["cpu"]["hisparse_config"]
    require(
        config["top_k"] == 2048 and config["device_buffer_size"] == 4096,
        "Capacity selector and hot buffer must remain fixed",
    )
    stage_path, evidence = destination / "stage.json", destination / "evidence"
    return {
        "id": case_id,
        "arm": arm,
        "global_repeat": repeat,
        "client_concurrency": concurrency,
        "num_prompts": NUM_PROMPTS,
        "stage": stage,
        "stage_path": str(stage_path),
        "evidence_dir": str(evidence),
        "status": "planned",
        "command": _command(stage_path, evidence, settings, concurrency, cap),
    }


def calibration_plan(args):
    root = args.output_dir.resolve()
    require(not root.exists(), "Use a new output directory for calibration")
    positive(args.calibration_token_cap, "calibration token cap")
    require(
        args.calibration_token_cap % PAGE == 0, "Calibration cap must be page aligned"
    )
    require(args.workload.is_file(), "A frozen workload manifest is required")
    settings = {
        "model": args.model,
        "workload": str(args.workload.resolve()),
        "port": args.port,
        "input_lens": [INPUT_LEN],
        "output_len": OUTPUT_LEN,
        "concurrencies": list(CONCURRENCIES),
        "num_prompts": NUM_PROMPTS,
        "capacity_ratio": BACKING_RATIO,
        "repeats": 1,
        "disable_cuda_graph": False,
        "xm_correctness_cohort_barrier": False,
        "named_hbm_budget_bytes": NAMED_BUDGET,
        "calibration_token_cap": args.calibration_token_cap,
    }
    return {
        "schema_version": 1,
        "kind": CALIBRATION_KIND,
        "phase": "capacity_calibration",
        "status": "planned",
        "source_fingerprint": BATCH.source_fingerprint(),
        "workload_identity": BATCH.identity(args.workload),
        "settings": settings,
        "cases": [
            _case(root, settings, arm, concurrency, 0, cap=args.calibration_token_cap)
            for concurrency in CONCURRENCIES
            for arm in ARMS
        ],
        "budget_scope": "Named cache including native RM plus unique attention backend owners",
        "separate_measurements": [
            "Torch allocated/reserved/peaks",
            "NVML sampled usage",
            "Graph pools",
        ],
        "GPU_execution": False,
    }


def _entry(shapes, name, expected_shape, dtype, *, size=None):
    require(name in shapes, "Missing variable owner: " + name)
    item = shapes[name]
    require(
        item.get("shape") == expected_shape and item.get("dtype") == dtype,
        "Variable owner shape or dtype differs: " + name,
    )
    item_sizes = {"torch.bfloat16": 2, "torch.int64": 8, "torch.int32": 4}
    require(dtype in item_sizes, "Unsupported projected owner dtype: " + dtype)
    expected_bytes = math.prod(expected_shape) * item_sizes[dtype]
    require(
        item.get("storage_bytes") == (expected_bytes if size is None else size),
        "Variable owner storage bytes differ: " + name,
    )
    return item


def owner_projection(capacity, *, arm, concurrency):
    """Derive a page-aligned cache function from real clear/idle owner metadata."""
    require(arm in ARMS and concurrency in CONCURRENCIES, "Unknown capacity point")
    require(
        capacity.get("tp_size") == 1
        and capacity.get("tp_rank") == 0
        and capacity.get("backing_store") == "cpu",
        "Expected one CPU-DDR compute rank",
    )
    slots = positive(capacity.get("physical_compute_slots"), "actual physical slots")
    require(slots % PAGE == 0, "Actual physical slots must be page aligned")
    require(
        capacity.get("requested_capacity_ratio") == BACKING_RATIO,
        "Calibration uses a different backing ratio",
    )
    snapshot = ANALYZE.memory_snapshot(capacity)
    require(
        snapshot["backend_inventory_observed"],
        "Observed attention backend owners are required",
    )
    expected_external = 2 << 20 if arm.startswith("gpucommand-") else 0
    require(
        snapshot["external_named_hbm_bytes"] == expected_external,
        "Native RM control storage differs from the explicit arm",
    )
    shapes = capacity["gpu_memory_ledger"]["named_compute_shapes"]
    # The frozen NoPD ReqToTokenPool allocates exactly max_running_requests
    # rows. ModelRunner adds four columns to the configured server context;
    # there is no reserved extra request row.
    request = _entry(
        shapes,
        "fixed.request_map",
        [concurrency, REQUEST_MAP_CONTEXT_LEN],
        "torch.int32",
    )
    require(
        request.get("stride") == [REQUEST_MAP_CONTEXT_LEN, 1]
        and request.get("storage_offset") == 0,
        "Request map must retain the frozen contiguous request/context layout",
    )
    variable = set()
    for kind in ("k", "v"):
        for layer in range(48):
            name = f"kv.{kind}[{layer}]"
            _entry(shapes, name, [slots + PAGE, 4, 128], "torch.bfloat16")
            variable.add(name)
    mapping = _entry(
        shapes,
        "capacity_dependent.logical_to_physical",
        [BACKING_RATIO * slots + PAGE + 1],
        "torch.int64",
    )
    require(
        shapes.get("capacity_dependent.allocator_mapping_alias") == mapping,
        "Logical map alias must retain exactly one storage owner",
    )
    variable.update(
        (
            "capacity_dependent.logical_to_physical",
            "capacity_dependent.allocator_mapping_alias",
        )
    )
    for pool, length in (
        ("physical", slots // PAGE),
        ("logical", BACKING_RATIO * slots // PAGE),
    ):
        for leaf, count in (("free_pages", length), ("release_pages", 0)):
            name = f"allocator_dynamic.{pool}.{leaf}"
            _entry(shapes, name, [count], "torch.int64")
            variable.add(name)
    variable_groups = {shapes[name]["allocation_group"] for name in variable}
    fixed, fixed_groups = 0, []
    for group in snapshot["cache_allocation_groups"]:
        aliases = set(group["alias_names"])
        if group["allocation_group"] in variable_groups:
            require(
                aliases <= variable,
                "Variable storage aliases an unexpected fixed owner",
            )
        else:
            require(not aliases & variable, "Fixed storage aliases a variable owner")
            fixed += group["storage_bytes"]
            fixed_groups.append(group)
    backend = sum(snapshot["backend_components"].values())
    result = {
        "observed_physical_slots": slots,
        "request_capacity": concurrency,
        "server_context_length": SERVER_CONTEXT_LEN,
        "request_map_shape": request["shape"],
        "request_map_storage_bytes": request["storage_bytes"],
        "fixed_named_cache_bytes": fixed,
        "calibrated_backend_bytes": backend,
        "observed_named_cache_bytes": snapshot["cache_named_gpu_bytes"],
        "external_rm_bytes_already_in_cache": expected_external,
        "fixed_cache_allocation_groups": fixed_groups,
        "formula": "fixed+(slots+64)*98304+8*(8*slots+65)+8*9*(slots/64)",
        "allocator_snapshot": snapshot["allocator"],
    }
    require(
        project_cache(result, slots) == snapshot["cache_named_gpu_bytes"],
        "Source projection does not reproduce the observed cache ledger",
    )
    return result


def project_cache(profile, slots):
    positive(slots, "candidate slots")
    require(slots % PAGE == 0, "Candidate slots must be page aligned")
    return (
        profile["fixed_named_cache_bytes"]
        + (slots + PAGE) * KV_ROW_BYTES
        + 8 * (BACKING_RATIO * slots + PAGE + 1)
        + 8 * (BACKING_RATIO + 1) * (slots // PAGE)
    )


def budget_from_profiles(profiles, *, max_slots=98304):
    require(profiles, "Actual owner calibration is required")
    positive(max_slots, "maximum candidate slots")
    backend = max(profile["calibrated_backend_bytes"] for profile in profiles)
    require(backend < NAMED_BUDGET, "Attention backend exhausts the named HBM budget")
    cache_budget = NAMED_BUDGET - backend

    # free_pages may retain its original storage after slicing while
    # release_pages owns another list. At idle the two lists contain at most
    # one full pool of pages, so one additional full worklist per pool bounds
    # that retained-storage overhead without counting the two lists as aliases.
    def worklist_headroom(slots):
        return 8 * (BACKING_RATIO + 1) * (slots // PAGE)

    candidates = [
        slots
        for slots in range(PAGE, max_slots + 1, PAGE)
        if max(project_cache(profile, slots) for profile in profiles)
        + worklist_headroom(slots)
        <= cache_budget
    ]
    require(candidates, "Named HBM budget cannot hold one KV page")
    candidate = candidates[-1]
    return {
        "named_hbm_budget_bytes": NAMED_BUDGET,
        "calibrated_backend_bytes": backend,
        "configured_cache_budget_bytes": cache_budget,
        "projected_max_physical_slots": candidate,
        "projected_named_cache_bytes": max(
            project_cache(profile, candidate) for profile in profiles
        ),
        "allocator_worklist_headroom_bytes": worklist_headroom(candidate),
        "profiled_max_total_tokens_cap": max_slots,
        "native_rm_already_in_cache": True,
        "prediction_scope": "Candidate upper bound; target must pass actual owner and budget verification",
    }


def native_manifest(plan_path, case, *, restore=None):
    local = Path(plan_path).parent / case["id"] / "evidence" / "manifest.json"
    if restore is not None:
        path, _ = restore.bind(
            case.get("raw_manifest"), local=local, label="Native raw manifest"
        )
        return path, read(path)
    declared = Path(case["evidence_dir"]) / "manifest.json"
    path = local if local.is_file() else declared
    require(path.is_file(), "Missing raw native manifest: " + case["id"])
    return path, read(path)


def _server_argument(command, flag):
    require(
        isinstance(command, list) and all(isinstance(value, str) for value in command),
        "Observed server command must contain string arguments",
    )
    values = [
        command[index + 1] for index, value in enumerate(command[:-1]) if value == flag
    ] + [value.split("=", 1)[1] for value in command if value.startswith(flag + "=")]
    require(len(values) == 1, "Require one observed server argument: " + flag)
    return values[0]


def _native_snapshots(manifest, case, settings):
    require(
        manifest.get("status") == "success" and manifest.get("stage") == case["stage"],
        "Native calibration is incomplete or uses a different stage",
    )
    actual = manifest.get("settings", {})
    for key, value in {
        "model": settings["model"],
        "num_prompts": NUM_PROMPTS,
        "output_len": OUTPUT_LEN,
        "input_lens": [INPUT_LEN],
        "concurrencies": [case["client_concurrency"]],
        "cpu_capacity_ratio": BACKING_RATIO,
        "disable_cuda_graph": False,
        "execute": True,
    }.items():
        require(actual.get(key) == value, "Native setting differs: " + key)
    groups = manifest.get("groups", [])
    require(
        len(groups) == 1
        and groups[0].get("status") == "success"
        and groups[0].get("variant") == "cpu"
        and groups[0].get("decode_cuda_graph_enabled") is True,
        "Expected one successfully measured Graph CPU-DDR group",
    )
    group = groups[0]
    require(
        len(group.get("cases", [])) == 1
        and group["cases"][0].get("status") == "success",
        "Expected one completed native serving point",
    )
    command = group.get("server_command", [])
    require(
        _server_argument(command, "--max-running-requests")
        == str(case["client_concurrency"])
        and _server_argument(command, "--context-length") == str(SERVER_CONTEXT_LEN)
        and _server_argument(command, "--cuda-graph-max-bs")
        == str(case["client_concurrency"]),
        "Observed server request capacity/context/Graph envelope differs from its target",
    )
    require(
        "--xm-correctness-cohort-barrier" not in command,
        "Capacity calibration must not use a cohort barrier",
    )
    initial = group.get("capacity", [])
    idle = group["cases"][0].get("idle_capacity", [])
    require(
        len(initial) == len(idle) == 1,
        "Actual initialized and idle owner snapshots are required",
    )
    return initial + idle


def collect_calibration(path, *, restore=None):
    if restore is not None:
        require(
            restore.source_binding is not None
            and restore.source_binding.get("core_fingerprint")
            == PHASE1.CORE_FINGERPRINT,
            "Offline calibration review requires a verified frozen source archive",
        )
    calibration = read(path)
    require(
        calibration.get("kind") == CALIBRATION_KIND
        and calibration.get("status") == "success"
        and calibration.get("GPU_execution") is True,
        "Completed phase1 calibration is required",
    )
    require(
        calibration.get("source_fingerprint")
        == (BATCH.source_fingerprint() if restore is None else PHASE1.CORE_FINGERPRINT),
        "Implementation changed after owner calibration",
    )
    settings = calibration["settings"]
    require(
        settings.get("named_hbm_budget_bytes") == NAMED_BUDGET
        and settings.get("num_prompts") == NUM_PROMPTS
        and settings.get("capacity_ratio") == BACKING_RATIO,
        "Calibration budget, workload size or backing ratio changed",
    )
    cases = calibration.get("cases", [])
    require(
        {(case["arm"], case["client_concurrency"]) for case in cases}
        == {(arm, concurrency) for arm in ARMS for concurrency in CONCURRENCIES}
        and len(cases) == len(ARMS) * len(CONCURRENCIES),
        "Missing or duplicate calibration points",
    )
    profiles = {}
    for case in cases:
        require(case.get("status") == "success", "Calibration point did not finish")
        raw_path, manifest = native_manifest(path, case, restore=restore)
        if restore is None:
            require(
                case.get("raw_manifest") == identity(raw_path),
                "Calibration raw manifest changed",
            )
        require(
            manifest.get("settings", {}).get("workload_sha256")
            == calibration["workload_identity"]["sha256"],
            "Calibration workload identity differs",
        )
        snapshots = _native_snapshots(manifest, case, settings)
        profile = owner_projection(
            snapshots[0], arm=case["arm"], concurrency=case["client_concurrency"]
        )
        profile["calibrated_backend_bytes"] = max(
            sum(ANALYZE.memory_snapshot(capacity)["backend_components"].values())
            for capacity in snapshots
        )
        profiles[case["arm"], case["client_concurrency"]] = {
            "raw_manifest": identity(raw_path),
            "profiles": [profile],
        }
        if restore is not None:
            profiles[case["arm"], case["client_concurrency"]]["raw_manifest"].update(
                declared_path=case["raw_manifest"]["path"],
                resolved_path=str(raw_path.resolve()),
            )
            if case.get("nvml_samples") is not None:
                restore.bind(
                    case["nvml_samples"],
                    local=Path(path).parent / case["id"] / "nvml-samples.jsonl",
                    label="Calibration NVML samples",
                )
    return calibration, profiles


def capacity_plan(args):
    root = args.output_dir.resolve()
    require(not root.exists(), "Use a new output directory for capacity")
    calibration, profiles = collect_calibration(args.calibration)
    settings = dict(calibration["settings"], repeats=3, cache_budget_bytes=NAMED_BUDGET)
    settings["port"] = args.port
    cases = []
    # Latin rotation balances the position of each arm across the three repeats.
    for repeat in range(3):
        order = ARMS[repeat:] + ARMS[:repeat]
        for concurrency in CONCURRENCIES:
            for arm in order:
                evidence = profiles[arm, concurrency]
                budget = budget_from_profiles(evidence["profiles"])
                case = _case(
                    root,
                    settings,
                    arm,
                    concurrency,
                    repeat,
                    budget=budget["configured_cache_budget_bytes"],
                    cap=budget["projected_max_physical_slots"],
                )
                case["owner_calibration"] = evidence
                case["named_budget"] = budget
                cases.append(case)
    return {
        "schema_version": 1,
        "kind": CAPACITY_KIND,
        "phase": "capacity",
        "status": "planned",
        "baseline_commit": BATCH.BASE_COMMIT,
        "source_fingerprint": calibration["source_fingerprint"],
        "workload_identity": calibration["workload_identity"],
        "settings": settings,
        "calibration_receipt": identity(args.calibration),
        "cases": cases,
        "budget_scope": "Named cache including native RM plus unique attention backend owners",
        "separate_measurements": [
            "Torch allocated/reserved/peaks",
            "NVML sampled usage",
            "Graph pools",
        ],
        "primary_comparison": [
            "fused-resident-full",
            "gpucommand-combined-resident-full-protected",
        ],
        "GPU_execution": False,
    }


def verify_target(case, native, settings):
    capacities = _native_snapshots(native, case, settings)
    profile = owner_projection(
        capacities[0], arm=case["arm"], concurrency=case["client_concurrency"]
    )
    budget = case["named_budget"]
    require(
        profile["observed_physical_slots"] <= budget["projected_max_physical_slots"],
        "Actual physical slots exceed the owner-calibrated projection",
    )
    reviews = []
    for role, capacity in zip(("initialized", "idle"), capacities):
        require(
            capacity.get("physical_compute_slots")
            == profile["observed_physical_slots"],
            "Physical pool changed within the target point",
        )
        snapshot = ANALYZE.memory_snapshot(capacity)
        backend = sum(snapshot["backend_components"].values())
        require(
            backend <= budget["calibrated_backend_bytes"],
            "Actual attention workspace exceeds its calibrated envelope",
        )
        require(
            snapshot["cache_named_gpu_bytes"]
            <= budget["configured_cache_budget_bytes"],
            "Actual named cache exceeds its configured budget",
        )
        require(
            snapshot["cache_named_gpu_bytes"] + backend <= NAMED_BUDGET,
            "Actual named cache plus backend exceeds 8 GiB",
        )
        reviews.append(
            {
                "role": role,
                "actual_physical_slots": profile["observed_physical_slots"],
                "actual_named_cache_bytes": snapshot["cache_named_gpu_bytes"],
                "actual_backend_unique_bytes": backend,
                "actual_named_total_bytes": snapshot["cache_named_gpu_bytes"] + backend,
                "external_rm_bytes_already_in_cache": snapshot[
                    "external_named_hbm_bytes"
                ],
                "allocator_snapshot": snapshot["allocator"],
                "status": "passed_actual_named_budget",
            }
        )
    return reviews


def recovery_review(args):
    """Rebuild owner/budget reviews from unchanged, relocated campaign evidence."""
    source = restored_source_binding(args.source_archive)
    restore = EvidenceRestore(args.path_map, source_binding=source)
    calibration, profiles = collect_calibration(args.calibration, restore=restore)
    restore.bind(
        calibration["workload_identity"],
        declared=calibration["settings"]["workload"],
        local=args.workload,
        label="Frozen workload",
    )
    target = None
    rows = []
    if args.capacity is not None:
        target = read(args.capacity)
        require(
            target.get("kind") == CAPACITY_KIND
            and target.get("status") == "success"
            and target.get("GPU_execution") is True,
            "Completed phase1 capacity is required",
        )
        require(
            target.get("source_fingerprint") == source["core_fingerprint"]
            and target.get("workload_identity") == calibration["workload_identity"],
            "Capacity source or workload differs from its calibration",
        )
        restore.bind(
            target.get("calibration_receipt"),
            local=args.calibration,
            label="Capacity calibration receipt",
        )
        cases = target.get("cases", [])
        require(
            len(cases) == 27
            and {
                (case["arm"], case["client_concurrency"], case["global_repeat"])
                for case in cases
            }
            == {
                (arm, concurrency, repeat)
                for arm in ARMS
                for concurrency in CONCURRENCIES
                for repeat in range(3)
            },
            "Missing or duplicate completed capacity points",
        )
        for case in cases:
            require(case.get("status") == "success", "Capacity point did not finish")
            calibrated = profiles[case["arm"], case["client_concurrency"]]
            retained = case.get("owner_calibration", {})
            require(
                retained.get("profiles") == calibrated["profiles"],
                "Capacity owner calibration differs from its raw evidence",
            )
            restore.bind(
                retained.get("raw_manifest"),
                local=calibrated["raw_manifest"]["path"],
                label="Capacity owner raw manifest",
            )
            require(
                case.get("named_budget")
                == budget_from_profiles(calibrated["profiles"]),
                "Capacity budget differs from its raw calibration",
            )
            raw_path, native = native_manifest(args.capacity, case, restore=restore)
            require(
                native.get("settings", {}).get("workload_sha256")
                == calibration["workload_identity"]["sha256"],
                "Capacity raw workload identity differs",
            )
            reviews = verify_target(case, native, target["settings"])
            if "actual_named_budget_review" in case:
                require(
                    case["actual_named_budget_review"] == reviews,
                    "Stored capacity budget review differs from its raw evidence",
                )
            _, nvml = restore.bind(
                case.get("nvml_samples"),
                local=Path(args.capacity).parent / case["id"] / "nvml-samples.jsonl",
                label="Capacity NVML samples",
            )
            rows.append(
                {
                    "id": case["id"],
                    "arm": case["arm"],
                    "client_concurrency": case["client_concurrency"],
                    "global_repeat": case["global_repeat"],
                    "raw_manifest": {
                        **identity(raw_path),
                        "declared_path": case["raw_manifest"]["path"],
                        "resolved_path": str(raw_path.resolve()),
                    },
                    "actual_named_budget_review": reviews,
                    "nvml_samples": nvml,
                }
            )
    return {
        "schema_version": 1,
        "kind": "xm_phase1_capacity_recovery_review_v1",
        "status": "passed",
        "GPU_execution": False,
        "review_scope": "Frozen source/workload, raw owner calibration, target named budgets and NVML content identities",
        "source_binding": source,
        "calibration_campaign": identity(args.calibration),
        "calibration_points": len(calibration["cases"]),
        "capacity_campaign": identity(args.capacity) if target is not None else None,
        "capacity_points": len(rows),
        "capacity_reviews": rows,
        "path_bindings": restore.bindings,
    }


def _nvml_sampler(path, stop):
    with Path(path).open("w", encoding="utf-8") as stream:
        while not stop.is_set():
            for scope, options in (
                ("gpu", ["--query-gpu=uuid,memory.used,memory.total"]),
                ("process", ["--query-compute-apps=pid,gpu_uuid,used_gpu_memory"]),
            ):
                try:
                    result = subprocess.run(
                        ["nvidia-smi", *options, "--format=csv,noheader,nounits"],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    row = {
                        "scope": scope,
                        "monotonic_ns": time.monotonic_ns(),
                        "returncode": result.returncode,
                        "csv": result.stdout,
                        "stderr": result.stderr,
                        "unit": "MiB",
                    }
                except (OSError, subprocess.TimeoutExpired) as error:
                    row = {
                        "scope": scope,
                        "monotonic_ns": time.monotonic_ns(),
                        "error": str(error),
                    }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
            stop.wait(0.5)


def execute(plan, path, correctness_campaign):
    require(
        sys.platform == "linux", "Execution requires Linux; planning remains portable"
    )
    settings = plan["settings"]
    gate_args = SimpleNamespace(
        correctness_campaign=correctness_campaign,
        model=settings["model"],
        arms=list(ARMS),
        input_lens=[INPUT_LEN],
        disable_cuda_graph=False,
    )
    plan["correctness_gate"] = BATCH.correctness_gate(gate_args, plan)
    require(
        BATCH.identity(settings["workload"]) == plan["workload_identity"],
        "Frozen workload changed",
    )
    plan.update(status="running", GPU_execution=True)
    write(path, plan)
    for case in plan["cases"]:
        if case["status"] != "planned":
            continue
        require(
            BATCH.source_fingerprint() == plan["source_fingerprint"],
            "Source changed before execution",
        )
        destination = Path(case["stage_path"]).parent
        destination.mkdir(parents=True, exist_ok=False)
        write(case["stage_path"], case["stage"])
        case["status"] = "running"
        write(path, plan)
        stop = threading.Event()
        sampler = threading.Thread(
            target=_nvml_sampler,
            args=(destination / "nvml-samples.jsonl", stop),
            daemon=True,
        )
        sampler.start()
        try:
            with (destination / "runner.log").open("w", encoding="utf-8") as stream:
                result = subprocess.run(
                    case["command"] + ["--execute"],
                    cwd=ROOT,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                )
            case["returncode"] = result.returncode
            require(result.returncode == 0, "Native serving runner failed")
            raw_path, native = native_manifest(path, case)
            if plan["kind"] == CAPACITY_KIND:
                case["actual_named_budget_review"] = verify_target(
                    case, native, settings
                )
            else:
                _native_snapshots(native, case, settings)
            require(
                BATCH.source_fingerprint() == plan["source_fingerprint"],
                "Source changed during execution",
            )
            case.update(status="success", raw_manifest=identity(raw_path))
        except Exception as error:
            case.update(status="failed", error=str(error))
            plan["status"] = "failed"
        finally:
            stop.set()
            sampler.join(timeout=12)
            case["nvml_samples"] = identity(destination / "nvml-samples.jsonl")
            write(path, plan)
        if case["status"] == "failed":
            break
    if all(case["status"] == "success" for case in plan["cases"]):
        plan["status"] = "success"
    write(path, plan)
    return 0 if plan["status"] == "success" else 1


def parse(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    calibration = commands.add_parser(
        "calibrate", help="Generate same-R actual-owner calibration cases"
    )
    calibration.add_argument("--model", required=True)
    calibration.add_argument("--workload", type=Path, required=True)
    calibration.add_argument("--calibration-token-cap", type=int, default=65536)
    capacity = commands.add_parser(
        "plan", help="Derive the 27-point plan from completed real calibration"
    )
    capacity.add_argument("--calibration", type=Path, required=True)
    review = commands.add_parser(
        "review", help="Audit unchanged calibration/capacity evidence after restoration"
    )
    review.add_argument("--calibration", type=Path, required=True)
    review.add_argument("--capacity", type=Path)
    review.add_argument("--source-archive", type=Path, required=True)
    review.add_argument("--workload", type=Path, required=True)
    review.add_argument("--path-map", action="append", default=[], metavar="OLD=NEW")
    review.add_argument("--output", type=Path, required=True)
    for command in (calibration, capacity):
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--port", type=int, default=31001)
        command.add_argument("--correctness-campaign", type=Path)
        command.add_argument("--execute", action="store_true")
    args = parser.parse_args(argv)
    if args.phase != "review":
        require(1 <= args.port <= 65535, "Invalid server port")
    return args


def main(argv=None):
    args = parse(argv)
    if args.phase == "review":
        require(not args.output.exists(), "Use a new output file for recovery review")
        result = recovery_review(args)
        write(args.output, result)
        print(
            json.dumps(
                {
                    "review": str(args.output.resolve()),
                    "status": result["status"],
                    "GPU_execution": False,
                }
            )
        )
        return 0
    plan = calibration_plan(args) if args.phase == "calibrate" else capacity_plan(args)
    args.output_dir.mkdir(parents=True)
    path = args.output_dir / "campaign.json"
    write(path, plan)
    if args.execute:
        return execute(plan, path, args.correctness_campaign)
    print(
        json.dumps(
            {
                "plan": str(path.resolve()),
                "points": len(plan["cases"]),
                "status": "planned",
                "GPU_execution": False,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
