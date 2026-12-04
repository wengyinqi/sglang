"""CPU evidence-contract tests for native-DMA capacity calibration and plans."""

import copy
import hashlib
import importlib.util
import io
import shutil
import tarfile
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]
SPEC = importlib.util.spec_from_file_location(
    "xm_phase1_capacity_test", ROOT / "benchmark/xm_sparse/phase1_capacity.py"
)
CAP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CAP)


def allocation(shape, dtype, group, *, size=None):
    itemsize = {
        "torch.bfloat16": 2,
        "torch.int64": 8,
        "torch.int32": 4,
        "torch.uint8": 1,
    }[dtype]
    count = 1
    for value in shape:
        count *= value
    stride, running_stride = [], 1
    for dimension in reversed(shape):
        stride.append(running_stride)
        running_stride *= dimension
    return {
        "shape": shape,
        "dtype": dtype,
        "storage_bytes": count * itemsize if size is None else size,
        "allocation_group": group,
        "stride": list(reversed(stride)),
        "storage_offset": 0,
    }


def capacity(arm="baseline", concurrency=8, slots=65536, backend_bytes=4096):
    shapes, index = {}, 0
    for kind in ("k", "v"):
        for layer in range(48):
            shapes[f"kv.{kind}[{layer}]"] = allocation(
                [slots + 64, 4, 128], "torch.bfloat16", index
            )
            index += 1
    mapping = allocation([8 * slots + 65], "torch.int64", index)
    shapes["capacity_dependent.logical_to_physical"] = mapping
    shapes["capacity_dependent.allocator_mapping_alias"] = copy.deepcopy(mapping)
    index += 1
    for pool, length in (("physical", slots // 64), ("logical", slots * 8 // 64)):
        for name, count in (("free_pages", length), ("release_pages", 0)):
            shapes[f"allocator_dynamic.{pool}.{name}"] = allocation(
                [count], "torch.int64", index
            )
            index += 1
    shapes["fixed.request_map"] = allocation(
        [concurrency, 32768 + 512 + 6], "torch.int32", index
    )
    index += 1
    shapes["fixed.quest.page_k_bounds"] = allocation([4096], "torch.uint8", index)
    index += 1
    external = 2 << 20 if arm.startswith("gpucommand-") else 0
    if external:
        shapes["backend_specific.prefetch_rm_control_hbm"] = {
            "shape": [external],
            "dtype": "nvidia_rm_byte_storage",
            "storage_bytes": external,
            "allocation_group": index,
            "allocation_kind": "external_native",
            "included_in_torch_allocated": False,
        }
    groups = {}
    for row in shapes.values():
        groups[row["allocation_group"]] = row["storage_bytes"]
    total = sum(groups.values())
    workspace = allocation([backend_bytes], "torch.uint8", 0)
    # The second backend entry aliases its first owner and must not add bytes.
    backend = {
        "retained_gpu_pool_bytes": backend_bytes + 256,
        "retained_gpu_pool_shapes": {
            "workspace_buffer": workspace,
            "workspace_alias": copy.deepcopy(workspace),
            "plan.source": allocation([256], "torch.uint8", 1),
        },
    }
    return {
        "tp_rank": 0,
        "tp_size": 1,
        "backing_store": "cpu",
        "physical_compute_slots": slots,
        "requested_capacity_ratio": 8,
        "gpu_memory_ledger": {
            "contract": "qwen_quest_v1",
            "named_compute_bytes": total,
            "named_torch_compute_bytes": total - external,
            "named_external_compute_bytes": external,
            "named_compute_shapes": shapes,
        },
        "allocated_prefetch_rm_hbm_bytes": external,
        "xm_attention_backend_memory": backend,
        "xm_allocator_snapshot": {
            "allocated_bytes": total - external + backend_bytes,
            "reserved_bytes": total - external + backend_bytes + 1024,
            "peak_allocated_bytes": total - external + backend_bytes,
        },
    }


def native_manifest(case, settings, *, slots=65536, backend_bytes=4096):
    state = capacity(case["arm"], case["client_concurrency"], slots, backend_bytes)
    return {
        "status": "success",
        "stage": case["stage"],
        "settings": {
            "model": settings["model"],
            "num_prompts": 32,
            "output_len": 512,
            "input_lens": [32768],
            "concurrencies": [case["client_concurrency"]],
            "cpu_capacity_ratio": 8,
            "disable_cuda_graph": False,
            "execute": True,
        },
        "groups": [
            {
                "status": "success",
                "variant": "cpu",
                "decode_cuda_graph_enabled": True,
                "server_command": [
                    "python",
                    "-m",
                    "sglang.launch_server",
                    "--max-running-requests",
                    str(case["client_concurrency"]),
                    "--context-length",
                    str(CAP.SERVER_CONTEXT_LEN),
                    "--cuda-graph-max-bs",
                    str(case["client_concurrency"]),
                ],
                "capacity": [copy.deepcopy(state)],
                "cases": [
                    {"status": "success", "idle_capacity": [copy.deepcopy(state)]}
                ],
            }
        ],
    }


@pytest.fixture
def completed_calibration(tmp_path, monkeypatch):
    monkeypatch.setattr(
        CAP.BATCH, "source_fingerprint", lambda: {"files": 1, "sha256": "a" * 64}
    )
    workload = tmp_path / "workload.json"
    workload.write_text("{}\n", encoding="utf-8")
    args = SimpleNamespace(
        output_dir=tmp_path / "calibration",
        calibration_token_cap=65536,
        workload=workload,
        model="/models/qwen",
        port=31001,
    )
    plan = CAP.calibration_plan(args)
    root = args.output_dir
    root.mkdir()
    for case in plan["cases"]:
        evidence = Path(case["evidence_dir"])
        evidence.mkdir(parents=True)
        native = native_manifest(case, plan["settings"])
        native["settings"]["workload_sha256"] = plan["workload_identity"]["sha256"]
        path = evidence / "manifest.json"
        CAP.write(path, native)
        case.update(status="success", raw_manifest=CAP.identity(path))
    plan.update(status="success", GPU_execution=True)
    path = root / "campaign.json"
    CAP.write(path, plan)
    return path


@pytest.mark.parametrize("arm", CAP.ARMS)
def test_projection_reproduces_real_named_storage_and_deduplicates_rm_and_plan(arm):
    state = capacity(arm)
    profile = CAP.owner_projection(state, arm=arm, concurrency=8)
    assert (
        CAP.project_cache(profile, 65536)
        == state["gpu_memory_ledger"]["named_compute_bytes"]
    )
    assert profile["calibrated_backend_bytes"] == 4096
    assert profile["external_rm_bytes_already_in_cache"] == (
        2 << 20 if arm.startswith("gpucommand-") else 0
    )
    budget = CAP.budget_from_profiles([profile])
    assert budget["configured_cache_budget_bytes"] == (8 << 30) - 4096
    assert budget["projected_max_physical_slots"] % 64 == 0
    assert (
        budget["projected_named_cache_bytes"]
        + budget["allocator_worklist_headroom_bytes"]
        + 4096
        <= 8 << 30
    )
    assert (
        CAP.project_cache(profile, budget["projected_max_physical_slots"] + 64) + 4096
        > 8 << 30
    )


@pytest.mark.parametrize("concurrency", CAP.CONCURRENCIES)
def test_request_map_matches_real_NoPD_pool_rows_and_context_padding(concurrency):
    state = capacity(concurrency=concurrency)
    profile = CAP.owner_projection(state, arm="baseline", concurrency=concurrency)
    assert profile["request_capacity"] == concurrency
    assert profile["server_context_length"] == 33282
    assert profile["request_map_shape"] == [concurrency, 33286]
    assert profile["request_map_storage_bytes"] == concurrency * 33286 * 4
    assert (
        CAP.project_cache(profile, 65536)
        == state["gpu_memory_ledger"]["named_compute_bytes"]
    )


@pytest.mark.parametrize(
    "tamper", ("reserved_row", "context_padding", "dtype", "stride", "offset", "bytes")
)
def test_request_map_contract_rejects_inconsistent_real_owner_metadata(tamper):
    state = capacity()
    entry = state["gpu_memory_ledger"]["named_compute_shapes"]["fixed.request_map"]
    if tamper == "reserved_row":
        entry["shape"][0] += 1
    elif tamper == "context_padding":
        entry["shape"][1] -= 4
    elif tamper == "dtype":
        entry["dtype"] = "torch.int64"
    elif tamper == "stride":
        entry["stride"] = [1, 8]
    elif tamper == "offset":
        entry["storage_offset"] = 1
    else:
        entry["storage_bytes"] += 4
        state["gpu_memory_ledger"]["named_compute_bytes"] += 4
        state["gpu_memory_ledger"]["named_torch_compute_bytes"] += 4
    with pytest.raises(ValueError):
        CAP.owner_projection(state, arm="baseline", concurrency=8)


@pytest.mark.parametrize(
    "tamper", ("requests", "context", "graph", "missing", "duplicate")
)
def test_actual_server_envelope_must_match_request_owner_and_target(tamper):
    settings = {"model": "/models/qwen"}
    case = {"arm": "baseline", "client_concurrency": 8, "stage": {}}
    native = native_manifest(case, settings)
    command = native["groups"][0]["server_command"]
    flag = {
        "requests": "--max-running-requests",
        "context": "--context-length",
        "graph": "--cuda-graph-max-bs",
    }.get(tamper, "--context-length")
    if tamper == "missing":
        index = command.index(flag)
        del command[index : index + 2]
    elif tamper == "duplicate":
        command.append("--context-length=33282")
    else:
        command[command.index(flag) + 1] = "16" if tamper != "context" else "33283"
    with pytest.raises(ValueError):
        CAP._native_snapshots(native, case, settings)


@pytest.mark.parametrize("tamper", ("alias", "request_rows", "ratio", "missing_kv"))
def test_owner_projection_rejects_unbound_or_corrupt_storage_shapes(tamper):
    state = capacity()
    shapes = state["gpu_memory_ledger"]["named_compute_shapes"]
    if tamper == "alias":
        shapes["capacity_dependent.allocator_mapping_alias"]["shape"] = [17]
    elif tamper == "request_rows":
        shapes["fixed.request_map"]["shape"][0] = 17
    elif tamper == "ratio":
        state["requested_capacity_ratio"] = 4
    else:
        shapes.pop("kv.k[0]")
    with pytest.raises(ValueError):
        CAP.owner_projection(state, arm="baseline", concurrency=8)


def test_calibration_plan_is_no_pd_graph_fixed_workload_and_never_executes(
    tmp_path, monkeypatch
):
    workload = tmp_path / "workload.json"
    workload.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(CAP.BATCH, "source_fingerprint", lambda: {})
    plan = CAP.calibration_plan(
        SimpleNamespace(
            output_dir=tmp_path / "planned",
            workload=workload,
            model="model",
            port=31001,
            calibration_token_cap=65536,
        )
    )
    assert len(plan["cases"]) == 9
    assert plan["GPU_execution"] is False
    for case in plan["cases"]:
        assert "server_options" not in case["stage"]
        assert "--execute" not in case["command"]
        assert "--disable-cuda-graph" not in case["command"]
        assert case["command"][case["command"].index("--num-prompts") + 1] == "32"
        assert case["command"][case["command"].index("--capacity-ratios") + 1] == "8"


def test_completed_actual_owner_calibration_builds_27_balanced_budget_points(
    completed_calibration, tmp_path
):
    plan = CAP.capacity_plan(
        SimpleNamespace(
            calibration=completed_calibration,
            output_dir=tmp_path / "target",
            port=31002,
        )
    )
    assert len(plan["cases"]) == 27
    assert plan["GPU_execution"] is False
    for repeat in range(3):
        for concurrency in CAP.CONCURRENCIES:
            points = [
                case
                for case in plan["cases"]
                if case["global_repeat"] == repeat
                and case["client_concurrency"] == concurrency
            ]
            assert [case["arm"] for case in points] == list(
                CAP.ARMS[repeat:] + CAP.ARMS[:repeat]
            )
    for case in plan["cases"]:
        config = case["stage"]["variants"]["cpu"]["hisparse_config"]
        assert (
            config["xm_cache_hbm_budget_bytes"]
            == case["named_budget"]["configured_cache_budget_bytes"]
        )
        assert "server_options" not in case["stage"]
        assert case["command"][case["command"].index("--num-prompts") + 1] == "32"
        assert case["command"][case["command"].index("--max-total-tokens") + 1] == str(
            case["named_budget"]["projected_max_physical_slots"]
        )


def test_raw_calibration_mutation_and_planned_calibration_are_rejected(
    completed_calibration,
):
    plan = CAP.read(completed_calibration)
    case = plan["cases"][0]
    path = Path(case["evidence_dir"]) / "manifest.json"
    native = CAP.read(path)
    native["settings"]["num_prompts"] = 8
    CAP.write(path, native)
    with pytest.raises(ValueError, match="raw manifest changed"):
        CAP.collect_calibration(completed_calibration)
    plan["GPU_execution"] = False
    CAP.write(completed_calibration, plan)
    with pytest.raises(ValueError, match="Completed phase1 calibration"):
        CAP.collect_calibration(completed_calibration)


def test_target_requires_actual_graph_and_workspace_budget(
    completed_calibration, tmp_path
):
    plan = CAP.capacity_plan(
        SimpleNamespace(
            calibration=completed_calibration,
            output_dir=tmp_path / "target",
            port=31002,
        )
    )
    case = plan["cases"][0]
    slots = case["named_budget"]["projected_max_physical_slots"]
    native = native_manifest(case, plan["settings"], slots=slots)
    reviews = CAP.verify_target(case, native, plan["settings"])
    assert len(reviews) == 2 and all(
        row["actual_named_total_bytes"] <= 8 << 30 for row in reviews
    )
    native["groups"][0]["decode_cuda_graph_enabled"] = False
    with pytest.raises(ValueError, match="Graph"):
        CAP.verify_target(case, native, plan["settings"])
    native = native_manifest(case, plan["settings"], slots=slots, backend_bytes=8192)
    with pytest.raises(ValueError, match="workspace exceeds"):
        CAP.verify_target(case, native, plan["settings"])


def test_explicit_capacity_num_prompts_is_kept_and_performance_stays_one_cohort(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(CAP.BATCH, "source_fingerprint", lambda: {})
    args = CAP.BATCH.parse(
        [
            "--model",
            "model",
            "--workload",
            str(tmp_path / "workload.json"),
            "--output-dir",
            str(tmp_path / "out"),
            "--phase",
            "capacity",
            "--cache-budget-bytes",
            str(8 << 30),
            "--concurrencies",
            "8",
            "16",
            "24",
            "--num-prompts",
            "32",
            "--arms",
            "baseline",
        ]
    )
    plan = CAP.BATCH.make_plan(args)
    assert all(
        case["command"][case["command"].index("--num-prompts") + 1] == "32"
        for case in plan["cases"]
    )
    args = CAP.BATCH.parse(
        [
            "--model",
            "model",
            "--workload",
            str(tmp_path / "workload.json"),
            "--output-dir",
            str(tmp_path / "out"),
            "--phase",
            "performance",
            "--concurrencies",
            "4",
            "--arms",
            "baseline",
        ]
    )
    plan = CAP.BATCH.make_plan(args)
    assert args.num_prompts == 4
    assert all(
        case["command"][case["command"].index("--num-prompts") + 1] == "4"
        for case in plan["cases"]
    )


def test_budget_cannot_use_missing_calibration_or_exhausted_backend():
    with pytest.raises(ValueError, match="calibration"):
        CAP.budget_from_profiles([])
    profile = CAP.owner_projection(capacity(), arm="baseline", concurrency=8)
    profile["calibrated_backend_bytes"] = 8 << 30
    with pytest.raises(ValueError, match="exhausts"):
        CAP.budget_from_profiles([profile])


@pytest.fixture
def restored_campaigns(completed_calibration, tmp_path, monkeypatch):
    """Move actual raw directories while retaining every original JSON path."""
    archive = tmp_path / "source.tar.gz"
    name, source_bytes = "python/sglang/srt/example.py", b"value = 1\n"
    with tarfile.open(archive, "w:gz") as package:
        member = tarfile.TarInfo(name)
        member.size = len(source_bytes)
        package.addfile(member, io.BytesIO(source_bytes))
    digest = hashlib.sha256()
    digest.update(name.encode() + b"\0")
    digest.update(hashlib.sha256(source_bytes).digest())
    fingerprint = {"files": 1, "sha256": digest.hexdigest()}
    monkeypatch.setattr(CAP.PHASE1, "CORE_FINGERPRINT", fingerprint)
    monkeypatch.setattr(
        CAP.PHASE1, "SOURCE_ARCHIVE_SHA256", CAP.identity(archive)["sha256"]
    )
    monkeypatch.setattr(CAP.BATCH, "source_fingerprint", lambda: fingerprint)
    calibration = CAP.read(completed_calibration)
    calibration["source_fingerprint"] = fingerprint
    CAP.write(completed_calibration, calibration)
    target_root = tmp_path / "capacity"
    target = CAP.capacity_plan(
        SimpleNamespace(
            calibration=completed_calibration, output_dir=target_root, port=31002
        )
    )
    for case in target["cases"]:
        slots = case["named_budget"]["projected_max_physical_slots"]
        native = native_manifest(case, target["settings"], slots=slots)
        native["settings"]["workload_sha256"] = target["workload_identity"]["sha256"]
        raw_path = Path(case["evidence_dir"]) / "manifest.json"
        CAP.write(raw_path, native)
        nvml_path = raw_path.parent.parent / "nvml-samples.jsonl"
        nvml_path.write_text('{"scope":"gpu","csv":"fixture"}\n', encoding="utf-8")
        case.update(
            status="success",
            raw_manifest=CAP.identity(raw_path),
            nvml_samples=CAP.identity(nvml_path),
            actual_named_budget_review=CAP.verify_target(
                case, native, target["settings"]
            ),
        )
    target.update(status="success", GPU_execution=True)
    target_path = target_root / "campaign.json"
    CAP.write(target_path, target)
    restored = tmp_path / "restored-bundle"
    restored.mkdir()
    for old in (
        completed_calibration.parent,
        target_root,
        archive,
        tmp_path / "workload.json",
    ):
        shutil.move(str(old), str(restored / old.name))
    # Current worktree bytes differ, as they do in a Windows CRLF checkout.
    monkeypatch.setattr(
        CAP.BATCH, "source_fingerprint", lambda: {"files": 1, "sha256": "f" * 64}
    )
    return SimpleNamespace(
        calibration=restored / "calibration/campaign.json",
        capacity=restored / "capacity/campaign.json",
        source_archive=restored / "source.tar.gz",
        workload=restored / "workload.json",
        path_map=[],
        output=restored / "recovery-review.json",
        original_calibration=completed_calibration,
    )


def test_real_relocated_calibration_and_capacity_review_uses_exact_archive_bytes(
    restored_campaigns, monkeypatch
):
    args = restored_campaigns
    assert not args.original_calibration.exists()
    with pytest.raises(ValueError, match="Implementation changed"):
        CAP.collect_calibration(args.calibration)

    def no_worktree_hash():
        raise AssertionError(
            "Offline archive review must not hash the current worktree"
        )

    monkeypatch.setattr(CAP.BATCH, "source_fingerprint", no_worktree_hash)
    review = CAP.recovery_review(args)
    assert review["status"] == "passed" and review["GPU_execution"] is False
    assert review["calibration_points"] == 9 and review["capacity_points"] == 27
    bindings = review["path_bindings"]
    assert any(row["declared_path"] != row["resolved_path"] for row in bindings)
    assert all(Path(row["resolved_path"]).is_file() for row in bindings)
    assert any(row["resolution"] == "restored_campaign_relative" for row in bindings)
    assert all(
        all(
            item["actual_named_total_bytes"] <= 8 << 30
            for item in row["actual_named_budget_review"]
        )
        for row in review["capacity_reviews"]
    )


@pytest.mark.parametrize(
    "artifact", ("source", "workload", "calibration_raw", "capacity_raw", "nvml")
)
def test_restoration_rejects_changed_contents_even_at_valid_new_paths(
    restored_campaigns, artifact
):
    args = restored_campaigns
    if artifact == "source":
        payload = bytearray(args.source_archive.read_bytes())
        payload[-1] ^= 1
        args.source_archive.write_bytes(payload)
    elif artifact == "workload":
        args.workload.write_text("[]\n", encoding="utf-8")
    else:
        campaign = CAP.read(
            args.calibration if artifact == "calibration_raw" else args.capacity
        )
        case = campaign["cases"][0]
        root = (
            args.calibration if artifact == "calibration_raw" else args.capacity
        ).parent
        if artifact == "nvml":
            (root / case["id"] / "nvml-samples.jsonl").write_text(
                "{}\n", encoding="utf-8"
            )
        else:
            path = root / case["id"] / "evidence/manifest.json"
            native = CAP.read(path)
            native["settings"]["num_prompts"] = 33
            CAP.write(path, native)
    with pytest.raises(ValueError, match="archive differs|changed after restoration"):
        CAP.recovery_review(args)


def test_explicit_path_map_restores_nonstandard_raw_directory(restored_campaigns):
    args = restored_campaigns
    raw_root = args.calibration.parent.parent / "native-calibration"
    raw_root.mkdir()
    for case in CAP.read(args.calibration)["cases"]:
        shutil.move(
            str(args.calibration.parent / case["id"]), str(raw_root / case["id"])
        )
    with pytest.raises(ValueError, match="Missing restored evidence"):
        CAP.recovery_review(args)
    args.path_map = [str(args.original_calibration.parent) + "=" + str(raw_root)]
    result = CAP.recovery_review(args)
    assert result["capacity_points"] == 27
    assert any(
        row["resolution"] == "explicit_path_map" for row in result["path_bindings"]
    )


@pytest.mark.parametrize("tamper", ("owner_bytes", "budget", "calibration_campaign"))
def test_capacity_stays_bound_to_its_original_raw_calibration(
    restored_campaigns, tamper
):
    args = restored_campaigns
    target = CAP.read(args.capacity)
    if tamper == "owner_bytes":
        target["cases"][0]["owner_calibration"]["raw_manifest"]["bytes"] += 1
    elif tamper == "budget":
        target["cases"][0]["named_budget"]["calibrated_backend_bytes"] += 1
    else:
        calibration = CAP.read(args.calibration)
        calibration["unbound_note"] = "modified"
        CAP.write(args.calibration, calibration)
    CAP.write(args.capacity, target)
    with pytest.raises(ValueError, match="changed after restoration|budget differs"):
        CAP.recovery_review(args)


def test_review_cli_writes_new_receipt_and_has_no_execute_option(restored_campaigns):
    args = restored_campaigns
    command = [
        "review",
        "--calibration",
        str(args.calibration),
        "--capacity",
        str(args.capacity),
        "--source-archive",
        str(args.source_archive),
        "--workload",
        str(args.workload),
        "--output",
        str(args.output),
    ]
    assert CAP.main(command) == 0
    assert CAP.read(args.output)["capacity_points"] == 27
    with pytest.raises(ValueError, match="new output file"):
        CAP.main(command)
    with pytest.raises(SystemExit):
        CAP.parse(command + ["--execute"])


def test_calibration_only_recovery_review_needs_no_target_campaign(restored_campaigns):
    restored_campaigns.capacity = None
    result = CAP.recovery_review(restored_campaigns)
    assert result["calibration_points"] == 9 and result["capacity_points"] == 0
    assert result["capacity_campaign"] is None
    assert result["source_binding"]["source_archive"]["resolved_path"] == str(
        restored_campaigns.source_archive.resolve()
    )


def test_linux_execute_still_requires_actual_unchanged_source(tmp_path, monkeypatch):
    workload = tmp_path / "workload.json"
    workload.write_text("{}", encoding="utf-8")
    accepted = {"files": 1, "sha256": "a" * 64}
    monkeypatch.setattr(CAP.BATCH, "source_fingerprint", lambda: accepted)
    plan = CAP.calibration_plan(
        SimpleNamespace(
            output_dir=tmp_path / "calibration",
            model="/models/qwen",
            workload=workload,
            port=31001,
            calibration_token_cap=65536,
        )
    )
    monkeypatch.setattr(CAP.sys, "platform", "linux")
    monkeypatch.setattr(CAP.BATCH, "correctness_gate", lambda *_: {})
    monkeypatch.setattr(
        CAP.BATCH, "source_fingerprint", lambda: {"files": 1, "sha256": "f" * 64}
    )
    with pytest.raises(ValueError, match="Source changed before execution"):
        CAP.execute(plan, tmp_path / "calibration/campaign.json", None)
