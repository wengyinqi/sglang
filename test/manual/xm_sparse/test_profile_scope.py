"""Synthetic scope fixtures exercise rejection boundaries, never real GPU proof."""

import importlib.util
import hashlib
import json
import sqlite3
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "xm_profile_scope_test", ROOT / "benchmark/xm_sparse/profile_scope.py"
)
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

GPU_UUID = "318d5f6b-cc4d-6350-e58f-2c93e73b02cf"


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def identity(path):
    return {"path": str(path), "sha256": S.sha(path), "bytes": path.stat().st_size}


def test_core_fingerprint_uses_posix_string_order_for_mixed_case_names(tmp_path):
    files = {
        "python/sglang/Z.py": b"# Uppercase source\n",
        "python/sglang/a.py": b"# Lowercase source\n",
    }
    for name, data in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    expected = hashlib.sha256()
    for name in ("python/sglang/Z.py", "python/sglang/a.py"):
        expected.update(name.encode() + b"\0")
        expected.update(hashlib.sha256(files[name]).digest())
    assert S.core_fingerprint(tmp_path) == {
        "files": 2, "sha256": expected.hexdigest()
    }


@pytest.fixture
def scope_fixture(tmp_path):
    def create(arm="fused", *, recipe_family="baseline", segment_bytes=1 << 20):
        campaign = (
            S.BATCHED.load_campaign(segment_bytes=segment_bytes)
            if recipe_family == "batched" else S.CAMPAIGN
        )
        source_root = tmp_path / arm / "source"
        source = source_root / "python/sglang/fixture.py"
        source.parent.mkdir(parents=True)
        source.write_text("# Synthetic source identity only\n")
        marker_path = source_root / ".mpu-source.json"
        marker = {
            "provenance": "git_archive",
            "source_commit": "c" * 40,
            "source_archive_sha256": "a" * 64,
        }
        write(marker_path, marker)
        fingerprint = S.core_fingerprint(source_root)
        stage = campaign.recipe(arm, cohort_barrier=True)
        runtime = {
            "git_commit": "c" * 40,
            "archived_source": marker,
            "git_commit_source": "archive_build_marker",
            "git_status": "unavailable: archived source has no Git index",
            "sglang_source": "/workspace/python/sglang/__init__.py",
            "gpu": "NVIDIA H800 PCIe, GPU-" + GPU_UUID + ", 81085 MiB, 580.0",
        }
        native_path = source_root.parent / "native-correctness.json"
        groups = [
            {
                "variant": variant,
                "eager": eager,
                "status": "success",
                "lifecycle_required": True,
                "lifecycle_results": [
                    {"case": name, "status": "passed"}
                    for name in ("abort_prefill", "abort_decode", "retract_decode")
                ],
            }
            for variant in ("cpu", "hbm")
            for eager in (True, False)
        ]
        native = {
            "status": "success",
            "stage": stage,
            "runtime": runtime,
            "groups": groups,
            "settings": {
                "model": "/models/qwen",
                "workload": "/results/workload.json",
                "workload_sha256": "b" * 64,
                "disable_cuda_graph": False,
            },
        }
        write(native_path, native)
        proof_path = source_root.parent / "correctness-campaign.json"
        proof = {
            "phase": "correctness",
            "status": "success",
            "source_fingerprint": fingerprint,
            "workload_identity": {"sha256": "b" * 64},
            "settings": {
                "model": "/models/qwen",
                "input_lens": [16384],
                "xm_correctness_cohort_barrier": True,
                "xm_correctness_cohort_timeout_seconds": 30.0,
            },
            "cases": [
                {"arm": arm, "stage": stage, "status": "success", "returncode": 0}
            ],
        }
        write(proof_path, proof)
        step = {
            "id": "correctness",
            "kind": "model",
            "status": "passed",
            "expected_model_stage": stage,
            "commands": [{"report": str(native_path)}],
            "results": [{"status": "passed"}],
        }
        acceptance_path = source_root.parent / "acceptance.json"
        receipt = {
            "status": "passed_correctness_only",
            "stage": stage,
            "runtime": runtime,
            "steps": [step],
            "correctness_campaign": identity(proof_path),
            "evidence_scope": {"target_model_correctness_executed": True},
        }
        write(acceptance_path, receipt)
        path = source_root.parent / "decode.sqlite"
        conn = sqlite3.connect(path)
        conn.executescript("""
            CREATE TABLE StringIds(id INTEGER,value TEXT);
            CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,correlationId INTEGER,nameId INTEGER);
            CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,deviceId INTEGER,streamId INTEGER,correlationId INTEGER,graphId INTEGER,demangledName INTEGER);
            CREATE TABLE TARGET_INFO_GPU(id INTEGER,uuid TEXT,name TEXT,busLocation TEXT,computeMajor INTEGER,computeMinor INTEGER);
        """)
        fused = campaign.ARMS[arm][0]
        config = stage["variants"]["cpu"]["hisparse_config"]
        full = config.get("xm_fused_resident_full_attention", False)
        two_stage = config.get("xm_fused_resident_first", False) and not full
        names = {
            1: "cudaGraphLaunch_v11000",
            2: "_quest_score_kernel",
            3: (
                "void xm_hisparse_tma::attention_kernel<2048, 32, 8>()"
                if fused
                else S.BASE_SCOPE.DECODE_ATTENTION_KERNEL
            ),
            4: "void xm_hisparse_tma::merge_kernel<32>()",
            5: "plan_cache_kernel",
            6: "child_checkpoint_kernel",
        }
        if full or two_stage:
            names[3] = (
                "void xm_hisparse_tma_mma::attention_kernel<2048, 16, false, 3>()"
                if full else "void xm_hisparse_tma_mma::attention_kernel<2048, 16, true, 1>()"
            )
            names[4] = "void xm_hisparse_tma_mma::merge_kernel<16>()"
        if two_stage:
            names[7] = "void xm_hisparse_tma_mma::attention_kernel<2048, 16, false, 2>()"
        conn.executemany("INSERT INTO StringIds VALUES (?,?)", names.items())
        conn.execute(
            "INSERT INTO TARGET_INFO_GPU VALUES (3,?,'NVIDIA H800 PCIe','0000:59:00.0',9,0)",
            (GPU_UUID,),
        )
        for correlation in (1, 2):
            conn.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,1)",
                (correlation * 10000, correlation * 10000 + 1, correlation),
            )
            for layer in range(48):
                base = correlation * 10000 + layer * 100
                for name, offset, duration in [(2, 0, 10), (5, 20, 10), (3, 40, 20)] + (
                    [(7, 62, 4)] if two_stage else []
                ) + (
                    [(4, 70, 10)] if fused else []
                ):
                    conn.execute(
                        "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?)",
                        (
                            base + offset,
                            base + offset + duration,
                            3,
                            7,
                            correlation,
                            11,
                            name,
                        ),
                    )
        conn.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (10001,20005,3,9,0,12,6)"
        )
        conn.commit()
        conn.close()
        ids = ["request-a", "request-b"]
        trace = [
            {
                "type": "session",
                "tp_size": 1,
                "pp_size": 1,
                "dp_size": 1,
                "disable_overlap_schedule": True,
                "disaggregation_mode": "null",
                "disable_radix_cache": True,
                "speculative_algorithm": None,
                "enable_mixed_chunk": False,
            }
        ]
        for sequence in range(101):
            trace.append(
                {
                    "type": "forward",
                    "sequence": sequence,
                    "forward_mode": "extend" if sequence == 0 else "decode",
                    "extend_lens": [16384, 16384] if sequence == 0 else None,
                    "success": True,
                    "request_ids": ids,
                    "stream_id": 111,
                    "launch_monotonic_ns": (sequence + 1) * 1000000,
                }
            )
        trace.append({"type": "idle_flush", "last_sequence": 100})
        trace_path = source_root.parent / "forward-0.jsonl"
        trace_path.write_text(
            "\n".join(json.dumps(row) for row in trace), encoding="utf-8"
        )
        profile = {
            "status": "captured_pending_role_analysis",
            "stage": stage,
            "runtime": runtime,
            "profile_variant": "cpu",
            "acceptance": identity(acceptance_path),
            "correctness_artifact": identity(native_path),
            "artifacts": [identity(path)],
            "configured_decode_steps": 2,
            "profile_request": {
                "activities": ["CUDA_PROFILER"],
                "num_steps": 2,
                "profile_by_stage": True,
                "profile_stages": ["decode"],
            },
            "server_command": [
                "--capture-range=cudaProfilerApi",
                "--cuda-graph-trace=node",
                "--xm-correctness-cohort-barrier",
                "--xm-correctness-cohort-timeout-seconds",
                "30.0",
                "--hisparse-config",
                json.dumps(stage["variants"]["cpu"]["hisparse_config"]),
            ],
            "workload": {
                "input_len": 16384,
                "output_len": 101,
                "concurrency": 2,
                "manifest": "/results/workload.json",
                "manifest_sha256": "b" * 64,
            },
            "completion_tokens": 202,
            "profiled_request_ids": ids,
            "stable_trigger": {
                "min_consecutive_decode_steps": 16,
                "required_actual_batch_size": 2,
            },
            "devices": [
                {"visible_ordinal": 0, "uuid": "GPU-" + GPU_UUID, "role": "compute"}
            ],
            "physical_gpu_inventory": "index, uuid, pci.bus_id, name\n0, GPU-"
            + GPU_UUID
            + ", 00000000:59:00.0, NVIDIA H800 PCIe",
        }
        for field, seq in (
            ("trigger_progress_before", 16),
            ("trigger_progress_after_ack", 17),
        ):
            profile[field] = dict(
                trace[seq + 1], consecutive_stable_decode_steps=seq, batch_size=len(ids)
            )
        profile_path = source_root.parent / "profile.json"
        write(profile_path, profile)
        return {
            "database": path,
            "profile_path": profile_path,
            "trace_path": trace_path,
            "correctness_campaign": proof_path,
            "acceptance": acceptance_path,
            "native_correctness": native_path,
            "archive_marker": marker_path,
            "source_root": source_root,
        }

    return create


@pytest.mark.parametrize("family,arm,segment_bytes", [
    ("baseline", "fused", 1 << 20),
    ("batched", "fused", 1 << 20),
    ("batched", "fused-resident-full", 1 << 20),
    ("batched", "gpucommand-combined-resident-full-protected", 65536),
    ("baseline", "fused-resident-first", 1 << 20),
    ("batched", "gpucommand-combined-resident-first-protected", 65536),
])
def test_recorded_recipe_family_roundtrip_keeps_legacy_and_new_arms(
    scope_fixture, family, arm, segment_bytes,
):
    args = scope_fixture(arm, recipe_family=family, segment_bytes=segment_bytes)
    report = S.verify(**args)
    stage = S.read(args["profile_path"])["stage"]
    campaign = S.campaign_for_stage(stage)
    assert campaign.recipe(arm, cohort_barrier=True) == stage
    assert campaign.BASE_COMMIT == (
        "5d1c8c55f2fe16733671165c76b3bd8d3bca2ddb"
        if family == "batched" else "b61d8c7f1529ff1971026ae68dcc42af80e7a592"
    )
    assert report["status"] == "passed"
    assert report["attention_kernels_per_layer"] == (2 if "resident-first" in arm else 1)


@pytest.mark.parametrize("mutation", ["family_marker", "segment_bytes"])
def test_batched_recipe_family_or_segment_cannot_drift(scope_fixture, mutation):
    args = scope_fixture(
        "fused-resident-full", recipe_family="batched", segment_bytes=65536
    )
    profile = S.read(args["profile_path"])
    if mutation == "family_marker":
        del profile["stage"]["xm_adaptation"]["transfer_backend"]
    else:
        profile["stage"]["variants"]["cpu"]["hisparse_config"]["xm_prefetch_segment_bytes"] = 32768
    write(args["profile_path"], profile)
    with pytest.raises(ValueError, match="exact arm recipe"):
        S.verify(**args)


@pytest.mark.parametrize("template", [
    "2048, 16, false, 0",
    "(int)2048, (int)16, (bool)0, (int)0",
])
def test_full_arm_requires_actual_phase3_and_rejects_a_renamed_phase0(scope_fixture, template):
    args = scope_fixture("fused-resident-full", recipe_family="batched")
    with sqlite3.connect(args["database"]) as conn:
        conn.execute(
            "UPDATE StringIds SET value=? WHERE id=3",
            ("void xm_hisparse_tma_mma::attention_kernel<" + template + ">(...)",),
        )
    reseal_sqlite_fixture(args)
    with pytest.raises(ValueError, match="single-kernel phase 3"):
        S.verify(**args)


@pytest.mark.parametrize("template", [
    "2048, 16, false, 3",
    "(int)2048, (int)16, (bool)0, (int)3",
])
def test_full_phase3_accepts_plain_and_real_cast_demangle(scope_fixture, template):
    args = scope_fixture("fused-resident-full", recipe_family="batched")
    with sqlite3.connect(args["database"]) as conn:
        conn.execute(
            "UPDATE StringIds SET value=? WHERE id=3",
            ("void xm_hisparse_tma_mma::attention_kernel<" + template + ">(...)",),
        )
    reseal_sqlite_fixture(args)
    report = S.verify(**args)
    assert report["status"] == "passed"
    assert report["attention_kernels_per_layer"] == 1


@pytest.mark.parametrize("arm", ["baseline", "fused", "combined-protected"])
def test_fixture_binds_main_graph_uuid_and_exact_arm(scope_fixture, arm):
    args = scope_fixture(arm)
    report = S.verify(**args)
    assert report["status"] == "passed"
    assert report["calls_per_graph"] == 48
    assert report["actual_batch_size"] == 2
    assert report["actual_decode_graph_launches"] == 2
    assert report["device_role"]["trace_device_id"] == 3
    assert report["device_role"]["mapping_verified_automatically"] is True
    assert report["graph_id"] == 11
    assert report["performance_result"] is False
    assert report["uses_author_flashmla_implementation"] is False
    if arm != "baseline":
        assert "scalar FP32" in report["attention_path"]
        assert report["fused_merge_calls"] == 96


def reseal_sqlite_fixture(args):
    profile = S.read(args["profile_path"])
    profile["artifacts"] = [identity(args["database"])]
    write(args["profile_path"], profile)


def test_mma_symbols_identify_path_without_claiming_native_instructions(scope_fixture):
    args = scope_fixture()
    with sqlite3.connect(args["database"]) as conn:
        conn.execute(
            "UPDATE StringIds SET value=replace(value, 'xm_hisparse_tma::', 'xm_hisparse_tma_mma::')"
        )
    reseal_sqlite_fixture(args)
    report = S.verify(**args)
    assert report["observed_fused_implementation"] == "bf16_mma"
    assert report["native_instruction_validation_included"] is False
    assert "native TMA/MMA instructions require separate" in report["attention_path"]


def test_mixed_fusion_implementations_are_rejected(scope_fixture):
    args = scope_fixture()
    with sqlite3.connect(args["database"]) as conn:
        conn.execute(
            "UPDATE StringIds SET value=replace(value, 'xm_hisparse_tma::', 'xm_hisparse_tma_mma::') WHERE id=3"
        )
    reseal_sqlite_fixture(args)
    with pytest.raises(ValueError, match="Mixed or missing fused"):
        S.verify(**args)


def test_fused_profile_cannot_hide_an_extra_reference_attention(scope_fixture):
    args = scope_fixture()
    with sqlite3.connect(args["database"]) as conn:
        conn.execute(
            "INSERT INTO StringIds VALUES (20, ?)",
            (S.BASE_SCOPE.DECODE_ATTENTION_KERNEL,),
        )
        conn.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (10050,10060,3,7,1,11,20)"
        )
    reseal_sqlite_fixture(args)
    with pytest.raises(ValueError, match="prefill kernel|reference/fallback"):
        S.verify(**args)


@pytest.mark.parametrize(
    "mutation,pattern",
    [
        ("source", "actual core fingerprint"),
        ("marker", "archive identity"),
        ("role", "exactly one captured compute"),
        ("uuid", "map uniquely"),
        ("recipe", "exact arm recipe"),
        ("command", "declared arm mechanism"),
        ("pending", "actual completed"),
        ("trigger", "metadata does not match"),
        ("native", "native correctness artifact identity"),
    ],
)
def test_unbound_source_role_recipe_or_trigger_never_passes(
    scope_fixture, mutation, pattern
):
    args = scope_fixture()
    profile = S.read(args["profile_path"])
    if mutation == "source":
        (args["source_root"] / "python/sglang/fixture.py").write_text("changed")
    elif mutation == "marker":
        profile["runtime"]["archived_source"]["source_archive_sha256"] = "d" * 64
    elif mutation == "role":
        profile["devices"][0]["role"] = "storage"
    elif mutation == "uuid":
        profile["devices"][0]["uuid"] = (
            "d" * 8 + "-" + "d" * 4 + "-" + "d" * 4 + "-" + "d" * 4 + "-" + "d" * 12
        )
    elif mutation == "recipe":
        profile["stage"]["xm_adaptation"]["arm"] = "baseline"
    elif mutation == "command":
        config = json.loads(profile["server_command"][-1])
        config["xm_fused_retrieval_attention"] = False
        profile["server_command"][-1] = json.dumps(config)
    elif mutation == "pending":
        profile["status"] = "planned"
    elif mutation == "trigger":
        profile["trigger_progress_before"]["launch_monotonic_ns"] += 1
    elif mutation == "native":
        native = S.read(args["native_correctness"])
        native["status"] = "running"
        write(args["native_correctness"], native)
    write(args["profile_path"], profile)
    with pytest.raises(ValueError, match=pattern):
        S.verify(**args)


@pytest.mark.parametrize(
    "mutation,pattern",
    [
        ("merge", "Missing layer"),
        ("child_attention", "unobserved main runtime"),
        ("duplicate_runtime", "runtime count"),
        ("device", "other-role device"),
        ("prefill", "genuine prefill"),
        ("layer_order", "exactly one attention"),
    ],
)
def test_incomplete_or_wrong_graph_activity_never_passes(
    scope_fixture, mutation, pattern
):
    args = scope_fixture()
    with sqlite3.connect(args["database"]) as conn:
        if mutation == "merge":
            conn.execute(
                "DELETE FROM CUPTI_ACTIVITY_KIND_KERNEL WHERE demangledName=4 AND start=12370"
            )
        elif mutation == "child_attention":
            conn.execute(
                "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET correlationId=0,graphId=12 WHERE demangledName=3 AND start=12340"
            )
        elif mutation == "duplicate_runtime":
            conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(1,2,1,1)")
            conn.execute("INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES(3,4,1,1)")
        elif mutation == "device":
            conn.execute(
                "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET deviceId=0 WHERE demangledName=3"
            )
        elif mutation == "prefill":
            conn.execute(
                "UPDATE StringIds SET value='genuine_prefill_kernel' WHERE id=6"
            )
        elif mutation == "layer_order":
            conn.execute(
                "UPDATE CUPTI_ACTIVITY_KIND_KERNEL SET start=12445,end=12465 WHERE demangledName=3 AND start=12340"
            )
    profile = S.read(args["profile_path"])
    profile["artifacts"] = [identity(args["database"])]
    write(args["profile_path"], profile)
    with pytest.raises(ValueError, match=pattern):
        S.verify(**args)


@pytest.mark.parametrize(
    "mutation,pattern",
    [
        ("missing", "Incomplete or reordered"),
        ("nonmonotonic", "Non-monotonic"),
        ("membership", "Profile decode output coverage"),
        ("batch", "Actual batch"),
    ],
)
def test_raw_forward_trace_boundaries_are_required(scope_fixture, mutation, pattern):
    args = scope_fixture()
    trace = [json.loads(line) for line in args["trace_path"].read_text().splitlines()]
    if mutation == "missing":
        del trace[22]
    elif mutation == "nonmonotonic":
        trace[50]["launch_monotonic_ns"] = trace[49]["launch_monotonic_ns"]
    elif mutation == "membership":
        trace[20]["request_ids"] = ["request-a"]
    elif mutation == "batch":
        trace[50]["batch_size"] = 3
    args["trace_path"].write_text("\n".join(json.dumps(row) for row in trace))
    with pytest.raises(ValueError, match=pattern):
        S.verify(**args)


def test_rejected_cli_scope_emits_failure_and_never_pass(scope_fixture, tmp_path):
    args = scope_fixture()
    profile = S.read(args["profile_path"])
    profile["status"] = "planned"
    write(args["profile_path"], profile)
    output = tmp_path / "failed-scope.json"
    argv = []
    for field, option in (
        ("database", "sqlite"),
        ("profile_path", "profile"),
        ("trace_path", "trace"),
        ("correctness_campaign", "correctness-campaign"),
        ("acceptance", "acceptance"),
        ("native_correctness", "native-correctness"),
        ("archive_marker", "archive-marker"),
        ("source_root", "source-root"),
    ):
        argv += ["--" + option, str(args[field])]
    assert S.main(argv + ["--output", str(output)]) == 2
    report = S.read(output)
    assert report["status"] == "failed_scope_verification"
    assert report["actual_decode_scope_verified"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        "proof_false",
        "proof_missing",
        "proof_integer",
        "proof_timeout_wrong",
        "proof_timeout_missing",
        "native_false",
        "receipt_false",
        "case_false",
        "profile_false",
        "all_false",
        "command_missing",
        "command_duplicate",
        "timeout_wrong",
        "timeout_missing_value",
    ],
)
def test_cohort_proof_stage_and_actual_command_must_agree(scope_fixture, mutation):
    args = scope_fixture()
    profile = S.read(args["profile_path"])
    proof = S.read(args["correctness_campaign"])
    receipt = S.read(args["acceptance"])
    native = S.read(args["native_correctness"])
    if mutation == "proof_false":
        proof["settings"]["xm_correctness_cohort_barrier"] = False
    elif mutation == "proof_missing":
        del proof["settings"]["xm_correctness_cohort_barrier"]
    elif mutation == "proof_integer":
        proof["settings"]["xm_correctness_cohort_barrier"] = 1
    elif mutation == "proof_timeout_wrong":
        proof["settings"]["xm_correctness_cohort_timeout_seconds"] = 60.0
    elif mutation == "proof_timeout_missing":
        del proof["settings"]["xm_correctness_cohort_timeout_seconds"]
    elif mutation == "native_false":
        native["stage"]["server_options"]["xm_correctness_cohort_barrier"] = False
    elif mutation == "receipt_false":
        receipt["stage"]["server_options"]["xm_correctness_cohort_barrier"] = False
    elif mutation == "case_false":
        proof["cases"][0]["stage"]["server_options"][
            "xm_correctness_cohort_barrier"
        ] = False
    elif mutation == "profile_false":
        profile["stage"]["server_options"]["xm_correctness_cohort_barrier"] = False
    elif mutation == "all_false":
        stage = S.CAMPAIGN.recipe("fused", cohort_barrier=False)
        proof["settings"]["xm_correctness_cohort_barrier"] = False
        proof["cases"][0]["stage"] = stage
        native["stage"] = stage
        receipt["stage"] = stage
        receipt["steps"][0]["expected_model_stage"] = stage
        profile["stage"] = stage
    elif mutation == "command_missing":
        profile["server_command"].remove("--xm-correctness-cohort-barrier")
    elif mutation == "command_duplicate":
        profile["server_command"].append("--xm-correctness-cohort-barrier")
    elif mutation == "timeout_wrong":
        index = profile["server_command"].index(
            "--xm-correctness-cohort-timeout-seconds"
        )
        profile["server_command"][index + 1] = "60.0"
    elif mutation == "timeout_missing_value":
        index = profile["server_command"].index(
            "--xm-correctness-cohort-timeout-seconds"
        )
        profile["server_command"] = profile["server_command"][: index + 1]
    write(args["correctness_campaign"], proof)
    write(args["native_correctness"], native)
    receipt["correctness_campaign"] = identity(args["correctness_campaign"])
    write(args["acceptance"], receipt)
    profile["acceptance"] = identity(args["acceptance"])
    profile["correctness_artifact"] = identity(args["native_correctness"])
    write(args["profile_path"], profile)
    with pytest.raises(
        ValueError, match="cohort barrier|exact arm recipe|exact successful"
    ):
        S.verify(**args)
