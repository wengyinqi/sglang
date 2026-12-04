"""Synthetic NVML/SQLite/counter contracts, never hardware performance evidence."""

import copy
import importlib.util
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "phase1_diagnostics_under_test", ROOT / "benchmark/xm_sparse/phase1_diagnostics.py"
)
D = importlib.util.module_from_spec(spec)
spec.loader.exec_module(D)


def telemetry_row(memory, *, uuid="GPU-test", status="success", phase="decode"):
    return {
        "monotonic_ns": 1_000_000_000,
        "query_status": status,
        "query_error": None if status == "success" else "synthetic query failure",
        "gpus": [{"index": "0", "uuid": uuid, "memory.used": str(memory)}]
        if status == "success"
        else [],
        "scheduler": {
            "status": "server_info_observed",
            "states": [
                {
                    "mpu_forward_progress": {
                        "forward_mode": phase,
                        "sequence": 17,
                    }
                }
            ],
        },
    }


def test_NVML_summary_uses_query_samples_and_GPU_total_only():
    rows = [
        telemetry_row(100, phase="prefill"),
        telemetry_row(999, status="failed"),
        telemetry_row(140, phase="decode"),
    ]
    result = D.summarize_nvml(rows, expected_uuid="GPU-test")
    assert result["query_samples"] == 3
    assert result["query_failures"] == 1
    assert result["gpus"]["GPU-test"]["memory_used_mib"] == {
        "samples": 2,
        "mean": 120,
        "max": 140,
    }
    gpu = result["gpus"]["GPU-test"]
    assert "phases" not in gpu and "prefill" not in gpu and "decode" not in gpu


def test_NVML_GPU_UUIDs_are_kept_separate():
    rows = [telemetry_row(100), telemetry_row(200, uuid="GPU-other")]
    result = D.summarize_nvml(rows)
    assert set(result["gpus"]) == {"GPU-test", "GPU-other"}
    assert result["gpus"]["GPU-test"]["memory_used_mib"]["mean"] == 100
    assert result["gpus"]["GPU-other"]["memory_used_mib"]["mean"] == 200


def test_NVML_expected_UUID_must_be_observed():
    with pytest.raises(ValueError):
        D.summarize_nvml([telemetry_row(100)], expected_uuid="GPU-missing")


def test_NVML_duplicate_UUID_in_one_query_is_rejected():
    row = telemetry_row(100)
    row["gpus"].append(copy.deepcopy(row["gpus"][0]))
    with pytest.raises(ValueError):
        D.summarize_nvml([row])


@pytest.mark.parametrize("value", ["NaN", "Infinity", "-1", "not-a-number"])
def test_NVML_invalid_memory_is_rejected(value):
    with pytest.raises(ValueError):
        D.summarize_nvml([telemetry_row(value)])


def counters():
    return {
        "gpu_batches": 0,
        "submitted_batches": 0,
        "completed_batches": 0,
        "cpu_publication_batches": 0,
        "doorbell_writes": 0,
        "gpu_generated_copy_commands": 0,
        "gpu_generated_checkpoint_commands": 0,
        "gpu_generated_command_dwords": 0,
        "requested_bytes": 0,
        "submitted_bytes": 0,
        "completed_bytes": 0,
        "cpu_submission_ns": 0,
        "errors": 0,
        "gpu_errors": 0,
    }


def completed_counters():
    result = counters()
    result.update(
        gpu_batches=2,
        submitted_batches=2,
        completed_batches=2,
        cpu_publication_batches=2,
        doorbell_writes=2,
        gpu_generated_copy_commands=4,
        gpu_generated_checkpoint_commands=2,
        gpu_generated_command_dwords=76,
        requested_bytes=4096,
        submitted_bytes=4096,
        completed_bytes=4096,
        cpu_submission_ns=6000,
    )
    return result


def test_native_counters_expose_publication_cost_and_exact_byte_scope():
    result = D.native_counter_statistics(counters(), completed_counters())
    assert result["delta"]["cpu_publication_batches"] == 2
    assert result["delta"]["doorbell_writes"] == 2
    assert result["cpu_publication_mean_us"] == 3
    assert result["submitted_bytes"] == 4096
    assert result["gpu_generated_copy_commands"] == 4
    assert result["gpu_generated_checkpoint_commands"] == 2
    assert result["hardware_copy_engine_bandwidth_measured"] is False


def test_native_idle_delta_does_not_invent_mean_publication_cost():
    before = completed_counters()
    result = D.native_counter_statistics(before, copy.deepcopy(before))
    assert result["cpu_publication_mean_us"] is None
    assert result["submitted_bytes"] == 0


@pytest.mark.parametrize(
    "field",
    ["requested_bytes", "completed_bytes", "doorbell_writes", "completed_batches"],
)
def test_native_counter_conservation_failure_is_rejected(field):
    after = completed_counters()
    after[field] -= 1
    with pytest.raises(ValueError):
        D.native_counter_statistics(counters(), after)


def test_native_decreasing_counter_is_rejected():
    before = completed_counters()
    after = copy.deepcopy(before)
    after["cpu_submission_ns"] -= 1
    with pytest.raises(ValueError):
        D.native_counter_statistics(before, after)


def sqlite_fixture(tmp_path, *, memcpy=True, runtime=True):
    path = tmp_path / "decode.sqlite"
    with sqlite3.connect(path) as connection:
        connection.executescript(
            "CREATE TABLE StringIds(id INTEGER, value TEXT);"
            "CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL("
            "start INTEGER,end INTEGER,deviceId INTEGER,streamId INTEGER,"
            "correlationId INTEGER,graphId INTEGER,demangledName INTEGER);"
        )
        connection.executemany(
            "INSERT INTO StringIds VALUES (?,?)",
            [
                (1, "cudaGraphLaunch"),
                (2, "cudaEventRecord"),
                (3, "xm_hisparse_tma_mma::resident_attention_kernel"),
                (4, "xm_prefetch_priority_gate_kernel"),
            ],
        )
        connection.executemany(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?,?)",
            [(100, 200, 0, 1, 100, 7, 3), (110, 120, 0, 9, 102, 9, 4)],
        )
        if runtime:
            connection.execute(
                "CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME("
                "start INTEGER,end INTEGER,correlationId INTEGER,nameId INTEGER)"
            )
            connection.executemany(
                "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?)",
                [(1, 2, 100, 1), (3, 4, 102, 2)],
            )
        if memcpy:
            connection.execute(
                "CREATE TABLE CUPTI_ACTIVITY_KIND_MEMCPY("
                "start INTEGER,end INTEGER,deviceId INTEGER,streamId INTEGER,"
                "correlationId INTEGER,graphId INTEGER,bytes INTEGER,"
                "copyKind INTEGER,srcKind INTEGER,dstKind INTEGER)"
            )
            connection.execute(
                "INSERT INTO CUPTI_ACTIVITY_KIND_MEMCPY VALUES (?,?,?,?,?,?,?,?,?,?)",
                (130, 180, 0, 9, 103, 0, 4096, 1, 1, 3),
            )
    return path


def test_SQLite_activity_keeps_observed_runtime_auxiliary_and_copy_rows(tmp_path):
    path = sqlite_fixture(tmp_path)
    result = D.sqlite_activity(path, graph_id=7, main_correlations=[100])
    runtime_text = json.dumps(result["runtime_api_rows"])
    assert "cudaGraphLaunch" in runtime_text and "cudaEventRecord" in runtime_text
    auxiliary_text = json.dumps(result["auxiliary_kernel_rows"])
    assert "xm_prefetch_priority_gate_kernel" in auxiliary_text
    assert "resident_attention_kernel" not in auxiliary_text
    assert result["memcpy"]["status"] == "observed"
    assert "4096" in json.dumps(result["memcpy"])
    assert "doorbell" not in runtime_text.lower()


def test_SQLite_absent_memcpy_is_unobserved_not_zero_bandwidth(tmp_path):
    path = sqlite_fixture(tmp_path, memcpy=False)
    result = D.sqlite_activity(path, graph_id=7, main_correlations=[100])
    assert result["memcpy"]["status"] == "not_observed"
    assert result["memcpy"].get("bandwidth_bytes_per_second") is None


def test_SQLite_absent_runtime_does_not_invent_publisher_calls(tmp_path):
    path = sqlite_fixture(tmp_path, runtime=False)
    result = D.sqlite_activity(path, graph_id=7, main_correlations=[100])
    assert result["runtime_api_rows"] == []


@pytest.mark.parametrize(
    "name,role",
    [
        (
            "void xm_hisparse_tma_mma::resident_order_kernel<128>(int*)",
            "resident_ordering",
        ),
        (
            "void (anonymous namespace)::produce_kernel((anonymous namespace)::DeviceState, int*)",
            "gpu_command_production",
        ),
        (
            "void (anonymous namespace)::forward_done_kernel((anonymous namespace)::DeviceState, int*)",
            "gpu_forward_completion_publication",
        ),
        (
            "void (anonymous namespace)::check_kernel((anonymous namespace)::DeviceState, int)",
            "gpu_dependency_wait",
        ),
        (
            "void (anonymous namespace)::protect_kernel((anonymous namespace)::DeviceState, int, bool)",
            "gpu_priority_gate",
        ),
        ("void gemm_kernel(float*)", None),
    ],
)
def test_observed_native_and_ordering_symbols_have_separate_roles(name, role):
    assert D.diagnostic_kernel_role(name) == role


def test_capture_plan_freezes_six_arms_and_observed_batch_without_running(tmp_path):
    profiles = tmp_path / "not_created"
    options = SimpleNamespace(
        correctness_campaign=Path("/results/phase1/correctness/campaign.json"),
        profiles_root=profiles,
        batch_size=4,
        expected_steps=96,
    )
    plan = D.capture_plan(options)
    assert plan["status"] == "planned_only"
    assert plan["actual_batch_required"] == 4
    assert plan["configured_profile_steps"] == 96
    assert plan["source_fingerprint_required"] == D.CORE_FINGERPRINT
    assert len(plan["commands"]) == 6
    assert plan["arm_aliases"] == D.ARMS
    assert "native-publisher" in plan["publisher_requirement"]
    for alias, arm, command in zip(D.ARMS, D.ARMS.values(), plan["commands"]):
        assert command[:2] == ["python", "benchmark/xm_sparse/profile_decode.py"]
        values = {
            name: command[command.index(name) + 1]
            for name in (
                "--arm",
                "--input-len",
                "--batch-size",
                "--output-len",
                "--profile-steps",
                "--stable-steps",
                "--output-dir",
                "--correctness-campaign",
            )
        }
        assert values == {
            "--arm": arm,
            "--input-len": "16384",
            "--batch-size": "4",
            "--output-len": "256",
            "--profile-steps": "96",
            "--stable-steps": "16",
            "--output-dir": (profiles / alias).as_posix(),
            "--correctness-campaign": options.correctness_campaign.as_posix(),
        }
        assert command[-1] == "--execute"
    assert not profiles.exists()


def test_capture_plan_requires_actual_correctness_receipt_path(tmp_path):
    options = SimpleNamespace(
        correctness_campaign=None,
        profiles_root=tmp_path,
        batch_size=4,
        expected_steps=96,
    )
    with pytest.raises(ValueError):
        D.capture_plan(options)


@pytest.mark.parametrize(
    "change,message",
    [
        ("arm", "arm differs"),
        ("batch", "batch/layer geometry"),
        ("steps", "step count"),
        ("archive", "archived model core"),
    ],
)
def test_capture_static_bindings_reject_before_SQLite_access(
    tmp_path, monkeypatch, change, message
):
    proof_sha = "a" * 64
    formal = {"correctness_receipt": {"sha256": proof_sha}}
    scope = {
        "status": "passed",
        "actual_decode_scope_verified": True,
        "provenance": {
            "source_fingerprint": copy.deepcopy(D.CORE_FINGERPRINT),
            "source_commit": D.PLAN.CORE_COMMIT,
            "source_archive_sha256": D.PLAN.SOURCE_ARCHIVE_SHA256,
            "correctness_campaign_sha256": proof_sha,
        },
        "arm": D.ARMS["baseline"],
        "actual_batch_size": 4,
        "calls_per_graph": 48,
        "configured_decode_steps": 96,
        "actual_decode_graph_launches": 97,
        "boundary_step_included": True,
    }
    if change == "arm":
        scope["arm"] = D.ARMS["resident-full"]
    elif change == "batch":
        scope["actual_batch_size"] = 8
    elif change == "steps":
        scope["configured_decode_steps"] = 95
    else:
        scope["provenance"]["source_archive_sha256"] = "b" * 64
    capture = tmp_path / "capture"
    capture.mkdir()
    (capture / "profile.json").write_text("{}", encoding="utf-8")
    (tmp_path / "decode-scope.json").write_text(json.dumps(scope), encoding="utf-8")
    (tmp_path / "diagnostic-status.json").write_text(
        json.dumps({"status": "diagnostic_complete"}), encoding="utf-8"
    )
    monkeypatch.setattr(D, "load", lambda *_: SimpleNamespace())

    def must_not_open_SQLite(*_, **__):
        raise AssertionError("Static source/arm/batch bindings must fail first")

    monkeypatch.setattr(D.sqlite3, "connect", must_not_open_SQLite)
    with pytest.raises(ValueError, match=message):
        D.validate_capture(
            tmp_path, "baseline", formal, batch_size=4, expected_steps=96
        )


def test_prepared_capture_reuses_SQLite_and_preserves_every_layer_result(
    tmp_path, monkeypatch
):
    fixtures = D.load(
        ROOT / "test/manual/xm_sparse/test_analysis.py", "diagnostic_cache_fixtures"
    )
    analysis = D.load(ROOT / "benchmark/xm_sparse/analyze.py", "diagnostic_cache_analysis")
    database, scope = fixtures.profile_fixture(tmp_path)
    expected = [analysis.attention_profile(database, scope, layer_index=i) for i in range(48)]
    connect = analysis.sqlite3.connect
    calls = []

    def observed_connect(*args, **kwargs):
        calls.append(args)
        return connect(*args, **kwargs)

    monkeypatch.setattr(analysis.sqlite3, "connect", observed_connect)
    prepared = analysis.prepare_attention_profile(database, scope)
    actual = [
        analysis.attention_profile(database, scope, layer_index=i, prepared=prepared)
        for i in range(48)
    ]
    assert actual == expected
    assert len(calls) == 1
    assert all(
        row["main_graph_kernel_inventory"] is prepared["main_graph_kernel_inventory"]
        for row in actual
    )


def test_prepared_capture_rejects_scope_change_and_database_modification(tmp_path):
    fixtures = D.load(
        ROOT / "test/manual/xm_sparse/test_analysis.py", "diagnostic_changed_fixtures"
    )
    analysis = D.load(ROOT / "benchmark/xm_sparse/analyze.py", "diagnostic_changed_analysis")
    database, scope = fixtures.profile_fixture(tmp_path)
    prepared = analysis.prepare_attention_profile(database, scope)
    with pytest.raises(ValueError, match="Prepared attention capture differs"):
        analysis.attention_profile(
            database, {**scope, "actual_batch_size": 2}, prepared=prepared
        )
    with database.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Prepared attention capture differs"):
        analysis.attention_profile(database, scope, prepared=prepared)
