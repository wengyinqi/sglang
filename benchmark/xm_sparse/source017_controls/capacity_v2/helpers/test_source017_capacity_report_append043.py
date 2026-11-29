"""CPU checks of v2 scope/template/rejection; accepted measured points stay0."""

import copy
import json
from pathlib import Path

import pytest

import source017_capacity_raw_review042 as RAW
import source017_capacity_report_append043 as REPORT
import source017_capacity_schema053 as SCHEMA

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "report-assembly-source017-current-ready022.json"


def synthetic_shape():
    names = set(RAW.REQUIRED_NAMES) | {
        "manifest",
        "info",
        "trace",
        "graph",
        "lifecycle",
        "fault0",
        "fault1",
        "fault2",
        "round0",
        "round1",
        "round2",
        "pre0",
        "pre1",
        "pre2",
        "response0",
        "response1",
        "response2",
    }
    records = [
        {
            "name": name,
            "role": "independent_review_tool",
            "path": "D:/explicit-synthetic-fixture/" + name,
            "origin_path": "/explicit-synthetic-fixture/" + name,
            "bytes": 1,
            "sha256": "0" * 64,
        }
        for name in sorted(names)
    ]
    groups = []
    for arm in ("baseline", "fused", "combined"):
        for eager in (True, False):
            groups.append(
                {
                    "arm": arm,
                    "eager": eager,
                    "group_id": arm + str(eager),
                    "native_manifest": "manifest",
                    "server_info": "info",
                    "native_trace": "trace",
                    "Graph_sidecar": "graph",
                    "lifecycle_baseline": "lifecycle",
                    "lifecycle_artifacts": ["fault0", "fault1", "fault2"],
                    "rounds": [
                        {
                            "raw_round": f"round{i}",
                            "before_HTTP": f"pre{i}",
                            "response_binding": f"response{i}",
                        }
                        for i in range(3)
                    ],
                }
            )
    return {
        "kind": "source017_capacity_raw_review_request_v2",
        "GPU_model_measurement": False,
        "synthetic_CPU_fixture": True,
        "request_slots_R": 14,
        "source_tree": "D:/explicit-synthetic-fixture/source",
        "artifact_bindings": records,
        "control_groups": groups,
        "reference_raw_round": "round0",
    }


def test_pending_v2_keeps_sealed_base_and_zero_results():
    before = REPORT.identity(BASE)
    value = REPORT.template(BASE)
    assert (
        value["kind"] == "source017_capacity_append_only_report_manifest_v2"
        and value["schema_version"] == 2
    )
    assert (
        value["accepted_points"] == []
        and value["status"] == "pending_GPU_strict_results"
    )
    assert (
        value["claims"]["capacity_benefit_established"] is False
        and value["claims"]["maximum_concurrency_established"] is False
    )
    assert value["pending_results"]["R_C_actual_B"] is None
    assert "HTTP-close TPOT" in value["metric_contract"]["primary"]
    assert REPORT.identity(BASE) == before


@pytest.mark.parametrize(
    "kind",
    [
        "source017_capacity_strict_raw_review",
        "source017_capacity_CPU_fixture_raw_review_v2",
        "source017_named8GiB_R14_direct_pressure_plan041",
    ],
)
def test_preparation_or_CPU_kind_cannot_enter_measured_report(tmp_path, kind):
    path = tmp_path / "explicit-synthetic.json"
    path.write_text(
        json.dumps(
            {
                "kind": kind,
                "status": "passed",
                "GPU_model_measurement": False,
                "synthetic_CPU_fixture": True,
            }
        )
    )
    with pytest.raises(ValueError):
        REPORT.validate_review(path)


def test_formal_kind_with_CPU_scope_is_rejected_before_any_artifact_access(tmp_path):
    path = tmp_path / "explicit-synthetic.json"
    path.write_text(
        json.dumps(
            {
                "kind": "source017_capacity_strict_raw_review_v2",
                "status": "passed",
                "all_required_gates_passed": True,
                "GPU_model_measurement": False,
                "raw_modified": False,
                "synthetic_CPU_fixture": True,
            }
        )
    )
    with pytest.raises(ValueError, match="No planned/CPU-only"):
        REPORT.validate_review(path)


def test_no_strict_measured_points_cannot_build_report():
    with pytest.raises(ValueError, match="No strict-pass"):
        REPORT.build(BASE, [])


def test_internal_CPU_shape_does_not_enable_formal_measured_acceptance():
    request = synthetic_shape()
    RAW.validate_request_shape(request, cpu_fixture=True)
    with pytest.raises(ValueError, match="Synthetic request"):
        RAW.validate_request_shape(request)
    schema = SCHEMA.schema()
    assert schema["properties"]["GPU_model_measurement"]["const"] is True
    assert schema["properties"]["synthetic_CPU_fixture"]["const"] is False
    assert schema["additionalProperties"] is False


@pytest.mark.parametrize(
    "mutation",
    [
        "missing_native_output",
        "bool_R",
        "repeat_group",
        "missing_lifecycle",
        "missing_before_HTTP",
        "unbound_reference",
        "duplicate_raw_name",
    ],
)
def test_v2_schema_runtime_rejects_incomplete_or_misaligned_raw_request(mutation):
    request = copy.deepcopy(synthetic_shape())
    if mutation == "missing_native_output":
        request["artifact_bindings"] = [
            row
            for row in request["artifact_bindings"]
            if row["name"] != "native_output"
        ]
    elif mutation == "bool_R":
        request["request_slots_R"] = True
    elif mutation == "repeat_group":
        request["control_groups"][1] = copy.deepcopy(request["control_groups"][0])
    elif mutation == "missing_lifecycle":
        request["control_groups"][0]["lifecycle_artifacts"] = []
    elif mutation == "missing_before_HTTP":
        del request["control_groups"][0]["rounds"][0]["before_HTTP"]
    elif mutation == "unbound_reference":
        request["reference_raw_round"] = "not_bound"
    else:
        request["artifact_bindings"].append(
            copy.deepcopy(request["artifact_bindings"][0])
        )
    with pytest.raises(ValueError):
        RAW.validate_request_shape(request, cpu_fixture=True)


def test_v2_budget_contract_keeps_configured_calibration_and_same_snapshot_separate():
    value = REPORT.template(BASE)
    assert "Configured cache budget" in value["schema_changes_from_024"]
    assert "each observed" in value["schema_changes_from_024"]
    assert "Unexposed allocator resolved bytes" in value["schema_changes_from_024"]
    assert "owned_PGID_teardown_original_RAM_gate" in value["required_raw_gates"]
    assert "original_control_calibration_all_raw" in value["required_raw_gates"]
    assert value["accepted_points"] == []
