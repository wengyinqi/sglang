"""Write v2 formal raw-review schema without creating measured results."""

import json
from pathlib import Path

import source017_capacity_raw_review042 as RAW
import source017_capacity_report_append043 as REPORT

ROOT = Path(__file__).resolve().parent.parent


def schema():
    name = {"type": "string", "minLength": 1}
    digest = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
    artifact = {
        "type": "object",
        "required": ["name", "role", "path", "bytes", "sha256", "origin_path"],
        "properties": {
            "name": name,
            "role": {"enum": list(REPORT.ROLES)},
            "path": {"type": "string", "pattern": "^[dD]:[\\/]"},
            "bytes": {"type": "integer", "minimum": 1},
            "sha256": digest,
            "origin_path": name,
            "origin_aliases": {"type": "array", "items": name, "uniqueItems": True},
        },
        "additionalProperties": False,
    }
    round_item = {
        "type": "object",
        "required": ["raw_round", "before_HTTP", "response_binding"],
        "properties": {
            key: name for key in ("raw_round", "before_HTTP", "response_binding")
        },
        "additionalProperties": False,
    }
    group = {
        "type": "object",
        "required": [
            "arm",
            "eager",
            "group_id",
            "native_manifest",
            "server_info",
            "native_trace",
            "Graph_sidecar",
            "lifecycle_baseline",
            "lifecycle_artifacts",
            "rounds",
        ],
        "properties": {
            "arm": {"enum": ["baseline", "fused", "combined"]},
            "eager": {"type": "boolean"},
            "group_id": name,
            **{
                key: name
                for key in (
                    "native_manifest",
                    "server_info",
                    "native_trace",
                    "Graph_sidecar",
                    "lifecycle_baseline",
                )
            },
            "lifecycle_artifacts": {
                "type": "array",
                "minItems": 3,
                "items": name,
                "uniqueItems": True,
            },
            "rounds": {
                "type": "array",
                "minItems": 3,
                "maxItems": 3,
                "items": round_item,
            },
        },
        "additionalProperties": False,
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "urn:source017:capacity-raw-review-request:v2",
        "title": "Source017 independent restored capacity raw review request v2",
        "description": "Formal real-measurement input only. Does not launch a GPU. Original long/reuse rounds use frozenfirstR16K; original short round65/4097 and lifecycle/readiness are separately scoped. Every Linux origin maps to immutable D bytes/SHA. Current runner protocol is exact R14/C14, three paired repeats, finite burst and actualGraph. No sustainedQPS/maxconcurrency claim.",
        "type": "object",
        "required": [
            "kind",
            "GPU_model_measurement",
            "request_slots_R",
            "source_tree",
            "artifact_bindings",
            "control_groups",
            "reference_raw_round",
        ],
        "properties": {
            "kind": {"const": "source017_capacity_raw_review_request_v2"},
            "GPU_model_measurement": {"const": True},
            "synthetic_CPU_fixture": {"const": False},
            "request_slots_R": {"const": 14},
            "source_tree": {"type": "string", "pattern": "^[dD]:[\\/]"},
            "reference_raw_round": name,
            "artifact_bindings": {
                "type": "array",
                "minItems": len(RAW.REQUIRED_NAMES),
                "items": artifact,
                "allOf": [
                    {
                        "contains": {
                            "type": "object",
                            "properties": {"name": {"const": key}},
                            "required": ["name"],
                        },
                        "minContains": 1,
                        "maxContains": 1,
                    }
                    for key in sorted(RAW.REQUIRED_NAMES)
                ],
            },
            "control_groups": {
                "type": "array",
                "minItems": 6,
                "maxItems": 6,
                "items": group,
                "allOf": [
                    {
                        "contains": {
                            "type": "object",
                            "properties": {
                                "arm": {"const": arm},
                                "eager": {"const": eager},
                            },
                            "required": ["arm", "eager"],
                        },
                        "minContains": 1,
                        "maxContains": 1,
                    }
                    for arm in ("baseline", "fused", "combined")
                    for eager in (True, False)
                ],
            },
        },
        "additionalProperties": False,
        "$comment": "Runtime additionally reopens all bytes, checks exact source1973/benchmark174/tool pins, origin aliases, round inputs/outputs, native11fields, fullglobaltrace/Graph and selectedRID ordinals, per-observation named-cache/backend budgets and original8QKV metadata/native binding. Formal acceptance has no --cpu-fixture CLI escape.",
    }


def main():
    output = ROOT / "source017-capacity-raw-review-request-v2-schema053.json"
    REPORT.write_new(output, schema())
    print(
        json.dumps(
            {
                "schema": REPORT.identity(output),
                "GPU_execution": False,
                "accepted_points": 0,
            }
        )
    )


if __name__ == "__main__":
    main()
