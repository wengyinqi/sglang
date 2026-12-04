"""Reopen six verified decode captures and report observed kernel/NVML costs.

This entry point never starts a model or contacts a server. --plan writes a
sequential capture script for the existing profile_decode.py entry point.
"""

import argparse
import csv
import hashlib
import json
import math
import shlex
import sqlite3
from collections import defaultdict
from pathlib import Path
from statistics import mean

DIRECTORY = Path(__file__).resolve().parent


def load(path, name):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PLAN = load(DIRECTORY / "phase1_campaign.py", "phase1_diagnostic_plan")
ARMS, CORE_FINGERPRINT = PLAN.ARMS, PLAN.CORE_FINGERPRINT


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def identity(path):
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(2**20), b""):
            digest.update(chunk)
    return {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def summarize_nvml(rows, *, expected_uuid=None):
    """Summarize successful GPU-total samples, without assigning phase labels."""
    values, failures = defaultdict(list), 0
    for row in rows:
        if row.get("query_status") != "success":
            failures += 1
            continue
        seen = set()
        for gpu in row.get("gpus", []):
            uuid = gpu.get("uuid")
            require(isinstance(uuid, str) and uuid, "NVML GPU UUID is missing")
            require(uuid not in seen, "Duplicate NVML GPU UUID in one query")
            seen.add(uuid)
            try:
                memory = float(gpu["memory.used"])
            except (ValueError, TypeError, KeyError) as error:
                raise ValueError("Invalid NVML memory.used sample") from error
            require(math.isfinite(memory) and memory >= 0, "Invalid NVML memory value")
            values[uuid].append(memory)
    if expected_uuid is not None:
        require(
            expected_uuid in values,
            "Expected compute UUID has no successful NVML sample",
        )
    return {
        "query_samples": len(rows),
        "query_failures": failures,
        "gpus": {
            uuid: {
                "memory_used_mib": {
                    "samples": len(samples),
                    "mean": mean(samples),
                    "max": max(samples),
                }
            }
            for uuid, samples in sorted(values.items())
        },
        "scope": "Successful whole-GPU NVML samples in this supplied collection interval",
    }


def native_counter_statistics(before, after):
    """Idle native counters measure publication accounting and host-call cost."""
    required = (
        "submitted_batches",
        "completed_batches",
        "cpu_publication_batches",
        "doorbell_writes",
        "gpu_generated_copy_commands",
        "gpu_generated_checkpoint_commands",
        "requested_bytes",
        "submitted_bytes",
        "completed_bytes",
        "errors",
        "gpu_errors",
    )
    require(
        all(key in before and key in after for key in required),
        "Missing native counter fields",
    )
    counters = set(required) | {
        "gpu_batches",
        "cpu_submission_ns",
        "gpu_generated_command_dwords",
        "host_batch_api_calls",
        "cpu_idle_polls",
        "submitted_descriptors",
        "submitted_segments",
        "segment_descriptors",
        "checkpoint_commands",
        "completed_segments",
        "future_batches",
        "future_submitted_bytes",
        "attention_pauses",
        "attention_resumes",
        "dispatch_pauses",
        "dispatch_resumes",
        "combine_pauses",
        "combine_resumes",
    }
    delta = {}
    for key in counters.intersection(set(before) | set(after)):
        left, right = before.get(key, 0), after.get(key, 0)
        require(
            type(left) is int and type(right) is int,
            "Non-integer native counter: " + key,
        )
        require(0 <= left <= right, "Decreasing/negative native counter: " + key)
        delta[key] = right - left
    publications = delta["cpu_publication_batches"]
    require(
        publications
        == delta["doorbell_writes"]
        == delta["submitted_batches"]
        == delta["completed_batches"],
        "Native publication/doorbell/batch counters do not conserve",
    )
    require(
        delta["requested_bytes"]
        == delta["submitted_bytes"]
        == delta["completed_bytes"],
        "Native requested/submitted/completed bytes do not conserve",
    )
    require(
        delta["errors"] == delta["gpu_errors"] == 0, "Native transport reports errors"
    )
    if "gpu_generated_command_dwords" in delta:
        require(
            delta["gpu_generated_command_dwords"]
            == 14 * publications
            + 9 * delta["gpu_generated_copy_commands"]
            + 6 * delta["gpu_generated_checkpoint_commands"],
            "Native COPY/WAIT/dword format differs",
        )
    return {
        "delta": delta,
        "cpu_publication_mean_us": delta["cpu_submission_ns"] / publications / 1000
        if publications and "cpu_submission_ns" in delta
        else None,
        "submitted_bytes": delta["submitted_bytes"],
        "gpu_generated_copy_commands": delta["gpu_generated_copy_commands"],
        "gpu_generated_checkpoint_commands": delta["gpu_generated_checkpoint_commands"],
        "hardware_copy_engine_bandwidth_measured": False,
        "cpu_timing_scope": "CPU worker native-command header validation, GPFIFO publication and doorbell, plus counter bookkeeping; excludes idle polling and completion wait",
    }


def sqlite_activity(database, *, graph_id, main_correlations):
    """Return only activity present in Nsight's exported CUPTI tables."""
    connection = sqlite3.connect(
        Path(database).resolve().as_uri() + "?mode=ro", uri=True
    )
    connection.row_factory = sqlite3.Row
    try:
        tables = {
            row[0]
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            )
        }
        strings = (
            dict(connection.execute("SELECT id,value FROM StringIds"))
            if "StringIds" in tables
            else {}
        )

        def rows(table):
            if table not in tables:
                return []
            activities = [
                dict(row)
                for row in connection.execute(
                    "SELECT * FROM " + table + " ORDER BY start"
                )
            ]
            require(
                all(
                    type(row.get("start")) is int
                    and type(row.get("end")) is int
                    and 0 <= row["start"] <= row["end"]
                    for row in activities
                ),
                "Invalid Nsight activity timestamps: " + table,
            )
            return activities

        runtime = rows("CUPTI_ACTIVITY_KIND_RUNTIME")
        for row in runtime:
            row["name"] = strings.get(row.get("nameId"), str(row.get("nameId")))
            row["duration_us"] = (row["end"] - row["start"]) / 1000
        correlations = set(main_correlations)
        auxiliary = []
        for row in rows("CUPTI_ACTIVITY_KIND_KERNEL"):
            if (
                row.get("graphId") == graph_id
                and row.get("correlationId") in correlations
            ):
                continue
            row["name"] = strings.get(
                row.get("demangledName"), str(row.get("demangledName"))
            )
            row["duration_us"] = (row["end"] - row["start"]) / 1000
            auxiliary.append(row)
        copies = rows("CUPTI_ACTIVITY_KIND_MEMCPY")
        for row in copies:
            row["duration_us"] = (row["end"] - row["start"]) / 1000
        return {
            "runtime_api_rows": runtime,
            "auxiliary_kernel_rows": auxiliary,
            "memcpy": {
                "status": "observed" if copies else "not_observed",
                "rows": copies,
                "observed_bytes": sum(row.get("bytes", 0) for row in copies)
                if copies
                else None,
                "observed_duration_sum_us": sum(row["duration_us"] for row in copies)
                if copies
                else None,
                "bandwidth_bytes_per_second": None,
            },
        }
    finally:
        connection.close()


def grouped_durations(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["name"]].append(row["duration_us"])
    return {
        name: {
            "invocations": len(values),
            "mean_us": mean(values),
            "sum_us": sum(values),
            "max_us": max(values),
        }
        for name, values in sorted(groups.items())
    }


def diagnostic_kernel_role(name):
    """Label observed ordering and native producer/dependency work by symbol."""
    if "resident_order_kernel" in name:
        return "resident_ordering"
    native_batch = "DeviceState" in name or "xm_bounds_batch::" in name
    native_symbol = native_batch or "xm_bounds" in name
    if (native_batch and "produce_kernel" in name) or "request_layer" in name:
        return "gpu_command_production"
    if (native_batch and "forward_done_kernel" in name) or "mark_forward_end" in name:
        return "gpu_forward_completion_publication"
    if native_symbol and any(
        token in name for token in ("check_kernel", "checkpoint_kernel", "wait_kernel")
    ):
        return "gpu_dependency_wait"
    if native_symbol and any(
        token in name for token in ("protect_kernel", "gate_kernel")
    ):
        return "gpu_priority_gate"
    if native_symbol:
        return "gpu_native_control"
    return None


def validate_capture(root, alias, formal, *, batch_size=4, expected_steps=96):
    """Rehash evidence and rerun trace, graph and physical-device verification."""
    scope_tool = load(DIRECTORY / "profile_scope.py", "phase1_reopen_scope")
    scope_path, profile_path = root / "decode-scope.json", root / "capture/profile.json"
    scope, profile, status = (
        read(scope_path),
        read(profile_path),
        read(root / "diagnostic-status.json"),
    )
    require(
        status.get("status") == "diagnostic_complete",
        "Capture diagnostic did not complete",
    )
    require(
        scope.get("status") == "passed"
        and scope.get("actual_decode_scope_verified") is True,
        "Capture scope did not pass",
    )
    provenance = scope.get("provenance", {})
    require(
        provenance.get("source_fingerprint") == CORE_FINGERPRINT
        and provenance.get("source_commit") == PLAN.CORE_COMMIT
        and provenance.get("source_archive_sha256") == PLAN.SOURCE_ARCHIVE_SHA256,
        "Capture uses another archived model core",
    )
    require(
        provenance.get("correctness_campaign_sha256")
        == formal["correctness_receipt"]["sha256"],
        "Capture uses another correctness campaign",
    )
    require(scope.get("arm") == ARMS[alias], "Capture arm differs from selected alias")
    require(
        scope.get("actual_batch_size") == batch_size
        and scope.get("calls_per_graph") == 48,
        "Capture batch/layer geometry differs",
    )
    require(
        scope.get("configured_decode_steps") == expected_steps,
        "Capture step count differs",
    )
    require(
        scope.get("actual_decode_graph_launches")
        == expected_steps + int(scope.get("boundary_step_included") is True),
        "Observed decode Graph count differs",
    )
    traces = sorted((root / "capture/forward-trace").glob("*.jsonl"))
    require(len(traces) == 1, "Require one complete forward trace")
    database = root / "capture/decode.sqlite"
    for path, key in (
        (scope_path, None),
        (database, "sqlite_sha256"),
        (profile_path, "profile_json_sha256"),
        (traces[0], "forward_trace_sha256"),
    ):
        if key:
            require(
                identity(path)["sha256"] == scope.get(key),
                "Capture artifact identity differs: " + key,
            )
    acceptance = root / "correctness-only-receipt.json"
    require(
        identity(acceptance)["sha256"] == provenance.get("acceptance_sha256"),
        "Adapted correctness acceptance identity differs",
    )
    trace = [
        json.loads(line)
        for line in traces[0].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    fresh_trace = scope_tool.verify_trace(profile, trace)
    with sqlite3.connect(
        database.resolve().as_uri() + "?mode=ro", uri=True
    ) as connection:
        fresh_role = scope_tool.verify_device_role(connection, profile)
        fresh_graph = scope_tool.verify_graphs(
            connection, profile, ARMS[alias], fresh_role["trace_device_id"]
        )
    for section in (fresh_trace, fresh_graph):
        require(
            all(scope.get(key) == value for key, value in section.items()),
            "Reopened scope differs from saved receipt",
        )
    require(
        scope.get("device_role") == fresh_role, "Reopened physical GPU role differs"
    )
    stage = read(root / "stage.json")
    require(
        stage == profile.get("stage") == read(acceptance).get("stage"),
        "Capture/acceptance stage differs",
    )
    return (
        scope,
        database,
        {
            "scope": identity(scope_path),
            "profile": identity(profile_path),
            "trace": identity(traces[0]),
        },
    )


def capture_plan(options):
    require(
        options.correctness_campaign is not None,
        "Capture planning requires --correctness-campaign",
    )
    commands = []
    for alias, arm in ARMS.items():
        commands.append(
            [
                "python",
                "benchmark/xm_sparse/profile_decode.py",
                "--correctness-campaign",
                options.correctness_campaign.as_posix(),
                "--arm",
                arm,
                "--input-len",
                "16384",
                "--batch-size",
                str(options.batch_size),
                "--output-len",
                "256",
                "--profile-steps",
                str(options.expected_steps),
                "--stable-steps",
                "16",
                "--output-dir",
                (options.profiles_root / alias).as_posix(),
                "--execute",
            ]
        )
    return {
        "status": "planned_only",
        "commands": commands,
        "arm_aliases": ARMS,
        "actual_batch_required": options.batch_size,
        "configured_profile_steps": options.expected_steps,
        "source_fingerprint_required": CORE_FINGERPRINT,
        "publisher_requirement": "Run inside the accepted native-publisher environment before invoking this script",
    }


def write_json(path, value):
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def write_csv(path, rows):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(options):
    require(
        options.phase1_review is not None, "Diagnostic summary requires --phase1-review"
    )
    formal = read(options.phase1_review)
    require(
        formal.get("status") == "passed"
        and formal.get("model_core_fingerprint") == CORE_FINGERPRINT
        and formal.get("model_core_commit") == PLAN.CORE_COMMIT
        and formal.get("actual_batch") == options.batch_size,
        "Require the passed same-core, same-batch formal phase1 review",
    )
    analysis = load(DIRECTORY / "analyze.py", "phase1_diagnostic_analysis")
    profile_map = read(options.profile_map_json) if options.profile_map_json else {}
    require(
        not profile_map or set(profile_map) == set(ARMS),
        "Explicit profile map must contain all six aliases",
    )
    arms, stages, kernels, graph_kernels, runtime_rows, auxiliary_rows = (
        {},
        [],
        [],
        [],
        [],
        [],
    )
    ordering_rows, native_work_rows = [], []
    for alias in ARMS:
        root = (
            Path(profile_map[alias]) if profile_map else options.profiles_root / alias
        )
        scope, database, identities = validate_capture(
            root,
            alias,
            formal,
            batch_size=options.batch_size,
            expected_steps=options.expected_steps,
        )
        prepared = analysis.prepare_attention_profile(database, scope)
        layers = [
            analysis.attention_profile(
                database, scope, layer_index=layer, prepared=prepared
            )
            for layer in range(48)
        ]
        inventory = prepared["main_graph_kernel_inventory"]
        for layer in layers:
            layer.pop("main_graph_kernel_inventory")
        for layer in layers:
            for stage, values in layer["stage_span_us"].items():
                stages.append(
                    {
                        "arm_alias": alias,
                        "arm": ARMS[alias],
                        "layer": layer["layer_index"],
                        "stage": stage,
                        "samples": layer["observed_decode_steps"],
                        "mean_span_us": values["mean"],
                        "min_span_us": values["min"],
                        "max_span_us": values["max"],
                        "mean_kernel_active_union_us": mean(
                            step["stages"]
                            .get(stage, {})
                            .get("kernel_active_union_us", 0)
                            for step in layer["per_step"]
                        ),
                        "mean_internal_idle_gap_us": mean(
                            step["stages"].get(stage, {}).get("internal_idle_gap_us", 0)
                            for step in layer["per_step"]
                        ),
                    }
                )
            for name, values in layer["kernel_mean_duration_us"].items():
                kernels.append(
                    {
                        "arm_alias": alias,
                        "layer": layer["layer_index"],
                        "kernel": name,
                        "mean_duration_us": values["mean"],
                        "min_duration_us": values["min"],
                        "max_duration_us": values["max"],
                    }
                )
        for name, value in inventory["kernels"].items():
            graph_kernels.append(
                {
                    "arm_alias": alias,
                    "kernel": name,
                    "mean_invocation_us": value["duration_per_invocation_us"]["mean"],
                    "mean_invocations_per_decode": value["invocations_per_decode_step"][
                        "mean"
                    ],
                    "mean_duration_sum_per_decode_us": value[
                        "duration_sum_per_decode_step_us"
                    ]["mean"],
                }
            )
            role = diagnostic_kernel_role(name)
            if role is not None:
                target = (
                    ordering_rows if role == "resident_ordering" else native_work_rows
                )
                target.append(
                    {
                        "arm_alias": alias,
                        "role": role,
                        "kernel": name,
                        "activity_scope": "verified_main_graph",
                        "observed_invocations": value["duration_per_invocation_us"][
                            "samples"
                        ],
                        "mean_invocation_us": value["duration_per_invocation_us"][
                            "mean"
                        ],
                        "duration_sum_us": value["duration_per_invocation_us"]["mean"]
                        * value["duration_per_invocation_us"]["samples"],
                        "mean_duration_sum_per_decode_us": value[
                            "duration_sum_per_decode_step_us"
                        ]["mean"],
                    }
                )
        activity = sqlite_activity(
            database,
            graph_id=scope["graph_id"],
            main_correlations=scope["main_runtime_correlation_ids"],
        )
        for destination, key in (
            (runtime_rows, "runtime_api_rows"),
            (auxiliary_rows, "auxiliary_kernel_rows"),
        ):
            destination.extend(
                {"arm_alias": alias, "name": name, **values}
                for name, values in grouped_durations(activity[key]).items()
            )
        for name, values in grouped_durations(
            activity["auxiliary_kernel_rows"]
        ).items():
            role = diagnostic_kernel_role(name)
            if role is not None:
                target = (
                    ordering_rows if role == "resident_ordering" else native_work_rows
                )
                target.append(
                    {
                        "arm_alias": alias,
                        "role": role,
                        "kernel": name,
                        "activity_scope": "outside_main_graph_in_bounded_capture",
                        "observed_invocations": values["invocations"],
                        "mean_invocation_us": values["mean_us"],
                        "duration_sum_us": values["sum_us"],
                        "mean_duration_sum_per_decode_us": None,
                    }
                )
        graph_spans = {
            key: analysis.summary(step[key] for step in inventory["per_step"])
            for key in (
                "parent_kernel_envelope_us",
                "parent_kernel_active_union_us",
                "parent_kernel_internal_idle_us",
            )
        }
        all_layer_spans = [
            sum(layer["per_step"][step]["total_path_span_us"] for layer in layers)
            for step in range(len(layers[0]["per_step"]))
        ]
        stage_labels = sorted(
            {label for layer in layers for label in layer["stage_span_us"]}
        )
        stage_sums = {
            label: {
                field: analysis.summary(
                    sum(
                        layer["per_step"][step]["stages"].get(label, {}).get(field, 0)
                        for layer in layers
                    )
                    for step in range(len(layers[0]["per_step"]))
                )
                for field in (
                    "span_us",
                    "kernel_active_union_us",
                    "internal_idle_gap_us",
                )
            }
            for label in stage_labels
        }
        arms[alias] = {
            "arm": ARMS[alias],
            "scope": scope,
            "artifact_identity": identities,
            "all_48_layer_path_sum_us": analysis.summary(all_layer_spans),
            "all_48_layer_stage_sums_us": stage_sums,
            "main_graph_spans_us": graph_spans,
            "main_graph_kernel_inventory": inventory,
            "layers": layers,
            "observed_activity": activity,
        }
        nvml_path = root / "nvml.jsonl"
        if nvml_path.exists():
            nvml_rows = [
                json.loads(line)
                for line in nvml_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            uuid = scope["device_role"]["uuid"]
            if not uuid.lower().startswith("gpu-"):
                uuid = "GPU-" + uuid
            arms[alias]["nvml"] = {
                "identity": identity(nvml_path),
                **summarize_nvml(nvml_rows, expected_uuid=uuid),
            }
        else:
            arms[alias]["nvml"] = {"status": "not_collected"}
    receipt_path = options.phase1_review.parent / "native-transport-receipts.json"
    native = []
    for receipt in read(receipt_path):
        counters = receipt["counters"]
        native.append(
            {
                "arm": receipt["arm"],
                "case_id": receipt["case_id"],
                "counter_scope": receipt["counter_scope"],
                **native_counter_statistics({key: 0 for key in counters}, counters),
            }
        )
    report = {
        "status": "passed",
        "formal_review_identity": identity(options.phase1_review),
        "model_core_fingerprint": CORE_FINGERPRINT,
        "actual_batch_size": options.batch_size,
        "configured_profile_steps": options.expected_steps,
        "arms": arms,
        "native_publication_statistics": native,
        "native_receipts_identity": identity(receipt_path),
        "resident_ordering_kernel_rows": ordering_rows,
        "native_gpu_work_kernel_rows": native_work_rows,
        "performance_result": False,
    }
    if options.nvml_jsonl:
        nvml_rows = [
            json.loads(line)
            for line in options.nvml_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        report["collection_nvml"] = {
            "identity": identity(options.nvml_jsonl),
            **summarize_nvml(nvml_rows),
        }
    output = options.output_dir
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "phase1-diagnostics.json", report)
    for name, rows in (
        ("layer-stages.csv", stages),
        ("layer-kernels.csv", kernels),
        ("main-graph-kernels.csv", graph_kernels),
        ("runtime-apis.csv", runtime_rows),
        ("auxiliary-kernels.csv", auxiliary_rows),
        ("resident-order-kernels.csv", ordering_rows),
        ("native-gpu-work-kernels.csv", native_work_rows),
    ):
        write_csv(output / name, rows)
    write_json(output / "native-publication-statistics.json", native)
    return {
        "status": report["status"],
        "arms": len(arms),
        "layers_per_arm": 48,
        "actual_batch_size": options.batch_size,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles-root", type=Path, required=True)
    parser.add_argument("--phase1-review", type=Path)
    parser.add_argument("--profile-map-json", type=Path)
    parser.add_argument("--nvml-jsonl", type=Path)
    parser.add_argument("--correctness-campaign", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, choices=(4, 8), default=4)
    parser.add_argument("--expected-steps", type=int, default=96)
    parser.add_argument("--plan", action="store_true")
    options = parser.parse_args(argv)
    require(
        1 <= options.expected_steps <= 128,
        "Capture steps must fit the fixed 256-token diagnostic output",
    )
    if options.plan:
        plan = capture_plan(options)
        options.output_dir.mkdir(parents=True, exist_ok=False)
        write_json(options.output_dir / "capture-plan.json", plan)
        (options.output_dir / "run-phase1-profiles.sh").write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            + "\n".join(shlex.join(command) for command in plan["commands"])
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(json.dumps({"status": "planned_only", "arms": len(plan["commands"])}))
        return 0
    print(json.dumps(summarize(options)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
