"""Eight-path memory matrix, phase-matched owners and net changes from Dense."""

import argparse
import csv
import json
import shlex
from pathlib import Path

from phase1_campaign import ARMS, CORE_FINGERPRINT
from phase1_diagnostics import identity

PATHS = {alias: (arm, "cpu") for alias, arm in ARMS.items()} | {
    "hbm-quest": ("baseline", "hbm"),
    "dense": ("baseline", "dense"),
}
METRICS = (
    "model_bytes",
    "named_cache_bytes",
    "unique_backend_bytes",
    "named_graph_io_bytes",
    "named_other_bytes",
    "named_torch_bytes",
    "external_rm_hbm_bytes",
    "graph_pool_allocated_bytes",
    "graph_pool_reserved_bytes",
    "allocated_bytes",
    "reserved_bytes",
    "peak_allocated_bytes",
    "peak_reserved_bytes",
    "nvml_gpu_total_mib",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def allocation_categories(inventory):
    result = {
        "model_bytes": 0,
        "cache_bytes": 0,
        "unique_backend_bytes": 0,
        "graph_io_bytes": 0,
        "other_bytes": 0,
    }
    prefixes = (
        ("model_bytes", {"model_parameters", "model_buffers"}),
        (
            "cache_bytes",
            {
                "kv_pool",
                "request_pool",
                "allocator",
                "hisparse",
                "quest",
                "quest_summary_tier",
                "backing_descriptors",
            },
        ),
        ("unique_backend_bytes", {"attention_backend", "attention_backend_provider"}),
        ("graph_io_bytes", {"graph_runner"}),
    )
    for allocation in inventory["allocations"]:
        names = {name.split(".")[0].split("[")[0] for name in allocation["alias_names"]}
        category = next(
            (key for key, accepted in prefixes if names.intersection(accepted)),
            "other_bytes",
        )
        result[category] += allocation["storage_bytes"]
    require(
        sum(result.values()) == inventory["named_torch_bytes"],
        "Exclusive named owner groups do not conserve the unique Torch total",
    )
    return result


def compare_to_dense(rows):
    dense = {}
    for row in rows:
        if row["arm_alias"] != "dense":
            continue
        key = (row["phase"], row.get("boundary", "after"))
        require(key not in dense, "Duplicate Dense phase/boundary baseline")
        dense[key] = row
    result = []
    for row in rows:
        key = (row["phase"], row.get("boundary", "after"))
        require(
            key in dense, "Missing Dense baseline for the same actual phase/boundary"
        )
        deltas = {}
        for metric in METRICS:
            if metric not in row:
                continue
            left, right = row[metric], dense[key].get(metric)
            deltas[metric] = (
                left - right if left is not None and right is not None else None
            )
        result.append({**row, "relative_dense_delta": deltas})
    return result


def boundary_row(alias, phase, boundary, snapshot, *, peak=None):
    inventory = snapshot["named_memory"]
    categories = allocation_categories(inventory)
    row = {
        "arm_alias": alias,
        "phase": phase,
        "boundary": boundary,
        "hook_sequence": snapshot["sequence"],
        "model_bytes": categories["model_bytes"],
        "named_cache_bytes": categories["cache_bytes"],
        "unique_backend_bytes": categories["unique_backend_bytes"],
        "named_graph_io_bytes": categories["graph_io_bytes"],
        "named_other_bytes": categories["other_bytes"],
        "named_torch_bytes": inventory["named_torch_bytes"],
        "external_rm_hbm_bytes": inventory["named_external_hbm_bytes"],
        "graph_pool_allocated_bytes": snapshot["graph_pool"].get("allocated_bytes"),
        "graph_pool_reserved_bytes": snapshot["graph_pool"].get("reserved_bytes"),
        **snapshot["allocator"],
        "nvml_gpu_total_mib": float(snapshot["nvml"]["gpu"]["memory.used"]),
    }
    if peak:
        row.update(peak)
    return row


def summarize(captures_root, output_dir, *, capture_map=None):
    mapping = capture_map or {alias: str(captures_root / alias) for alias in PATHS}
    require(
        set(mapping) == set(PATHS),
        "Memory matrix requires all six CPU arms, HBM Quest and Dense",
    )
    reviews, rows, artifacts, reference = {}, [], [], None
    for alias, (arm, variant) in PATHS.items():
        root = Path(mapping[alias])
        capture_path, review_path = (
            root / "memory-capture.json",
            root / "review/memory-review.json",
        )
        capture, review = (
            json.loads(path.read_text(encoding="utf-8"))
            for path in (capture_path, review_path)
        )
        require(
            review.get("status") == "passed"
            and review.get("model_core_fingerprint") == CORE_FINGERPRINT
            and review.get("actual_batch") == 4,
            "Memory matrix path lacks a passed current-core actual-B4 review",
        )
        require(
            (review["arm"], review["variant"]) == (arm, variant),
            "Memory alias points to another arm/variant",
        )
        require(
            review["capture_identity"] == identity(capture_path),
            "Memory capture changed after its phase review",
        )
        config = capture["config"]
        require(
            config.get("batch_size") == 4
            and config.get("input_tokens") == 16384
            and type(config.get("physical_compute_slots")) is int
            and config["physical_compute_slots"] > 0,
            "Memory matrix is missing the fixed B4/16K/physical KV contract",
        )
        comparable = {
            key: config.get(key)
            for key in (
                "model",
                "revision",
                "physical_compute_slots",
                "output_tokens",
                "input_tokens",
                "batch_size",
                "model_core_fingerprint",
                "correctness_receipt",
                "workload_identity",
            )
        }
        if reference is None:
            reference = comparable
        require(
            comparable == reference,
            "Memory paths use different source/model/cohort/physical KV settings",
        )
        snapshots = review["named_snapshots"]
        init = next(row for row in snapshots if row["phase"] == "initialization")
        for phase in ("initialization", "graph_warmup", "prefill", "stable_decode"):
            selected = [row for row in snapshots if row["phase"] == phase]
            completed = [
                row for row in selected if row["boundary"] in ("exit", "complete")
            ]
            require(completed, "Memory path lacks actual phase boundary: " + phase)
            before = (
                init
                if phase == "graph_warmup"
                else next((row for row in selected if row["boundary"] == "enter"), None)
            )
            after = completed[-1]
            peak = {
                key: max(row["allocator"][key] for row in completed)
                for key in ("peak_allocated_bytes", "peak_reserved_bytes")
            }
            if before is not None:
                rows.append(boundary_row(alias, phase, "before", before))
            rows.append(boundary_row(alias, phase, "after", after, peak=peak))
        reviews[alias] = {
            "capture": identity(capture_path),
            "review": identity(review_path),
            "allocator_intervals": review["allocator_intervals"],
        }
        artifacts.extend([identity(capture_path), identity(review_path)])
    paired = compare_to_dense(rows)
    result = {
        "status": "passed",
        "paths": PATHS,
        "model_core_fingerprint": CORE_FINGERPRINT,
        "shared_settings": reference,
        "phase_boundary_rows": paired,
        "path_receipts": reviews,
        "artifacts": artifacts,
        "accounting_scope": "Named model/cache/unique backend/Graph-IO groups partition unique Torch storage. Native RM HBM is separate. Graph private-pool totals are a subset of Torch allocator totals; phase peak and transient high water are separate observations, never added to named owners.",
        "delta_definition": "Path minus Dense at the same actual phase and before/after boundary; all byte fields retain their own accounting scope",
        "formal_performance_sample": False,
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "memory-matrix.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    flat = [
        {
            **{
                key: value
                for key, value in row.items()
                if key != "relative_dense_delta"
            },
            **{
                "delta_from_dense_" + key: value
                for key, value in row["relative_dense_delta"].items()
            },
        }
        for row in paired
    ]
    with (output_dir / "memory-matrix.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captures-root", type=Path, required=True)
    parser.add_argument("--capture-map-json", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--correctness-campaign", type=Path)
    options = parser.parse_args(argv)
    if options.plan:
        require(
            options.correctness_campaign is not None,
            "Eight-path memory planning requires --correctness-campaign",
        )
        commands = []
        for alias, (arm, variant) in PATHS.items():
            capture_root = options.captures_root / alias
            commands.extend(
                [
                    [
                        "python",
                        "benchmark/xm_sparse/memory_capture.py",
                        "--correctness-campaign",
                        options.correctness_campaign.as_posix(),
                        "--arm",
                        arm,
                        "--variant",
                        variant,
                        "--output-dir",
                        capture_root.as_posix(),
                        "--execute",
                    ],
                    [
                        "python",
                        "benchmark/xm_sparse/memory_review.py",
                        "--capture-dir",
                        capture_root.as_posix(),
                        "--output-dir",
                        (capture_root / "review").as_posix(),
                    ],
                ]
            )
        commands.append(
            [
                "python",
                "benchmark/xm_sparse/memory_matrix.py",
                "--captures-root",
                options.captures_root.as_posix(),
                "--output-dir",
                (options.captures_root / "matrix").as_posix(),
            ]
        )
        options.output_dir.mkdir(parents=True, exist_ok=False)
        (options.output_dir / "memory-plan.json").write_text(
            json.dumps(
                {"status": "planned_only", "paths": PATHS, "commands": commands},
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        (options.output_dir / "run-eight-memory-captures.sh").write_text(
            "#!/usr/bin/env bash\nset -euo pipefail\n"
            + "\n".join(shlex.join(command) for command in commands)
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print(
            json.dumps(
                {
                    "status": "planned_only",
                    "paths": len(PATHS),
                    "commands": len(commands),
                }
            )
        )
        return 0
    mapping = (
        json.loads(options.capture_map_json.read_text(encoding="utf-8"))
        if options.capture_map_json
        else None
    )
    result = summarize(options.captures_root, options.output_dir, capture_map=mapping)
    print(
        json.dumps(
            {
                "status": result["status"],
                "paths": len(result["paths"]),
                "phase_boundary_rows": len(result["phase_boundary_rows"]),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
