"""Validate real memory hook phases and publish allocator/owner/Graph tables."""

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from statistics import mean

from phase1_campaign import CORE_FINGERPRINT
from phase1_diagnostics import identity


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalized_uuid(value):
    return value.lower().removeprefix("gpu-")


def quest_cache_aliases(inventory):
    """Name exact Quest owners as cache without changing unique allocations."""
    prefixes = ("attention_backend.decode_backend.quest.", "attention_backend.quest.")
    excluded = {"_summary_req_indices", "_summary_active_count"}
    allocations, receipt = [], []
    for allocation in inventory["allocations"]:
        original = allocation["alias_names"]
        aliases = set(original)
        sources = set()
        for alias in original:
            prefix = next(
                (value for value in prefixes if alias.startswith(value)), None
            )
            if prefix is None:
                continue
            relative = alias[len(prefix) :]
            field = relative.split(".", 1)[0].split("[", 1)[0]
            if field in excluded:
                continue
            canonical = (
                "quest_summary_tier." + relative[len("bounds_tier.") :]
                if relative.startswith("bounds_tier.")
                else "quest." + relative
            )
            if canonical not in aliases:
                aliases.add(canonical)
                sources.add(alias)
        added = sorted(aliases.difference(original))
        allocations.append({**allocation, "alias_names": sorted(aliases)})
        if added:
            receipt.append(
                {
                    "allocation_group": allocation["allocation_group"],
                    "source_aliases": sorted(sources),
                    "added_cache_aliases": added,
                    "storage_bytes": allocation["storage_bytes"],
                }
            )
    return {**inventory, "allocations": allocations}, receipt


def prefill_scope(rows, capture, cohort):
    """Separate full short warmup requests from the proven 16K chunk epochs."""
    command = capture.get("server_command", [])
    chunk_values = [
        command[index + 1]
        for index, value in enumerate(command[:-1])
        if value == "--chunked-prefill-size"
    ] + [
        value.split("=", 1)[1]
        for value in command
        if value.startswith("--chunked-prefill-size=")
    ]
    require(len(chunk_values) == 1, "Missing unique observed prefill chunk setting")
    try:
        chunk_size = int(chunk_values[0])
    except (ValueError, TypeError) as error:
        raise ValueError("Invalid observed prefill chunk setting") from error
    input_tokens = capture["config"].get("input_tokens")
    require(
        input_tokens == 16384 and chunk_size > 64 and input_tokens % chunk_size == 0,
        "Memory workload requires exactly divisible real 16K prefill chunks",
    )
    coverage = Counter()
    measured, warmup = set(), set()
    pending = None
    for row in rows:
        if row.get("phase") != "prefill":
            continue
        if row["boundary"] == "enter":
            require(pending is None, "Nested or unmatched prefill entry")
            pending = row
            continue
        require(
            row["boundary"] == "exit" and pending is not None, "Unmatched prefill exit"
        )
        start = pending
        pending = None
        forward = row["actual_forward"]
        entry_forward = start["actual_forward"]
        require(
            start["sequence"] + 1 == row["sequence"]
            and all(
                entry_forward.get(key) == forward.get(key)
                for key in (
                    "actual_batch_size",
                    "request_pool_indices",
                    "extend_lengths",
                    "sequence_lengths",
                    "forward_pass_id",
                )
            ),
            "Prefill enter/exit do not describe the same observed forward",
        )
        indices = forward.get("request_pool_indices")
        lengths = forward.get("extend_lengths")
        sequence_lengths = forward.get("sequence_lengths")
        require(
            isinstance(indices, list)
            and isinstance(lengths, list)
            and isinstance(sequence_lengths, list)
            and len(indices) == len(lengths) == len(sequence_lengths) > 0
            and len(set(indices)) == len(indices)
            and all(
                type(value) is int and value > 0 for value in lengths + sequence_lengths
            ),
            "Missing real positive prefill chunk/sequence lengths",
        )
        pair = {start["sequence"], row["sequence"]}
        if all(
            length == sequence <= 64
            for length, sequence in zip(lengths, sequence_lengths)
        ):
            warmup.update(pair)
            continue
        require(
            all(
                index in cohort
                and length == chunk_size
                and sequence == coverage[index] + chunk_size
                and sequence <= input_tokens
                for index, length, sequence in zip(indices, lengths, sequence_lengths)
            ),
            "Prefill cannot be classified as short serving warmup or the observed 16K workload epoch",
        )
        for index, length in zip(indices, lengths):
            coverage[index] += length
        measured.update(pair)
    require(pending is None, "Missing prefill exit")
    require(
        all(coverage[index] == input_tokens for index in cohort),
        "Memory cohort does not cover the frozen 16K inputs exactly",
    )
    return (
        measured,
        warmup,
        {
            "classification": "observed full short requests versus exact configured 16K chunk epochs",
            "chunked_prefill_size": chunk_size,
            "input_tokens_per_request": input_tokens,
            "cohort_coverage_tokens": dict(coverage),
            "workload_prefill_sequences": sorted(measured),
            "serving_warmup_sequences": sorted(warmup),
        },
    )


def validate_snapshot(row, *, uuid):
    require(
        row.get("type") == "phase_snapshot" and row.get("cuda_synchronized") is True,
        "Memory phase lacks a synchronized real hook snapshot",
    )
    phase, boundary, hook = row.get("phase"), row.get("boundary"), row.get("hook")
    expected = {
        ("initialization", "complete"): "ModelRunner.kernel_warmup:enter",
        ("graph_warmup", "complete"): "ModelRunner.init_device_graphs:exit",
        ("prefill", "enter"): "ModelRunner.forward:enter",
        ("prefill", "exit"): "ModelRunner.forward:exit",
        ("stable_decode", "enter"): "ModelRunner.forward:enter",
        ("stable_decode", "exit"): "ModelRunner.forward:exit",
    }
    require(
        expected.get((phase, boundary)) == hook,
        "Memory phase is not attached to the expected real hook",
    )
    require(
        normalized_uuid(row["gpu_uuid"]) == normalized_uuid(uuid),
        "Memory phase GPU differs from session",
    )
    stats = row["allocator"]
    require(
        all(
            type(stats.get(key)) is int and stats[key] >= 0
            for key in (
                "allocated_bytes",
                "reserved_bytes",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
            )
        ),
        "Invalid allocator byte counters",
    )
    require(
        stats["allocated_bytes"] <= stats["reserved_bytes"]
        and stats["allocated_bytes"] <= stats["peak_allocated_bytes"]
        and stats["reserved_bytes"] <= stats["peak_reserved_bytes"],
        "Allocator counters do not conserve",
    )
    inventory = row["named_memory"]
    allocations = inventory["allocations"]
    require(
        len({allocation["allocation_group"] for allocation in allocations})
        == len(allocations),
        "Duplicate allocation group in memory ledger",
    )
    require(
        sum(allocation["storage_bytes"] for allocation in allocations)
        == inventory["named_torch_bytes"],
        "Named storage dedup total differs",
    )
    require(
        inventory["named_torch_bytes"] <= stats["allocated_bytes"],
        "Named Torch storage exceeds allocator active bytes",
    )
    nvml = row["nvml"]
    require(nvml.get("status") == "observed", "Memory phase has no matched NVML sample")
    require(
        normalized_uuid(nvml["gpu"]["uuid"]) == normalized_uuid(uuid),
        "NVML phase UUID differs from compute GPU",
    )
    require(
        row["started_monotonic_ns"]
        <= nvml["query_started_monotonic_ns"]
        <= nvml["query_finished_monotonic_ns"]
        <= row["finished_monotonic_ns"],
        "NVML query is outside its synchronized hook interval",
    )
    memory = float(nvml["gpu"]["memory.used"])
    require(math.isfinite(memory) and memory >= 0, "Invalid NVML GPU-total MiB")
    if phase in ("prefill", "stable_decode"):
        forward = row["actual_forward"]
        require(
            forward.get("mode") == ("prefill" if phase == "prefill" else "decode"),
            "Phase forward mode differs",
        )
        require(
            len(forward["request_pool_indices"]) == forward["actual_batch_size"],
            "Phase actual batch differs from request membership",
        )
        if phase == "stable_decode" and boundary == "exit":
            require(
                forward["actual_batch_size"] == 4
                and forward["consecutive_actual_decode_steps"] >= 16
                and forward["actual_graph_enabled"] is True,
                "Memory stable decode is not actual B4 Graph after 16 constant-cohort steps",
            )
            require(
                forward.get("graph_replay_batch") in (None, 4),
                "Memory Graph replay batch differs from B4",
            )
    return {
        "phase": phase,
        "boundary": boundary,
        "sequence": row["sequence"],
        "hook": hook,
        **stats,
        "named_torch_bytes": inventory["named_torch_bytes"],
        "unclassified_allocated_bytes": stats["allocated_bytes"]
        - inventory["named_torch_bytes"],
        "named_external_hbm_bytes": inventory["named_external_hbm_bytes"],
        "graph_pool_reserved_bytes": row["graph_pool"].get("reserved_bytes"),
        "graph_pool_allocated_bytes": row["graph_pool"].get("allocated_bytes"),
        "nvml_gpu_total_mib": memory,
        "actual_batch_size": row.get("actual_forward", {}).get("actual_batch_size")
        if row.get("actual_forward")
        else None,
    }


def review(capture_dir, output_dir):
    capture = json.loads(
        (capture_dir / "memory-capture.json").read_text(encoding="utf-8")
    )
    require(
        capture.get("status") == "captured_pending_memory_review"
        and capture.get("source_fingerprint") == CORE_FINGERPRINT,
        "Require a completed current-core memory capture",
    )
    files = sorted((capture_dir / "memory-hooks").glob("memory-*.jsonl"))
    require(len(files) == 1, "Require one completed single-compute memory hook stream")
    rows = [
        json.loads(line)
        for line in files[0].read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    session = rows[0]
    require(
        session.get("type") == "session"
        and session.get("tp_size") == 1
        and session.get("config") == capture["config"],
        "Memory worker session differs from source-bound capture config",
    )
    require(
        [row["sequence"] for row in rows] == list(range(len(rows))),
        "Memory hook stream is incomplete or reordered",
    )
    summaries = [validate_snapshot(row, uuid=session["gpu_uuid"]) for row in rows[1:]]
    alias_receipts = []
    normalized_rows = [session]
    for row in rows[1:]:
        inventory, receipt = quest_cache_aliases(row["named_memory"])
        normalized_rows.append({**row, "named_memory": inventory})
        if receipt:
            alias_receipts.append({"sequence": row["sequence"], "allocations": receipt})
    rows = normalized_rows
    phases = Counter((row["phase"], row["boundary"]) for row in summaries)
    require(
        phases[("initialization", "complete")]
        == phases[("graph_warmup", "complete")]
        == 1,
        "Missing actual initialization/Graph warmup hook",
    )
    require(
        phases[("stable_decode", "exit")] == phases[("stable_decode", "enter")] == 4,
        "Missing four matched actual B4 stable-decode memory intervals",
    )
    stable = [
        row
        for row in rows[1:]
        if row["phase"] == "stable_decode" and row["boundary"] == "exit"
    ]
    require(
        all(row["graph_pool"].get("status") == "observed" for row in stable),
        "Stable decode has no actual CUDA Graph private-pool segment accounting",
    )
    cohort = tuple(sorted(stable[0]["actual_forward"]["request_pool_indices"]))
    require(
        all(
            tuple(sorted(row["actual_forward"]["request_pool_indices"])) == cohort
            for row in stable
        ),
        "Stable memory samples changed the actual request cohort",
    )
    measured_prefill_sequences, warmup_sequences, scope = prefill_scope(
        rows[1:], capture, cohort
    )
    warmup_rows = [
        {**row, "phase": "serving_warmup", "source_phase": "prefill"}
        for row in summaries
        if row["sequence"] in warmup_sequences
    ]
    selected = [
        row
        for row in summaries
        if row["phase"] != "prefill" or row["sequence"] in measured_prefill_sequences
    ]
    intervals = []
    pending = {}
    for row in rows[1:]:
        phase, boundary = row["phase"], row["boundary"]
        if phase == "initialization":
            pending["graph_warmup"] = row
        elif boundary == "enter":
            pending[phase] = row
        elif phase in ("graph_warmup", "prefill", "stable_decode") and boundary in (
            "exit",
            "complete",
        ):
            start = pending.pop(phase, None)
            require(
                start is not None and start["peak_reset_after_snapshot"] is True,
                "Phase peak lacks a matching reset at the actual entry hook",
            )
            baseline = max(
                start["allocator"]["allocated_bytes"],
                row["allocator"]["allocated_bytes"],
            )
            intervals.append(
                {
                    "phase": phase,
                    "start_sequence": start["sequence"],
                    "end_sequence": row["sequence"],
                    "entry_allocated_bytes": start["allocator"]["allocated_bytes"],
                    "exit_allocated_bytes": row["allocator"]["allocated_bytes"],
                    "peak_allocated_bytes": row["allocator"]["peak_allocated_bytes"],
                    "transient_allocator_high_water_bytes": max(
                        0, row["allocator"]["peak_allocated_bytes"] - baseline
                    ),
                }
            )
    warmup_intervals = [
        {**interval, "phase": "serving_warmup", "source_phase": "prefill"}
        for interval in intervals
        if interval["end_sequence"] in warmup_sequences
    ]
    intervals = [
        interval
        for interval in intervals
        if interval["phase"] != "prefill"
        or interval["end_sequence"] in measured_prefill_sequences
    ]
    totals = {}
    for phase in ("initialization", "graph_warmup", "prefill", "stable_decode"):
        completed = [
            row
            for row in selected
            if row["phase"] == phase and row["boundary"] in ("exit", "complete")
        ]
        require(completed, "Missing measured phase: " + phase)
        totals[phase] = {
            key: {
                "mean": mean(row[key] for row in completed),
                "max": max(row[key] for row in completed),
            }
            for key in (
                "allocated_bytes",
                "reserved_bytes",
                "peak_allocated_bytes",
                "peak_reserved_bytes",
                "named_torch_bytes",
                "named_external_hbm_bytes",
                "unclassified_allocated_bytes",
                "nvml_gpu_total_mib",
            )
        }
    result = {
        "status": "passed",
        "arm": capture["arm"],
        "variant": capture["variant"],
        "model_core_fingerprint": CORE_FINGERPRINT,
        "capture_identity": identity(capture_dir / "memory-capture.json"),
        "hook_stream_identity": identity(files[0]),
        "actual_batch": 4,
        "actual_request_pool_indices": list(cohort),
        "prefill_scope": scope,
        "cache_alias_normalization": {
            "method": "exact backend Quest owner prefix to canonical cache owner alias",
            "source_prefixes": [
                "attention_backend.decode_backend.quest.",
                "attention_backend.quest.",
            ],
            "excluded_batch_alias_fields": [
                "_summary_req_indices",
                "_summary_active_count",
            ],
            "allocation_bytes_unchanged": True,
            "receipts": alias_receipts,
        },
        "serving_warmup_rows": warmup_rows,
        "serving_warmup_allocator_intervals": warmup_intervals,
        "serving_warmup_named_snapshots": [
            {**row, "phase": "serving_warmup", "source_phase": "prefill"}
            for row in rows[1:]
            if row["sequence"] in warmup_sequences
        ],
        "phase_totals": totals,
        "rows": selected,
        "allocator_intervals": intervals,
        "named_snapshots": [
            row
            for row in rows[1:]
            if row["sequence"] in {value["sequence"] for value in selected}
        ],
        "formal_performance_sample": False,
        "allocator_scope": "Allocated/reserved and stage high water are Torch totals; named owners are deduplicated across cache/backend/graph aliases; Graph pool is a subset joined by pool ID; native RM HBM is separate",
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "memory-review.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    with (output_dir / "memory-phases.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    if warmup_rows:
        with (output_dir / "memory-serving-warmup.csv").open(
            "w", encoding="utf-8", newline=""
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=list(warmup_rows[0]))
            writer.writeheader()
            writer.writerows(warmup_rows)
    owners = []
    for row in rows[1:]:
        for allocation in row["named_memory"]["allocations"]:
            owners.append(
                {
                    "phase": "serving_warmup"
                    if row["sequence"] in warmup_sequences
                    else row["phase"],
                    "boundary": row["boundary"],
                    "sequence": row["sequence"],
                    "allocation_group": allocation["allocation_group"],
                    "storage_bytes": allocation["storage_bytes"],
                    "device": allocation["device"],
                    "alias_names": json.dumps(allocation["alias_names"]),
                }
            )
    with (output_dir / "memory-owners.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(owners[0]))
        writer.writeheader()
        writer.writerows(owners)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    options = parser.parse_args(argv)
    result = review(options.capture_dir, options.output_dir)
    print(
        json.dumps(
            {key: result[key] for key in ("status", "arm", "variant", "actual_batch")}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
