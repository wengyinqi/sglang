"""Independent phase-boundary Giga index owner/allocator/NVML capture."""

import importlib.util
import json
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location("giga_index_memory_" + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RUN = load("run", HERE.parent / "mpu_stages/run.py")
WORKLOAD = RUN.load("workload")
PROFILE = load("profile", HERE.parent / "mpu_stages/profile_decode.py")


def snapshots(directory):
    records = []
    for path in sorted(Path(directory).glob("memory-rank*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            value = json.loads(line)
            if value.get("type") == "memory_snapshot":
                records.append(value)
    return records


def named_budget(record):
    """Cache and unique backend owner budget, with external RM added once."""
    excluded = {"graph_live_owned", "model_weights", "model_buffers"}
    selected = [
        storage
        for storage in record["storages"]
        if str(storage["device"]).split(":")[0] == "cuda"
        and any(component not in excluded for component in storage["components"])
    ]
    external = [
        entry
        for entry in record.get("native_external_allocations", [])
        if entry["device_type"] == "cuda"
    ]
    ids = [item["allocation_id"] for item in external]
    if len(ids) != len(set(ids)) or any(
        item["included_in_tensor_inventory"] is not False for item in external
    ):
        raise ValueError("Native RM budget must be unique and outside Torch owners")
    tensor_bytes = sum(item["storage_bytes"] for item in selected)
    native_bytes = sum(item["bytes"] for item in external)
    return {
        "tensor_bytes": tensor_bytes,
        "native_external_bytes": native_bytes,
        "total_bytes": tensor_bytes + native_bytes,
        "allocation_groups": [item["allocation_group"] for item in selected],
        "allocator": record.get("allocator"),
        "graph_pools": record.get("graph_pools"),
        "nvml": record.get("nvml"),
        "scope": "cache_and_unique_backend_owners_including_gdn",
    }


def state_capacity(record):
    tensors = [
        value
        for name, value in record["tensors"].items()
        if name.startswith("linear_state.") and len(value["shape"]) >= 3
    ]
    if not tensors or any(
        value["shape"][0] != 24 or value["shape"][1] != 33 for value in tensors
    ):
        raise ValueError(
            "Actual GDN owners do not contain24layers and33 fixed state slots"
        )
    return {"gdn_layers": 24, "allocated_state_slots": 33, "request_capacity": 32}


def review(directory, *, stable_required=True, expected_batch=4):
    records = snapshots(directory)
    phases = {record["context"]["phase"] for record in records}
    required = {"initialization", "graph_warmup", "prefill", "idle"}
    if stable_required:
        required.add("stable_decode")
    if not required <= phases:
        raise ValueError(
            "Missing independent memory phases: " + str(sorted(required - phases))
        )
    selected = [
        record for record in records if record["context"].get("measured_workload")
    ]
    stable = [
        record for record in selected if record["context"]["phase"] == "stable_decode"
    ]
    if stable_required and (
        not stable
        or any(
            record["context"].get("actual_batch") != expected_batch for record in stable
        )
    ):
        raise ValueError("Memory capture lacks the requested stable decode batch")
    idle = [record for record in selected if record["context"]["phase"] == "idle"]
    if not idle:
        raise ValueError("No measured workload idle owner snapshot")
    budget = named_budget(idle[-1])
    state = state_capacity(idle[-1])
    domains = idle[-1].get("named_storage_bytes_by_device", {})
    return {
        "schema_version": 1,
        "status": "passed",
        "snapshot_count": len(records),
        "phase_counts": {
            phase: sum(row["context"]["phase"] == phase for row in records)
            for phase in sorted(phases)
        },
        "stable_boundaries": len(stable),
        "idle_named_budget": budget,
        "state_capacity": state,
        "named_storage_bytes_by_device": domains,
        "snapshots": [
            {
                "snapshot_id": row["context"]["snapshot_id"],
                "context": row["context"],
                "budget": named_budget(row),
                "logical_regions": row.get("logical_regions", []),
                "storages": row["storages"],
                "tensors": row["tensors"],
                "native_external_allocations": row.get(
                    "native_external_allocations", []
                ),
                "named_storage_bytes_by_device": row.get(
                    "named_storage_bytes_by_device", {}
                ),
            }
            for row in records
        ],
    }


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--calibration-mode", action="store_true")
    control, forwarded = parser.parse_known_args(argv)
    stage, args = RUN.STAGE.parse_args(forwarded)
    if (
        args.workload is None
        or len(args.input_lens) != 1
        or len(args.concurrencies) != 1
    ):
        raise ValueError("Memory capture requires one frozen input/concurrency point")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    memory_dir = args.output_dir / "memory"
    manifest = RUN.new_manifest(stage, args, [], "gigachat4_index_memory")
    path = args.output_dir / "manifest.json"
    RUN.COMMON.write_manifest(path, manifest)
    if not args.execute:
        return 0
    process = None
    try:
        RUN.require_cuda(stage, args)
        command = RUN.STAGE.server_command(
            stage, args, "cpu", args.input_lens[0], args.capacity_ratios[0]
        )
        manifest["server_command"] = command
        trace_dir = args.output_dir / "forward-trace"
        with (args.output_dir / "server.log").open("w", encoding="utf-8") as log:
            process = RUN.COMMON.start_server(
                args, command, log, trace_dir=str(trace_dir)
            )
            RUN.COMMON.wait_ready(process, args.port, args.startup_timeout)
            info = RUN.COMMON.request_json(args.port, "get_server_info")
            manifest["server_info"] = info
            if info.get("max_running_requests") != 32:
                raise ValueError("Actual server request capacity differs from32")
            RUN.COMMON.request_json(
                args.port,
                "generate",
                {
                    "input_ids": [42] * 64,
                    "sampling_params": {
                        "temperature": 0,
                        "max_new_tokens": 4,
                        "ignore_eos": True,
                    },
                },
                timeout=300,
            )
            flush_ack = PROFILE.post_text(args.port, "flush_cache?timeout=60", {})
            if not flush_ack.startswith("Cache flushed."):
                raise ValueError("Scheduler did not acknowledge the cache flush")
            manifest["flush_ack"] = flush_ack
            memory_dir.mkdir(parents=True, exist_ok=True)
            RUN.COMMON.write_manifest(
                memory_dir / "measurement-start.json",
                {"input_len": args.input_lens[0], "num_documents": args.num_prompts},
            )
            count = args.num_prompts
            inputs = WORKLOAD.inputs(args.workload, args.input_lens[0], count)
            # Separate waves preserve requested client C for owner calibrations.
            outputs, ids = [], []
            for first in range(0, count, args.concurrencies[0]):
                rows = inputs[first : first + args.concurrencies[0]]
                rids = ["giga-index-memory-" + uuid.uuid4().hex for _ in rows]
                response = RUN.COMMON.request_json(
                    args.port,
                    "generate",
                    {
                        "input_ids": rows,
                        "rid": rids,
                        "sampling_params": {
                            "temperature": 0,
                            "max_new_tokens": args.output_len,
                            "ignore_eos": True,
                        },
                    },
                    timeout=args.benchmark_timeout,
                )
                if len(response) != len(rows) or any(
                    item["meta_info"].get("completion_tokens") != args.output_len
                    for item in response
                ):
                    raise ValueError(
                        "Memory workload did not complete every requested output"
                    )
                outputs.extend(response)
                ids.extend(rids)
                manifest["capacity"] = RUN.wait_capacities(
                    trace_dir,
                    stage,
                    args,
                    "cpu",
                    args.capacity_ratios[0],
                    request_ids=rids,
                    require_idle=True,
                )
            RUN.COMMON.write_manifest(args.output_dir / "responses.json", outputs)
            manifest["request_ids"] = ids
        RUN.COMMON.stop_server(process)
        process = None
        manifest["review"] = review(
            memory_dir,
            stable_required=not control.calibration_mode,
            expected_batch=args.concurrencies[0],
        )
        manifest["status"] = "success"
    except Exception as error:
        manifest.update(
            status="failed", error=str(error), error_type=type(error).__name__
        )
    finally:
        if process is not None:
            RUN.COMMON.stop_server(process)
        RUN.COMMON.write_manifest(path, manifest)
    return int(manifest["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
