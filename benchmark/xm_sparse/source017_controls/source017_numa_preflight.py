"""CPU-only NUMA capacity check outside the frozen model source.

Run in a CPU-only container with the model launcher's actual cpuset-mems. This
checks conservative planned backing/summary bounds and records available-memory
estimates; only actual native allocation and model gates prove execution.
"""

import argparse
import datetime
import hashlib
import json
import math
import re
import sys
from pathlib import Path


def node_list(value):
    nodes = set()
    for field in value.strip().split(","):
        if not re.fullmatch(r"\d+(?:-\d+)?", field):
            raise ValueError("Missing or invalid effective NUMA node list")
        ends = list(map(int, field.split("-")))
        lo, hi = ends[0], ends[-1]
        if lo > hi:
            raise ValueError("Descending NUMA range")
        nodes.update(range(lo, hi + 1))
    return sorted(nodes)


def check_capacity(nodes, planned_bytes, reserve_bytes, cgroup_remaining=None):
    total = sum(node["MemTotal"] for node in nodes)
    free = sum(node["MemFree"] for node in nodes)
    inactive_file = sum(node.get("Inactive(file)", 0) for node in nodes)
    dirty = sum(node.get("Dirty", 0) + node.get("Writeback", 0) for node in nodes)
    estimated_available = min(total, free + max(0, inactive_file - dirty))
    effective = estimated_available
    if cgroup_remaining is not None:
        effective = min(effective, max(0, cgroup_remaining))
    required = planned_bytes + reserve_bytes
    reasons = []
    if required > total:
        reasons.append(
            "Planned backing/summary plus reserve exceed allowed-node physical total"
        )
    if required > effective:
        reasons.append(
            "Planned backing/summary plus reserve exceed conservative allowed-node/cgroup availability estimate"
        )
    return {
        "status": "passed_preflight" if not reasons else "failed_preflight",
        "reasons": reasons,
        "allowed_node_total_bytes": total,
        "allowed_node_free_bytes": free,
        "allowed_node_inactive_file_bytes": inactive_file,
        "allowed_node_dirty_writeback_bytes": dirty,
        "estimated_allowed_node_available_bytes": estimated_available,
        "effective_available_after_cgroup_bytes": effective,
        "minimum_required_bytes": required,
        "availability_estimate": "MemFree + max(0, Inactive(file) - Dirty - Writeback), restricted to effective allowed nodes; active file/slab are excluded. This is an estimate, not guaranteed pinnable RAM.",
    }


def observe_linux():
    status = Path("/proc/self/status").read_text()
    match = re.search(r"^Mems_allowed_list:\s*(.+)$", status, re.MULTILINE)
    if match is None:
        raise ValueError(
            "Effective Mems_allowed_list absent; never substitute global RAM"
        )
    allowed = node_list(match.group(1))
    nodes = []
    for node in allowed:
        path = Path(f"/sys/devices/system/node/node{node}/meminfo")
        raw = path.read_text()
        values = {
            m.group(1): int(m.group(2)) * 1024
            for m in re.finditer(r"Node\s+\d+\s+(.+?):\s*(\d+)\s*kB", raw)
        }
        if not all(key in values for key in ("MemTotal", "MemFree", "Inactive(file)")):
            raise ValueError("Allowed node has incomplete sysfs memory metadata")
        nodes.append(
            {
                "node": node,
                "path": str(path),
                "raw_sha256": hashlib.sha256(raw.encode()).hexdigest(),
                **values,
            }
        )
    cgroup = {}
    for name in ("cpuset.mems.effective", "memory.max", "memory.current"):
        path = Path("/sys/fs/cgroup") / name
        if path.is_file():
            cgroup[name] = path.read_text().strip()
    remaining = None
    if "memory.max" in cgroup and cgroup["memory.max"] != "max":
        remaining = max(0, int(cgroup["memory.max"]) - int(cgroup["memory.current"]))
    global_meminfo = Path("/proc/meminfo").read_text()
    global_values = {
        m.group(1): int(m.group(2)) * 1024
        for m in re.finditer(
            r"^(MemTotal|MemFree|MemAvailable):\s+(\d+)\s+kB",
            global_meminfo,
            re.MULTILINE,
        )
    }
    return allowed, nodes, cgroup, remaining, global_values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--max-total-tokens", type=int, required=True)
    parser.add_argument("--cpu-capacity-ratio", type=int, required=True)
    parser.add_argument("--max-running-requests", type=int, required=True)
    parser.add_argument("--context-length", type=int, required=True)
    parser.add_argument("--page-size", type=int, default=64)
    parser.add_argument("--reserve-bytes", type=int, default=10 << 30)
    parser.add_argument("--expected-allowed-nodes", default="0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if sys.platform != "linux":
        parser.error("Real NUMA observation requires Linux; no GPU is used")
    if (
        min(
            args.max_total_tokens,
            args.cpu_capacity_ratio,
            args.max_running_requests,
            args.context_length,
            args.page_size,
            args.reserve_bytes,
        )
        <= 0
    ):
        parser.error("Positive planned allocations and reserve required")
    if args.output.exists():
        parser.error("Preflight receipts cannot overwrite an earlier observation")
    report = {
        "schema_version": 1,
        "kind": "external_cpu_numa_preflight",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "gpu_used": False,
        "model_source_modified": False,
        "tool_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "actual_allocation_verified": False,
        "model_correctness_verified": False,
        "performance_result": False,
    }
    try:
        config = json.loads(args.model_config.read_text())
        shape = {
            "layers": config["num_hidden_layers"],
            "kv_heads": config["num_key_value_heads"],
            "head_dim": config["head_dim"],
            "element_bytes": 2,
        }
        if shape != {"layers": 48, "kv_heads": 4, "head_dim": 128, "element_bytes": 2}:
            raise ValueError(
                "This external preflight covers the actual Qwen BF16 KV shape only"
            )
        allowed, nodes, cgroup, remaining, global_info = observe_linux()
        if allowed != node_list(args.expected_allowed_nodes):
            raise ValueError(
                "CPU-only preflight does not share the model launcher's effective NUMA placement"
            )
        kv_bytes = 2 * math.prod(shape.values())
        backing_slots = (
            args.max_total_tokens * args.cpu_capacity_ratio // args.page_size + 1
        ) * args.page_size
        backing_bytes = backing_slots * kv_bytes
        summary_pages = math.ceil(args.context_length / args.page_size) + 1
        host_summary_upper = args.max_running_requests * summary_pages * kv_bytes
        report.update(
            model_config={
                "path": str(args.model_config),
                "sha256": hashlib.sha256(args.model_config.read_bytes()).hexdigest(),
            },
            kv_shape=shape,
            kv_bytes_per_token=kv_bytes,
            planned_physical_compute_slots_upper_bound=args.max_total_tokens,
            selected_cpu_ratio=args.cpu_capacity_ratio,
            planned_cpu_backing_slots_with_padding=backing_slots,
            planned_cpu_backing_bytes_upper_bound=backing_bytes,
            planned_host_quest_summary_bytes_upper_bound=host_summary_upper,
            host_reserve_bytes=args.reserve_bytes,
            effective_allowed_nodes=allowed,
            nodes=nodes,
            cgroup=cgroup,
            global_meminfo_for_context_only=global_info,
            scope="CPU-only check of the actual launch cpuset. The full requested physical cap is conservatively used before cache-budget resolution, and host Quest summary capacity is included even for resident-summary arms. Native actual pool/usable-backing/admission/batch/model gates remain required.",
        )
        report.update(
            check_capacity(
                nodes, backing_bytes + host_summary_upper, args.reserve_bytes, remaining
            )
        )
    except (OSError, ValueError, KeyError) as error:
        report.update(status="failed_preflight", error=str(error))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "status": report["status"],
                "reasons": report.get("reasons"),
                "error": report.get("error"),
                "allowed_nodes": report.get("effective_allowed_nodes"),
                "required_bytes": report.get("minimum_required_bytes"),
                "estimated_available_bytes": report.get(
                    "effective_available_after_cgroup_bytes"
                ),
            },
            indent=2,
        )
    )
    return 0 if report["status"] == "passed_preflight" else 2


if __name__ == "__main__":
    raise SystemExit(main())
