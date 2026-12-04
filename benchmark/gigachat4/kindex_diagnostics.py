"""Attribute independent Nsight kernels to observed B4 Giga forwards."""

import argparse
import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path


def kernel_role(name):
    text = name.lower()
    if "produce_pages_kernel" in text:
        return "gpu_dma_command_producer"
    if "xm_index_pages" in text or "devicestate" in text:
        return "gpu_dma_dependency_and_publication"
    if "topk" in text or "top_k" in text:
        return "indexer_topk"
    if "mqa" in text and "logit" in text or "indexer_score" in text:
        return "indexer_score"
    if any(
        value in text
        for value in ("gated_delta", "gdn", "recurrent", "conv1d", "delta_rule")
    ):
        return "gdn"
    if any(value in text for value in ("flash_fwd", "flash::", "mha_fwd", "attention")):
        return "attention"
    if any(value in text for value in ("moe", "grouped_gemm", "expert", "permute")):
        return "moe"
    return "model_compute_and_other"


def analyze(database, profile, traces):
    expected_ids = set(profile["profiled_request_ids"])
    if (
        profile.get("status") != "captured_pending_role_analysis"
        or len(expected_ids) != 4
    ):
        raise ValueError("Expected a completed independent B4 profile")
    identities = [
        artifact
        for artifact in profile.get("artifacts", [])
        if Path(artifact["path"]).suffix == ".sqlite"
    ]
    if (
        len(identities) != 1
        or hashlib.sha256(Path(database).read_bytes()).hexdigest()
        != identities[0]["sha256"]
    ):
        raise ValueError("Nsight SQLite bytes differ from the captured artifact")
    native = {
        row["sequence"]: row
        for trace in traces
        for row in trace
        if row.get("forward_mode") == "decode"
        and set(row.get("request_ids", [])) == expected_ids
    }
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
        required = {
            "NVTX_EVENTS",
            "StringIds",
            "CUPTI_ACTIVITY_KIND_RUNTIME",
            "CUPTI_ACTIVITY_KIND_KERNEL",
        }
        if not required <= tables:
            raise ValueError("Nsight lacks required scope/runtime/kernel tables")
        strings = dict(connection.execute("SELECT id,value FROM StringIds"))
        nvtx = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM NVTX_EVENTS WHERE end IS NOT NULL"
            )
        ]
        runtime = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM CUPTI_ACTIVITY_KIND_RUNTIME ORDER BY start"
            )
        ]
        kernels = [
            dict(row)
            for row in connection.execute(
                "SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
            )
        ]
        scopes = []
        for row in nvtx:
            text = row.get("text") or strings.get(row.get("textId"), "")
            if not text.startswith("giga-index-decode|"):
                continue
            metadata = json.loads(text.split("|", 1)[1])
            sequence = metadata["sequence"]
            if (
                metadata.get("actual_batch") != 4
                or set(metadata.get("request_ids", [])) != expected_ids
                or sequence not in native
            ):
                raise ValueError(
                    "Observed profiler forward does not match actual B4 trace/request identities"
                )
            launches = [
                entry
                for entry in runtime
                if row["start"] <= entry["start"] < row["end"]
                and entry.get("globalTid") == row.get("globalTid")
            ]
            correlations = {entry["correlationId"] for entry in launches}
            selected = [
                entry for entry in kernels if entry.get("correlationId") in correlations
            ]
            graph_calls = [
                entry
                for entry in launches
                if "cudaGraphLaunch" in strings.get(entry.get("nameId"), "")
            ]
            if not graph_calls or not selected:
                # Boundary ranges cut by CUDA profiler start/stop are retained
                # in the SQLite, but lack a complete submitted graph.
                continue
            scopes.append(
                {
                    "sequence": sequence,
                    "start": row["start"],
                    "end": row["end"],
                    "runtime_graph_launches": len(graph_calls),
                    "kernels": selected,
                }
            )
        sequences = [scope["sequence"] for scope in scopes]
        if len(sequences) < 16 or len(sequences) != len(set(sequences)):
            raise ValueError("Profiler lacks enough distinct actual decode scopes")
        if any(b != a + 1 for a, b in zip(sorted(sequences), sorted(sequences)[1:])):
            raise ValueError("Profiler decode scopes are interrupted")
        groups = defaultdict(list)
        seen = set()
        for scope in scopes:
            for row in scope["kernels"]:
                key = (
                    row.get("deviceId"),
                    row.get("streamId"),
                    row["start"],
                    row["end"],
                    row.get("correlationId"),
                )
                if key in seen:
                    raise ValueError(
                        "One kernel was assigned to multiple forward scopes"
                    )
                seen.add(key)
                name = strings.get(
                    row.get("demangledName"),
                    strings.get(row.get("shortName"), str(row.get("demangledName"))),
                )
                if row["end"] < row["start"]:
                    raise ValueError("Invalid kernel duration")
                groups[name].append((row["end"] - row["start"]) / 1000)
        inventory, roles = [], defaultdict(lambda: {"invocations": 0, "sum_us": 0.0})
        forwards = len(scopes)
        for name, values in sorted(groups.items()):
            role = kernel_role(name)
            row = {
                "kernel": name,
                "role": role,
                "invocations": len(values),
                "mean_us_per_invocation": sum(values) / len(values),
                "sum_us": sum(values),
                "us_per_observed_forward": sum(values) / forwards,
            }
            inventory.append(row)
            roles[role]["invocations"] += len(values)
            roles[role]["sum_us"] += sum(values)
        for role, value in roles.items():
            value["us_per_observed_forward"] = value["sum_us"] / forwards
            if role in {
                "indexer_score",
                "indexer_topk",
                "attention",
                "gpu_dma_command_producer",
                "gpu_dma_dependency_and_publication",
            }:
                value["us_per_dsa_layer"] = value["sum_us"] / (forwards * 8)
            if role == "gdn":
                value["us_per_gdn_layer"] = value["sum_us"] / (forwards * 24)
        return {
            "schema_version": 1,
            "status": "passed",
            "actual_batch": 4,
            "observed_forward_count": forwards,
            "configured_profile_steps": profile["configured_decode_steps"],
            "dsa_layers": 8,
            "gdn_layers": 24,
            "sequence_range": [min(sequences), max(sequences)],
            "graph_launches_per_forward": [
                scope["runtime_graph_launches"] for scope in scopes
            ],
            "kernel_inventory": inventory,
            "roles": dict(roles),
            "normalization": "actual NVTX decode scopes joined to native request/sequence metadata and CUPTI submission correlations",
            "native_ce_bytes_source": "independent synchronized index_cache_statistics at idle",
        }
    finally:
        connection.close()


def main(argv=None):
    import importlib.util

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    profile = json.loads(
        (args.profile_dir / "profile.json").read_text(encoding="utf-8")
    )
    spec = importlib.util.spec_from_file_location(
        "giga_index_diag_native",
        Path(__file__).resolve().parent.parent / "mpu_stages/analyze.py",
    )
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    result = analyze(
        args.profile_dir / "decode.sqlite",
        profile,
        native.load_traces(args.profile_dir / "forward-trace"),
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
