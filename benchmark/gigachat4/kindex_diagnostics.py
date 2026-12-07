"""Attribute independent Nsight kernels to observed Giga decode forwards."""

import argparse
import hashlib
import json
import re
import sqlite3
import statistics
from collections import defaultdict
from functools import cache
from pathlib import Path


DSA_LAYERS = 8


def hisparse_fused_page_plan(name):
    """Identify SkipIO + RecordSelectedHost in the compiled HiSparse planner."""
    template = re.search(r"load_cache_to_device_buffer_kernel<([^>]+)>", name)
    if not template:
        return False
    arguments = [part.strip() for part in template[1].split(",")]
    true = {"(bool)1", "true"}
    return len(arguments) >= 13 and arguments[8] in true and arguments[10] in true


def kernel_role(name, *, xm_roles=False):
    text = name.lower()
    if (
        xm_roles
        and ("xm_fused" in text or "mla_fused" in text)
        and ("merge" in text or "reduce" in text)
    ):
        return "fused_attention_merge"
    if xm_roles and ("xm_fused" in text or "mla_fused" in text):
        return "fused_retrieval_attention"
    if xm_roles and "load_cache_to_device_buffer" in text:
        if hisparse_fused_page_plan(text):
            return "hisparse_fused_page_plan"
        return "hisparse_resolve"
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


def kernel_name(row, strings):
    return strings.get(
        row.get("demangledName"),
        strings.get(row.get("shortName"), str(row.get("demangledName"))),
    )


@cache
def dependency_role(name):
    # Restrict the endpoints to the known Hopper GigaChat4 kernels. The
    # coarse inventory's score bucket also contains once-per-forward metadata.
    text = name.lower()
    for stem, role in (
        ("sm90_fp8_paged_mqa_logits", "indexer_score"),
        ("filteredtopkunifiedkernel", "indexer_topk_select"),
        ("finalizetopkindiceskernel", "indexer_topk_finalize"),
        ("fused_rope_kernel<(bool)0,", "mla_preparation_rope"),
        ("fused_rope_kernel<false,", "mla_preparation_rope"),
        ("set_mla_kv_buffer_kernel", "main_kv_write"),
        ("prepare_varlen_num_blocks_kernel", "fa3_preparation"),
        ("flashattnfwdsm90", "fa3_attention"),
        ("flashattnfwdcombine", "fa3_attention_merge"),
        ("flash_fwd_combine", "fa3_attention_merge"),
    ):
        if stem in text:
            return role
    role = kernel_role(name, xm_roles=True)
    if role in {
        "hisparse_resolve",
        "hisparse_fused_page_plan",
        "fused_retrieval_attention",
        "fused_attention_merge",
        "gpu_dma_command_producer",
        "gpu_dma_dependency_and_publication",
    }:
        return role
    return None


def kernel_context(row):
    return tuple(
        row.get(key)
        for key in (
            "globalPid",
            "deviceId",
            "contextId",
            "correlationId",
            "graphId",
            "streamId",
        )
    )


def kernel_busy_ns(kernels, start, end):
    """Union observed intervals, because Nsight node durations can overlap."""
    point, busy = start, 0
    for row in kernels:
        left, right = max(start, row["start"]), min(end, row["end"])
        if right > max(point, left):
            busy += right - max(point, left)
            point = right
    return busy


def forward_dependency_spans(scope, strings):
    if scope["runtime_graph_launches"] != 1:
        raise ValueError("Expected one observed graph launch for the forward")
    graph_correlation = scope["graph_correlation_ids"][0]
    tagged = [
        (row, dependency_role(kernel_name(row, strings))) for row in scope["kernels"]
    ]
    anchors = [i for i, (_, role) in enumerate(tagged) if role == "indexer_score"]
    if len(anchors) != DSA_LAYERS:
        raise ValueError("Expected exactly eight per-layer indexer score anchors")

    prefix = ("indexer_score", "indexer_topk_select", "indexer_topk_finalize")
    optional = {
        "mla_preparation_rope",
        "main_kv_write",
        "fa3_preparation",
        "fa3_attention_merge",
    }
    dma_roles = {"gpu_dma_command_producer", "gpu_dma_dependency_and_publication"}
    if any(role and role not in dma_roles for _, role in tagged[: anchors[0]]):
        raise ValueError("Dependency kernel precedes the first per-layer score anchor")
    path_roles = {
        prefix + ("hisparse_resolve", "fa3_attention"): "separate_retrieval_and_fa3",
        prefix
        + ("hisparse_fused_page_plan", "fused_retrieval_attention"): "fused_retrieval_attention",
        prefix
        + (
            "hisparse_fused_page_plan",
            "fused_retrieval_attention",
            "fused_attention_merge",
        ): "fused_retrieval_attention",
    }

    layers, paths = [], set()
    for i, (a, b) in enumerate(zip(anchors, [*anchors[1:], len(tagged)]), start=1):
        candidates = [
            (row, role) for row, role in tagged[a:b] if role and role not in dma_roles
        ]
        roles = [role for _, role in candidates]
        path = path_roles.get(tuple(role for role in roles if role not in optional))
        if path is None or len(roles) != len(set(roles)):
            raise ValueError(
                "Layer has missing, repeated or unordered dependency kernels"
            )
        paths.add(path)

        by_role = {role: row for row, role in candidates}
        first = by_role["indexer_score"]
        split = path == "separate_retrieval_and_fa3"
        kv_role = "hisparse_resolve" if split else "hisparse_fused_page_plan"
        attention_role = "fa3_attention" if split else "fused_retrieval_attention"
        planner = by_role[kv_role]
        attention = by_role[attention_role]
        merge = by_role.get("fa3_attention_merge" if split else "fused_attention_merge")
        terminal = merge or attention
        context = kernel_context(first)
        if (
            first["correlationId"] != graph_correlation
            or first.get("streamId") is None
            or any(kernel_context(row) != context for row, _ in candidates)
        ):
            raise ValueError(
                "Layer dependency kernels do not share the same graph/stream"
            )

        phase_prefix_end = by_role["indexer_topk_finalize"]["end"]
        prep = by_role.get("fa3_preparation")
        if (
            first["end"] > by_role["indexer_topk_select"]["start"]
            or by_role["indexer_topk_select"]["end"]
            > by_role["indexer_topk_finalize"]["start"]
            or phase_prefix_end > planner["start"]
            or planner["end"] > attention["start"]
            or (merge and attention["end"] > merge["start"])
            or any(
                row["start"] < phase_prefix_end or row["end"] > planner["start"]
                for role in ("mla_preparation_rope", "main_kv_write")
                if (row := by_role.get(role)) is not None
            )
            or (
                prep
                and (
                    not split
                    or prep["start"] < planner["end"]
                    or prep["start"] > attention["start"]
                    or prep["end"] > attention["end"]
                )
            )
            or (not split and "fa3_attention_merge" in roles)
            or (b < len(tagged) and terminal["end"] > tagged[b][0]["start"])
        ):
            raise ValueError(
                "Layer timestamps do not identify a unique dependency span"
            )

        start, end = first["start"], terminal["end"]
        timeline = [row for row, _ in tagged[a:b] if kernel_context(row) == context]
        named = defaultdict(float)
        for row, role in tagged[a:b]:
            if (
                role
                and kernel_context(row) == context
                and start <= row["start"] <= row["end"] <= end
            ):
                named[role] += (row["end"] - row["start"]) / 1000
        layers.append(
            {
                "layer_ordinal": i,
                "span_us": (end - start) / 1000,
                "dependency_stream_gap_us": (
                    end - start - kernel_busy_ns(timeline, start, end)
                )
                / 1000,
                "named_kernel_us": dict(named),
            }
        )
    if len(paths) != 1:
        raise ValueError("A decode forward mixes distinct attention paths")
    return paths.pop(), layers


def dependency_spans_for_scopes(scopes, strings):
    paths, matched, rejected = set(), [], []
    for scope in sorted(scopes, key=lambda scope: scope["sequence"]):
        try:
            path, layers = forward_dependency_spans(scope, strings)
        except ValueError as error:
            rejected.append({"sequence": scope["sequence"], "reason": str(error)})
        else:
            paths.add(path)
            matched.append({"sequence": scope["sequence"], "layers": layers})

    result = {"matched_forward_count": len(matched), "rejected_forwards": rejected}
    if rejected or len(paths) != 1:
        return {
            **result,
            "status": "not_attributed",
            "reason": "An unambiguous eight-layer sequence on one attention path is required for every forward",
        }

    def stats(values):
        return {
            "samples": len(values),
            "mean": statistics.mean(values),
            "median": statistics.median(values),
            "min": min(values),
            "max": max(values),
        }

    def summarize(layers):
        named = defaultdict(list)
        for layer in layers:
            for role, duration in layer["named_kernel_us"].items():
                named[role].append(duration)
        return {
            "span_us": stats([layer["span_us"] for layer in layers]),
            "dependency_stream_gap_us": stats(
                [layer["dependency_stream_gap_us"] for layer in layers]
            ),
            "named_kernel_us": {
                role: stats(values) for role, values in sorted(named.items())
            },
        }

    return {
        **result,
        "status": "measured",
        "path": paths.pop(),
        "span_definition": "GPU timestamps from per-layer Indexer score start through attention or final split merge end, including intervening work and gaps; each has the same forward, launch, GPU context and stream",
        "gap_definition": "Time in the span outside the union of kernels on the matched graph stream; other streams, CE and CPU may be active",
        "named_kernel_definition": "Identified kernel durations with their own sample counts; concurrent durations need not add up to the span. Fused payload retrieval and attention share one kernel and one timing entry.",
        "all_layers": summarize(
            [layer for forward in matched for layer in forward["layers"]]
        ),
        "per_layer_ordinal": [
            {
                "layer_ordinal": i + 1,
                **summarize([forward["layers"][i] for forward in matched]),
            }
            for i in range(DSA_LAYERS)
        ],
        "per_forward": matched,
    }


def analyze(database, profile, traces, *, dependency_spans=False):
    expected_ids = set(profile["profiled_request_ids"])
    declared_batch = profile.get("stable_trigger", {}).get("required_actual_batch_size")
    legacy_batch = profile.get("required_actual_batch_size")
    if (
        declared_batch is not None
        and legacy_batch is not None
        and declared_batch != legacy_batch
    ):
        raise ValueError("Conflicting fixed-batch constraints in the profile receipt")
    batch = declared_batch if declared_batch is not None else legacy_batch
    if batch is None:
        batch = 4
    if (
        type(batch) is not int
        or batch < 1
        or profile.get("status") != "captured_pending_role_analysis"
        or len(expected_ids) != batch
    ):
        raise ValueError("Expected a completed independent fixed-batch profile")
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
                metadata.get("actual_batch") != batch
                or set(metadata.get("request_ids", [])) != expected_ids
                or sequence not in native
            ):
                raise ValueError(
                    "Observed profiler forward does not match actual batch/request identities"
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
                    "graph_correlation_ids": [
                        entry["correlationId"] for entry in graph_calls
                    ],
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
                name = kernel_name(row, strings)
                if row["end"] < row["start"]:
                    raise ValueError("Invalid kernel duration")
                groups[name].append((row["end"] - row["start"]) / 1000)
        inventory, roles = [], defaultdict(lambda: {"invocations": 0, "sum_us": 0.0})
        forwards = len(scopes)
        for name, values in sorted(groups.items()):
            role = kernel_role(name, xm_roles=dependency_spans)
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
                "hisparse_resolve",
                "hisparse_fused_page_plan",
                "fused_retrieval_attention",
                "fused_attention_merge",
                "gpu_dma_command_producer",
                "gpu_dma_dependency_and_publication",
            }:
                value["us_per_dsa_layer"] = value["sum_us"] / (forwards * DSA_LAYERS)
            if role == "gdn":
                value["us_per_gdn_layer"] = value["sum_us"] / (forwards * 24)
        result = {
            "schema_version": 1,
            "status": "passed",
            "actual_batch": batch,
            "observed_forward_count": forwards,
            "configured_profile_steps": profile["configured_decode_steps"],
            "dsa_layers": DSA_LAYERS,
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
        if dependency_spans:
            result["attention_dependency_spans"] = dependency_spans_for_scopes(
                scopes, strings
            )
        return result
    finally:
        connection.close()


def main(argv=None):
    import importlib.util

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dependency-spans", action="store_true")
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
        dependency_spans=args.dependency_spans,
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
