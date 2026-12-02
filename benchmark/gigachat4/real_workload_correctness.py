"""Full frozen-document GigaChat4 CPU-DDR/HBM correctness and slot reuse.

Each storage/graph combination owns one server lifetime. Every requested
document is submitted in fixed batches at every concurrency and repeat, with
no cache flush between waves. Planning never starts a model server.
"""

import argparse
import copy
import importlib.util
import json
import math
import re
import shutil
import sys
import traceback
import uuid
from pathlib import Path, PurePosixPath, PureWindowsPath
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "gigachat_real_correctness_run", HERE.parent / "mpu_stages" / "run.py"
)
RUN = importlib.util.module_from_spec(spec)
spec.loader.exec_module(RUN)
WORKLOAD = RUN.load("workload")
COMPARE = RUN.load("comparison")
CHECK = RUN.load("checkpoint")
ACCEPT = RUN.load("acceptance")


def parse_args(argv=None):
    control_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    control_parser.add_argument("--model-manifest", type=Path)
    control_parser.add_argument("--validate-results", type=Path)
    control, forwarded = control_parser.parse_known_args(argv)
    def present(flag):
        return any(value == flag or value.startswith(flag + "=") for value in forwarded)
    if not present("--stage"):
        forwarded += ["--stage", str(HERE / "stage.json")]
    if not present("--output-len"):
        forwarded += ["--output-len", "32"]
    if "--include-hbm" not in forwarded:
        forwarded += ["--include-hbm"]
    stage, args = RUN.STAGE.parse_args(forwarded, correctness=False)
    if args.workload is None:
        raise ValueError("Real-document correctness requires --workload")
    if args.disable_cuda_graph:
        raise ValueError("This gate requires both eager and CUDA Graph execution")
    if (
        stage["family"] != "gigachat4" or stage["tp_size"] != 1
        or stage["variant"] != "cpu" or not stage.get("hbm_preserves_selector")
    ):
        raise ValueError("This gate requires the GigaChat4 CPU-DDR/HBM TP1 stage")
    if len(set(args.capacity_ratios)) != 1:
        raise ValueError("Real correctness uses one fixed CPU backing ratio")
    if args.logprob_atol > 0.02:
        raise ValueError("The real-document logprob gate must not exceed 0.02")
    return stage, args, control


def frozen_rows(args):
    """Check actual selected rows, not only the manifest's declared count."""
    manifest = WORKLOAD.load_manifest(
        args.workload, lengths=args.input_lens, count=args.num_prompts,
        expected_sha256=args.workload_sha256,
    )
    tokenizer = manifest.get("tokenizer_files")
    if (
        not isinstance(tokenizer, dict) or not tokenizer
        or any(not isinstance(name, str) or Path(name).name != name
               or not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest)
               for name, digest in tokenizer.items())
    ):
        raise ValueError("Frozen workload requires tokenizer file fingerprints")
    vocabulary = manifest.get("vocabulary_size")
    if type(vocabulary) is not int or vocabulary <= 0:
        raise ValueError("Frozen workload requires its positive vocabulary size")
    if type(manifest.get("num_distinct_documents")) is not int or manifest["num_distinct_documents"] < args.num_prompts:
        raise ValueError("Not enough distinct frozen documents")
    result = {}
    reference_ids = None
    for length in dict.fromkeys(args.input_lens):
        path, item = WORKLOAD.bucket(args.workload, length)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if (
            payload.get("schema_version") != 1 or payload.get("kind") != "mpu_frozen_token_ids"
            or payload.get("input_len") != length
            or payload.get("tokenizer_files") != tokenizer
            or payload.get("vocabulary_size") != vocabulary
        ):
            raise ValueError("Frozen bucket identity differs from its manifest")
        inputs = WORKLOAD.inputs(args.workload, length, args.num_prompts)
        rows = payload["rows"][:args.num_prompts]
        identities = [row.get("source_id") for row in rows]
        if any(not isinstance(value, str) or not value for value in identities) or len(set(identities)) != args.num_prompts:
            raise ValueError("Frozen selection must contain distinct source documents")
        hashes = [row["input_sha256"] for row in rows]
        if len(set(hashes)) != args.num_prompts:
            raise ValueError("Frozen selection repeats an input token sequence")
        if reference_ids is not None and reference_ids != identities:
            raise ValueError("Frozen length buckets must preserve document order")
        reference_ids = identities
        for tokens in inputs:
            if any(token >= vocabulary for token in tokens):
                raise ValueError("Frozen token ID exceeds the tokenizer vocabulary")
        result[length] = [
            dict(ordinal=index, source_id=row["source_id"], input_sha256=row["input_sha256"],
                 source_context_sha256=row.get("source_context_sha256"), input_ids=tokens)
            for index, (row, tokens) in enumerate(zip(rows, inputs))
        ]
    return result


def make_plan(stage, args, rows=None):
    rows = frozen_rows(args) if rows is None else rows
    page = stage.get("page_size", 64)
    groups = []
    peak = 0
    for eager in (True, False):
        for variant, ratio in (("cpu", args.capacity_ratios[0]), ("hbm", None)):
            gid = f"{variant}-{'eager' if eager else 'graph'}"
            cases = []
            for length in dict.fromkeys(args.input_lens):
                if len(rows[length]) != args.num_prompts:
                    raise ValueError("Every requested document must be selected")
                for concurrency in dict.fromkeys(args.concurrencies):
                    slots = concurrency * math.ceil((length + args.output_len) / page) * page
                    peak = max(peak, slots)
                    if slots > args.max_total_tokens:
                        raise ValueError(f"Frozen concurrency requires at least {slots} requested token slots")
                    for repeat in range(args.repeats):
                        cid = f"{gid}-in{length}-c{concurrency}-r{repeat}"
                        batches = [
                            dict(index=index, ordinals=list(range(first, min(first + concurrency, args.num_prompts))),
                                 result_path=str(args.output_dir / "raw" / f"{cid}-batch{index}.json"))
                            for index, first in enumerate(range(0, args.num_prompts, concurrency))
                        ]
                        cases.append(dict(
                            id=cid, input_len=length, concurrency=concurrency, repeat=repeat,
                            num_documents=args.num_prompts, status="planned", execution_status="planned",
                            planned_peak_original_token_slots=slots, batches=batches,
                        ))
            groups.append(dict(
                id=gid, variant=variant, ratio=ratio, eager=eager, status="planned",
                trace_dir=str(args.output_dir / f"{gid}-trace"), cases=cases,
                server_command=RUN.STAGE.server_command(
                    stage, args, variant, max(args.input_lens), ratio, eager=eager
                ),
            ))
    return groups, peak


def register_target_config():
    import sglang.srt.utils.hf_transformers.common  # noqa: F401


def verify_target_model(stage, args, model_manifest):
    identity = CHECK.identity(RUN.COMMON, ACCEPT, stage, args, model_manifest)
    manifest = WORKLOAD.load_manifest(args.workload, expected_sha256=args.workload_sha256)
    for name, expected in manifest["tokenizer_files"].items():
        if CHECK.sha(Path(args.model) / name) != expected:
            raise ValueError(f"Frozen inputs use a different target tokenizer: {name}")
    identity.update(
        workload_manifest_sha256=WORKLOAD.file_sha256(args.workload),
        workload_tokenizer_files=manifest["tokenizer_files"],
        correctness_entrypoint_sha256=CHECK.sha(Path(__file__)),
    )
    return identity


def verify_server_info(info, stage, args, group, identity):
    expected = dict(model_path=args.model, tp_size=1, ep_size=1,
                    dtype="bfloat16", kv_cache_dtype="bfloat16",
                    dsa_prefill_backend="fa3", dsa_decode_backend="fa3",
                    dsa_topk_backend="flashinfer",
                    disaggregation_mode="null", disable_radix_cache=True,
                    disable_overlap_schedule=True, enable_hisparse=group["variant"] == "cpu")
    if "--enable-deterministic-inference" in stage.get("server_args", []):
        if info.get("enable_deterministic_inference") is not True:
            raise ValueError("Actual server setting differs from the requested GigaChat gate: enable_deterministic_inference")
        expected.update(linear_attn_backend="triton", linear_attn_prefill_backend="triton")
    for name, value in expected.items():
        if info.get(name) != value:
            raise ValueError(f"Actual server setting differs from the requested GigaChat gate: {name}")
    if identity.get("environment", {}).get("SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD") != "0":
        raise ValueError("The real-document gate requires the actual sparse-prefill threshold environment to be zero")
    for name, value in (("SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC", "1"),
                        ("SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK", "small")):
        if identity.get("environment", {}).get(name) != value:
            raise ValueError(f"The real-document gate requires the actual deterministic TopK environment: {name}={value}")
    if group["variant"] == "cpu":
        config = info.get("hisparse_config")
        if isinstance(config, str):
            config = json.loads(config)
        if not isinstance(config, dict):
            raise ValueError("Actual CPU server did not expose its HiSparse configuration")
        requested = RUN.STAGE.config_for(stage, args, "cpu", group["ratio"])
        for name, value in requested.items():
            if config.get(name) != value:
                raise ValueError(f"Actual CPU HiSparse configuration differs: {name}")
    return RUN.decode_graph_enabled(info)


def copy_frozen_workload(args):
    directory = args.output_dir / "frozen-workload"
    directory.mkdir()
    manifest = WORKLOAD.load_manifest(args.workload, expected_sha256=args.workload_sha256)
    for item in manifest["files"].values():
        original = Path(args.workload).parent / item["path"]
        target = directory / item["path"]
        if not target.resolve().is_relative_to(directory.resolve()):
            raise ValueError("Frozen workload copies must remain inside the evidence directory")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(original, target)
    target = directory / "workload.json"
    shutil.copyfile(args.workload, target)
    return dict(manifest_path=str(target), sha256=WORKLOAD.file_sha256(target))


def verify_named_capacity(capacities):
    for capacity in capacities:
        RUN.verify_retained_pools(capacity, required=True)
        if any(capacity.get(name) != 0 for name in ("used_slots", "reserved_slots")):
            raise ValueError("Request-scoped idle capacity must release all used and reserved KV slots")
    return capacities


def forward_evidence(trace_dir, request_ids, input_len, output_len, graph_enabled):
    expected = set(request_ids)
    records = [record for trace in RUN.ANALYZE.load_traces(trace_dir) for record in trace
               if record.get("type") == "forward" and expected.intersection(record.get("request_ids", []))]
    if not records:
        raise ValueError("No actual forward trace for the returned request IDs")
    facts = {rid: dict(prefill_tokens=0, decode_forwards=0, actual_batches=[]) for rid in request_ids}
    graph_records = []
    for record in records:
        ids = record.get("request_ids", [])
        if not ids or len(set(ids)) != len(ids) or not set(ids) <= expected or record.get("success") is not True:
            raise ValueError("Forward trace has failed or unrelated requests")
        mode = record.get("forward_mode")
        if mode == "extend":
            lengths = record.get("extend_lens")
            if not isinstance(lengths, list) or len(lengths) != len(ids) or any(type(n) is not int or n <= 0 for n in lengths):
                raise ValueError("Prefill trace has missing chunk lengths")
            for rid, length in zip(ids, lengths):
                facts[rid]["prefill_tokens"] += length
        elif mode == "decode":
            actual_graph = record.get("actual_cuda_graph")
            if type(actual_graph) is not bool or actual_graph != graph_enabled:
                raise ValueError("Actual decode CUDA Graph execution differs from the selected case")
            graph_records.append(dict(sequence=record["sequence"], request_ids=ids,
                                      actual_batch=len(ids), actual_cuda_graph=actual_graph))
            for rid in ids:
                facts[rid]["decode_forwards"] += 1
                facts[rid]["actual_batches"].append(len(ids))
        else:
            raise ValueError(f"Unexpected request forward mode: {mode}")
    for fact in facts.values():
        if fact["prefill_tokens"] != input_len or fact["decode_forwards"] != output_len - 1:
            raise ValueError("Actual request forwards do not cover the full fixed input/output")
    return dict(requests=facts, decode_graph_records=graph_records)


def batch_idle_capacity(trace_dir, request_ids, tp_size):
    """Recover the first idle snapshot after this batch's last real forward."""
    expected = set(request_ids)
    selected = []
    for trace in RUN.ANALYZE.load_traces(trace_dir):
        records = [record for record in trace if record.get("type") == "forward"
                   and expected.intersection(record.get("request_ids", []))]
        if not records:
            continue
        last = max(record["sequence"] for record in records)
        cut = next((index for index, record in enumerate(trace)
                    if record.get("type") == "idle_flush" and record.get("last_sequence", -1) >= last), None)
        if cut is None:
            raise ValueError("No actual idle trace follows the completed request batch")
        selected.append(trace[:cut + 1])
    return RUN.ANALYZE.read_capacities(selected, tp_size, request_ids, require_idle=True)


def compare_cases(manifest, atol):
    indexed = {}
    for group in manifest["groups"]:
        for case in group["cases"]:
            if case["execution_status"] == "success":
                indexed[group["variant"], group["eager"], case["input_len"], case["concurrency"], case["repeat"]] = case
    comparisons = []
    for group in manifest["groups"]:
        for case in group["cases"]:
            if case["execution_status"] != "success":
                continue
            keys = []
            if case["repeat"] > 0:
                keys.append(("same_path_repeat", (group["variant"], group["eager"], case["input_len"], case["concurrency"], 0)))
            if group["variant"] == "hbm":
                keys.append(("cpu_ddr_vs_hbm", ("cpu", group["eager"], case["input_len"], case["concurrency"], case["repeat"])))
            for kind, key in keys:
                result = dict(kind=kind, actual_case=case["id"], eager=group["eager"],
                              concurrency=case["concurrency"], input_len=case["input_len"], repeat=case["repeat"])
                try:
                    reference = indexed.get(key)
                    if reference is None:
                        raise ValueError("Required same-mode/concurrency/document reference did not complete")
                    result["reference_case"] = reference["id"]
                    if case["documents"] != reference["documents"]:
                        raise ValueError("Frozen request identities differ between paired cases")
                    result.update(COMPARE.compare([reference["normalized_outputs"]], [case["normalized_outputs"]], atol), status="passed")
                except Exception as error:
                    result.update(status="failed", error=str(error), error_type=type(error).__name__)
                    case["status"] = "failed"
                    group["status"] = "failed"
                comparisons.append(result)
    manifest["comparisons"] = comparisons
    return bool(comparisons) and all(item["status"] == "passed" for item in comparisons)


def validate_results(path):
    """Recompute the full gate from saved inputs/responses on a CPU-only host.

    Absolute container paths are resolved inside a restored result directory.
    No recorded comparison status or normalized token array is trusted.
    """
    source = Path(path)
    if source.is_dir():
        source = source / "manifest.json"
    receipt = dict(status="failed", manifest_path=str(source), comparisons=[])
    try:
        manifest = json.loads(source.read_text(encoding="utf-8"))
        if manifest.get("kind") != "real_document_correctness" or manifest.get("schema_version") != 1 or manifest.get("status") != "success":
            raise ValueError("The real-document gate did not report complete successful execution")
        settings = manifest["settings"]
        if not isinstance(settings.get("logprob_atol"), (int, float)) or not math.isfinite(settings["logprob_atol"]) or not 0 <= settings["logprob_atol"] <= 0.02:
            raise ValueError("Saved result changed the required logprob gate")
        original_root = str(settings["output_dir"])
        root = source.resolve().parent
        def restored(value):
            text = str(value)
            if text.startswith("/"):
                relative = PurePosixPath(text).relative_to(PurePosixPath(original_root))
            elif PureWindowsPath(text).is_absolute():
                relative = PureWindowsPath(text).relative_to(PureWindowsPath(original_root))
            else:
                relative = Path(text)
            result = root.joinpath(*relative.parts).resolve()
            if not result.is_relative_to(root):
                raise ValueError("Raw evidence must remain inside the result directory")
            return result
        stage = manifest["stage"]
        if stage.get("family") != "gigachat4" or stage.get("tp_size") != 1 or stage.get("variant") != "cpu" or stage.get("hbm_preserves_selector") is not True:
            raise ValueError("Saved gate is not the GigaChat4 CPU/HBM TP1 stage")
        identity = manifest.get("identity", {})
        for name, size in (("source_commit", 40), ("model_manifest_sha256", 64),
                           ("workload_manifest_sha256", 64), ("correctness_entrypoint_sha256", 64),
                           ("model_content_fingerprint", 64)):
            if not isinstance(identity.get(name), str) or not re.fullmatch(r"[0-9a-f]{" + str(size) + r"}", identity[name]):
                raise ValueError(f"Saved gate is missing its trusted identity: {name}")
        fingerprint = identity.get("source", {})
        if not re.fullmatch(r"[0-9a-f]{64}", fingerprint.get("sha256", "")) or type(fingerprint.get("files")) is not int or fingerprint["files"] <= 0:
            raise ValueError("Saved gate is missing its actual source content fingerprint")
        snapshot = manifest["workload_snapshot"]
        workload_path = restored(snapshot["manifest_path"])
        expected_sha = settings["workload_sha256"]
        frozen_manifest = WORKLOAD.load_manifest(workload_path, lengths=settings["input_lens"], count=settings["num_prompts"], expected_sha256=expected_sha)
        if snapshot["sha256"] != expected_sha or identity["workload_manifest_sha256"] != expected_sha or manifest.get("workload") != frozen_manifest:
            raise ValueError("Saved workload provenance and frozen manifest disagree")
        if identity.get("workload_tokenizer_files") != frozen_manifest["tokenizer_files"]:
            raise ValueError("Saved model/tokenizer identity differs from the frozen workload")
        args = SimpleNamespace(**settings)
        args.workload = workload_path
        selected_rows = frozen_rows(args)
        expected_groups = {(variant, eager) for variant in ("cpu", "hbm") for eager in (True, False)}
        groups = manifest["groups"]
        if len(groups) != 4 or {(group["variant"], group["eager"]) for group in groups} != expected_groups:
            raise ValueError("Missing CPU/HBM eager/Graph execution groups")
        expected_cases = {(length, concurrency, repeat)
                          for length in set(settings["input_lens"])
                          for concurrency in set(settings["concurrencies"])
                          for repeat in range(settings["repeats"])}
        count, output_len = settings["num_prompts"], settings["output_len"]
        all_ids = set()
        document_count = 0
        for group in groups:
            if group["status"] != "success" or verify_server_info(group["server_info"], stage, args, group, identity) == group["eager"]:
                raise ValueError("A real-document group failed or used the wrong graph mode")
            verify_named_capacity(RUN.verify_capacities(group["capacity"], stage, args, group["variant"], group["ratio"]))
            fixed = RUN.enforce_fixed_compute(None, group["capacity"])
            point = RUN.enforce_point_memory(None, group["capacity"])
            cases = group["cases"]
            if len(cases) != len(expected_cases) or {(case["input_len"], case["concurrency"], case["repeat"]) for case in cases} != expected_cases:
                raise ValueError("Missing requested length/concurrency/repeat cases")
            for case in cases:
                if case["status"] != "success" or case["execution_status"] != "success":
                    raise ValueError("A real-document request case did not complete")
                if len(case["documents"]) != count or [row["ordinal"] for row in case["documents"]] != list(range(count)):
                    raise ValueError("The case omitted or reordered frozen documents")
                provenance = [{key: row[key] for key in ("ordinal", "source_id", "input_sha256", "source_context_sha256")}
                              for row in selected_rows[case["input_len"]]]
                if case["documents"] != provenance:
                    raise ValueError("The case changed the selected frozen document provenance")
                if len({row["source_id"] for row in case["documents"]}) != count or len({row["input_sha256"] for row in case["documents"]}) != count:
                    raise ValueError("The case repeats a source document or input sequence")
                expected_batches = [list(range(first, min(first + case["concurrency"], count)))
                                    for first in range(0, count, case["concurrency"])]
                if [batch["ordinals"] for batch in case["batches"]] != expected_batches:
                    raise ValueError("A batch omitted documents, including the final partial batch")
                normalized = []
                for batch in case["batches"]:
                    raw = json.loads(restored(batch["result_path"]).read_text(encoding="utf-8"))
                    if raw["status"] != "passed" or batch.get("status") != "passed":
                        raise ValueError("A raw request batch failed")
                    documents, payload = raw["documents"], raw["payload"]
                    if [row["ordinal"] for row in documents] != batch["ordinals"] or payload["input_ids"] != [row["input_ids"] for row in documents]:
                        raise ValueError("Saved inputs do not cover the exact planned batch")
                    for row in documents:
                        tokens = row["input_ids"]
                        if len(tokens) != case["input_len"] or any(type(token) is not int or token < 0 for token in tokens) or WORKLOAD.token_sha256(tokens) != row["input_sha256"]:
                            raise ValueError("Saved frozen input IDs are malformed or changed")
                        if {key: row[key] for key in ("ordinal", "source_id", "input_sha256", "source_context_sha256")} != case["documents"][row["ordinal"]]:
                            raise ValueError("Saved request provenance differs from its frozen document")
                    if payload["sampling_params"] != dict(temperature=0, max_new_tokens=output_len, ignore_eos=True) or payload.get("return_logprob") is not True or payload.get("stream") is not False:
                        raise ValueError("Saved request changed the deterministic output policy")
                    outputs = raw["responses"]
                    values = COMPARE.normalize_outputs(outputs, [case["input_len"]] * len(documents), output_len)
                    if values != raw.get("normalized_outputs"):
                        raise ValueError("Raw normalized outputs disagree with their original server responses")
                    ids = [output["meta_info"].get("id") for output in outputs]
                    if ids != payload["rid"] or ids != batch["request_ids"] or len(set(ids)) != len(ids) or all_ids.intersection(ids):
                        raise ValueError("Saved native request IDs are missing, reordered or reused")
                    all_ids.update(ids)
                    verify_named_capacity(RUN.verify_capacities(raw["idle_capacity"], stage, args, group["variant"], group["ratio"]))
                    if raw["idle_capacity"] != batch["idle_capacity"]:
                        raise ValueError("Raw and case idle capacities disagree")
                    traced_capacity = batch_idle_capacity(restored(group["trace_dir"]), ids, stage["tp_size"])
                    if traced_capacity != raw["idle_capacity"]:
                        raise ValueError("Saved idle capacities disagree with the actual request-scoped trace")
                    RUN.enforce_fixed_compute(fixed, raw["idle_capacity"])
                    RUN.enforce_point_memory(point, raw["idle_capacity"])
                    facts = forward_evidence(restored(group["trace_dir"]), ids, case["input_len"], output_len, not group["eager"])
                    if facts != raw["forward_evidence"] or facts != batch["forward_evidence"]:
                        raise ValueError("Saved forward facts disagree with the actual request trace")
                    normalized.extend(values)
                if len(normalized) != count or normalized != case["normalized_outputs"]:
                    raise ValueError("Normalized outputs disagree with complete raw responses")
                case["normalized_outputs"] = normalized
                document_count += count
        if not compare_cases(manifest, settings["logprob_atol"]):
            receipt["comparisons"] = manifest["comparisons"]
            raise ValueError("Recomputed same-path or CPU-DDR/HBM token/logprob comparison failed")
        receipt.update(status="passed", groups=len(groups), cases=sum(len(group["cases"]) for group in groups),
                       requests=document_count, comparisons=manifest["comparisons"],
                       exact_greedy_token_match=True, logprob_atol=settings["logprob_atol"],
                       max_abs_logprob_error=max(item["max_abs_logprob_error"] for item in manifest["comparisons"]))
    except Exception as error:
        receipt.update(status="failed", error=str(error), error_type=type(error).__name__)
    return receipt


def execute(stage, args, manifest, path, control):
    RUN.require_cuda(stage, args)
    register_target_config()
    manifest["identity"] = verify_target_model(stage, args, control.model_manifest)
    rows = frozen_rows(args)
    response_ids = set()
    for group in manifest["groups"]:
        process = None
        try:
            with (args.output_dir / f"{group['id']}-server.log").open("w", encoding="utf-8") as log:
                process = RUN.COMMON.start_server(args, group["server_command"], log, trace_dir=group["trace_dir"])
                RUN.COMMON.wait_ready(process, args.port, args.startup_timeout)
                info = RUN.COMMON.request_json(args.port, "get_server_info")
                group["server_info"] = info
                RUN.COMMON.write_manifest(args.output_dir / f"{group['id']}-server-info.json", info)
                enabled = verify_server_info(info, stage, args, group, manifest["identity"])
                group["decode_cuda_graph_enabled"] = enabled
                if enabled == group["eager"]:
                    raise ValueError("Resolved server CUDA Graph setting differs from the selected case")
                group["capacity"] = verify_named_capacity(RUN.wait_capacities(
                    group["trace_dir"], stage, args, group["variant"], group["ratio"], require_idle=True
                ))
                fixed = RUN.enforce_fixed_compute(None, group["capacity"])
                point = RUN.enforce_point_memory(None, group["capacity"])
                for case in group["cases"]:
                    case["execution_status"] = "running"
                    case["documents"] = [{key: row[key] for key in ("ordinal", "source_id", "input_sha256", "source_context_sha256")}
                                         for row in rows[case["input_len"]]]
                    normalized = []
                    for batch in case["batches"]:
                        selected = [rows[case["input_len"]][index] for index in batch["ordinals"]]
                        ids = [f"g4-real-{uuid.uuid4().hex}-{row['ordinal']}" for row in selected]
                        payload = dict(input_ids=[row["input_ids"] for row in selected], rid=ids,
                                       sampling_params=dict(temperature=0, max_new_tokens=args.output_len, ignore_eos=True),
                                       return_logprob=True, stream=False)
                        raw_path = Path(batch["result_path"])
                        raw = dict(status="submitted", case=case["id"], batch=batch["index"],
                                   documents=selected, payload=payload)
                        RUN.COMMON.write_manifest(raw_path, raw)
                        try:
                            outputs = RUN.COMMON.request_json(args.port, "generate", payload, timeout=args.benchmark_timeout)
                            raw.update(status="received", responses=outputs)
                            RUN.COMMON.write_manifest(raw_path, raw)
                            values = COMPARE.normalize_outputs(outputs, [case["input_len"]] * len(selected), args.output_len)
                            native_ids = [output["meta_info"].get("id") for output in outputs]
                            if native_ids != ids or response_ids.intersection(native_ids):
                                raise ValueError("Native response IDs do not uniquely match every submitted document")
                            response_ids.update(native_ids)
                            capacity = verify_named_capacity(RUN.wait_capacities(
                                group["trace_dir"], stage, args, group["variant"], group["ratio"],
                                request_ids=native_ids, require_idle=True,
                            ))
                            RUN.enforce_fixed_compute(fixed, capacity)
                            RUN.enforce_point_memory(point, capacity)
                            facts = forward_evidence(group["trace_dir"], native_ids, case["input_len"], args.output_len, enabled)
                            raw.update(status="passed", normalized_outputs=values, idle_capacity=capacity, forward_evidence=facts)
                            normalized.extend(values)
                            batch.update(status="passed", request_ids=native_ids, actual_submission_batch=len(selected),
                                         idle_capacity=capacity, forward_evidence=facts)
                        except Exception as error:
                            raw.update(status="failed", error=str(error), error_type=type(error).__name__)
                            batch.update(status="failed", error=str(error), error_type=type(error).__name__)
                            raise
                        finally:
                            RUN.COMMON.write_manifest(raw_path, raw)
                            RUN.COMMON.write_manifest(path, manifest)
                    if len(normalized) != args.num_prompts:
                        raise ValueError("Not every frozen document produced a complete output")
                    case.update(status="success", execution_status="success", normalized_outputs=normalized)
                    RUN.COMMON.write_manifest(path, manifest)
                group["status"] = "success"
        except Exception as error:
            group.update(status="failed", error=str(error), error_type=type(error).__name__, traceback=traceback.format_exc())
            for case in group["cases"]:
                if case["execution_status"] == "running":
                    case.update(status="failed", execution_status="failed", error=str(error))
                elif case["execution_status"] == "planned":
                    case.update(status="not_run_after_group_failure", execution_status="not_run_after_group_failure")
        finally:
            try:
                if process is not None:
                    RUN.COMMON.stop_server(process)
            except Exception as error:
                group.update(status="failed", cleanup_error=str(error))
            RUN.COMMON.write_manifest(path, manifest)
    compared = compare_cases(manifest, args.logprob_atol)
    return compared and all(group["status"] == "success" for group in manifest["groups"])


def main(argv=None):
    stage, args, control = parse_args(argv)
    if control.validate_results is not None:
        result = validate_results(control.validate_results)
        try:
            if result["status"] != "passed":
                raise ValueError(result.get("error", "Saved real-document validation failed"))
            manifest_path = control.validate_results
            if manifest_path.is_dir():
                manifest_path = manifest_path / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest["stage"] != stage:
                raise ValueError("Saved gate stage recipe differs from the current request")
            current = verify_target_model(stage, args, control.model_manifest)
            names = ("source_commit", "source", "model_manifest_sha256", "model_content_fingerprint",
                     "workload_manifest_sha256", "workload_tokenizer_files", "correctness_entrypoint_sha256")
            if any(manifest["identity"].get(name) != current.get(name) for name in names):
                raise ValueError("Saved gate source/model/workload identity differs from the current experiment")
            for name in ("model", "revision", "input_lens", "output_len", "concurrencies", "num_prompts", "repeats",
                         "max_total_tokens", "chunked_prefill_size", "prefill_max_requests", "mem_fraction_static",
                         "top_k", "device_buffer_size", "capacity_ratios", "logprob_atol"):
                if manifest["settings"].get(name) != getattr(args, name):
                    raise ValueError(f"Saved gate experiment setting differs from the current request: {name}")
            for group in manifest["groups"]:
                command = RUN.STAGE.server_command(stage, args, group["variant"], max(args.input_lens), group["ratio"], eager=group["eager"])
                if group["server_command"] != command:
                    raise ValueError("Saved gate server command differs from the current request")
        except Exception as error:
            result.update(status="failed", error=str(error), error_type=type(error).__name__)
        print(json.dumps(result, ensure_ascii=False))
        return int(result["status"] != "passed")
    rows = frozen_rows(args)
    groups, peak = make_plan(stage, args, rows)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "raw").mkdir()
    manifest = RUN.new_manifest(stage, args, groups, "real_document_correctness")
    manifest.update(
        schema_version=1,
        model_manifest=str(control.model_manifest.resolve()) if control.model_manifest else None,
        workload_snapshot=copy_frozen_workload(args),
        planned_peak_original_token_slots=peak,
        comparison_policy=dict(greedy="exact", logprob_atol=args.logprob_atol,
                               scope="same frozen document, concurrency, eager/Graph mode; same-path repeats and CPU-DDR/HBM pairs"),
    )
    path = args.output_dir / "manifest.json"
    RUN.COMMON.write_manifest(path, manifest)
    if args.execute:
        try:
            manifest["status"] = "success" if execute(stage, args, manifest, path, control) else "failed"
        except (Exception, KeyboardInterrupt) as error:
            manifest.update(status="failed", error=str(error), error_type=type(error).__name__, traceback=traceback.format_exc())
        finally:
            RUN.COMMON.write_manifest(path, manifest)
    print(path)
    return int(manifest["status"] == "failed")


if __name__ == "__main__":
    raise SystemExit(main())
