"""Summarize restored, pinned GigaChat4 target-model campaign evidence.

Usage: python benchmark/gigachat4/summarize_results.py --results-root RESULTS
RESULTS is campaign's results/baseline-001 directory, including its checkpoint
receipt. The tool does not load a model, launch CUDA, or alter source evidence.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
MODEL = "ai-sage/GigaChat4-37B-A4B"
REVISION = "af4aac63c24348e7bcfce5c3b8fd57824364fb65"
MODULES = {}


def shared(name):
    if name not in MODULES:
        spec = importlib.util.spec_from_file_location(
            f"gigachat_summary_{name}", HERE.parent / "mpu_stages" / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        MODULES[name] = module
    return MODULES[name]


def read(path):
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def evidence(path):
    path = Path(path)
    return {"path": str(path), "sha256": shared("checkpoint").sha(path)}


def command_value(command, flag):
    if not isinstance(command, list) or flag not in command:
        return None
    i = command.index(flag)
    return command[i + 1] if i + 1 < len(command) else None


def reject_dummy(record):
    """Inspect execution metadata, not arbitrary natural-language model output."""
    if not isinstance(record, dict):
        return
    if record.get("synthetic") is True or record.get("dummy") is True:
        raise ValueError("Synthetic/dummy evidence is not target-model evidence")
    if record.get("load_format") == "dummy":
        raise ValueError("Dummy model load is not target-model evidence")
    for key in ("command", "server_command"):
        if command_value(record.get(key), "--load-format") == "dummy":
            raise ValueError("Dummy model command is not target-model evidence")
    for key in ("stage", "settings", "runtime", "context"):
        if isinstance(record.get(key), dict):
            reject_dummy(record[key])
    if any("dummy" in str(record.get(key, "")).lower() for key in ("id", "model", "model_path")):
        raise ValueError("Dummy execution identity is not target-model evidence")


def target_manifest(manifest, kind):
    reject_dummy(manifest)
    stage, settings = manifest.get("stage", {}), manifest.get("settings", {})
    if (stage.get("family"), stage.get("default_model"), stage.get("default_revision")) != (
        "gigachat4", MODEL, REVISION
    ):
        raise ValueError("Manifest does not identify the pinned GigaChat4 target")
    if manifest.get("kind") != kind or settings.get("execute") is not True:
        raise ValueError("Manifest was not executed in the requested experiment scope")
    if any(stage.get(k, 1) != 1 for k in ("tp_size", "attn_dp_size", "ep_size")):
        raise ValueError("Summary requires the single-compute-GPU baseline")
    if not settings.get("model"):
        raise ValueError("Executed manifest has no model path")


def reroot(value, old_root, local_root):
    """Map container paths into the same restored evidence directory."""
    local_root = Path(local_root).resolve()
    normalized = str(value).replace("\\", "/")
    old = str(old_root).replace("\\", "/").rstrip("/")
    if old and normalized.startswith(old + "/"):
        relative = normalized[len(old) + 1 :]
    elif not PurePosixPath(normalized).is_absolute() and ":" not in normalized:
        relative = normalized
    else:
        raise ValueError(f"Evidence path is outside its original results root: {value}")
    parts = PurePosixPath(relative).parts
    if any(p in ("..", ".") for p in parts):
        raise ValueError("Evidence path traversal is not permitted")
    destination = local_root.joinpath(*parts).resolve()
    if not destination.is_relative_to(local_root):
        raise ValueError("Restored evidence escaped its results root")
    return destination


def checkpoint_status(root):
    path = root / "checkpoint-verified.json"
    if not path.is_file():
        return {"status": "missing"}
    try:
        report = read(path)
        reject_dummy(report)
        if (report.get("status"), report.get("repository"), report.get("revision")) != (
            "passed", MODEL, REVISION
        ):
            raise ValueError("Checkpoint verification did not pass for the fixed target")
        spec = importlib.util.spec_from_file_location("gigachat_summary_weights", HERE / "verify_checkpoint.py")
        reference = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(reference)
        files = {f["path"]: f for f in report.get("files", [])}
        expected_names = set(reference.WEIGHTS) | set(reference.METADATA)
        if set(files) != expected_names:
            raise ValueError("Checkpoint receipt does not contain the complete fixed file set")
        for name, (size, digest) in reference.WEIGHTS.items():
            if files[name].get("size") != size or files[name].get("sha256") != digest:
                raise ValueError(f"Fixed target shard differs: {name}")
        for name, digest in reference.METADATA.items():
            if files[name].get("sha256") != digest:
                raise ValueError(f"Fixed target metadata differs: {name}")
        return {"status": "passed", "evidence": evidence(path), "file_count": len(files)}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"status": "invalid", "reason": str(error), "path": str(path)}


def native_status(root, verified):
    path = root / "native-smoke" / "native-smoke.json"
    if not path.is_file():
        return {"status": "missing"}
    try:
        record = read(path)
        result = {"status": record.get("status", "unknown"), "evidence": evidence(path)}
        reject_dummy(record)
        if (record.get("model"), record.get("revision")) != (MODEL, REVISION):
            raise ValueError("Native smoke model identity differs")
        if result["status"] != "success":
            result["reason"] = record.get("error")
            return result
        if not verified:
            raise ValueError("Fixed checkpoint verification is missing or invalid")
        meta = record.get("response", {}).get("meta_info", {})
        if record.get("arithmetic_answer_correct") is not True or meta.get("completion_tokens", 0) <= 0:
            raise ValueError("Native smoke lacks a successful response/health check")
        prompt_tokens = record.get("actual_prompt_tokens")
        if type(prompt_tokens) is not int or prompt_tokens <= 0 or len(record.get("input_ids", [])) != prompt_tokens:
            raise ValueError("Native smoke lacks its actual prompt token count")
        if meta.get("prompt_tokens") != prompt_tokens:
            raise ValueError("Native smoke response prompt count differs")
        answers = re.findall(r"(?<!\d)-?\d+(?!\d)", record["response"].get("text", ""))
        if not answers or answers[-1] != "42":
            raise ValueError("Saved native arithmetic response did not answer 42")
        result.update(actual_prompt_tokens=record.get("actual_prompt_tokens"),
                      output_tokens=meta["completion_tokens"],
                      arithmetic_answer_correct=True, response_text=record["response"].get("text"))
        return result
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"status": "invalid", "reason": str(error), "path": str(path)}


def correctness_status(root, verified):
    pointer = root / "correctness-result.path"
    directory = root / "correctness"
    if pointer.is_file():
        name = PurePosixPath(pointer.read_text(encoding="utf-8").strip().replace("\\", "/")).name
        if not name.startswith("correctness") or name in (".", ".."):
            return {"status": "invalid", "reason": "Invalid correctness-result.path"}
        directory = root / name
    path = directory / "manifest.json"
    if not path.is_file():
        return {"status": "missing", "path": str(path), "groups": []}
    try:
        manifest = read(path)
        result = {"status": manifest.get("status", "unknown"), "evidence": evidence(path), "groups": []}
        target_manifest(manifest, "correctness")
        if not verified:
            raise ValueError("Fixed checkpoint verification is missing or invalid")
        settings = manifest["settings"]
        comparison = shared("comparison")
        reference = None
        variants = {"cpu", "hbm"} if settings.get("include_hbm") else {"cpu"}
        modes = {True} if settings.get("disable_cuda_graph") else {True, False}
        expected_scope = {(variant, eager) for variant in variants for eager in modes}
        actual_scope = [(g.get("variant"), g.get("eager")) for g in manifest.get("groups", [])]
        if manifest.get("status") == "success" and (len(actual_scope) != len(expected_scope) or set(actual_scope) != expected_scope):
            raise ValueError("Successful correctness manifest does not cover its requested storage/graph modes")
        for group in manifest.get("groups", []):
            item = {k: group.get(k) for k in ("id", "variant", "ratio", "eager", "status")}
            result["groups"].append(item)
            if group.get("status") != "success":
                item["reason"] = group.get("error")
                continue
            try:
                reject_dummy(group)
                if group.get("variant") not in ("cpu", "hbm"):
                    raise ValueError("Unexpected storage variant")
                if PurePosixPath(group["id"]).name != group["id"]:
                    raise ValueError("Invalid correctness group identity")
                if command_value(group.get("server_command"), "--model-path") != settings["model"]:
                    raise ValueError("Correctness group loaded a different model path")
                rounds = []
                item["round_evidence"] = []
                for index, lengths in enumerate(group["rounds"]):
                    raw_path = directory / f"{group['id']}-round{index}.json"
                    raw = read(raw_path)
                    reject_dummy(raw)
                    if [len(ids) for ids in raw["input_ids"]] != lengths:
                        raise ValueError("Correctness raw prompt lengths differ")
                    rounds.append(comparison.normalize_outputs(raw["responses"], lengths, settings["output_len"]))
                    item["round_evidence"].append(evidence(raw_path))
                if reference is None:
                    if group["variant"] != "cpu" or group.get("eager") is not True:
                        raise ValueError("Successful CPU eager reference is required first")
                    reference = rounds
                item["comparison_to_cpu_hisparse"] = comparison.compare(reference, rounds, settings["logprob_atol"])
                item["slot_reuse_comparison"] = comparison.compare([rounds[0]], [rounds[2]], settings["logprob_atol"])
                required = group.get("lifecycle_cases", [])
                if bool(group.get("lifecycle_required")) != bool(settings.get("lifecycle")):
                    raise ValueError("Correctness lifecycle scope differs from requested settings")
                receipts = [r for r in group.get("lifecycle_results", []) if r.get("status") == "passed"]
                item["lifecycle"] = {"status": "not_requested", "cases": []}
                if group.get("lifecycle_required"):
                    if set(required) != {"abort_prefill", "abort_decode", "retract_decode"}:
                        raise ValueError("Incomplete required lifecycle cases")
                    accepted = []
                    input_len, output_len = max(settings["input_lens"]), settings["output_len"]
                    baseline_path = directory / f"{group['id']}-lifecycle-baseline.json"
                    expected = comparison.normalize_outputs([read(baseline_path)], [input_len], output_len)
                    trace_dir = reroot(group["trace_dir"], settings["output_dir"], directory)
                    traces = shared("analyze").load_traces(trace_dir)
                    for case in required:
                        matches = [r for r in receipts if r.get("case") == case]
                        if len(matches) != 1:
                            raise ValueError(f"Missing unique successful lifecycle receipt: {case}")
                        receipt = matches[0]
                        reject_dummy(receipt)
                        receipt_path = directory / f"{group['id']}-lifecycle-{case}-{receipt['attempt']}.json"
                        if read(receipt_path) != receipt:
                            raise ValueError("Lifecycle manifest receipt differs from its saved evidence")
                        facts = shared("lifecycle").forward_facts(traces, receipt["request_id"], 1)
                        if facts != receipt["forward_facts"]:
                            raise ValueError("Lifecycle fault phase differs from raw trace")
                        shared("lifecycle").validate_fault(case, receipt["response"], facts, input_len, output_len)
                        recovered = comparison.normalize_outputs([receipt["recovery_response"]], [input_len], output_len)
                        recovery = comparison.compare([expected], [recovered], settings["logprob_atol"])
                        if recovery != receipt.get("recovery_comparison"):
                            raise ValueError("Lifecycle recovery summary differs from saved model outputs")
                        if case == "retract_decode":
                            resumed = comparison.normalize_outputs([receipt["response"]], [input_len], output_len)
                            if comparison.compare([expected], [resumed], settings["logprob_atol"]) != receipt.get("resumed_comparison"):
                                raise ValueError("Lifecycle resumed output comparison differs")
                        if not receipt.get("idle_capacity") or any(c.get("used_slots") != 0 or c.get("reserved_slots") != 0
                                                                  for c in receipt["idle_capacity"]):
                            raise ValueError("Lifecycle recovery did not release all slots")
                        accepted.append({"case": case, "status": "passed", "request_id": receipt.get("request_id"),
                                         "recovery_comparison": recovery, "evidence": evidence(receipt_path)})
                    item["lifecycle"] = {"status": "passed", "cases": accepted}
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                item.update(status="invalid_evidence", reason=str(error))
        if result["status"] == "success" and (not result["groups"] or any(g["status"] != "success" for g in result["groups"])):
            result["status"] = "invalid_evidence"
        return result
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"status": "invalid", "reason": str(error), "path": str(path), "groups": []}


def retained_memory(capacities):
    rows = []
    for capacity in capacities or []:
        shapes = capacity.get("retained_gpu_pool_shapes", {})
        allocations = {}
        for name, description in shapes.items():
            number = description.get("storage_bytes")
            if type(number) is not int or number < 0:
                raise ValueError("Invalid named retained storage bytes")
            key = description["allocation_group"]
            entry = allocations.setdefault(key, {"bytes": number, "owners": set()})
            if entry["bytes"] != number:
                raise ValueError("Aliased retained allocation sizes differ")
            entry["owners"].add(".".join(name.split("[", 1)[0].split(".")[:2]))
        components = Counter()
        for entry in allocations.values():
            owner = next(iter(entry["owners"])) if len(entry["owners"]) == 1 else "shared_components"
            components[owner] += entry["bytes"]
        amount = sum(components.values())
        if shapes and amount != capacity.get("retained_gpu_pool_bytes"):
            raise ValueError("Named retained allocations disagree with total bytes")
        rows.append({"rank": capacity.get("tp_rank"), "status": "measured_named_pools" if shapes else "capacity_only",
                     "compute_kv_bytes": capacity.get("compute_kv_bytes"),
                     "compute_kv_scope": capacity.get("scope", "main KV physical pool"),
                     "backing_kv_bytes": capacity.get("backing_kv_bytes"),
                     "physical_compute_slots": capacity.get("physical_compute_slots"),
                     "backing_slots": capacity.get("backing_slots"),
                     "named_retained_pool_bytes": amount if shapes else None,
                     "named_retained_component_bytes": dict(components),
                     "gpu_memory_ledger": capacity.get("gpu_memory_ledger"),
                     "named_pool_shapes": shapes})
    return rows


def memory_snapshots(trace_dir):
    rows, errors = [], []
    for path in sorted(trace_dir.glob("memory-*.jsonl")):
        try:
            for record in shared("analyze").read_jsonl(path):
                if record.get("type") != "memory_snapshot":
                    continue
                reject_dummy(record)
                shared("memory_contract").validate_snapshot(record)
                context = record["context"]
                if context.get("model_revision") != REVISION:
                    raise ValueError("Memory snapshot target revision differs or is missing")
                rows.append({"evidence_path": str(path), "snapshot_id": context["snapshot_id"],
                             "phase": context["phase"], "actual_batch": context.get("actual_batch"),
                             "named_storage_bytes": record.get("named_storage_bytes"),
                             "named_component_bytes": record.get("exclusive_component_bytes"),
                             "allocator": record.get("allocator"), "graph_pools": record.get("graph_pools"),
                             "nvml": {k: v for k, v in record.get("nvml", {}).items() if k != "samples"},
                             "workspace": record.get("allocator_history_transients")})
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append({"path": str(path), "reason": str(error)})
    return {"status": "measured" if rows else "invalid" if errors else "missing", "snapshots": rows, "errors": errors}


def performance_status(root, verified):
    directory, path = root / "performance", root / "performance" / "manifest.json"
    if not path.is_file():
        return {"status": "missing", "rows": [], "samples": [], "blocks": []}
    try:
        manifest = read(path)
        result = {"status": manifest.get("status", "unknown"), "evidence": evidence(path),
                  "rows": [], "samples": [], "blocks": [], "workload": manifest.get("workload"),
                  "runtime": manifest.get("runtime"), "source_summary": manifest.get("summary")}
        target_manifest(manifest, "benchmark")
        if not verified:
            raise ValueError("Fixed checkpoint verification is missing or invalid")
        settings = manifest["settings"]
        old_root = settings["output_dir"]
        identity = manifest.get("paired_execution", {}).get("identity")
        if not isinstance(identity, dict) or any(
            not isinstance(identity.get(k), str) or len(identity[k]) != 64
            or any(c not in "0123456789abcdef" for c in identity[k])
            for k in ("model_content_fingerprint", "model_manifest_sha256")
        ):
            raise ValueError("Performance lacks its verified target-model execution identity")
        result["execution_identity"] = identity
        verified_cases, group_records = {}, {}
        planned_cases = {}
        for group in manifest.get("groups", []):
            for case in group.get("cases", []):
                if case.get("id") in planned_cases:
                    raise ValueError("Duplicate planned sample ID")
                planned_cases[case.get("id")] = (group, case)
        for block in manifest.get("paired_execution", {}).get("blocks", []):
            block_result = {"id": block.get("id"), "status": block.get("status")}
            result["blocks"].append(block_result)
            if block.get("status") != "success":
                continue
            try:
                attempts = block["attempts"]
                if PurePosixPath(block["id"]).name != block["id"] or block["id"] in (".", ".."):
                    raise ValueError("Invalid paired block directory identity")
                block_dir = directory / "blocks" / block["id"] / f"attempt-{len(attempts):04d}"
                shared("checkpoint").verify(block_dir, attempts[-1]["receipt"])
                report = read(block_dir / "block.json")
                groups = report.get("groups", [])
                if report.get("status") != "success" or {g.get("variant") for g in groups} != {"cpu", "hbm"}:
                    raise ValueError("Completed paired block must contain both CPU and HBM")
                local_cases = []
                for group in groups:
                    reject_dummy(group)
                    if group.get("status") != "success" or group["input_len"] != block["input_len"]:
                        raise ValueError("Failed or changed group in successful paired block")
                    if command_value(group.get("server_command"), "--model-path") != settings["model"]:
                        raise ValueError("Group loaded a different model path")
                    trace_dir = reroot(group["trace_dir"], old_root, directory)
                    traces = shared("analyze").load_traces(trace_dir)
                    memory = retained_memory(group.get("capacity"))
                    snapshots = memory_snapshots(trace_dir)
                    for case in group["cases"]:
                        reject_dummy(case)
                        if case.get("status") != "success" or case["repeat"] != block["repeat"]:
                            raise ValueError("Incomplete case in successful paired block")
                        planned_group, planned = planned_cases.get(case["id"], ({}, {}))
                        if any(group.get(k) != planned_group.get(k) for k in ("id", "variant", "ratio", "input_len")) or any(
                            case.get(k) != planned.get(k) for k in ("id", "repeat", "concurrency")
                        ):
                            raise ValueError("Successful case differs from the campaign's fixed sample plan")
                        raw_path = reroot(case["result_path"], old_root, directory)
                        raw = shared("analyze").read_jsonl(raw_path)
                        if len(raw) != 1:
                            raise ValueError("Expected one native benchmark record")
                        reject_dummy(raw[0])
                        shared("common").check_result(raw[0], settings["num_prompts"], group["input_len"], settings["output_len"])
                        analysis = shared("analyze").analyze(raw[0], traces)
                        if analysis != case.get("analysis"):
                            raise ValueError("Saved timing summary differs from raw benchmark/trace")
                        steady = shared("steady_decode").analyze(raw[0], traces)
                        if steady != case.get("steady_decode"):
                            raise ValueError("Saved actual-batch summary differs from raw trace")
                        sample = {"id": case["id"], "variant": group["variant"], "ratio": group.get("ratio"),
                                  "input_len": group["input_len"], "client_concurrency": case["concurrency"],
                                  "repeat": case["repeat"], "status": "verified", "analysis": analysis,
                                  "steady_decode": steady, "memory": memory, "memory_snapshots": snapshots,
                                  "benchmark_evidence": evidence(raw_path), "trace_dir": str(trace_dir)}
                        local_cases.append((group, case, sample))
                ids = [case["id"] for group, case, sample in local_cases]
                if len(ids) != len(set(ids)) or any(cid in verified_cases for cid in ids):
                    raise ValueError("Duplicate successful sample ID")
                for group, case, sample in local_cases:
                    verified_cases[case["id"]] = case
                    group_records[group["id"]] = group
                    result["samples"].append(sample)
                block_result["status"] = "verified"
            except (OSError, ValueError, KeyError, TypeError, IndexError) as error:
                block_result.update(status="invalid_evidence", reason=str(error))
        valid_groups = []
        planned_counts = {}
        for original in manifest.get("groups", []):
            group = copy.deepcopy(group_records.get(original["id"], original))
            group["cases"] = [verified_cases[c["id"]] for c in original["cases"] if c["id"] in verified_cases]
            for concurrency in {c["concurrency"] for c in original["cases"]}:
                planned_counts[original["id"], concurrency] = sum(c["concurrency"] == concurrency for c in original["cases"])
            if group["cases"]:
                valid_groups.append(group)
        summary = shared("run").summarize(valid_groups, settings.get("plateau_threshold", 0.05))
        by_key = {(g["variant"], g["input_len"], g.get("ratio")): g for g in valid_groups}
        for row in summary["rows"]:
            group = by_key[row["variant"], row["input_len"], row["ratio"]]
            samples = [s for s in result["samples"] if s["variant"] == row["variant"] and s["input_len"] == row["input_len"]
                       and s["ratio"] == row["ratio"] and s["client_concurrency"] == row["concurrency"]]
            row["planned_repeats"] = planned_counts[group["id"], row["concurrency"]]
            row["status"] = "complete" if row["successful_repeats"] == row["planned_repeats"] else "partial"
            row["repeat_ids"] = sorted(s["repeat"] for s in samples)
            distribution = Counter()
            for sample in samples:
                distribution.update(sample["steady_decode"]["actual_decode_batch_distribution"])
            row["actual_decode_batch_distribution"] = dict(distribution)
            row["memory"] = samples[0]["memory"]
            row["decode_estimate_method"] = samples[0]["analysis"]["decode_only_estimate"]["method"]
            row["stable_windows"] = [dict(w, repeat=s["repeat"]) for s in samples for w in s["steady_decode"]["windows"]]
            result["rows"].append(row)
        result["verified_sample_count"] = len(result["samples"])
        if result["status"] == "success" and (not result["rows"] or any(b["status"] != "verified" for b in result["blocks"])
                                               or any(r["status"] != "complete" for r in result["rows"])):
            result["status"] = "invalid_evidence"
        return result
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"status": "invalid", "reason": str(error), "path": str(path), "rows": [], "samples": [], "blocks": []}


def real_workload_status(root):
    pointer = root / "real-workload-correctness-result.path"
    directory = root / "real-workload-correctness"
    required = pointer.exists() or directory.exists()
    try:
        if pointer.exists():
            name = pointer.read_text(encoding="utf-8").strip().replace("\\", "/").rsplit("/", 1)[-1]
            if not name.startswith("real-workload-correctness") or name in (".", ".."):
                raise ValueError("Invalid real-workload-correctness-result.path")
            directory = root / name
        path = directory / "manifest.json"
        if not path.exists():
            return {"status": "missing" if required else "not_recorded", "required": required}
        manifest = read(path)
        target_manifest(manifest, "real_document_correctness")
        spec = importlib.util.spec_from_file_location(
            "gigachat_real_correctness_audit", HERE / "real_workload_correctness.py"
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        verified = module.validate_results(path)
        if manifest["identity"]["model_manifest_sha256"] != shared("checkpoint").sha(root / "model-snapshot.json"):
            raise ValueError("Real-document gate and campaign model snapshot differ")
        performance_path = root / "performance" / "manifest.json"
        if performance_path.exists():
            performance_manifest = read(performance_path)
            if manifest["identity"]["source_commit"] != performance_manifest["runtime"]["git_commit"]:
                raise ValueError("Real-document gate and performance source commits differ")
        return {"status": "success" if manifest["status"] == "success" and verified["status"] == "passed" else "failed",
                "required": required, "evidence": evidence(path), "verification": verified}
    except (OSError, ValueError, KeyError, TypeError) as error:
        return {"status": "invalid", "required": required, "reason": str(error)}


def summarize(root):
    root = Path(root).resolve()
    checkpoint = checkpoint_status(root)
    verified = checkpoint["status"] == "passed"
    report = {"schema_version": 1, "kind": "gigachat4_target_campaign_summary", "model": MODEL,
              "revision": REVISION, "results_root": str(root), "generated_utc": datetime.now(timezone.utc).isoformat(),
              "checkpoint": checkpoint, "native_smoke": native_status(root, verified),
              "correctness": correctness_status(root, verified), "performance": performance_status(root, verified),
              "real_workload_correctness": real_workload_status(root),
              "units": {"latency": "ms", "throughput": "output tokens/s", "cuda_time": "s", "memory": "bytes"}}
    statuses = [report[k]["status"] for k in ("native_smoke", "correctness", "performance")]
    if report["real_workload_correctness"]["required"]:
        statuses.append(report["real_workload_correctness"]["status"])
    report["status"] = "complete" if verified and all(s == "success" for s in statuses) else "awaiting_results" if set(statuses) == {"missing"} else "partial"
    report["comparisons"] = []
    lookup = {(r["variant"], r["input_len"], r["concurrency"]): r for r in report["performance"]["rows"]}
    for (variant, length, concurrency), cpu in lookup.items():
        if variant != "cpu" or ("hbm", length, concurrency) not in lookup:
            continue
        hbm = lookup["hbm", length, concurrency]
        if cpu["repeat_ids"] != hbm["repeat_ids"] or cpu["decode_estimate_method"] != hbm["decode_estimate_method"]:
            continue
        pair = {"input_len": length, "client_concurrency": concurrency, "repeat_ids": cpu["repeat_ids"],
                "status": "complete" if cpu["status"] == hbm["status"] == "complete" else "partial"}
        for field, name in (("median_mean_ttft_ms", "ttft_reduction_fraction"), ("median_mean_tpot_ms", "tpot_reduction_fraction")):
            pair[name] = 1 - cpu[field] / hbm[field]
        for field, name in (("median_output_throughput_tokens_per_second", "output_throughput_gain_fraction"),
                            ("median_decode_estimate", "decode_estimate_gain_fraction")):
            pair[name] = cpu[field] / hbm[field] - 1
        report["comparisons"].append(pair)
    return report


def number(value):
    return "—" if value is None else f"{value:,.3f}"


def markdown(report):
    lines = ["# GigaChat4-37B-A4B 单卡 H800 HiSparse 基线", "", f"模型版本：`{report['revision']}`。", "",
             "| 阶段 | 状态 |", "| --- | --- |",
             *[f"| {label} | {report[key]['status']} |" for label, key in (("权重校验", "checkpoint"), ("原生 HBM 健康检查", "native_smoke"),
                                                                        ("正确性与生命周期", "correctness"), ("真实文档输出复验", "real_workload_correctness"),
                                                                        ("CPU DDR / HBM 性能对照", "performance"))],
             "", "## 正确性与生命周期", "", "| 路径 | 模式 | 状态 | Token 一致 | 最大 logprob 误差 | 槽位复用 | 生命周期 |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for group in report["correctness"].get("groups", []):
        comparison = group.get("comparison_to_cpu_hisparse", {})
        lines.append(f"| {group.get('variant')} | {'Eager' if group.get('eager') else 'Graph'} | {group['status']} | "
                     f"{comparison.get('exact_greedy_token_match', '—')} | {number(comparison.get('max_abs_logprob_error'))} | "
                     f"{group.get('slot_reuse_comparison', {}).get('exact_greedy_token_match', '—')} | {group.get('lifecycle', {}).get('status', '—')} |")
    lines += ["", "## 请求性能", "", "下表采用成功配对轮次的中位数；TTFT 与 TPOT 是每轮客户端请求均值。", "",
              "| 输入 tokens | 客户端并发 | 路径 | 完成轮次 | TTFT (ms) | TPOT (ms) | 输出吞吐 (tokens/s) | Decode 估算 (tokens/s) | 实际 decode batch：forward 次数 |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in report["performance"]["rows"]:
        batches = ", ".join(f"{k}: {v}" for k, v in sorted(row["actual_decode_batch_distribution"].items(), key=lambda x: int(x[0])))
        lines.append(f"| {row['input_len']} | {row['concurrency']} | {row['variant']} | {row['successful_repeats']}/{row['planned_repeats']} | "
                     f"{number(row.get('median_mean_ttft_ms'))} | {number(row.get('median_mean_tpot_ms'))} | "
                     f"{number(row.get('median_output_throughput_tokens_per_second'))} | {number(row.get('median_decode_estimate'))} | {batches or '—'} |")
    lines += ["", "Decode 估算使用实测 wall time 减去 prefill CUDA batch 时间，decode token 数扣除每个请求的首 token。", "",
              "## 稳定 Decode 窗口", "", "| 输入 tokens | 客户端并发 | 路径 | 实际 batch | 区间数 | CUDA forward / step (ms) | Scheduler 吞吐 (tokens/s) |",
              "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in report["performance"]["rows"]:
        windows = defaultdict(list)
        for window in row["stable_windows"]:
            windows[window["actual_batch_size"]].append(window)
        for batch, items in sorted(windows.items()):
            steps = sum(w["measured_launch_intervals"] for w in items)
            duration = sum(w["scheduler_launch_span_seconds"] for w in items)
            cuda = sum(w["cuda_forward_seconds_over_same_intervals"] for w in items)
            tokens = sum(w["decode_tokens_over_launch_intervals"] for w in items)
            lines.append(f"| {row['input_len']} | {row['concurrency']} | {row['variant']} | {batch} | {len(items)} | {number(cuda / steps * 1000)} | {number(tokens / duration)} |")
    lines += ["", "## 具名显存与后备存储", "", "| 输入 tokens | 路径 | Rank | 分配对象 | MiB |", "| --- | --- | --- | --- | --- |"]
    seen = set()
    for row in report["performance"]["rows"]:
        for rank in row["memory"]:
            key = row["variant"], row["input_len"], rank["rank"]
            if key in seen:
                continue
            seen.add(key)
            values = {"Compute KV pool": rank["compute_kv_bytes"], "CPU DDR backing KV": rank["backing_kv_bytes"],
                      **rank["named_retained_component_bytes"]}
            for name, amount in values.items():
                lines.append(f"| {row['input_len']} | {row['variant']} | {rank['rank']} | {name} | {number(amount / 1024**2) if amount is not None else '—'} |")
    lines += ["", "具名对象按 storage 去重；Compute KV pool 与具名 hot KV 为同一池时分别展示，不相加。", "",
              "## Memory 阶段采样", "", "| 路径 | 输入 tokens | 阶段 | 实际 batch | Named (MiB) | Allocated (MiB) | Reserved (MiB) | NVML peak (MiB) |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    memory_seen = set()
    for sample in report["performance"]["samples"]:
        for snapshot in sample["memory_snapshots"]["snapshots"]:
            key = snapshot["evidence_path"], snapshot["snapshot_id"]
            if key in memory_seen:
                continue
            memory_seen.add(key)
            allocated = (snapshot.get("allocator") or {}).get("allocated_bytes")
            reserved = (snapshot.get("allocator") or {}).get("reserved_bytes")
            nvml = snapshot["nvml"].get("sampled_used_peak_bytes")
            values = [number(v / 1024**2) if v is not None else "—" for v in (snapshot["named_storage_bytes"], allocated, reserved, nvml)]
            lines.append(f"| {sample['variant']} | {sample['input_len']} | {snapshot['phase']} | {snapshot['actual_batch']} | " + " | ".join(values) + " |")
    if not memory_seen:
        state = "invalid" if any(s["memory_snapshots"]["errors"] for s in report["performance"]["samples"]) else "missing"
        lines += ["", f"阶段采样状态：{state}。具名池与容量记录见上表。"]
    lines += ["", "## CPU DDR 相对 HBM", "", "| 输入 tokens | 客户端并发 | TTFT 降低 | TPOT 降低 | 输出吞吐变化 | Decode 估算变化 |", "| --- | --- | --- | --- | --- | --- |"]
    for pair in report["comparisons"]:
        values = [f"{pair[k] * 100:+.2f}%" for k in ("ttft_reduction_fraction", "tpot_reduction_fraction", "output_throughput_gain_fraction", "decode_estimate_gain_fraction")]
        lines.append(f"| {pair['input_len']} | {pair['client_concurrency']} | " + " | ".join(values) + " |")
    lines += ["", f"原始证据目录：`{report['results_root']}`。JSON 中保留阶段状态、校验值、逐轮指标、trace 与显存记录。", ""]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    report = summarize(args.results_root)
    output = args.output_dir or args.results_root
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (output / "summary.md").write_text(markdown(report), encoding="utf-8")
    print(json.dumps({"status": report["status"], "summary_json": str(output / "summary.json"), "summary_markdown": str(output / "summary.md")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
