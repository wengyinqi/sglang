"""Match verified CPU/HBM decode intervals by frozen request and decode ordinal.

This is an offline consumer of the existing campaign evidence. It does not launch
a server or add GPU experiments. The CPU and HBM schedulers assign different
request IDs; the frozen input order recovers the identity shared by both runs.
"""

import argparse
import hashlib
import importlib.util
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("gigachat_window_summary", HERE / "summarize_results.py")
SUM = importlib.util.module_from_spec(spec)
spec.loader.exec_module(SUM)
MIN_RECORDS = 16
EDGE_TRIM = 4


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def request_mapping(raw, rows, input_len):
    """Raw outputs preserve the task/input order, rather than completion order."""
    SUM.reject_dummy(raw)
    ids = raw.get("request_ids", [])
    if not ids or len(ids) > len(rows) or len(set(ids)) != len(ids):
        raise ValueError("Request IDs must be nonempty, unique and covered by frozen rows")
    if any(not isinstance(rid, str) or not rid for rid in ids):
        raise ValueError("Malformed native request ID")
    if raw.get("input_lens") != [input_len] * len(ids):
        raise ValueError("Native input lengths differ from the selected frozen bucket")
    texts = raw.get("generated_texts")
    if not isinstance(texts, list) or len(texts) != len(ids) or any(not isinstance(t, str) for t in texts):
        raise ValueError("Native outputs must retain every generated text")
    mapping, seen = {}, set()
    for ordinal, (rid, row, text) in enumerate(zip(ids, rows, texts)):
        tokens, source = row.get("input_ids"), row.get("source_id")
        if not isinstance(source, str) or not source or source in seen:
            raise ValueError("Frozen source IDs must be distinct and nonempty")
        if not isinstance(tokens, list) or len(tokens) != input_len or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("Malformed frozen input tokens")
        digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode("ascii")).hexdigest()
        if digest != row.get("input_sha256"):
            raise ValueError("Frozen row token SHA256 changed")
        seen.add(source)
        mapping[rid] = {"ordinal": ordinal, "source_id": source, "input_sha256": digest,
                        "generated_text": text, "generated_text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()}
    return mapping


def signature(record, mapping, ordinals):
    return tuple(sorted((mapping[rid]["ordinal"], mapping[rid]["source_id"],
                         mapping[rid]["input_sha256"], ordinals[rid]) for rid in record["request_ids"]))


def interval_index(records, mapping, windows):
    """Count decode ordinals before trimming; retain both interval boundaries."""
    ordinals, snapshots = Counter(), {}
    for record in records:
        if record["forward_mode"] == "decode":
            ordinals.update(record["request_ids"])
            snapshots[record["sequence"]] = signature(record, mapping, ordinals)
    intervals = {}
    for window in windows:
        first, right = window["first_sequence"], window["right_boundary_sequence"]
        selected = [r for r in records if first <= r["sequence"] <= right]
        if len(selected) != window["forward_records"] or len(selected) < MIN_RECORDS:
            raise ValueError("Stable window has changed or lacks enough forward records")
        for a, b in zip(selected, selected[1:]):
            if b["sequence"] != a["sequence"] + 1 or a["forward_mode"] != "decode" or b["forward_mode"] != "decode":
                raise ValueError("Stable interval is interrupted by another forward")
            if set(a["request_ids"]) != set(b["request_ids"]):
                raise ValueError("Stable interval request membership changed")
            left_key, right_key = snapshots[a["sequence"]], snapshots[b["sequence"]]
            if tuple((*x[:3], x[3] + 1) for x in left_key) != right_key:
                raise ValueError("Stable interval decode ordinals are not consecutive")
            seconds = (b["launch_monotonic_ns"] - a["launch_monotonic_ns"]) / 1e9
            if seconds <= 0 or a["cuda_seconds"] <= 0:
                raise ValueError("Stable interval must have positive timing")
            if left_key in intervals:
                raise ValueError("Overlapping stable windows duplicate a decode interval")
            intervals[left_key] = {"first_sequence": a["sequence"], "right_sequence": b["sequence"],
                                   "right_signature": right_key, "scheduler_seconds": seconds,
                                   "cuda_seconds": a["cuda_seconds"], "actual_batch": len(left_key)}
    return intervals


def paired_segments(cpu, hbm, min_records=MIN_RECORDS):
    if type(min_records) is not int or min_records < 2:
        raise ValueError("Paired segments require at least two forward boundaries")
    common = sorted(cpu.keys() & hbm.keys(), key=lambda key: cpu[key]["first_sequence"])
    runs, run = [], []
    for key in common:
        if run:
            previous = run[-1]
            continuous = all(side[previous]["right_sequence"] == side[key]["first_sequence"]
                             and side[previous]["right_signature"] == key for side in (cpu, hbm))
            if not continuous:
                runs.append(run)
                run = []
        if cpu[key]["right_signature"] != hbm[key]["right_signature"]:
            raise ValueError("Matched interval right boundaries disagree")
        run.append(key)
    if run:
        runs.append(run)
    return [run for run in runs if len(run) + 1 >= min_records]


def segment_metrics(keys, side):
    seconds = sum(side[key]["scheduler_seconds"] for key in keys)
    cuda = sum(side[key]["cuda_seconds"] for key in keys)
    count, batch = len(keys), len(keys[0])
    return {"measured_launch_intervals": count, "forward_boundaries": count + 1,
            "first_sequence": side[keys[0]]["first_sequence"], "right_boundary_sequence": side[keys[-1]]["right_sequence"],
            "scheduler_seconds": seconds, "cuda_forward_seconds": cuda,
            "cuda_forward_ms_per_interval": cuda / count * 1000,
            "scheduler_gap_ms_per_interval": seconds / count * 1000,
            "decode_tokens": batch * count, "scheduler_tokens_per_second": batch * count / seconds}


def compare_pair(cpu, hbm):
    if cpu["key"] != hbm["key"]:
        raise ValueError("CPU/HBM length, client concurrency and repeat must agree")
    by_ordinal = [{item["ordinal"]: item for item in sample["mapping"].values()} for sample in (cpu, hbm)]
    if by_ordinal[0].keys() != by_ordinal[1].keys():
        raise ValueError("CPU/HBM frozen request counts differ")
    text_rows = []
    for ordinal in sorted(by_ordinal[0]):
        a, b = by_ordinal[0][ordinal], by_ordinal[1][ordinal]
        if any(a[k] != b[k] for k in ("source_id", "input_sha256")):
            raise ValueError("CPU/HBM frozen request identity differs")
        text_rows.append({"ordinal": ordinal, "source_id": a["source_id"], "input_sha256": a["input_sha256"],
                          "generated_texts_equal": a["generated_text"] == b["generated_text"],
                          "cpu_text_sha256": a["generated_text_sha256"], "hbm_text_sha256": b["generated_text_sha256"]})
    runs = paired_segments(cpu["intervals"], hbm["intervals"])
    windows = []
    for keys in runs:
        members = [item[0] for item in keys[0]]
        a, b = segment_metrics(keys, cpu["intervals"]), segment_metrics(keys, hbm["intervals"])
        windows.append({"actual_batch": len(members), "requests": [text_rows[i] for i in members],
                        "left_decode_ordinals": {str(item[0]): item[3] for item in keys[0]},
                        "right_decode_ordinals": {str(item[0]): item[3] + 1 for item in keys[-1]},
                        "request_texts_equal": all(text_rows[i]["generated_texts_equal"] for i in members),
                        "cpu": a, "hbm": b,
                        "cpu_cuda_change_vs_hbm_fraction": a["cuda_forward_seconds"] / b["cuda_forward_seconds"] - 1,
                        "cpu_scheduler_throughput_change_vs_hbm_fraction": a["scheduler_tokens_per_second"] / b["scheduler_tokens_per_second"] - 1})
    return {"input_len": cpu["key"][0], "client_concurrency": cpu["key"][1], "repeat": cpu["key"][2],
            "status": "matched" if windows else "no_common_windows", "requests": text_rows,
            "all_generated_texts_equal": all(row["generated_texts_equal"] for row in text_rows),
            "common_candidate_intervals": len(cpu["intervals"].keys() & hbm["intervals"].keys()),
            "windows": windows, "cpu_evidence": cpu["evidence"], "hbm_evidence": hbm["evidence"]}


def validate_snapshot(root, identity):
    path = root / "model-snapshot.json"
    snapshot = read(path)
    SUM.reject_dummy(snapshot)
    if (snapshot.get("family"), snapshot.get("model_id"), snapshot.get("revision")) != ("gigachat4", SUM.MODEL, SUM.REVISION):
        raise ValueError("Model snapshot differs from the fixed GigaChat4 target")
    if snapshot.get("status") != "full-content-fingerprint" or snapshot.get("full_checksum") is not True or snapshot.get("upstream_identity_verified") is not True:
        raise ValueError("Model snapshot lacks full trusted target checksums")
    fingerprint = SUM.shared("model_snapshot").fingerprint(snapshot["files"])
    if fingerprint != snapshot.get("content_fingerprint_sha256") or fingerprint != identity.get("model_content_fingerprint") or sha(path) != identity.get("model_manifest_sha256"):
        raise ValueError("Performance model identity differs from the restored snapshot")
    reference = read(HERE / "model-reference.json")
    for name, record in reference["files"].items():
        if any(snapshot["files"].get(name, {}).get(k) != record[k] for k in ("size", "sha256")):
            raise ValueError(f"Model snapshot changed fixed target file: {name}")
    return {"path": str(path), "sha256": sha(path), "content_fingerprint_sha256": fingerprint}


def sample_commands(root, manifest):
    commands = {}
    for block in manifest["paired_execution"]["blocks"]:
        if block["status"] != "success":
            continue
        directory = root / "performance" / "blocks" / block["id"] / f"attempt-{len(block['attempts']):04d}"
        SUM.shared("checkpoint").verify(directory, block["attempts"][-1]["receipt"])
        for group in read(directory / "block.json")["groups"]:
            for case in group["cases"]:
                if case["id"] in commands:
                    raise ValueError("Duplicate native sample command")
                commands[case["id"]] = case["command"]
    return commands


def validate_command(command, item, count, input_len, concurrency, output_len):
    expected = {"--dataset-name": "frozen-ids", "--frozen-ids-sha256": item["sha256"],
                "--num-prompts": str(count), "--random-input-len": str(input_len), "--request-rate": "inf",
                "--max-concurrency": str(concurrency), "--random-output-len": str(output_len)}
    for flag, value in expected.items():
        if command.count(flag) != 1 or SUM.command_value(command, flag) != value:
            raise ValueError(f"Native benchmark command changed {flag}")
    if "--tokenize-prompt" not in command or "--output-details" not in command:
        raise ValueError("Native run did not send frozen token IDs and retain native details")
    if Path(SUM.command_value(command, "--dataset-path") or "").name != item["path"]:
        raise ValueError("Native benchmark selected another frozen input bucket")


def match(root, workload_path):
    root, workload_path = Path(root).resolve(), Path(workload_path).resolve()
    campaign = SUM.summarize(root)
    performance = campaign["performance"]
    if campaign["checkpoint"]["status"] != "passed" or performance["status"] in ("missing", "invalid", "invalid_evidence"):
        raise ValueError("Matching requires a fixed target checkpoint and verified performance receipts")
    identity = performance["execution_identity"]
    snapshot = validate_snapshot(root, identity)
    workload = SUM.shared("workload").load_manifest(workload_path)
    if workload != performance.get("workload"):
        raise ValueError("Restored frozen workload differs from the executed performance snapshot")
    model_files = read(root / "model-snapshot.json")["files"]
    for name, expected in workload["tokenizer_files"].items():
        if model_files.get(name, {}).get("sha256") != expected:
            raise ValueError("Frozen workload tokenizer differs from the target snapshot")
    manifest = read(root / "performance" / "manifest.json")
    if manifest.get("runtime", {}).get("git_commit") != identity.get("source_commit"):
        raise ValueError("Performance source commit differs from its execution identity")
    commands = sample_commands(root, manifest)
    samples, bucket_evidence = {}, {}
    for sample in performance["samples"]:
        length = sample["input_len"]
        item = workload["files"][str(length)]
        bucket = workload_path.parent / item["path"]
        payload = read(bucket)
        if (payload.get("schema_version"), payload.get("kind"), payload.get("input_len")) != (1, "mpu_frozen_token_ids", length) or len(payload.get("rows", [])) != item["num_requests"]:
            raise ValueError("Frozen length bucket row count/length changed")
        if payload.get("vocabulary_size") != workload["vocabulary_size"] or payload.get("tokenizer_files") != workload["tokenizer_files"]:
            raise ValueError("Frozen length bucket tokenizer identity changed")
        rows = payload["rows"]
        raw = SUM.shared("analyze").read_jsonl(sample["benchmark_evidence"]["path"])[0]
        count = len(raw["request_ids"])
        validate_command(commands[sample["id"]], item, count, length, sample["client_concurrency"], manifest["settings"]["output_len"])
        mapping = request_mapping(raw, rows, length)
        traces = SUM.shared("analyze").load_traces(sample["trace_dir"])
        for trace in traces:
            for record in trace:
                SUM.reject_dummy(record)
        steady = SUM.shared("steady_decode").analyze(raw, traces, min_steps=MIN_RECORDS, edge_trim_steps=EDGE_TRIM)
        selected = [SUM.shared("analyze")._selected(t, set(mapping)) for t in traces]
        selected = [records for records in selected if records]
        if len(selected) != 1:
            raise ValueError("Native sample must have one selected scheduler trace")
        key = (length, sample["client_concurrency"], sample["repeat"])
        sample_key = (*key, sample["variant"])
        if sample_key in samples:
            raise ValueError("Duplicate successful length/concurrency/repeat/storage sample")
        samples[sample_key] = {"key": key, "mapping": mapping, "intervals": interval_index(selected[0], mapping, steady["windows"]),
                               "evidence": {"benchmark": sample["benchmark_evidence"], "traces": [SUM.evidence(p) for p in sorted(Path(sample["trace_dir"]).glob("forward-*.jsonl"))]}}
        bucket_evidence[str(length)] = {"path": str(bucket), "sha256": sha(bucket)}
    pairs, missing = [], []
    for key in sorted({k[:3] for k in samples}):
        if all((*key, variant) in samples for variant in ("cpu", "hbm")):
            pairs.append(compare_pair(samples[(*key, "cpu")], samples[(*key, "hbm")]))
        else:
            missing.append({"input_len": key[0], "client_concurrency": key[1], "repeat": key[2]})
    return {"schema_version": 1, "kind": "gigachat4_matched_decode_windows", "model": SUM.MODEL, "revision": SUM.REVISION,
            "generated_utc": datetime.now(timezone.utc).isoformat(), "status": "matched" if any(p["windows"] for p in pairs) else "no_common_windows",
            "analysis_tool": SUM.evidence(Path(__file__)),
            "campaign_performance_status": performance["status"], "source_execution_identity": identity,
            "model_snapshot": snapshot, "performance_manifest": SUM.evidence(root / "performance" / "manifest.json"),
            "frozen_workload": SUM.evidence(workload_path), "frozen_buckets": bucket_evidence,
            "matching_policy": {"request_identity": "frozen ordinal/source_id/input_sha256", "progress": "per-request decode-forward ordinal counted before trimming",
                                "min_forward_boundaries": MIN_RECORDS, "edge_trim_per_side": EDGE_TRIM,
                                "continuity": "both original scheduler sequences and both boundary ordinal signatures",
                                "cuda_scope": "left forward CUDA event duration over matched launch intervals",
                                "scheduler_scope": "right launch minus left launch; batch times intervals divided by summed gaps"},
            "pairs": pairs, "missing_pairs": missing, "rows": aggregate(pairs)}


def aggregate(pairs):
    by_group = defaultdict(lambda: defaultdict(list))
    for pair in pairs:
        per_batch = defaultdict(list)
        for window in pair["windows"]:
            per_batch[window["actual_batch"]].append(window)
        for batch, windows in per_batch.items():
            key = (pair["input_len"], pair["client_concurrency"], batch)
            count = sum(w["cpu"]["measured_launch_intervals"] for w in windows)
            by_group[key]["repeat_ids"].append(pair["repeat"])
            by_group[key]["interval_counts"].append(count)
            for variant in ("cpu", "hbm"):
                cuda = sum(w[variant]["cuda_forward_seconds"] for w in windows)
                seconds = sum(w[variant]["scheduler_seconds"] for w in windows)
                by_group[key][f"{variant}_cuda_ms"].append(cuda / count * 1000)
                by_group[key][f"{variant}_scheduler_tokens_per_second"].append(batch * count / seconds)
    return [{"input_len": key[0], "client_concurrency": key[1], "actual_batch": key[2],
             "matched_repeats": len(values["repeat_ids"]), "repeat_ids": values["repeat_ids"],
             "matched_launch_intervals": sum(values["interval_counts"]),
             **{f"median_{field}": statistics.median(values[field]) for field in ("cpu_cuda_ms", "hbm_cuda_ms", "cpu_scheduler_tokens_per_second", "hbm_scheduler_tokens_per_second")}}
            for key, values in sorted(by_group.items())]


def markdown(report):
    lines = ["# GigaChat4 CPU DDR / HBM 同请求 Decode 窗口", "", f"状态：`{report['status']}`。模型 revision：`{report['revision']}`。", "",
             "窗口按冻结请求身份及每请求 decode ordinal 配对；两侧保留相同请求集合与连续生成进度。", "",
             "| 输入 tokens | 客户端并发 | 实际 batch | 匹配 repeats | 匹配 intervals | CPU CUDA / step (ms) | HBM CUDA / step (ms) | CPU Scheduler (tokens/s) | HBM Scheduler (tokens/s) |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in report["rows"]:
        fields = ("input_len", "client_concurrency", "actual_batch", "matched_repeats", "matched_launch_intervals")
        metrics = ("median_cpu_cuda_ms", "median_hbm_cuda_ms", "median_cpu_scheduler_tokens_per_second", "median_hbm_scheduler_tokens_per_second")
        lines.append("| " + " | ".join([str(row[k]) for k in fields] + [f"{row[k]:,.3f}" for k in metrics]) + " |")
    if not report["rows"]:
        lines += ["", "共同连续窗口为空，指标保留空结果。"]
    lines += ["", "| 输入 tokens | 客户端并发 | repeat | 共同窗口数 | 全请求生成文本一致 | 窗口内请求文本一致 |", "| --- | --- | --- | --- | --- | --- |"]
    for pair in report["pairs"]:
        equal = all(w["request_texts_equal"] for w in pair["windows"]) if pair["windows"] else "—"
        lines.append(f"| {pair['input_len']} | {pair['client_concurrency']} | {pair['repeat']} | {len(pair['windows'])} | {pair['all_generated_texts_equal']} | {equal} |")
    lines += ["", "CUDA 列计算配对区间左端 forward 的 CUDA event 时间；Scheduler 列计算配对 launch 间隔的 token 速率。表中性能值为各 repeat 先聚合后取中位数。", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", required=True, type=Path)
    parser.add_argument("--workload", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    report = match(args.results_root, args.workload)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "match.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "match.md").write_text(markdown(report), encoding="utf-8")
    print(args.output_dir / "match.json")


if __name__ == "__main__":
    main()
