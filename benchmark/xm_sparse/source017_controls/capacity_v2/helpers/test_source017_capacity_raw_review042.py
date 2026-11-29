"""CPU raw replay/regressions only; no synthetic result is formal GPU evidence."""

import copy
import hashlib
import json
from pathlib import Path

import pytest

import source017_capacity_raw_review042 as M
import pressure_native_output_binding029 as N

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "r14q037-custody001/raw"
CONTROL = RAW / "results/localQKV037-R14-B14-control001"
EVIDENCE = CONTROL / "b14-baseline/evidence"


def load(path):
    return M.decode_json(Path(path).read_text(encoding="utf-8"))


def original():
    manifest = load(EVIDENCE / "manifest.json")
    group = manifest["groups"][0]
    trace_path = next((EVIDENCE / "cpu-eager-ratio8-trace").glob("forward-*.jsonl"))
    trace = [M.decode_json(line) for line in trace_path.read_text().splitlines()]
    rounds = [load(EVIDENCE / f"cpu-eager-ratio8-round{i}.json") for i in range(3)]
    return group, trace_path, trace, rounds


def binding(path, name, role="budget_inventory"):
    return {"name": name, "role": role, "origin_path": name, **M.identity(path)}


def auxiliary_reader(group, tmp_path):
    baseline = EVIDENCE / "cpu-eager-ratio8-lifecycle-baseline.json"
    records = [binding(baseline, "lifecycle_baseline")]
    names = []
    for i, item in enumerate(group["lifecycle_results"]):
        name = f"fault{i}"
        path = (
            EVIDENCE
            / f"cpu-eager-ratio8-lifecycle-{item['case']}-{item['attempt']}.json"
        )
        records.append(binding(path, name))
        names.append(name)
    return M.RawReader({"artifact_bindings": records}, cpu_fixture=True), {
        "lifecycle_baseline": "lifecycle_baseline",
        "lifecycle_artifacts": names,
    }


def numeric_record():
    prompt = [7] * 16384
    start, post = 10_000_000_000, 10_001_000_000
    frames, native_frames = [], []
    for count in range(1, 513):
        when = start + 20_000_000 + (count - 1) * 30_000_000
        reason = {"type": "length", "length": 512} if count == 512 else None
        data = {
            "output_ids": list(range(count)),
            "meta_info": {
                "id": "CPU-rid",
                "prompt_tokens": 16384,
                "completion_tokens": count,
                "output_token_logprobs": [[-0.1, token] for token in range(count)],
                "finish_reason": reason,
            },
        }
        frames.append(
            {
                "type": "numeric_sse",
                "received_monotonic_ns": when,
                "request_id": "CPU-rid",
                "cumulative_completion_tokens": count,
                "new_tokens": 1,
                "cumulative_output_ids": list(range(count)),
                "cumulative_output_logprobs": [-0.1] * count,
                "finish_reason": reason,
                "raw_sse_utf8": json.dumps(data),
            }
        )
        native_frames.append(
            {
                "received_monotonic_ns": when + 200,
                "cumulative_completion_tokens": count,
                "new_tokens": 1,
                "finish_reason": reason,
            }
        )
    last = frames[-1]["received_monotonic_ns"]
    frames.append(
        {
            "type": "done",
            "received_monotonic_ns": last + 1_000_000,
            "raw_sse_utf8": "[DONE]",
        }
    )
    record = {
        "input_row_index": 0,
        "input_ids_sha256": M.input_digest(prompt),
        "capture_error": None,
        "rejected_frames": [],
        "eof_seen": True,
        "HTTP_response": {"status": 200},
        "HTTP_error_body": None,
        "frames": frames,
        "done_seen": True,
        "request_id": "CPU-rid",
        "output_ids": list(range(512)),
        "output_logprobs": [-0.1] * 512,
        "finish_reason": {"type": "length", "length": 512},
        "post_started_monotonic_ns": post,
        "HTTP_closed_monotonic_ns": last + 3_000_000,
        "native_request_metrics": {
            "success": True,
            "request_id": "CPU-rid",
            "prompt_len": 16384,
            "output_len": 512,
            "error": "",
            "ttft": 0.02,
            "latency": (last - start) / 1e9,
            "start_monotonic_ns": start,
            "completion_monotonic_ns": last + 2_000_000,
            "stream_frames": native_frames,
            "itl": [0.03] * 511,
            "generated_text": "",
        },
    }
    return prompt, record


def test_real_original_rounds_keep_long_short_duplicate_and_reuse_scope():
    group, _, _, rounds = original()
    files = list((CONTROL / "inputs-baseline").glob("*-response-binding.json"))
    checked = []
    for i, payload in enumerate(rounds):
        rids = [response["meta_info"]["id"] for response in payload["responses"]]
        matches = [
            load(path)
            for path in files
            if load(path)["native_response_ids_in_original_order"] == rids
        ]
        assert len(matches) == 1
        witness = matches[0]
        before_path = RAW / witness["before_HTTP"]["path"].removeprefix("/results/")
        checked.append(
            M.review_original_round(
                payload, load(before_path), witness, R=14, lengths=group["rounds"][i]
            )
        )
    assert checked[0]["input_ids"] == checked[2]["input_ids"]
    assert checked[1]["actual_input_lengths"] == [65, 4097] * 7
    assert len({M.input_digest(prompt) for prompt in checked[1]["input_ids"]}) == 2
    assert M.compare_complete(checked[0], checked[2]) <= 0.02


def test_preserved_failed_original039_cannot_be_complete_control_or_calibration():
    reader = M.RawReader(
        {
            "artifact_bindings": [
                binding(
                    CONTROL / "largeCPU-control033.json",
                    "original_control",
                    "native_manifest",
                )
            ]
        },
        cpu_fixture=True,
    )
    with pytest.raises(ValueError, match="not complete"):
        M.review_original_control({"request_slots_R": 14}, reader, None)
    assert reader.json("original_control")["status"] == "failed"
    reader.unchanged()


def test_real_original_full_sequence_separates_health_warmup_and_lifecycle(tmp_path):
    group, trace_path, trace, rounds = original()
    rids = [
        response["meta_info"]["id"]
        for payload in rounds
        for response in payload["responses"]
    ]
    reader, descriptor = auxiliary_reader(group, tmp_path)
    auxiliary = M.review_control_auxiliary(group, descriptor, trace, rids, reader)
    assert len(auxiliary["warmup_request_ids"]) == 1
    assert auxiliary["health_request_ids"] and all(
        rid.startswith("HEALTH_CHECK_") for rid in auxiliary["health_request_ids"]
    )
    lengths = {
        response["meta_info"]["id"]: len(prompt)
        for payload in rounds
        for prompt, response in zip(payload["input_ids"], payload["responses"])
    }
    proof = M.review_trace(
        trace,
        rids,
        cohort=True,
        rounds=[
            [response["meta_info"]["id"] for response in payload["responses"]]
            for payload in rounds
        ],
        prompt_lengths=lengths,
        extra_request_ids=auxiliary["extra_request_ids"],
    )
    assert proof["decode_request_occurrences"] == 42 * 511 and proof[
        "actual_batch_histogram"
    ] == {"14": 3 * 511}
    graph = [
        load_line
        for line in trace_path.with_name("graphmode-" + trace_path.stem + ".ndjson")
        .read_text()
        .splitlines()
        if (load_line := M.decode_json(line))
    ]
    outcomes = M.review_Graph(
        trace,
        graph,
        graph[0]["observer"],
        R=14,
        requested_Graph=False,
        decode_sequences=proof["decode_sequences"],
    )
    assert outcomes == [
        {
            "actual_B": 14,
            "can_run_graph": False,
            "cuda_graph_batch": None,
            "forwards": 3 * 511,
        }
    ]
    observations = M.review_observations(
        trace, arm="baseline", R=14, configured=None, calibrated=None
    )
    assert observations and all(
        row["physical_KV_slots"] == 98304 for row in observations
    )
    reader.unchanged()


@pytest.mark.parametrize(
    "mutation", ["capacity_future", "idle_wrong", "capacity_reordered"]
)
def test_real_idle_inventory_rejects_invented_boundary(mutation):
    _, _, rows, _ = original()
    rows = copy.deepcopy(rows)
    index = next(i for i, row in enumerate(rows) if row.get("type") == "capacity")
    if mutation == "capacity_future":
        rows[index]["after_sequence"] = 1
    elif mutation == "idle_wrong":
        rows[index + 1]["last_sequence"] = 1
    else:
        rows[index], rows[index + 1] = rows[index + 1], rows[index]
    with pytest.raises(ValueError):
        M.review_observations(
            rows, arm="baseline", R=14, configured=None, calibrated=None
        )


@pytest.mark.parametrize(
    "mutation", ["alias_bytes", "dtype", "out_of_storage", "padded_KV"]
)
def test_real_named_inventory_rejects_alias_dtype_or_padding_changes(mutation):
    _, _, trace, _ = original()
    capacity = copy.deepcopy(
        next(row["capacity"] for row in trace if row.get("type") == "capacity")
    )
    shapes = capacity["gpu_memory_ledger"]["named_compute_shapes"]
    if mutation == "alias_bytes":
        shapes["fixed.quest.page_k_max"]["storage_bytes"] += 2
    elif mutation == "dtype":
        shapes["fixed.quest.page_k_bounds"]["dtype"] = "torch.float16"
    elif mutation == "out_of_storage":
        shapes["fixed.quest.page_k_max"]["storage_offset"] = 10**12
    else:
        shapes["kv.k[0]"]["shape"][0] -= 64
    with pytest.raises(ValueError):
        M.review_inventory(capacity, arm="baseline", R=14)


def test_full512_raw_SSE_independently_recomputes_HTTP_close_metrics():
    prompt, record = numeric_record()
    checked = M.review_SSE_record(record, prompt, 0, 1)
    metrics = M.complete_HTTP_metrics([checked], {"prefill_cuda_seconds": 0.001})
    assert checked["strict_HTTP_TBT_ms"] == [30.0] * 511
    assert metrics["mean_TBT_ms"] == metrics["case_p99_TBT_ms"] == 30
    assert metrics["mean_TTFT_ms"] == 19
    assert metrics["request_TPOT_ms"] > metrics["mean_TBT_ms"]
    assert metrics["prefill_subtraction_proxy"]["true_decode_only_measurement"] is False
    assert (
        metrics["prefill_subtraction_proxy"]["removes_admission_or_queue_difference"]
        is False
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "RID",
        "prefix",
        "native_start",
        "closed",
        "HTTP_status",
        "LP",
        "normalized_count",
    ],
)
def test_full512_raw_SSE_rejects_mutated_original_or_normalized_capture(mutation):
    prompt, record = numeric_record()
    if mutation == "RID":
        record["request_id"] = "other"
    elif mutation == "prefix":
        raw = json.loads(record["frames"][2]["raw_sse_utf8"])
        raw["output_ids"][0] = 99
        record["frames"][2]["raw_sse_utf8"] = json.dumps(raw)
    elif mutation == "native_start":
        record["native_request_metrics"]["start_monotonic_ns"] = True
    elif mutation == "closed":
        record["HTTP_closed_monotonic_ns"] = record["post_started_monotonic_ns"]
    elif mutation == "HTTP_status":
        record["HTTP_response"]["status"] = 400
    elif mutation == "LP":
        raw = json.loads(record["frames"][2]["raw_sse_utf8"])
        raw["meta_info"]["output_token_logprobs"][0][0] = float("nan")
        record["frames"][2]["raw_sse_utf8"] = json.dumps(raw)
    else:
        record["frames"][2]["new_tokens"] = True
    with pytest.raises(ValueError):
        M.review_SSE_record(record, prompt, 0, 1)


def test_native11_details_binding_rejects_finite_metric_rewrite(tmp_path):
    _, record = numeric_record()
    output = {
        field: [record["native_request_metrics"][nativefield]]
        for field, nativefield in M.DETAIL_FIELDS.items()
    }
    output.update(
        completed=1,
        stream_timing_contract=N.TIMING_CONTRACT,
        synthetic_CPU_fixture=True,
    )
    path = tmp_path / "native.jsonl"
    path.write_text(json.dumps(output) + "\n")
    capture = {
        "status": "passed_complete_capture",
        "requests": [record],
        "synthetic_CPU_fixture": True,
    }
    capture["native_output_binding"] = N.bind_native_output(path, [record])
    reader = M.RawReader(
        {
            "artifact_bindings": [
                binding(path, "native_output", "full_HTTP_streams"),
                binding(
                    Path(N.__file__), "native_binding_tool", "independent_review_tool"
                ),
            ]
        },
        cpu_fixture=True,
    )
    assert (
        M.review_native_result(
            capture, reader.rows("native_output"), reader, "native_output"
        )["independent11_details_exact"]
        is True
    )
    record["native_request_metrics"]["latency"] += 1
    with pytest.raises(ValueError):
        M.review_native_result(
            capture, reader.rows("native_output"), reader, "native_output"
        )


def test_synthetic_request_and_synthetic_raw_cannot_be_formal_measured_evidence(
    tmp_path,
):
    with pytest.raises(ValueError, match="Synthetic request"):
        M.review(
            {
                "kind": "source017_capacity_raw_review_request_v2",
                "synthetic_CPU_fixture": True,
            }
        )
    path = tmp_path / "synthetic.json"
    path.write_text(json.dumps({"synthetic_CPU_fixture": True}))
    reader = M.RawReader(
        {"artifact_bindings": [binding(path, "fixture")]}, cpu_fixture=True
    )
    assert reader.json("fixture")["synthetic_CPU_fixture"] is True
    reader.cpu_fixture = False
    with pytest.raises(ValueError, match="Synthetic fixture"):
        reader.json("fixture")


def linked_original_fixture():
    """Synthetic producer aggregate over unchanged039 raw bytes, CPU-only."""
    group, trace_path, _, rounds = original()
    group = copy.deepcopy(group)
    records, checked, descriptors, declared, witnessed = [], [], [], [], []

    def add(path, name):
        original_path = "/results/" + path.relative_to(RAW).as_posix()
        item = binding(path, name)
        item["origin_path"] = original_path
        records.append(item)
        return {**M.identity(path), "path": original_path}

    trace_identity = add(trace_path, "native_trace")
    sidecar_identity = add(
        trace_path.with_name("graphmode-" + trace_path.stem + ".ndjson"),
        "Graph_sidecar",
    )
    add(EVIDENCE / "cpu-eager-ratio8-server-info.json", "server_info")
    files = list((CONTROL / "inputs-baseline").glob("*-response-binding.json"))
    for ordinal, raw in enumerate(rounds):
        rids = [response["meta_info"]["id"] for response in raw["responses"]]
        binding_path = next(
            path
            for path in files
            if load(path)["native_response_ids_in_original_order"] == rids
        )
        witness = load(binding_path)
        before_path = RAW / witness["before_HTTP"]["path"].removeprefix("/results/")
        raw_identity = add(
            EVIDENCE / f"cpu-eager-ratio8-round{ordinal}.json", f"round{ordinal}"
        )
        before_identity = add(before_path, f"before{ordinal}")
        binding_identity = add(binding_path, f"binding{ordinal}")
        checked.append(
            M.review_original_round(
                raw, load(before_path), witness, R=14, lengths=group["rounds"][ordinal]
            )
        )
        descriptors.append(
            {
                "raw_round": f"round{ordinal}",
                "before_HTTP": f"before{ordinal}",
                "response_binding": f"binding{ordinal}",
            }
        )
        declared.append(
            {"round": ordinal, "request_ids": rids, "response": raw_identity}
        )
        witnessed.append(
            {**witness, "before_HTTP": before_identity, "binding": binding_identity}
        )
    group["large_batch_trace_equivalence"] = {
        "status": "passed",
        "trace": trace_identity,
        "actual_graph_sidecar": sidecar_identity,
        "rounds": declared,
        "before_HTTP_witness": {
            "status": "passed",
            "full_round_payloads_before_HTTP": witnessed,
        },
        "synthetic_CPU_fixture": True,
    }
    descriptor = {
        "native_trace": "native_trace",
        "Graph_sidecar": "Graph_sidecar",
        "server_info": "server_info",
        "rounds": descriptors,
    }
    return (
        group,
        descriptor,
        checked,
        M.RawReader({"artifact_bindings": records}, cpu_fixture=True),
    )


def test_original_manifest_links_reopen_real039_bytes_with_CPU_only_aggregate():
    group, descriptor, checked, reader = linked_original_fixture()
    assert (
        M.review_control_artifact_links(group, descriptor, checked, reader)
        == group["large_batch_trace_equivalence"]["rounds"]
    )
    reader.unchanged()


@pytest.mark.parametrize(
    "mutation",
    [
        "trace",
        "sidecar",
        "round_response",
        "beforeHTTP",
        "binding",
        "ordinal",
        "RID",
        "trace_directory",
        "server_info",
    ],
)
def test_original_manifest_links_reject_self_consistent_cross_artifact_substitution(
    mutation,
):
    group, descriptor, checked, reader = linked_original_fixture()
    evidence = group["large_batch_trace_equivalence"]
    if mutation == "trace":
        evidence["trace"] = evidence["actual_graph_sidecar"]
    elif mutation == "sidecar":
        evidence["actual_graph_sidecar"] = evidence["trace"]
    elif mutation == "round_response":
        evidence["rounds"][0]["response"] = evidence["rounds"][1]["response"]
    elif mutation in ("beforeHTTP", "binding"):
        key = "before_HTTP" if mutation == "beforeHTTP" else "binding"
        witnesses = evidence["before_HTTP_witness"]["full_round_payloads_before_HTTP"]
        witnesses[0][key] = witnesses[1][key]
    elif mutation == "ordinal":
        evidence["rounds"][0]["round"] = True
    elif mutation == "RID":
        evidence["rounds"][0]["request_ids"] = list(reversed(checked[0]["request_ids"]))
    elif mutation == "trace_directory":
        group["trace_dir"] += "-other"
    else:
        descriptor["server_info"] = "round0"
    with pytest.raises(ValueError):
        M.review_control_artifact_links(group, descriptor, checked, reader)


def owned_member_fixture():
    fields = ["R", "1", "123", "123", *(["0"] * 15), "100", *(["0"] * 30)]
    status = "Pid:\t123\nMems_allowed_list:\t0\n"
    command = "/runtime/python\0-m\0sglang.launch_server\0"
    return {
        "pid": 123,
        "state": "R",
        "ppid": 1,
        "pgid": 123,
        "session_id": 123,
        "starttime_clock_ticks": 100,
        "raw_stat": "123 (python) " + " ".join(fields) + "\n",
        "raw_status_hex": status.encode().hex(),
        "raw_status_sha256": hashlib.sha256(status.encode()).hexdigest(),
        "raw_cmdline_hex": command.encode().hex(),
        "raw_cmdline_sha256": hashlib.sha256(command.encode()).hexdigest(),
    }


@pytest.mark.parametrize(
    "mutation",
    ["none", "session", "starttime", "rawstat", "status_SHA", "cmdline_SHA", "NUMA1"],
)
def test_owned_proc_identity_reparsed_and_raw_SHA_bound(mutation):
    member = owned_member_fixture()
    if mutation == "none":
        assert M.review_owned_member(member, 123, 123, 100).endswith("\0")
        return
    if mutation == "session":
        member["session_id"] = 124
    elif mutation == "starttime":
        member["starttime_clock_ticks"] = 101
    elif mutation == "rawstat":
        member["raw_stat"] = member["raw_stat"].replace("123 (", "124 (")
    elif mutation == "status_SHA":
        member["raw_status_sha256"] = "0" * 64
    elif mutation == "cmdline_SHA":
        member["raw_cmdline_sha256"] = "0" * 64
    else:
        status = "Pid:\t123\nMems_allowed_list:\t1\n"
        member["raw_status_hex"] = status.encode().hex()
        member["raw_status_sha256"] = hashlib.sha256(status.encode()).hexdigest()
    with pytest.raises(ValueError):
        M.review_owned_member(member, 123, 123, 100)


def NUMA_fixture():
    return {
        "raw_nodes": [
            {
                "node": 0,
                "raw_sha256": "1" * 64,
                "MemTotal": 1000,
                "MemFree": 500,
                "Inactive(file)": 400,
                "Dirty": 50,
                "Writeback": 25,
            }
        ],
        "raw_cgroup": {
            "cpuset.mems.effective": "0",
            "memory.max": "1000",
            "memory.current": "300",
        },
        "allowed_node_total_bytes": 1000,
        "allowed_node_free_bytes": 500,
        "allowed_node_inactive_file_bytes": 400,
        "allowed_node_dirty_writeback_bytes": 75,
        "estimated_allowed_node_available_bytes": 825,
        "effective_available_after_cgroup_bytes": 700,
        "minimum_required_bytes": 650,
        "status": "passed_preflight",
    }


@pytest.mark.parametrize(
    "mutation", ["none", "free", "cgroup", "derived", "status", "bool", "node"]
)
def test_NUMA_gate_recomputed_from_original_observed_nodes_and_cgroup(mutation):
    capacity = NUMA_fixture()
    if mutation == "none":
        assert M.review_NUMA_capacity_values(capacity, 650) is True
        capacity["nodes"] = capacity.pop("raw_nodes")
        capacity["cgroup"] = capacity.pop("raw_cgroup")
        assert M.review_NUMA_capacity_values(capacity, 650) is True
        return
    if mutation == "free":
        capacity["raw_nodes"][0]["MemFree"] += 1
    elif mutation == "cgroup":
        capacity["raw_cgroup"]["memory.current"] = "400"
    elif mutation == "derived":
        capacity["effective_available_after_cgroup_bytes"] += 1
    elif mutation == "status":
        capacity["status"] = "failed_preflight"
    elif mutation == "bool":
        capacity["raw_nodes"][0]["Writeback"] = True
    else:
        capacity["raw_nodes"][0]["node"] = 1
    with pytest.raises(ValueError):
        M.review_NUMA_capacity_values(capacity, 650)


@pytest.mark.parametrize(
    "mutation",
    [
        "late_health",
        "zero_health_timestamp",
        "bad_health_timestamp",
        "mixed_health",
        "failed_warmup",
        "late_warmup",
    ],
)
def test_startup_auxiliary_rejects_foreign_late_failed_or_malformed_trajectory(
    mutation,
):
    _, _, trace, rounds = original()
    trace = copy.deepcopy(trace)
    rids = [
        response["meta_info"]["id"]
        for payload in rounds
        for response in payload["responses"]
    ]
    health_rows = [
        row
        for row in trace
        if row.get("type") == "forward"
        and any(rid.startswith("HEALTH_CHECK_") for rid in row.get("request_ids", []))
    ]
    health_rids = {rid for row in health_rows for rid in row["request_ids"]}
    first_forward = next(row for row in trace if row.get("type") == "forward")
    warmup_rid = first_forward["request_ids"][0]
    all_rids = {
        rid
        for row in trace
        if row.get("type") == "forward"
        for rid in row.get("request_ids", [])
    }
    known = all_rids - health_rids - {warmup_rid}
    first = min(
        row["sequence"]
        for row in trace
        if row.get("type") == "forward"
        and set(row.get("request_ids", [])).intersection(known)
    )
    if mutation == "late_health":
        health_rows[0]["sequence"] = first + 1
    elif mutation in ("zero_health_timestamp", "bad_health_timestamp"):
        health_rows[0]["request_ids"] = [
            (
                "HEALTH_CHECK_0"
                if mutation == "zero_health_timestamp"
                else "HEALTH_CHECK_nan"
            )
        ]
    elif mutation == "mixed_health":
        health_rows[0]["request_ids"].append(rids[0])
    elif mutation == "failed_warmup":
        first_forward["success"] = False
    else:
        first_forward["sequence"] = first + 1
    with pytest.raises(ValueError):
        M.review_startup_auxiliary(trace, known)


def owned_chain_fixture(tmp_path):
    """Explicit synthetic CPU fixture, never a real GPU/process/RAM receipt."""
    member = owned_member_fixture()
    group = {
        "pgid": 123,
        "members": [member],
        "proc_census_complete": True,
        "proc_read_errors": [],
    }
    proof = {
        "kind": "start_time_live_owned_Popen_PGID_identity043",
        "owned_pid": 123,
        "owned_pgid": 123,
        "owned_session_id": 123,
        "owned_leader_starttime_clock_ticks": 100,
        "python_process_object_id": 1,
        "owned_group_at_start": group,
    }
    proof["identity_sha256"] = hashlib.sha256(
        json.dumps(
            proof, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    contract = {
        "minimum_required_bytes": M.PRESSURE_RAM_MINIMUM,
        "effective_allowed_nodes": [0],
        "planned_backing_and_summary_bytes": 77315702784 + 14 * 266 * 98304,
        "host_reserve_bytes": 12 << 30,
    }
    contract_sha = hashlib.sha256(
        json.dumps(
            contract, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()
    capacity = {
        "raw_nodes": [
            {
                "node": 0,
                "raw_sha256": "1" * 64,
                "MemTotal": 2 * M.PRESSURE_RAM_MINIMUM,
                "MemFree": M.PRESSURE_RAM_MINIMUM,
                "Inactive(file)": 0,
                "Dirty": 0,
                "Writeback": 0,
            }
        ],
        "raw_cgroup": {
            "cpuset.mems.effective": "0",
            "memory.max": "max",
            "memory.current": "0",
        },
        "allowed_node_total_bytes": 2 * M.PRESSURE_RAM_MINIMUM,
        "allowed_node_free_bytes": M.PRESSURE_RAM_MINIMUM,
        "allowed_node_inactive_file_bytes": 0,
        "allowed_node_dirty_writeback_bytes": 0,
        "estimated_allowed_node_available_bytes": M.PRESSURE_RAM_MINIMUM,
        "effective_available_after_cgroup_bytes": M.PRESSURE_RAM_MINIMUM,
        "minimum_required_bytes": M.PRESSURE_RAM_MINIMUM,
        "effective_allowed_nodes": [0],
        "status": "passed_preflight",
    }
    gpu = {
        "kind": "actual_readonly_GPU_compute_process_query",
        "returncode": 0,
        "argv": [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name",
            "--format=csv,noheader",
        ],
        "stdout": "",
        "processes": [],
    }
    polls = [
        {
            "phase": "before_unchanged_original_stop",
            "observed_monotonic_seconds": 1,
            "capacity_contract_sha256": contract_sha,
            "owned_group": group,
            "independent_leader_PID_identity": member,
            "non_zombie_owned_pids": [123],
            "NUMA_capacity": capacity,
            "GPU": gpu,
        },
        {
            "phase": "after_unchanged_original_stop",
            "observed_monotonic_seconds": 2,
            "capacity_contract_sha256": contract_sha,
            "owned_group": {**group, "members": []},
            "independent_leader_PID_identity": None,
            "non_zombie_owned_pids": [],
            "NUMA_capacity": capacity,
            "GPU": gpu,
        },
    ]
    teardown = {
        "kind": "bounded_owned_PGID_after_unchanged_native_stop043",
        "status": "passed_owned_teardown",
        "start_time_ownership_proof": proof,
        "owned_pid": 123,
        "owned_pgid": 123,
        "original_stop_called": True,
        "new_kill_signals_sent_by_helper": False,
        "nonowned_processes_signalled_by_helper": False,
        "drop_cache_called": False,
        "budget_changed": False,
        "frozen_capacity_contract": contract,
        "capacity_contract_sha256": contract_sha,
        "timeout_seconds": 10,
        "teardown_wait_seconds": 1,
        "observations": 2,
        "terminal_observation": polls[-1],
    }
    return (
        proof,
        teardown,
        polls,
        {"server_command": ["/runtime/python", "-m", "sglang.launch_server"]},
    )


@pytest.mark.parametrize(
    "mutation",
    [
        "none",
        "other_point_command",
        "mocked_GPU",
        "GPU_argv",
        "RAM_derived",
        "worker_PID",
        "poll_reordered",
        "independent_leader_reuse",
        "terminal_live",
    ],
)
def test_owned_teardown_full_saved_chain_rejects_other_server_or_forged_terminal(
    tmp_path, mutation
):
    proof, teardown, polls, point = owned_chain_fixture(tmp_path)
    trace_name = "forward-tp0-pid123.jsonl"
    if mutation == "other_point_command":
        point["server_command"] = ["/runtime/python", "-m", "different_server"]
    elif mutation == "mocked_GPU":
        polls[-1]["GPU"]["kind"] = "mock_GPU_query"
    elif mutation == "GPU_argv":
        polls[-1]["GPU"]["argv"] = ["nvidia-smi"]
    elif mutation == "RAM_derived":
        polls[-1]["NUMA_capacity"]["effective_available_after_cgroup_bytes"] += 1
    elif mutation == "worker_PID":
        trace_name = "forward-tp0-pid124.jsonl"
    elif mutation == "poll_reordered":
        polls[1]["observed_monotonic_seconds"] = 0
    elif mutation == "independent_leader_reuse":
        polls[0]["independent_leader_PID_identity"] = {
            **polls[0]["independent_leader_PID_identity"],
            "starttime_clock_ticks": 101,
        }
    elif mutation == "terminal_live":
        polls[-1]["non_zombie_owned_pids"] = [123]
    records = []
    trace_path = tmp_path / trace_name
    trace_path.write_text('{"type":"CPU_fixture"}\n')
    records.append(binding(trace_path, "native_trace"))
    poll_path = tmp_path / "polls.ndjson"
    poll_path.write_text("".join(json.dumps(row) + "\n" for row in polls))
    records.append(binding(poll_path, "owned_teardown_observations"))
    teardown["poll_log"] = M.identity(poll_path)
    raw = {"native_trace": "native_trace"}
    for name, value in (("owned_startproof", proof), ("owned_teardown", teardown)):
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(value))
        records.append(binding(path, name))
        raw[name] = name
    raw["owned_teardown_observations"] = "owned_teardown_observations"
    reader = M.RawReader({"artifact_bindings": records}, cpu_fixture=True)
    if mutation == "none":
        assert (
            M.review_owned_teardown(raw, reader, point, [])["status"]
            == "passed_independent_owned_teardown_raw_review"
        )
        reader.unchanged()
    else:
        with pytest.raises(ValueError):
            M.review_owned_teardown(raw, reader, point, [])


@pytest.mark.parametrize(
    "mutation",
    [
        "none",
        "top_skip_warmup",
        "state_skip_warmup",
        "top_warmups",
        "state_tokenizer",
        "hicache",
        "prefix",
        "argv",
    ],
)
def test_actual_server_source_startup_and_cache_settings_are_bound(mutation):
    group, _, _, _ = original()
    info = load(EVIDENCE / "cpu-eager-ratio8-server-info.json")
    command = list(group["server_command"])
    if mutation == "top_skip_warmup":
        info["skip_server_warmup"] = True
    elif mutation == "state_skip_warmup":
        info["internal_states"][0]["skip_server_warmup"] = True
    elif mutation == "top_warmups":
        info["warmups"] = ["custom"]
    elif mutation == "state_tokenizer":
        info["internal_states"][0]["skip_tokenizer_init"] = True
    elif mutation == "hicache":
        info["enable_hierarchical_cache"] = True
    elif mutation == "prefix":
        info["disable_radix_cache"] = False
    elif mutation == "argv":
        command.append("--skip-server-warmup")
    if mutation == "none":
        assert (
            M.review_server_configuration(
                info,
                command,
                arm="baseline",
                R=14,
                configured=None,
                cohort=True,
                eager=True,
            )["actual_server_config_matches_command_and_calibration"]
            is True
        )
    else:
        with pytest.raises(ValueError):
            M.review_server_configuration(
                info,
                command,
                arm="baseline",
                R=14,
                configured=None,
                cohort=True,
                eager=True,
            )
