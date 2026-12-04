"""Synthetic memory phase receipts; no actual allocator/GPU measurements."""

import copy
import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
DIRECTORY = ROOT / "benchmark/xm_sparse"
sys.path.insert(0, str(DIRECTORY))
spec = importlib.util.spec_from_file_location(
    "phase1_memory_review_tests", DIRECTORY / "memory_review.py"
)
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


def snapshot(
    phase, boundary, *, batch=4, indices=(0, 1, 2, 3), length=8192, seq_length=8192
):
    hooks = {
        "initialization": "ModelRunner.kernel_warmup:enter",
        "graph_warmup": "ModelRunner.init_device_graphs:exit",
    }
    row = {
        "type": "phase_snapshot",
        "phase": phase,
        "boundary": boundary,
        "hook": hooks.get(phase, "ModelRunner.forward:" + boundary),
        "sequence": 1,
        "gpu_uuid": "GPU-test",
        "cuda_synchronized": True,
        "started_monotonic_ns": 100,
        "finished_monotonic_ns": 200,
        "allocator": {
            "allocated_bytes": 100,
            "reserved_bytes": 200,
            "peak_allocated_bytes": 150,
            "peak_reserved_bytes": 200,
        },
        "named_memory": {
            "named_torch_bytes": 64,
            "named_external_hbm_bytes": 16,
            "allocations": [
                {
                    "allocation_group": 0,
                    "storage_bytes": 64,
                    "device": "cuda:0",
                    "alias_names": ["cache", "backend"],
                }
            ],
        },
        "graph_pool": {
            "status": "observed",
            "reserved_bytes": 32,
            "allocated_bytes": 16,
        },
        "nvml": {
            "status": "observed",
            "query_started_monotonic_ns": 120,
            "query_finished_monotonic_ns": 180,
            "gpu": {"uuid": "GPU-test", "memory.used": "1024"},
        },
        "peak_reset_after_snapshot": boundary in ("enter", "complete"),
        "actual_forward": None,
    }
    if phase in ("prefill", "stable_decode"):
        row["actual_forward"] = {
            "mode": "prefill" if phase == "prefill" else "decode",
            "actual_batch_size": batch,
            "request_pool_indices": list(indices),
            "extend_lengths": [length] * batch,
            "sequence_lengths": [seq_length] * batch,
            "consecutive_actual_decode_steps": 17,
            "actual_graph_enabled": True,
            "graph_replay_batch": 4,
        }
    return row


def test_matched_hook_UUID_and_query_interval_validate():
    result = M.validate_snapshot(snapshot("stable_decode", "exit"), uuid="GPU-test")
    assert result["named_torch_bytes"] == 64
    assert result["unclassified_allocated_bytes"] == 36
    assert result["nvml_gpu_total_mib"] == 1024


@pytest.mark.parametrize(
    "change",
    [
        "hook",
        "uuid",
        "outside_query",
        "unobserved",
        "aliases",
        "overallocated",
        "batch",
        "early",
        "eager",
        "graph_batch",
    ],
)
def test_invalid_phase_receipt_is_rejected(change):
    row = snapshot("stable_decode", "exit")
    if change == "hook":
        row["hook"] = "HTTP poll"
    elif change == "uuid":
        row["nvml"]["gpu"]["uuid"] = "GPU-other"
    elif change == "outside_query":
        row["nvml"]["query_finished_monotonic_ns"] = 201
    elif change == "unobserved":
        row["nvml"]["status"] = "not_observed"
    elif change == "aliases":
        row["named_memory"]["allocations"].append(
            copy.deepcopy(row["named_memory"]["allocations"][0])
        )
    elif change == "overallocated":
        row["named_memory"]["allocations"][0]["storage_bytes"] = row["named_memory"][
            "named_torch_bytes"
        ] = 101
    else:
        row["actual_forward"][
            {
                "batch": "actual_batch_size",
                "early": "consecutive_actual_decode_steps",
                "eager": "actual_graph_enabled",
                "graph_batch": "graph_replay_batch",
            }[change]
        ] = {"batch": 3, "early": 15, "eager": False, "graph_batch": 8}[change]
    with pytest.raises(ValueError):
        M.validate_snapshot(row, uuid="GPU-test")


def capture_fixture(tmp_path):
    directory = tmp_path / "capture"
    (directory / "memory-hooks").mkdir(parents=True)
    config = {
        "batch_size": 4,
        "input_tokens": 16384,
        "model_core_fingerprint": M.CORE_FINGERPRINT,
    }
    rows = [{"type": "session", "tp_size": 1, "gpu_uuid": "GPU-test", "config": config}]
    rows.extend(
        [snapshot("initialization", "complete"), snapshot("graph_warmup", "complete")]
    )
    # Startup warmup reuses pool index 0; a fresh first chunk resets its epoch.
    rows.extend(
        [
            snapshot("prefill", boundary, batch=1, indices=(0,), length=8, seq_length=8)
            for boundary in ("enter", "exit")
        ]
    )
    for index in range(4):
        for chunk in range(4):
            rows.extend(
                [
                    snapshot(
                        "prefill",
                        boundary,
                        batch=1,
                        indices=(index,),
                        length=4096,
                        seq_length=4096 * (chunk + 1),
                    )
                    for boundary in ("enter", "exit")
                ]
            )
    for _ in range(4):
        rows.extend(
            [snapshot("stable_decode", boundary) for boundary in ("enter", "exit")]
        )
    for sequence, row in enumerate(rows):
        row["sequence"] = sequence
    (directory / "memory-hooks/memory-test.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    capture = {
        "status": "captured_pending_memory_review",
        "source_fingerprint": M.CORE_FINGERPRINT,
        "config": config,
        "arm": "baseline",
        "variant": "cpu",
        "server_command": [
            "python",
            "memory_server.py",
            "--chunked-prefill-size",
            "4096",
        ],
    }
    (directory / "memory-capture.json").write_text(
        json.dumps(capture), encoding="utf-8"
    )
    return directory, rows


def test_full_memory_review_uses_actual_prefill_epoch_and_transient_high_water(
    tmp_path,
):
    directory, rows = capture_fixture(tmp_path)
    result = M.review(directory, tmp_path / "review")
    assert result["status"] == "passed" and result["actual_batch"] == 4
    assert len([row for row in result["rows"] if row["phase"] == "prefill"]) == 32
    assert {
        interval["transient_allocator_high_water_bytes"]
        for interval in result["allocator_intervals"]
    } == {50}
    assert (tmp_path / "review/memory-owners.csv").is_file()
    assert all(row["sequence"] not in (3, 4) for row in result["rows"])
    assert [row["sequence"] for row in result["serving_warmup_rows"]] == [3, 4]
    assert result["prefill_scope"]["chunked_prefill_size"] == 4096
    assert result["prefill_scope"]["cohort_coverage_tokens"] == {
        0: 16384,
        1: 16384,
        2: 16384,
        3: 16384,
    }
    assert all(
        row["phase"] == "serving_warmup" for row in result["serving_warmup_rows"]
    )
    assert len(result["serving_warmup_allocator_intervals"]) == 1


def test_serving_warmup_peak_and_owners_are_separate_from_real_workload(tmp_path):
    directory, rows = capture_fixture(tmp_path)
    for row in rows[3:5]:
        row["actual_forward"]["extend_lengths"] = [64]
        row["actual_forward"]["sequence_lengths"] = [64]
        row["allocator"]["allocated_bytes"] = 900
        row["allocator"]["reserved_bytes"] = 1200
        row["allocator"]["peak_allocated_bytes"] = 1000
        row["allocator"]["peak_reserved_bytes"] = 1200
    (directory / "memory-hooks/memory-test.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    result = M.review(directory, tmp_path / "review")
    assert result["phase_totals"]["prefill"]["allocated_bytes"] == {
        "mean": 100,
        "max": 100,
    }
    assert result["phase_totals"]["prefill"]["peak_allocated_bytes"] == {
        "mean": 150,
        "max": 150,
    }
    assert result["serving_warmup_rows"][1]["peak_allocated_bytes"] == 1000
    assert all(row["sequence"] not in (3, 4) for row in result["named_snapshots"])
    with (tmp_path / "review/memory-owners.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        owners = list(csv.DictReader(stream))
    assert {row["phase"] for row in owners if row["sequence"] in ("3", "4")} == {
        "serving_warmup"
    }
    assert (tmp_path / "review/memory-serving-warmup.csv").is_file()


def test_exact_nested_Quest_aliases_reclassify_storage_without_adding_bytes():
    import memory_matrix as matrix

    def group(index, name, size):
        return {
            "allocation_group": index,
            "storage_bytes": size,
            "device": "cuda:0",
            "alias_names": [name],
        }

    original = {
        "named_torch_bytes": 100,
        "allocations": [
            group(0, "attention_backend.decode_backend.quest.page_k_bounds", 60),
            group(
                1,
                "attention_backend.decode_backend.quest.bounds_tier.cached_bounds",
                20,
            ),
            group(2, "attention_backend.decode_backend.quest._summary_req_indices", 4),
            group(3, "attention_backend.decode_backend.quest_like.workspace", 8),
            group(4, "attention_backend.workspace.quest_scratch", 8),
        ],
    }
    before = copy.deepcopy(original)
    normalized, receipt = M.quest_cache_aliases(original)
    assert original == before
    assert normalized["named_torch_bytes"] == original["named_torch_bytes"]
    assert [v["storage_bytes"] for v in normalized["allocations"]] == [60, 20, 4, 8, 8]
    assert len(normalized["allocations"]) == len(original["allocations"])
    assert matrix.allocation_categories(original)["unique_backend_bytes"] == 100
    categories = matrix.allocation_categories(normalized)
    assert categories["cache_bytes"] == 80 and categories["unique_backend_bytes"] == 20
    assert receipt[0]["added_cache_aliases"] == ["quest.page_k_bounds"]
    assert receipt[1]["added_cache_aliases"] == ["quest_summary_tier.cached_bounds"]
    again, repeat_receipt = M.quest_cache_aliases(normalized)
    assert again == normalized and repeat_receipt == []


def test_review_applies_nested_Quest_aliases_and_retains_raw_capture_identity(tmp_path):
    directory, rows = capture_fixture(tmp_path)
    for row in rows[1:]:
        row["named_memory"]["allocations"][0]["alias_names"] = [
            "attention_backend.decode_backend.quest.page_k_bounds"
        ]
    hooks = directory / "memory-hooks/memory-test.jsonl"
    hooks.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    original_identity = M.identity(hooks)
    result = M.review(directory, tmp_path / "review")
    assert result["hook_stream_identity"] == original_identity == M.identity(hooks)
    assert result["cache_alias_normalization"]["allocation_bytes_unchanged"] is True
    assert len(result["cache_alias_normalization"]["receipts"]) == len(rows) - 1
    for row in result["named_snapshots"]:
        assert row["named_memory"]["named_torch_bytes"] == 64
        assert (
            "quest.page_k_bounds"
            in row["named_memory"]["allocations"][0]["alias_names"]
        )


@pytest.mark.parametrize(
    "change",
    [
        "ambiguous_short",
        "missing_chunk_setting",
        "duplicate_chunk_setting",
        "wrong_sequence",
        "different_forward",
        "wrong_chunk",
    ],
)
def test_prefill_scope_rejects_ambiguous_or_unproven_workload_chunks(tmp_path, change):
    directory, rows = capture_fixture(tmp_path)
    capture_path = directory / "memory-capture.json"
    capture = json.loads(capture_path.read_text(encoding="utf-8"))
    if change == "missing_chunk_setting":
        capture["server_command"] = ["python", "memory_server.py"]
    elif change == "duplicate_chunk_setting":
        capture["server_command"] += ["--chunked-prefill-size=4096"]
    elif change == "ambiguous_short":
        for row in rows[3:5]:
            row["actual_forward"]["sequence_lengths"] = [128]
            row["actual_forward"]["extend_lengths"] = [128]
    elif change == "wrong_sequence":
        for row in rows[7:9]:
            row["actual_forward"]["sequence_lengths"] = [12288]
    elif change == "different_forward":
        rows[5]["actual_forward"]["forward_pass_id"] = 10
        rows[6]["actual_forward"]["forward_pass_id"] = 11
    else:
        for row in rows[5:7]:
            row["actual_forward"]["extend_lengths"] = [2048]
    capture_path.write_text(json.dumps(capture), encoding="utf-8")
    (directory / "memory-hooks/memory-test.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        M.review(directory, tmp_path / "review")


@pytest.mark.parametrize(
    "change",
    [
        "missing_prefill",
        "missing_probe",
        "peak_reset",
        "missing_graph_pool",
        "changed_cohort",
    ],
)
def test_full_review_rejects_incomplete_or_changed_actual_phase_scope(tmp_path, change):
    directory, rows = capture_fixture(tmp_path)
    if change == "missing_prefill":
        next(
            row
            for row in rows
            if row.get("phase") == "prefill"
            and row.get("boundary") == "exit"
            and row["actual_forward"]["request_pool_indices"] == [3]
        )["actual_forward"]["extend_lengths"] = [1]
    elif change == "missing_probe":
        rows[-1]["phase"] = "prefill"
        rows[-1]["hook"] = "ModelRunner.forward:exit"
        rows[-1]["actual_forward"]["mode"] = "prefill"
    elif change == "peak_reset":
        rows[-2]["peak_reset_after_snapshot"] = False
    elif change == "missing_graph_pool":
        rows[-1]["graph_pool"]["status"] = "not_observed"
    else:
        rows[-1]["actual_forward"]["request_pool_indices"] = [0, 1, 2, 5]
    (directory / "memory-hooks/memory-test.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
    )
    with pytest.raises(ValueError):
        M.review(directory, tmp_path / "review")


def test_all_eight_reviewed_paths_keep_unique_groups_and_Dense_net_deltas(tmp_path):
    import memory_matrix as matrix

    mapping = {}
    for alias, (arm, variant) in matrix.PATHS.items():
        directory, rows = capture_fixture(tmp_path / alias)
        config = {
            "batch_size": 4,
            "input_tokens": 16384,
            "physical_compute_slots": 98304,
            "output_tokens": 64,
            "model": "/models/synthetic",
            "revision": "synthetic",
            "model_core_fingerprint": M.CORE_FINGERPRINT,
            "correctness_receipt": {"sha256": "synthetic"},
            "workload_identity": {"sha256": "synthetic"},
        }
        rows[0]["config"] = config
        cache_bytes = 32 if alias == "dense" else 64 if alias == "hbm-quest" else 48
        backend_bytes = (
            8 if "resident-full" in arm else 16 if variant in ("hbm", "dense") else 24
        )
        for row in rows[1:]:
            row["named_memory"]["allocations"] = [
                {
                    "allocation_group": 0,
                    "storage_bytes": 16,
                    "device": "cuda:0",
                    "alias_names": ["model_parameters.weight"],
                },
                {
                    "allocation_group": 1,
                    "storage_bytes": cache_bytes,
                    "device": "cuda:0",
                    "alias_names": ["kv_pool.k_buffer", "attention_backend.cache_view"],
                },
                {
                    "allocation_group": 2,
                    "storage_bytes": backend_bytes,
                    "device": "cuda:0",
                    "alias_names": ["attention_backend.workspace"],
                },
            ]
            row["named_memory"]["named_torch_bytes"] = 16 + cache_bytes + backend_bytes
            row["named_memory"]["named_external_hbm_bytes"] = (
                16 if arm.startswith("gpucommand-") else 0
            )
        capture = {
            "status": "captured_pending_memory_review",
            "source_fingerprint": M.CORE_FINGERPRINT,
            "config": config,
            "arm": arm,
            "variant": variant,
            "server_command": [
                "python",
                "memory_server.py",
                "--chunked-prefill-size",
                "4096",
            ],
        }
        (directory / "memory-capture.json").write_text(
            json.dumps(capture), encoding="utf-8"
        )
        (directory / "memory-hooks/memory-test.jsonl").write_text(
            "\n".join(json.dumps(row) for row in rows), encoding="utf-8"
        )
        M.review(directory, directory / "review")
        mapping[alias] = str(directory)
    result = matrix.summarize(tmp_path, tmp_path / "matrix", capture_map=mapping)
    assert result["status"] == "passed"
    assert len(result["paths"]) == 8 and len(result["phase_boundary_rows"]) == 56
    baseline = next(
        row
        for row in result["phase_boundary_rows"]
        if row["arm_alias"] == "baseline"
        and row["phase"] == "prefill"
        and row["boundary"] == "after"
    )
    assert baseline["relative_dense_delta"]["named_cache_bytes"] == 16
    fused = next(
        row
        for row in result["phase_boundary_rows"]
        if row["arm_alias"] == "resident-full"
        and row["phase"] == "stable_decode"
        and row["boundary"] == "after"
    )
    assert fused["relative_dense_delta"]["unique_backend_bytes"] == -8
    assert fused["graph_pool_allocated_bytes"] == 16
    assert (tmp_path / "matrix/memory-matrix.csv").is_file()
