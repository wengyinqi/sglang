"""Portable experiment contracts; these fixtures are not model/GPU evidence."""

import importlib.util
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(
        "giga_index_test_" + name, ROOT / path
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


CAMPAIGN = load("campaign", "benchmark/gigachat4/kindex_campaign.py")
COHORT = load("cohort", "benchmark/gigachat4/kindex_cohort.py")
WORKER = load("worker", "benchmark/gigachat4/kindex_worker.py")
CAPACITY = load("capacity", "benchmark/gigachat4/kindex_capacity.py")
MEMORY = load("memory", "benchmark/gigachat4/kindex_memory.py")
DIAGNOSTICS = load("diagnostics", "benchmark/gigachat4/kindex_diagnostics.py")
REVIEW = load("review", "benchmark/gigachat4/kindex_review.py")


def test_cohort_validates_effective_scheduler_prefill_interval():
    scheduler = SimpleNamespace(
        server_args=SimpleNamespace(
            tp_size=1,
            dp_size=1,
            pp_size=1,
            disable_overlap_schedule=True,
            disaggregation_mode="null",
            speculative_algorithm=None,
            prefill_decode_interval=None,
            enable_mixed_chunk=False,
        ),
        prefill_decode_interval=0,
    )
    COHORT.validate_cohort_scheduler(scheduler)
    scheduler.prefill_decode_interval = 22
    with pytest.raises(ValueError, match="prefill_decode_interval=0"):
        COHORT.validate_cohort_scheduler(scheduler)


@pytest.mark.parametrize("arm", CAMPAIGN.ARMS)
def test_recipes_preserve_giga_and_explicit_transport(arm):
    stage = CAMPAIGN.recipe(arm, ratio=8)
    config = stage["variants"]["cpu"]["hisparse_config"]
    assert stage["family"] == "gigachat4" and stage["tp_size"] == 1
    assert config["top_k"] == 2048 and config["device_buffer_size"] == 4096
    assert config["host_to_device_ratio"] == 8
    if arm == "resident":
        assert not CAMPAIGN.INDEX_KEYS & config.keys()
    else:
        assert config["index_cache_transfer_backend"] == "gpu_commands"
        assert config["index_cache_prefetch_mode"] == (
            "on_demand" if arm == "on-demand" else "lookahead"
        )
        assert config["index_cache_protect"] is False
        assert config["index_cache_segment_bytes"] == 1048576


def test_three_arm_schedule_balances_each_order_position():
    blocks = CAMPAIGN.schedule(3, 1729)
    assert len(blocks) == 3
    assert all(
        {block["arm_order"][position] for block in blocks} == set(CAMPAIGN.ARMS)
        for position in range(3)
    )
    with pytest.raises(ValueError):
        CAMPAIGN.schedule(2, 1)


def test_fixed_request_state_capacity_launcher():
    import sys

    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--max-running-requests",
        "4",
        "--cuda-graph-max-bs-decode",
        "4",
    ]
    result = WORKER.launch_command(command, 32)
    assert result[2] == "benchmark.gigachat4.kindex_server"
    assert result[result.index("--max-running-requests") + 1] == "32"
    assert result[result.index("--max-mamba-cache-size") + 1] == "32"
    assert command[2] == "sglang.launch_server"
    with pytest.raises(ValueError):
        WORKER.launch_command(command + ["--max-running-requests", "8"], 32)


def test_scoped_hold_preserves_plan_staging_and_prefill():
    class Scheduler:
        def __init__(self):
            self.server_args = SimpleNamespace(
                tp_size=1,
                dp_size=1,
                pp_size=1,
                disable_overlap_schedule=True,
                disaggregation_mode="null",
                speculative_algorithm=None,
            )
            self.waiting_queue, self.chunked_req = [object()], None
            self.prefill_decode_interval = 0
            self.hisparse_coordinator = SimpleNamespace(
                has_ongoing_staging=lambda: False
            )
            self.mutations, self.staging_collections = 0, 0
            self.prefill = None

        def get_new_batch_prefill(self, running):
            return SimpleNamespace(batch_to_run=self.prefill, running_batch=running)

        def update_running_batch(self, running):
            self.mutations += 1
            return running

        def get_next_batch_to_run(self, running, last):
            self.staging_collections += 1
            prefill = self.get_new_batch_prefill(running)
            batch = prefill.batch_to_run or self.update_running_batch(
                prefill.running_batch
            )
            return SimpleNamespace(
                batch_to_run=batch, running_batch=prefill.running_batch
            )

    COHORT.install(Scheduler, enabled=True)
    scheduler, running = Scheduler(), object()
    result = scheduler.get_next_batch_to_run(running, None)
    assert result.batch_to_run is None and result.running_batch is running
    assert scheduler.mutations == 0 and scheduler.staging_collections == 1
    # Calls outside get_next_batch retain lifecycle/cleanup behavior.
    assert scheduler.update_running_batch(running) is running
    scheduler.waiting_queue = []
    assert scheduler.get_next_batch_to_run(running, None).batch_to_run is running
    assert scheduler.staging_collections == 2


def test_hold_timeout_and_actual_prefill_progress():
    now = [0.0]
    hold = COHORT.DecodeHold(enabled=True, timeout=10, clock=lambda: now[0])
    scheduler = SimpleNamespace(
        waiting_queue=[object()], chunked_req=None, hisparse_coordinator=None
    )
    with hold.decision():
        assert hold.should_hold(scheduler)
        now[0] = 9
        hold.prefill_progress(
            SimpleNamespace(
                batch_to_run=SimpleNamespace(
                    forward_mode=SimpleNamespace(is_extend=lambda: True)
                )
            )
        )
        now[0] = 18
        assert hold.should_hold(scheduler)
        now[0] = 20
        with pytest.raises(TimeoutError):
            hold.should_hold(scheduler)


@pytest.mark.parametrize(
    "arm,index_layers", [("resident", 8), ("on-demand", 2), ("lookahead", 2)]
)
def test_owner_budget_fits_cache_geometry_but_keeps_backend_outside_slope(
    arm, index_layers
):
    cell = 8 * 1152 + index_layers * 132 * 8 + 64
    fixed = 33 * 49.125 * 2**20
    points = [
        {
            "client_concurrency": concurrency,
            "physical_compute_slots": physical,
            "cache_bytes": int(fixed) + cell * physical,
            "backend_bytes": concurrency * 1000,
            "external_bytes": 2**21 if index_layers == 2 else 0,
        }
        for concurrency, physical in zip(CAPACITY.CONCURRENCIES, CAPACITY.PHYSICAL)
    ]
    result = CAPACITY.calibrated_geometry(points, arm, 3 * 2**30)
    assert result["cache_bytes_per_physical_slot"]["numerator"] == cell
    assert result["worst_measured_backend_bytes"] == 24000
    assert result["selected_physical_slots"] % 64 == 0
    assert result["source_geometry"]["gdn_state_slots"] == 33
    points[1]["cache_bytes"] += 1
    with pytest.raises(ValueError, match="not affine"):
        CAPACITY.calibrated_geometry(points, arm, 3 * 2**30)


def test_named_budget_excludes_model_and_counts_native_once():
    record = {
        "storages": [
            {
                "allocation_group": 0,
                "device": "cuda:0",
                "storage_bytes": 100,
                "components": ["compute_kv", "attention_backend_owned"],
            },
            {
                "allocation_group": 1,
                "device": "cuda:0",
                "storage_bytes": 10000,
                "components": ["model_weights"],
            },
            {
                "allocation_group": 2,
                "device": "cpu",
                "storage_bytes": 1000,
                "components": ["indexer_backing_keys_scales"],
            },
            {
                "allocation_group": 3,
                "device": "cuda:0",
                "storage_bytes": 20,
                "components": ["graph_live_owned"],
            },
        ],
        "native_external_allocations": [
            {
                "allocation_id": "rm",
                "device_type": "cuda",
                "bytes": 2097152,
                "included_in_tensor_inventory": False,
            }
        ],
    }
    budget = MEMORY.named_budget(record)
    assert budget["tensor_bytes"] == 100 and budget["total_bytes"] == 2097252
    record["native_external_allocations"] *= 2
    with pytest.raises(ValueError):
        MEMORY.named_budget(record)


def test_nsight_uses_actual_nvtx_forwards_and_correlations(tmp_path):
    path = tmp_path / "trace.sqlite"
    connection = sqlite3.connect(path)
    connection.executescript("""
        CREATE TABLE StringIds(id INTEGER,value TEXT);
        CREATE TABLE NVTX_EVENTS(start INTEGER,end INTEGER,globalTid INTEGER,text TEXT,textId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_RUNTIME(start INTEGER,end INTEGER,globalTid INTEGER,nameId INTEGER,correlationId INTEGER);
        CREATE TABLE CUPTI_ACTIVITY_KIND_KERNEL(start INTEGER,end INTEGER,deviceId INTEGER,streamId INTEGER,correlationId INTEGER,demangledName INTEGER);
    """)
    connection.executemany(
        "INSERT INTO StringIds VALUES (?,?)",
        [(1, "cudaGraphLaunch"), (2, "xm_index_pages::produce_pages_kernel")],
    )
    ids = ["a", "b", "c", "d"]
    trace = []
    for sequence in range(16):
        start = sequence * 1000
        metadata = json.dumps(
            {"sequence": sequence, "actual_batch": 4, "request_ids": ids}
        )
        connection.execute(
            "INSERT INTO NVTX_EVENTS VALUES (?,?,?,?,?)",
            (start, start + 500, 1, "giga-index-decode|" + metadata, None),
        )
        connection.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_RUNTIME VALUES (?,?,?,?,?)",
            (start + 100, start + 120, 1, 1, sequence + 100),
        )
        connection.execute(
            "INSERT INTO CUPTI_ACTIVITY_KIND_KERNEL VALUES (?,?,?,?,?,?)",
            (start + 600, start + 700, 0, 1, sequence + 100, 2),
        )
        trace.append(
            {"sequence": sequence, "forward_mode": "decode", "request_ids": ids}
        )
    connection.commit()
    connection.close()
    profile = {
        "status": "captured_pending_role_analysis",
        "profiled_request_ids": ids,
        "configured_decode_steps": 96,
        "artifacts": [{"path": str(path), "sha256": CAMPAIGN.CHECK.sha(path)}],
    }
    result = DIAGNOSTICS.analyze(path, profile, [trace])
    assert result["observed_forward_count"] == 16
    assert result["roles"]["gpu_dma_command_producer"]["us_per_observed_forward"] == 0.1
    assert result["kernel_inventory"][0]["invocations"] == 16
    trace[3]["request_ids"] = ["e"]
    with pytest.raises(ValueError):
        DIAGNOSTICS.analyze(path, profile, [trace])


def test_unprotected_gpu_commands_accept_zero_priority_checkpoints(tmp_path):
    statistics = {
        "transfer_backend": "gpu_commands",
        "prefetch_mode": "on_demand",
        "command_producer": "gpu_commands",
        "publication_backend": "hopper_rm_gpfifo",
        "doorbell_backend": "hopper_usermode_mmio",
        "gpu_counters_synchronized": True,
        "host_memcpy_api_calls": 0,
        "errors": 0,
        "gpu_errors": 0,
        "priority_enabled": False,
        "gpu_generated_checkpoint_commands": 0,
        "gpu_generated_copy_commands": 4,
        "gpu_generated_command_dwords": 64,
        "cpu_publication_batches": 2,
        "doorbell_writes": 2,
        "h2d_bytes": 2 * 8448,
        "d2h_bytes": 2 * 8448,
        "submitted_h2d_bytes": 2 * 8448,
        "submitted_d2h_bytes": 2 * 8448,
        "gpu_h2d_copy_commands": 2,
        "gpu_d2h_copy_commands": 2,
        "gpu_produced_h2d_copy_commands": 2,
        "gpu_produced_d2h_copy_commands": 2,
        "submitted_bytes": 4 * 8448,
        "completed_bytes": 4 * 8448,
    }
    path = tmp_path / "kindex-worker-1.jsonl"
    path.write_text(
        json.dumps(
            {
                "type": "index_cache_statistics",
                "after_sequence": 99,
                "statistics": statistics,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    report = {"groups": [{"variant": "cpu", "trace_dir": str(tmp_path)}]}
    assert REVIEW.native_proof(report, "on-demand")["status"] == "passed"
    statistics["priority_enabled"] = True
    path.write_text(
        json.dumps(
            {
                "type": "index_cache_statistics",
                "after_sequence": 99,
                "statistics": statistics,
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="checkpoints"):
        REVIEW.native_proof(report, "on-demand")


def test_native_segment_and_queue_match_core_bounds():
    for segment in (0, 0x80000000):
        with pytest.raises(ValueError):
            CAMPAIGN.recipe("lookahead", segment=segment)
    for depth in (1, 1025):
        with pytest.raises(ValueError):
            CAMPAIGN.recipe("lookahead", queue_depth=depth)
    assert CAMPAIGN.recipe("lookahead", segment=1, queue_depth=1024)


def test_real_campaign_plan_and_nine_calibration_shapes(tmp_path, monkeypatch):
    gate_tests = load(
        "fixture", "test/manual/gigachat/test_real_workload_correctness.py"
    )
    workload, unused = gate_tests.fixture(tmp_path, count=32, lengths=(16384, 32768))
    args = CAMPAIGN.parse_args(
        [
            "--model",
            str(tmp_path / "model"),
            "--workload",
            str(workload),
            "--output-dir",
            str(tmp_path / "index-plan"),
        ]
    )
    monkeypatch.setattr(
        CAMPAIGN.CHECK,
        "source_fingerprint",
        lambda repo: {"sha256": "a" * 64, "files": 10},
    )
    planned = CAMPAIGN.make_plan(args)
    assert len(planned["correctness"]) == 6
    assert sum(len(block["cases"]) for block in planned["paired_blocks"]) == 9
    assert len(planned["diagnostics"]) == 6
    assert all(
        "--cohort-hold" in case["command"]
        for block in planned["paired_blocks"]
        for case in block["cases"]
    )
    calibration = CAPACITY.calibration_plan(args)
    assert len(calibration["cases"]) == 9
    assert {
        (case["client_concurrency"], case["requested_physical_slots"])
        for case in calibration["cases"]
    } == set(zip((8, 16, 24), (65536, 98304, 131072)))
    for case in calibration["cases"]:
        command = case["command"]
        assert command[command.index("--cohort-hold") + 1] == "0"
        assert command[command.index("--num-prompts") + 1] == "32"
        assert "--calibration-mode" in command


def test_http_launcher_forwards_importable_scheduler_from_profile_runpy(monkeypatch):
    import pickle
    import sys
    from types import ModuleType
    from benchmark.gigachat4 import kindex_server

    fake = ModuleType("sglang.srt.entrypoints.http_server")
    calls = []

    def launch(server_args, *, run_scheduler_process_func=None):
        calls.append((server_args, run_scheduler_process_func))

    fake.launch_server = launch
    package = ModuleType("sglang.srt.entrypoints")
    package.http_server = fake
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints", package)
    monkeypatch.setitem(sys.modules, "sglang.srt.entrypoints.http_server", fake)
    monkeypatch.setattr(sys, "argv", ["test"])

    def run_module(name, *, run_name):
        assert name == "sglang.launch_server" and run_name == "__main__"
        fake.launch_server("actual-http-server-args")

    monkeypatch.setattr(kindex_server.runpy, "run_module", run_module)
    kindex_server.main()
    assert calls == [("actual-http-server-args", kindex_server.run_scheduler)]
    assert (
        calls[0][1].__module__
        == "benchmark.gigachat4.kindex_server"
    )
    assert (
        pickle.loads(pickle.dumps(calls[0][1]))
        is kindex_server.run_scheduler
    )


def test_actual_worker_dry_plan_applies_fixed_capacity(tmp_path, monkeypatch):
    gate_tests = load(
        "worker_fixture", "test/manual/gigachat/test_real_workload_correctness.py"
    )
    workload, options = gate_tests.fixture(tmp_path, count=2, lengths=(16384, 32768))
    stage = tmp_path / "native-stage.json"
    stage.write_text(json.dumps(CAMPAIGN.recipe("lookahead")), encoding="utf-8")
    options[options.index("--stage") + 1] = str(stage)
    monkeypatch.setattr(WORKER.sys, "argv", ["test"])
    assert (
        WORKER.main(
            [
                "--task",
                "real-correctness",
                "--request-capacity",
                "32",
                "--cohort-hold",
                "0",
                *options,
            ]
        )
        == 0
    )
    report = CAMPAIGN.read(tmp_path / "result/manifest.json")
    for group in report["groups"]:
        command = group["server_command"]
        assert command[2] == "benchmark.gigachat4.kindex_server"
        assert command[command.index("--max-running-requests") + 1] == "32"
        assert command[command.index("--max-mamba-cache-size") + 1] == "32"
    assert CAMPAIGN.read(tmp_path / "result/kindex-worker.json")["status"] == "planned"
