"""Benchmark launcher installed independently in spawned scheduler workers."""

import hashlib
import json
import os
import runpy
import sys
import time
from functools import partial
from pathlib import Path


def emit(record):
    root = os.environ.get("SGLANG_GIGA_KINDEX_RECEIPT_DIR")
    if root:
        directory = Path(root)
        directory.mkdir(parents=True, exist_ok=True)
        with (directory / f"kindex-worker-{os.getpid()}.jsonl").open(
            "a", encoding="utf-8"
        ) as stream:
            stream.write(
                json.dumps({"host_monotonic_ns": time.monotonic_ns(), **record}) + "\n"
            )


def install_memory_observer():
    if not os.environ.get("SGLANG_EXPERIMENT_MEMORY_DIR"):
        return
    from sglang.srt.observability import experiment_memory as memory
    from sglang.srt.observability import experiment_memory_observer as observer

    original_capture = memory.capture_memory_snapshot
    original_class = observer.ExperimentMemoryObserver

    class IndexMemoryObserver(original_class):
        def __init__(self, runner, *args, **kwargs):
            self._giga_stable_count = 0
            self._giga_members = None
            self._giga_measurement = False
            self._giga_last_batch = None
            original_capture_local = original_capture

            def capture(context, trees, **options):
                options["device_types"] = ("cuda", "cpu")
                record = original_capture_local(context, trees, **options)
                record["native_external_allocations"] = (
                    memory.collect_indexer_external_allocations(
                        "gigachat4", model_runner=runner
                    )
                )
                return record

            memory.capture_memory_snapshot = capture
            super().__init__(runner, *args, **kwargs)

        def begin_phase(self, phase, metadata=None):
            if phase == "idle":
                metadata = {
                    **(metadata or {}),
                    "measured_workload": self._giga_measurement,
                }
            super().begin_phase(phase, metadata)

        def before_forward(self, batch):
            marker = (
                Path(os.environ["SGLANG_EXPERIMENT_MEMORY_DIR"])
                / "measurement-start.json"
            )
            self._giga_measurement = marker.is_file()
            lengths = getattr(batch, "seq_lens_cpu", None)
            if lengths is None:
                lengths = getattr(batch, "seq_lens", None)
                lengths = lengths.detach().cpu() if lengths is not None else []
            lengths = lengths.tolist() if hasattr(lengths, "tolist") else list(lengths)
            rows = getattr(batch, "req_pool_indices", None)
            rows = rows.detach().cpu().tolist() if rows is not None else []
            members = tuple(sorted(int(value) for value in rows))
            mode = batch.forward_mode
            phase = (
                "decode"
                if mode.is_decode()
                else "prefill"
                if mode.is_extend()
                else "idle"
            )
            metadata = {
                "actual_batch": int(batch.batch_size),
                "request_pool_members": list(members),
                "seq_lens": [int(value) for value in lengths],
                "live_history_tokens": sum(lengths) or None,
                "forward_mode": mode.name.lower(),
                "measured_workload": self._giga_measurement,
            }
            stable = (
                self._phase == "stable_decode"
                and phase == "decode"
                and members == self._giga_members
            )
            if stable:
                metadata["stable_request_set_verified_steps"] = 16
            if not stable and self._phase != phase:
                self.begin_phase(phase, metadata)
                self.checkpoint(final=False)
            else:
                self._metadata = metadata
            if phase != "decode" or members != self._giga_members or len(members) != 4:
                self._giga_stable_count = 0
            self._giga_members, self._giga_last_batch = members, batch

        def after_forward(self, output):
            if self._phase == "stable_decode":
                self.torch.cuda.synchronize(self.device)
                self._steps += 1
                self._metadata["actual_cuda_graph"] = bool(output.can_run_graph)
                if not output.can_run_graph:
                    raise ValueError("Stable memory window lost CUDA Graph execution")
                if self._steps in {1, 16, 32, 64}:
                    self.checkpoint(final=False)
                return
            super().after_forward(output)
            if (
                self._phase == "decode"
                and self._giga_measurement
                and len(self._giga_members or ()) == 4
                and output.can_run_graph
            ):
                self._giga_stable_count += 1
                if self._giga_stable_count == 16:
                    metadata = {
                        **self._metadata,
                        "stable_request_set_verified_steps": 16,
                    }
                    self.begin_phase("stable_decode", metadata)
                    self.checkpoint(final=False)
            else:
                self._giga_stable_count = 0

        def finish_idle(self):
            if self._phase == "stable_decode":
                self.checkpoint(final=True)
                self.begin_phase(
                    "idle",
                    {
                        "actual_batch": 0,
                        "request_pool_members": [],
                        "seq_lens": [],
                        "measured_workload": self._giga_measurement,
                    },
                )
                self.checkpoint(final=True)
            else:
                super().finish_idle()

    observer.ExperimentMemoryObserver = IndexMemoryObserver


def run_scheduler(*args, **kwargs):
    from benchmark.gigachat4.kindex_cohort import install
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process

    enabled = os.environ.get("SGLANG_GIGA_KINDEX_COHORT_HOLD", "0") == "1"
    install(Scheduler, enabled=enabled, emit=emit)
    original_idle = Scheduler.on_idle

    def idle(scheduler, *values, **options):
        timer = getattr(scheduler, "mpu_stage_timer", None)
        sequence = getattr(timer, "_sequence", 0)
        # Publish the idle benchmark records before the normal timing flush
        # tells clients that they can close this scheduler.
        if scheduler.is_fully_idle() and sequence != getattr(
            scheduler, "_giga_index_stats_sequence", -1
        ):
            runner = scheduler.tp_worker.model_runner
            pool = getattr(
                runner.token_to_kv_pool, "full_kv_pool", runner.token_to_kv_pool
            )
            cache = getattr(pool, "index_key_cache", None)
            engine = getattr(cache, "engine", None)
            if engine is not None:
                method = getattr(cache, "statistics", None)
                statistics = (
                    method(synchronize=True)
                    if callable(method)
                    else engine.statistics(synchronize=True)
                )
                statistics.update(
                    transfer_backend="gpu_commands",
                    prefetch_mode=cache.mode,
                    index_page_bytes=8448,
                    stage_count=2,
                    layers=cache.layers,
                    page_capacity=cache.pages,
                )
                emit(
                    {
                        "type": "index_cache_statistics",
                        "after_sequence": sequence - 1,
                        "statistics": statistics,
                    }
                )
            if os.environ.get("SGLANG_GIGA_KINDEX_OWNER_CAPTURE") == "1":
                from sglang.srt.observability import experiment_memory as memory

                trees = memory.collect_model_tensor_trees(
                    "gigachat4", model_runner=runner
                )
                regions = memory.collect_model_logical_regions(
                    "gigachat4", model_runner=runner
                )
                capacity = (
                    timer._capacity_provider()
                    if timer and timer._capacity_provider
                    else None
                )
                record = memory.capture_memory_snapshot(
                    {
                        "family": "gigachat4",
                        "phase": "initial" if sequence == 0 else "idle",
                        "snapshot_id": f"index-owner:{sequence}",
                        "actual_batch": 0,
                    },
                    trees,
                    regions=regions,
                    device_types=("cuda", "cpu"),
                )
                record["native_external_allocations"] = (
                    memory.collect_indexer_external_allocations(
                        "gigachat4", model_runner=runner
                    )
                )
                emit(
                    {
                        "type": "index_owner_snapshot",
                        "after_sequence": sequence - 1,
                        "capacity": capacity,
                        "snapshot": record,
                    }
                )
            scheduler._giga_index_stats_sequence = sequence
        return original_idle(scheduler, *values, **options)

    Scheduler.on_idle = idle
    if os.environ.get("SGLANG_PROFILE_V2") == "1":
        original_run = Scheduler.run_batch

        def run_batch(scheduler, batch, *values, **options):
            if not batch.forward_mode.is_decode():
                return original_run(scheduler, batch, *values, **options)
            import torch

            timer = getattr(scheduler, "mpu_stage_timer", None)
            metadata = {
                "sequence": getattr(timer, "_sequence", None),
                "actual_batch": batch.batch_size(),
                "request_ids": sorted(req.rid for req in batch.reqs),
            }
            torch.cuda.nvtx.range_push(
                "giga-index-decode|" + json.dumps(metadata, separators=(",", ":"))
            )
            try:
                return original_run(scheduler, batch, *values, **options)
            finally:
                torch.cuda.nvtx.range_pop()

        Scheduler.run_batch = run_batch
    install_memory_observer()
    emit(
        {
            "type": "index_benchmark_installed",
            "cohort_hold": enabled,
            "request_capacity": int(
                os.environ.get("SGLANG_GIGA_KINDEX_REQUEST_CAPACITY", "32")
            ),
            "launcher_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
    )
    return run_scheduler_process(*args, **kwargs)


def main():
    from benchmark.gigachat4 import kindex_server as registered
    from sglang.srt.entrypoints import http_server

    # A canonical module symbol remains picklable when Nsight starts this
    # launcher through a Python -c/runpy wrapper.
    # HTTP launch binds its scheduler default independently of Engine's class
    # attribute, so pass the benchmark worker through the actual HTTP entry.
    http_server.launch_server = partial(
        http_server.launch_server,
        run_scheduler_process_func=registered.run_scheduler,
    )
    sys.argv[0] = "sglang.launch_server"
    runpy.run_module("sglang.launch_server", run_name="__main__")


if __name__ == "__main__":
    main()
