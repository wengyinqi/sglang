"""External, source-pinned, NON-TIMED source017 trajectory recording adapter.

Every patched original is called once. Observation errors poison evidence but
do not replace original returns/exceptions. Tensor-to-CPU copies synchronize
the diagnostic run and therefore cannot provide performance/capacity results.
The hook records actual ModelRunner forwards, including each Graph replay;
it does NOT claim that Python attention callbacks ran inside those replays.
"""
import atexit
import dataclasses
import functools
import gzip
import hashlib
import importlib.abc
import json
import os
from pathlib import Path
import sys
import threading
import time
from shadow214 import Recipe, SOURCE_COMMIT, MODEL_CONFIG_SHA, canonical, digest, require, exact_int

MARKER = {"source_commit": SOURCE_COMMIT, "source_archive_sha256": "0398ab41b5220aa08fc083a3668541483bd967638270cea31e06cd45a9368e84", "provenance": "git_archive"}
TARGETS = {
    "sglang.srt.mem_cache.memory_pool": "python/sglang/srt/mem_cache/memory_pool.py",
    "sglang.srt.managers.schedule_batch": "python/sglang/srt/managers/schedule_batch.py",
    "sglang.srt.managers.hisparse_coordinator": "python/sglang/srt/managers/hisparse_coordinator.py",
    "sglang.srt.model_executor.model_runner": "python/sglang/srt/model_executor/model_runner.py",
}
ACQUISITION_TARGETS = {
    "sglang.srt.mem_cache.hisparse_memory_pool": "python/sglang/srt/mem_cache/hisparse_memory_pool.py",
    "sglang.srt.layers.attention.flashinfer_hisparse_backend": "python/sglang/srt/layers/attention/flashinfer_hisparse_backend.py",
}


def target_modules(config):
    return {**TARGETS, **(ACQUISITION_TARGETS if config.get("enable_attention_shadow") is True else {})}
CORE_FIELDS = ("input_ids", "req_pool_indices", "seq_lens", "out_cache_loc", "seq_lens_cpu", "seq_lens_sum", "return_logprob", "top_logprobs_nums", "token_ids_logprobs", "orig_seq_lens")
EXTEND_FIELDS = ("extend_num_tokens", "extend_seq_lens", "extend_prefix_lens", "extend_logprob_start_lens", "extend_input_logprob_token_ids")
FORWARD_FIELDS = ("positions", "extend_start_loc", "extend_seq_lens_cpu", "extend_prefix_lens_cpu", "extend_logprob_start_lens_cpu", "num_token_non_padded_cpu")
UNSUPPORTED = ("multimodal_inputs", "mm_inputs", "encoder_lens", "encoder_out_cache_loc", "input_embeds", "replace_embeds", "replace_positions", "token_type_ids", "mamba_track_indices", "mamba_track_mask", "mamba_track_seqlens", "spec_info", "dimensions", "mrope_positions", "ngram_embedding_info", "ne_token_table")


def cpu_value(value):
    if value is None or type(value) in (str, bool, int, float):
        return value
    if isinstance(value, (list, tuple)):
        return [cpu_value(x) for x in value]
    if isinstance(value, dict):
        return {str(k): cpu_value(v) for k, v in value.items()}
    if hasattr(value, "detach"):
        return cpu_value(value.detach().cpu().tolist())
    if hasattr(value, "tolist"):
        return cpu_value(value.tolist())
    if hasattr(value, "name"):
        return value.name.lower()
    raise ValueError("Unserializable required state: " + type(value).__name__)


def mode_name(batch):
    return batch.forward_mode.name.lower()


def batch_snapshot(batch, kind):
    mode = mode_name(batch)
    require(mode in ("extend", "decode"), "Mixed/spec/split/idle cohort mode is not covered")
    for name in UNSUPPORTED:
        require(getattr(batch, name, None) is None, "Unsupported active state: " + name)
    require(not getattr(batch, "has_grammar", False), "Grammar trajectory is not covered")
    loras = getattr(batch, "lora_ids", None)
    require(loras is None or all(x is None for x in loras), "LoRA trajectory is not covered")
    for name in ("global_num_tokens", "global_num_tokens_cpu", "global_num_tokens_gpu", "dp_padding_mode", "attn_cp_metadata", "tbo_children"):
        require(getattr(batch, name, None) is None, "DP/CP/TBO trajectory is not covered: " + name)
    sampling = getattr(batch, "sampling_info", None)
    require(sampling is not None and cpu_value(getattr(sampling, "is_all_greedy", None)) is True, "Actual greedy sampling flag required")
    require(getattr(sampling, "grammars", None) is None and getattr(sampling, "vocab_mask", None) is None, "Unsupported constrained sampling")
    fields = CORE_FIELDS + EXTEND_FIELDS + (FORWARD_FIELDS if kind == "ForwardBatch" else ())
    data = {name: cpu_value(getattr(batch, name, None)) for name in fields}
    require(all(data[name] is not None for name in ("input_ids", "req_pool_indices", "seq_lens", "out_cache_loc", "seq_lens_cpu", "seq_lens_sum")), "Missing core batch tensors")
    data.update(kind=kind, forward_mode=mode, actual_batch=len(data["req_pool_indices"]), sampling_is_all_greedy=True)
    require(data["seq_lens"] == data["seq_lens_cpu"] and data["seq_lens_sum"] == sum(data["seq_lens"]), "Actual CPU/GPU sequence state differs")
    if kind == "ForwardBatch":
        require(data["positions"] is not None, "Missing actual positions")
    return data


def validate_config(config):
    require(config.get("kind") == "source017_non_timed_same_trajectory_recording214_v1", "Wrong recording kind")
    require(config.get("source_marker") == MARKER, "Wrong source017 marker")
    require(config.get("model_config_sha256") == MODEL_CONFIG_SHA, "Wrong Qwen model config")
    require(set(config["module_sha256"]) == set(target_modules(config)), "Unreviewed recording hook targets")
    rows = config.get("request_rows")
    require(rows and [r["input_row"] for r in rows] == list(range(len(rows))), "Incomplete input rows")
    require(len({r["rid"] for r in rows}) == len(rows), "Duplicate RID")
    for row in rows:
        require(row["prompt_ids"] and all(type(x) is int and x >= 0 for x in row["prompt_ids"]), "Missing complete real input token IDs")
        require(row.get("input_sha256") == digest(row["prompt_ids"]), "Input digest mismatch")
    require(config.get("performance_result") is False and config.get("capacity_result") is False, "Recording must be diagnostic")
    require(config.get("expected_output_tokens") == 512, "Full512 output contract required")
    require(config.get("seed") == 1729, "Changed seed")
    if config.get("enable_attention_shadow") is True:
        require(canonical(config.get("diagnostic_recipe")) == canonical(dataclasses.asdict(Recipe())) and config.get("diagnostic_recipe_sha256") == digest(dataclasses.asdict(Recipe())), "Frozen214 full offline recipe differs")
        raw_budget = config.get("raw_evidence_budget", {})
        for name in ("uncompressed_payload_budget_bytes", "index_and_trajectory_budget_bytes", "disk_reserved_free_bytes", "CPU_record_transient_budget_bytes", "CPU_offline_transient_budget_bytes", "CPU_offline_reserved_free_bytes"):
            exact_int(raw_budget.get(name), "Explicit214 raw/offline " + name, 1)
        budgets = config.get("reference_budget", {})
        for name in ("cpu_backing_budget_bytes", "GPU_persistent_bank_budget_bytes", "GPU_transient_workspace_budget_bytes", "CPU_reserved_free_bytes", "GPU_reserved_free_bytes"):
            exact_int(budgets.get(name), "Explicit reference-only " + name, 1)
        nodes = budgets.get("expected_allowed_NUMA_nodes")
        require(nodes and len(set(nodes)) == len(nodes) and all(type(x) is int and x >= 0 for x in nodes), "Explicit original allowed NUMA nodes required")
        need = sum((len(r["prompt_ids"]) + 511) * 48 * 4 * 128 * 2 * 2 for r in rows)
        require(need <= budgets["cpu_backing_budget_bytes"], "Independent CPU backing exceeds explicit reference-only budget")
    return config


class Recorder:
    def __init__(self, config):
        self.config = validate_config(config)
        self.rows = {r["rid"]: r for r in config["request_rows"]}
        self.active, self.generations, self.worker_snapshots = {}, {}, {}
        self.generated = {rid: [] for rid in self.rows}
        self.sequence, self.event_index, self.previous_hash = 0, 0, "0" * 64
        self.invalid, self.closed = [], False
        self.acquisition = None
        self.local, self.lock = threading.local(), threading.RLock()
        output = Path(config["output_dir"]) / ("worker-pid" + str(os.getpid()))
        output.mkdir(parents=True, exist_ok=False)
        self.output_root = output
        self.stream = gzip.open(output / "trajectory214.ndjson.gz", "xt", encoding="utf-8", newline="\n", compresslevel=1) if config.get("compress_record") is True else (output / "trajectory214.ndjson").open("x", encoding="utf-8", newline="\n")
        self.emit("session", config=config, pid=os.getpid(), scope="NON-TIMED diagnostic; original fixed-reference gates unchanged", graph_attention_hook_coverage=False)

    def emit(self, event, **fields):
        with self.lock:
            require(not self.closed, "Record after terminal seal")
            row = {"event": event, "event_index": self.event_index, "monotonic_ns": time.monotonic_ns(), "previous_sha256": self.previous_hash, **fields}
            row["sha256"] = digest(row)
            self.stream.write(canonical(row).decode() + "\n")
            self.stream.flush()
            self.previous_hash = row["sha256"]
            self.event_index += 1

    def observe(self, function):
        try:
            return function()
        except BaseException as error:
            self.invalid.append(type(error).__name__ + ": " + str(error))
            try:
                self.emit("observation_invalid", error=self.invalid[-1])
            except BaseException:
                pass
            return None

    def allocation(self, reqs, before, result):
        if result is None:
            return
        for req, old_slot, slot in zip(reqs, before, result):
            if req.rid not in self.rows:
                continue
            prompt = cpu_value(req.origin_input_ids)
            require(prompt == self.rows[req.rid]["prompt_ids"], "Allocated RID prompt differs")
            if old_slot is None:
                require(slot not in self.active, "Active slot reallocated")
                gen = self.generations.get(slot, 0) + 1
                self.generations[slot] = gen
                self.active[slot] = {"rid": req.rid, "slot": slot, "generation": gen, "input_row": self.rows[req.rid]["input_row"]}
                params = {name: cpu_value(getattr(req.sampling_params, name, None)) for name in ("temperature", "top_p", "top_k", "min_p", "frequency_penalty", "presence_penalty", "repetition_penalty", "ignore_eos", "max_new_tokens", "sampling_seed")}
                self.emit("request_alloc", **self.active[slot], prompt_ids=prompt, sampling_params=params)
                if self.acquisition is not None:
                    self.acquisition.allocated(self.active[slot])
            else:
                require(slot in self.active and self.active[slot]["rid"] == req.rid, "Reused slot/RID differs")
                self.emit("request_slot_reuse", **self.active[slot])

    def identity_for_slots(self, slots):
        require(all(slot in self.active for slot in slots), "Unrecorded RID/slot generation")
        members = [dict(self.active[s]) for s in slots]
        require(len({m["rid"] for m in members}) == len(members), "Duplicate batch RID")
        return members

    def mappings(self, runner, slots, lengths):
        pool, allocator, coordinator = runner.req_to_token_pool, runner.token_to_kv_pool_allocator, runner.hisparse_coordinator
        rows = []
        for slot, length in zip(slots, lengths):
            logical = pool.req_to_token[slot, :length]
            row = {"slot": slot, "logical_token_locs": cpu_value(logical)}
            if hasattr(allocator, "full_to_hisparse_device_index_mapping"):
                row["logical_to_physical"] = cpu_value(allocator.full_to_hisparse_device_index_mapping[logical.long()])
            if coordinator is not None:
                row["host_locs"] = cpu_value(coordinator.req_to_host_pool[slot, :length])
                row["hot_buffer_locs"] = cpu_value(coordinator.req_to_device_buffer[slot])
                row["hot_buffer_size"] = cpu_value(coordinator.req_device_buffer_size[slot])
                row["hot_token_positions_by_layer"] = cpu_value(coordinator.req_device_buffer_tokens[:, slot])
            rows.append(row)
        return {"request_rows": rows, "req_pool_free_slots": cpu_value(pool.free_slots), "allocator_type": type(allocator).__name__, "allocator_page_size": allocator.page_size, "allocator_available": allocator.available_size(), "host_capacity": coordinator.mem_pool_host.size if coordinator else None}

    def forward_start(self, runner, batch):
        snapshot = batch_snapshot(batch, "ForwardBatch")
        slots = snapshot["req_pool_indices"]
        # Initialization/warmup dummy slots occur before real cohort allocation.
        if not any(slot in self.active for slot in slots):
            return None
        members = self.identity_for_slots(slots)
        physical = getattr(getattr(runner.token_to_kv_pool_allocator, "hisparse_attn_allocator", None), "size", None)
        if self.config.get("target_expected_physical_cap") is not None:
            require(physical == self.config["target_expected_physical_cap"], "Original target physical capacity changed")
        worker = self.worker_snapshots.pop(tuple(slots), None)
        require(worker is not None, "Missing actual ModelWorkerBatch before forward")
        for field in ("input_ids", "req_pool_indices", "seq_lens", "out_cache_loc", "seq_lens_sum"):
            require(worker[field] == snapshot[field], "Worker/forward state differs: " + field)
        if snapshot["forward_mode"] == "decode":
            require(len(snapshot["input_ids"]) == len(members), "Decode input count differs")
            for i, member in enumerate(members):
                history = self.rows[member["rid"]]["prompt_ids"] + self.generated[member["rid"]]
                require(len(history) == snapshot["seq_lens"][i] and history[-1] == snapshot["input_ids"][i], "Actual target input history is discontinuous")
                require(snapshot["positions"][i] == len(history) - 1, "Actual target position differs")
                member.update(decode_ordinal=len(self.generated[member["rid"]]), token_history_sha256=digest(history))
        frame = {"sequence": self.sequence, "members": members, "worker_batch": worker, "forward_batch": snapshot}
        self.sequence += 1
        self.emit("forward_start", **frame, mappings=self.mappings(runner, slots, snapshot["seq_lens"]), original_target_physical_cap=physical, reference_only_buffers_excluded_from_target_budget=True)
        self.local.current = frame
        if self.acquisition is not None:
            self.acquisition.forward_before()
        return frame

    def forward_return(self, runner, frame, result):
        if frame is None:
            return
        require(type(result.can_run_graph) is bool, "Actual Graph outcome must be a bool")
        used = result.can_run_graph
        graph = getattr(runner, "graph_runner", None)
        captured = cpu_value(getattr(graph, "bs", None)) if used else None
        require(not used or type(captured) is int and captured >= len(frame["members"]), "Missing actual Graph replay captured B")
        self.emit("forward_return", sequence=frame["sequence"], graph_used=used, captured_graph_batch=captured, actual_batch=len(frame["members"]), success=True)
        if self.acquisition is not None:
            self.acquisition.forward_after(runner, frame, used, captured)

    def sampled(self, logits_output, batch, result):
        frame = getattr(self.local, "current", None)
        if frame is None:
            return
        slots = cpu_value(batch.req_pool_indices)
        require(slots == [m["slot"] for m in frame["members"]], "Sample/forward slot binding changed")
        ids = cpu_value(result)
        lp = cpu_value(getattr(logits_output, "next_token_logprobs", None))
        require(len(ids) == len(frame["members"]) and all(type(x) is int and x >= 0 for x in ids), "Missing actual sampled greedy IDs")
        require(lp is not None and len(lp) == len(ids), "Actual sampled LP missing")
        rows = []
        for m, token, logprob in zip(frame["members"], ids, lp):
            index = len(rows)
            effective = frame["forward_batch"]["forward_mode"] == "decode" or frame["forward_batch"]["seq_lens"][index] == len(self.rows[m["rid"]]["prompt_ids"])
            ordinal = len(self.generated[m["rid"]])
            require(ordinal < self.config["expected_output_tokens"], "Unexpected extra target output")
            if effective:
                self.generated[m["rid"]].append(token)
            rows.append({**m, "output_ordinal": ordinal if effective else None, "effective_output": effective, "greedy_token_id": token, "greedy_logprob": logprob})
        self.emit("sample_return", sequence=frame["sequence"], rows=rows, raw_output_modified=False)
        if self.acquisition is not None:
            self.acquisition.sampled(rows)
        self.local.current = None

    def staging(self, event, coordinator, req):
        if req.rid not in self.rows:
            return
        slot = req.req_pool_idx
        require(slot in self.active and self.active[slot]["rid"] == req.rid, "Staging RID generation differs")
        self.emit(event, **self.active[slot], fill_ids=cpu_value(req.fill_ids), kv_allocated_len=req.kv_allocated_len, kv_committed_len=req.kv_committed_len, hisparse_staging=req.hisparse_staging, host_locs=cpu_value(coordinator.req_to_host_pool[slot, :req.kv_allocated_len]))
        if event == "staging_ready_return" and self.acquisition is not None:
            self.acquisition.ready(req.rid, self.active[slot]["generation"])

    def close(self):
        if self.closed:
            return
        if self.acquisition is not None:
            self.observe(self.acquisition.terminal)
        complete = not self.active and not self.invalid and all(len(v) == 512 for v in self.generated.values())
        self.emit("session_terminal", recording_complete=complete, invalid=self.invalid, active_slots=list(self.active), generated_tokens={k: len(v) for k, v in self.generated.items()}, full_model_greedy_proof=False, performance_result=False, capacity_result=False, original_fixed_reference_gates_still_required=True)
        self.stream.flush(); os.fsync(self.stream.fileno()); self.stream.close(); self.closed = True


def patch_pool(cls, recorder):
    require(not getattr(cls, "_xm214_recorded", False), "Duplicate pool recorder")
    alloc, free = cls.alloc, cls.free
    @functools.wraps(alloc)
    def allocate(self, reqs):
        before = [r.req_pool_idx for r in reqs]
        result = alloc(self, reqs)
        recorder.observe(lambda: recorder.allocation(reqs, before, result))
        return result
    @functools.wraps(free)
    def release(self, req):
        slot, rid = req.req_pool_idx, req.rid
        state = recorder.active.get(slot)
        result = free(self, req)
        def observed():
            if rid in recorder.rows:
                require(state is not None and state["rid"] == rid, "Unbound free")
                recorder.emit("request_free", **state, generated_tokens=len(recorder.generated[rid]))
                if recorder.acquisition is not None:
                    recorder.acquisition.freed(state)
                del recorder.active[slot]
        recorder.observe(observed)
        return result
    cls.alloc, cls.free, cls._xm214_recorded = allocate, release, True


def patch_schedule(cls, recorder):
    original = cls.get_model_worker_batch
    @functools.wraps(original)
    def get_batch(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        def observed():
            if not any(r.rid in recorder.rows for r in self.reqs):
                return
            snap = batch_snapshot(result, "ModelWorkerBatch")
            members = recorder.identity_for_slots(snap["req_pool_indices"])
            require([m["rid"] for m in members] == [r.rid for r in self.reqs], "Schedule/worker ordered RID binding differs")
            snap["request_state"] = [{"rid": r.rid, "fill_ids": cpu_value(r.fill_ids), "output_ids": cpu_value(r.output_ids), "kv_allocated_len": r.kv_allocated_len, "kv_committed_len": r.kv_committed_len, "is_chunked": r.is_chunked, "hisparse_staging": r.hisparse_staging, "decode_batch_idx": r.decode_batch_idx, "extend_batch_idx": r.extend_batch_idx} for r in self.reqs]
            recorder.worker_snapshots[tuple(snap["req_pool_indices"])] = snap
        recorder.observe(observed)
        return result
    cls.get_model_worker_batch = get_batch


def patch_runner(cls, recorder):
    forward, sample = cls.forward, cls.sample
    @functools.wraps(forward)
    def run(self, batch, *args, **kwargs):
        # Dummy warmups have no real cohort binding. No tensor access is added.
        slots_cpu = getattr(batch, "seq_lens_cpu", None)
        eligible = bool(recorder.active) and slots_cpu is not None
        frame = recorder.observe(lambda: recorder.forward_start(self, batch)) if eligible else None
        try:
            result = forward(self, batch, *args, **kwargs)
        except BaseException as error:
            if frame is not None:
                recorder.observe(lambda: recorder.emit("forward_exception", sequence=frame["sequence"], exception_type=type(error).__name__))
            raise
        recorder.observe(lambda: recorder.forward_return(self, frame, result))
        return result
    @functools.wraps(sample)
    def sampled(self, logits, batch):
        result = sample(self, logits, batch)
        recorder.observe(lambda: recorder.sampled(logits, batch, result))
        return result
    cls.forward, cls.sample = run, sampled


def patch_coordinator(cls, recorder):
    admit, collect = cls.admit_request_into_staging, cls.collect_ready_reqs
    @functools.wraps(admit)
    def admitted(self, req):
        result = admit(self, req)
        recorder.observe(lambda: recorder.staging("staging_admit_return", self, req))
        return result
    @functools.wraps(collect)
    def collected(self):
        result = collect(self)
        for req in result:
            recorder.observe(lambda req=req: recorder.staging("staging_ready_return", self, req))
        if any(req.rid in recorder.rows for req in result):
            recorder.observe(lambda: recorder.emit("staging_ready_group", rows=[dict(recorder.active[req.req_pool_idx]) for req in result], original_return_order=[req.rid for req in result]))
        return result
    cls.admit_request_into_staging, cls.collect_ready_reqs = admitted, collected
    for name in ("abort_staging_request", "retract_req", "request_finished"):
        original = getattr(cls, name)
        def wrapped(self, req, *args, _original=original, _name=name, **kwargs):
            if req.rid in recorder.rows:
                recorder.observe(lambda: recorder.staging("lifecycle_" + _name + "_before", self, req))
            result = _original(self, req, *args, **kwargs)
            if req.rid in recorder.rows:
                recorder.observe(lambda: recorder.emit("lifecycle_" + _name + "_return", rid=req.rid))
                if _name != "request_finished":
                    recorder.invalid.append("Retract/abort occurred: independent replay requires reviewed recompute handling")
            return result
        setattr(cls, name, functools.wraps(original)(wrapped))


def install_import_hook(config_path):
    config = validate_config(json.loads(Path(config_path).read_text(encoding="utf-8")))
    source = Path(config["source_root"]).resolve()
    require(json.loads((source / ".mpu-source.json").read_text()) == MARKER, "Frozen marker changed")
    require(hashlib.sha256(Path(config["model_config_path"]).read_bytes()).hexdigest() == MODEL_CONFIG_SHA, "Runtime model config differs")
    targets = target_modules(config)
    for module, relative in targets.items():
        require(module not in sys.modules, "Recording installed after target import")
        require(hashlib.sha256((source / relative).read_bytes()).hexdigest() == config["module_sha256"][module], "Frozen hook target changed")
    require(hashlib.sha256(Path(__file__).read_bytes()).hexdigest() == config["record_module_sha256"], "Recording adapter changed")
    recorder = Recorder(config)
    if config.get("enable_attention_shadow") is True:
        from acquire214 import Acquisition
        require(hashlib.sha256(Path(__file__).with_name("acquire214.py").read_bytes()).hexdigest() == config.get("acquire_module_sha256"), "Acquisition adapter changed")
        require(hashlib.sha256(Path(__file__).with_name("raw214.py").read_bytes()).hexdigest() == config.get("raw_module_sha256"), "Raw/offline adapter changed")
        recorder.acquisition = Acquisition(recorder)
    atexit.register(recorder.close)
    def patched(name, module):
        if name.endswith("hisparse_memory_pool"):
            from acquire214 import patch_pool as patch_acquisition_pool
            patch_acquisition_pool(module.HiSparseMHATokenToKVPool, recorder.acquisition)
        elif name.endswith("flashinfer_hisparse_backend"):
            from acquire214 import patch_backend
            patch_backend(module.FlashInferHiSparseDecodeBackend, recorder.acquisition)
        elif name.endswith("memory_pool"):
            patch_pool(module.ReqToTokenPool, recorder)
        elif name.endswith("schedule_batch"):
            patch_schedule(module.ScheduleBatch, recorder)
        elif name.endswith("hisparse_coordinator"):
            patch_coordinator(module.HiSparseCoordinator, recorder)
        else:
            patch_runner(module.ModelRunner, recorder)
    class Loader(importlib.abc.Loader):
        def __init__(self, original, name, origin):
            self.original, self.name, self.origin = original, name, origin
        def create_module(self, spec):
            return self.original.create_module(spec) if hasattr(self.original, "create_module") else None
        def exec_module(self, module):
            origin = Path(self.origin).resolve()
            require(origin.is_relative_to(source) and hashlib.sha256(origin.read_bytes()).hexdigest() == config["module_sha256"][self.name], "Imported source differs")
            self.original.exec_module(module)
            patched(self.name, module)
    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname not in targets:
                return None
            for finder in list(sys.meta_path):
                if finder is self:
                    continue
                find = getattr(finder, "find_spec", None)
                spec = find(fullname, path, target) if find else None
                if spec is not None:
                    require(spec.loader is not None and spec.origin is not None, "Missing original loader")
                    spec.loader = Loader(spec.loader, fullname, spec.origin)
                    return spec
            raise ImportError("Source017 recording target unavailable")
    sys.meta_path.insert(0, Finder())
    return recorder
