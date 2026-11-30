"""Validate a fresh complete trajectory, then optionally replay an independent baseline.

Validation-only is CPU. The explicit --execute-gpu path imports source017 and
loads a new model, allocates NEW request/token/CPU-backing pools, reproduces
prefill chunks and ordered decode batches, teacher-forces TARGET historical
tokens, and compares BASELINE original sampled greedy IDs and sampled LP.
Target physical addresses are never installed into the independent pools.
Retract, mixed/spec/DP/CP modes and unrecorded lifecycle fail closed.
This is a non-timed diagnostic and cannot replace original fixed references.
"""
import argparse
import dataclasses
import hashlib
import gzip
import json
import math
import os
from pathlib import Path
import sys
from shadow214 import canonical, digest, require, exact_int, Recipe, SOURCE_COMMIT, MODEL_CONFIG_SHA
from record214 import MARKER, TARGETS, target_modules, validate_config, batch_snapshot, cpu_value


def read_chain(path):
    rows, previous = [], "0" * 64
    text = gzip.open(path, "rt", encoding="utf-8").read() if Path(path).suffix == ".gz" else Path(path).read_text(encoding="utf-8")
    for index, line in enumerate(text.splitlines()):
        row = json.loads(line)
        claimed = row.pop("sha256")
        require(row["event_index"] == index and row["previous_sha256"] == previous and digest(row) == claimed, "Broken raw trajectory hash chain")
        require(type(row["monotonic_ns"]) is int and row["monotonic_ns"] > 0, "Missing event clock")
        row["sha256"] = claimed
        rows.append(row); previous = claimed
    require(rows and rows[0]["event"] == "session" and rows[-1]["event"] == "session_terminal", "Incomplete fresh record boundaries")
    require(all(a["monotonic_ns"] <= b["monotonic_ns"] for a, b in zip(rows, rows[1:])), "Event clock regressed")
    return rows


def validate_trajectory(rows):
    config = validate_config(rows[0]["config"])
    require(rows[-1].get("recording_complete") is True and not rows[-1].get("invalid") and rows[-1].get("active_slots") == [], "Incomplete/invalid runtime recording")
    expected = {r["rid"]: r for r in config["request_rows"]}
    active, generations, prefills, ready, generated, starts, returns, samples = {}, {}, dict.fromkeys(expected, 0), set(), {r: [] for r in expected}, {}, {}, {}
    full_layers = 48
    for row in rows[1:-1]:
        event = row["event"]
        require(event not in ("observation_invalid", "forward_exception", "lifecycle_retract_req_before", "lifecycle_abort_staging_request_before"), "Unsupported/failed actual lifecycle")
        if event == "request_alloc":
            rid, slot, gen = row["rid"], row["slot"], row["generation"]
            require(rid in expected and slot not in active and rid not in [x["rid"] for x in active.values()], "Duplicate/foreign allocation")
            require(row["input_row"] == expected[rid]["input_row"] and row["prompt_ids"] == expected[rid]["prompt_ids"], "Input row/prompt differs")
            require(type(gen) is int and gen == generations.get(slot, 0) + 1, "Allocation generation is stale")
            params = row["sampling_params"]
            require(params.get("top_k") == 1 and params.get("ignore_eos") is True and params.get("max_new_tokens") == 512, "Recorded sampling is not full512 greedy")
            require(params.get("frequency_penalty") == params.get("presence_penalty") == 0 and params.get("repetition_penalty") == 1, "Penalty state replay is not covered")
            generations[slot], active[slot] = gen, {"rid": rid, "slot": slot, "generation": gen, "input_row": row["input_row"]}
        elif event == "request_slot_reuse":
            require(active.get(row["slot"]) == {k: row[k] for k in ("rid", "slot", "generation", "input_row")}, "Reused generation differs")
        elif event == "forward_start":
            seq = row["sequence"]
            require(type(seq) is int and seq == len(starts), "Missing/duplicate actual forward sequence")
            wb, fb, members = row["worker_batch"], row["forward_batch"], row["members"]
            require(wb["forward_mode"] == fb["forward_mode"] in ("extend", "decode"), "Unsupported mode")
            require(len(members) == fb["actual_batch"] == wb["actual_batch"] > 0, "Actual B mismatch")
            if config.get("target_expected_physical_cap") is not None:
                require(row.get("original_target_physical_cap") == config["target_expected_physical_cap"] and row.get("reference_only_buffers_excluded_from_target_budget") is True, "Target capacity/reference resource scope differs")
            require(len({m["rid"] for m in members}) == len(members), "Duplicate actual RID")
            require([m["slot"] for m in members] == fb["req_pool_indices"] == wb["req_pool_indices"], "Actual slot order differs")
            states = wb.get("request_state")
            require(states and [s["rid"] for s in states] == [m["rid"] for m in members], "Missing actual prepared request state/RID order")
            for state, member, length in zip(states, members, fb["seq_lens"]):
                require(state["kv_allocated_len"] == state["kv_committed_len"] == length and state["output_ids"] == generated[member["rid"]], "Actual prepared allocation/committed/output history differs")
                require(type(state["is_chunked"]) is int and state["is_chunked"] >= 0 and type(state["decode_batch_idx"]) is int and type(state["extend_batch_idx"]) is int, "Missing actual chunk/forward counters")
            for m in members:
                require(active.get(m["slot"]) == {k: m[k] for k in ("rid", "slot", "generation", "input_row")}, "RID generation unbound")
            for field in ("input_ids", "seq_lens", "seq_lens_cpu", "seq_lens_sum", "out_cache_loc"):
                require(wb[field] == fb[field], "Worker/forward actual field differs: " + field)
            require(wb["sampling_is_all_greedy"] is True and fb["sampling_is_all_greedy"] is True, "Actual greedy sampler not captured")
            require(fb["seq_lens"] == fb["seq_lens_cpu"] and fb["seq_lens_sum"] == sum(fb["seq_lens"]), "Sequence CPU/GPU mismatch")
            for name in ("input_ids", "seq_lens", "out_cache_loc", "positions"):
                require(all(type(v) is int and v >= 0 for v in fb[name]), "Noninteger runtime tensor: " + name)
            require(len(fb["input_ids"]) == len(fb["out_cache_loc"]) == len(fb["positions"]), "Token/location/position lengths differ")
            mapping_rows = row["mappings"]["request_rows"]
            require([r["slot"] for r in mapping_rows] == fb["req_pool_indices"], "Missing mapping row")
            for mr, length in zip(mapping_rows, fb["seq_lens"]):
                require(len(mr["logical_token_locs"]) == length and len(mr["host_locs"]) == length and len(mr["logical_to_physical"]) == length, "Missing full token/host/physical mapping")
                require(len(mr["hot_token_positions_by_layer"]) == full_layers and len(mr["hot_buffer_locs"]) > 0, "Missing all48 hot mapping")
            cursor = 0
            for i, member in enumerate(members):
                rid = member["rid"]
                if fb["forward_mode"] == "extend":
                    p, n = wb["extend_prefix_lens"][i], wb["extend_seq_lens"][i]
                    require(p == prefills[rid] and p + n == fb["seq_lens"][i] <= len(expected[rid]["prompt_ids"]), "Prefill chunk/prefix mismatch")
                    require(fb["positions"][cursor:cursor + n] == list(range(p, p + n)) and fb["input_ids"][cursor:cursor + n] == expected[rid]["prompt_ids"][p:p + n], "Actual prefill token/position history differs")
                    prefills[rid] += n; cursor += n
                    require(states[i]["fill_ids"] == expected[rid]["prompt_ids"][:prefills[rid]], "Actual prefill fill_ids differ")
                else:
                    history = expected[rid]["prompt_ids"] + generated[rid]
                    require(rid in ready and member["decode_ordinal"] == len(generated[rid]) in range(1, 512), "Missing staging/decode ordinal")
                    require(fb["seq_lens"][i] == len(history) and fb["positions"][i] == len(history) - 1 and fb["input_ids"][i] == history[-1], "Decode teacher-forced history differs")
                    require(member["token_history_sha256"] == digest(history), "Decode token history digest differs")
                    require(states[i]["decode_batch_idx"] == member["decode_ordinal"], "Actual decode counter differs")
            starts[seq] = row
        elif event == "forward_return":
            seq = row["sequence"]
            require(seq in starts and seq not in returns and row.get("success") is True, "Missing/duplicate original forward return")
            require(row["actual_batch"] == len(starts[seq]["members"]) and type(row["graph_used"]) is bool, "Graph actual B missing")
            require((type(row["captured_graph_batch"]) is int and row["captured_graph_batch"] >= row["actual_batch"]) if row["graph_used"] else row["captured_graph_batch"] is None, "Graph capture B missing")
            returns[seq] = row
        elif event == "sample_return":
            seq = row["sequence"]
            require(seq in returns and seq not in samples and row.get("raw_output_modified") is False, "Sampling original binding missing")
            members = starts[seq]["members"]
            require([r["rid"] for r in row["rows"]] == [m["rid"] for m in members], "Sample ordered RID differs")
            for result, member in zip(row["rows"], members):
                require(all(result[k] == member[k] for k in ("rid", "slot", "generation", "input_row")), "Sample generation mismatch")
                token, lp = result["greedy_token_id"], result["greedy_logprob"]
                require(type(token) is int and token >= 0 and type(lp) in (int, float) and math.isfinite(lp) and lp <= 0, "Invalid sampled ID/LP")
                if result["effective_output"]:
                    rid = result["rid"]
                    require(result["output_ordinal"] == len(generated[rid]) < 512, "Missing/duplicate full512 output")
                    generated[rid].append(token)
            samples[seq] = row
        elif event == "staging_admit_return":
            require(row["rid"] in expected and prefills[row["rid"]] == len(expected[row["rid"]]["prompt_ids"]) and row["hisparse_staging"] is True, "Staging before complete actual prefill")
        elif event == "staging_ready_return":
            rid = row["rid"]
            require(rid not in ready and row["hisparse_staging"] is False and prefills[rid] == len(expected[rid]["prompt_ids"]), "Duplicate/premature ready")
            ready.add(rid)
        elif event == "staging_ready_group":
            require(row["original_return_order"] == [r["rid"] for r in row["rows"]] and all(r["rid"] in ready for r in row["rows"]), "Incomplete staging group")
        elif event == "request_free":
            slot, rid = row["slot"], row["rid"]
            require(slot in active and active[slot]["rid"] == rid and active[slot]["generation"] == row["generation"] and len(generated[rid]) == row["generated_tokens"] == 512, "Premature/stale free")
            del active[slot]
        elif event in ("lifecycle_request_finished_before", "lifecycle_request_finished_return"):
            require(len(generated[row["rid"]]) == 512, "Premature finished lifecycle")
        elif event in ("shadow_reference_bank_created", "shadow_forward_complete", "shadow_comparison_failure", "shadow_terminal"):
            require(config.get("enable_attention_shadow") is True, "Unapproved shadow events")
            if event in ("shadow_reference_bank_created", "shadow_forward_complete"):
                require(row.get("performance_result") is False and row.get("capacity_result") is False, "Reference-only resource credited as performance/capacity")
        else:
            require(False, "Unknown/uncovered runtime event: " + event)
    require(not active and set(starts) == set(returns), "Incomplete return/lifecycle coverage")
    require(all(len(ids) == 512 for ids in generated.values()), "Incomplete full512 actual outputs")
    require(rows[-1]["generated_tokens"] == {r: 512 for r in expected}, "Terminal output counts differ")
    shadow_terminals = [r for r in rows if r["event"] == "shadow_terminal"]
    return {"status": "passed_complete_runtime_trajectory_contract214", "config": config, "forwards": starts, "returns": returns, "samples": samples, "generated": generated, "shadow_verified": False, "shadow_terminal_count": len(shadow_terminals), "shadow_comparison_failures_recorded": len([r for r in rows if r["event"] == "shadow_comparison_failure"]), "scope": "Raw trajectory contract only. Numerical shadow requires separate complete acquisition gate and independent raw review.", "performance_result": False, "capacity_result": False, "full_model_greedy_proof": False, "original_fixed_reference_gates_still_required": True}


def validate_shadow_acquisition(rows):
    proof = validate_trajectory(rows)
    require(proof["config"].get("enable_attention_shadow") is True, "No approved shadow acquisition")
    decoded = {seq: row for seq, row in proof["forwards"].items() if row["forward_batch"]["forward_mode"] == "decode"}
    complete = [r for r in rows if r["event"] == "shadow_forward_complete"]
    require(len(complete) == len(decoded) and {r["sequence"] for r in complete} == set(decoded), "Missing/duplicate actual decode shadow coverage")
    for row in complete:
        seq = row["sequence"]
        require(row["actual_batch"] == len(decoded[seq]["members"]) and row["actual_request_layer_steps"] == row["actual_batch"] * 48 and row["captured_graph_batch"] == proof["returns"][seq]["captured_graph_batch"], "Shadow actual/captured B or all48 layer steps differ")
        require(row["failures_this_run"] == 0, "Numerical shadow comparison failed")
    terminal = [r for r in rows if r["event"] == "shadow_terminal"]
    require(len(terminal) == 1, "Missing/duplicate shadow terminal")
    receipt = terminal[0]["receipt"]
    expected = len(proof["config"]["request_rows"]) * 48 * 511
    require(receipt["status"] == "passed_complete_raw_acquisition_pending_offline_review214" and receipt["coverage_complete"] is True and receipt.get("raw_numerical_proof") is False, "Incomplete/self-promoted full48x511 raw acquisition terminal")
    require(receipt["expected_request_layer_steps"] == receipt["observed_request_layer_steps"] == sum(r["actual_request_layer_steps"] for r in complete) == expected, "Incomplete actual RID/layer/ordinal shadow coverage")
    expected_recipe = dataclasses.asdict(Recipe())
    require(canonical(receipt.get("recipe")) == canonical(expected_recipe), "Changed frozen full shadow recipe")
    require(receipt.get("recipe_sha256") == digest(expected_recipe), "Missing/changed frozen full shadow recipe digest")
    require("accumulated_GPU_flags" not in receipt and receipt.get("index_file", {}).get("bytes", 0) > 0 and receipt.get("payload_file", {}).get("bytes", 0) > 0, "Raw bytes missing or flags presented as proof")
    require(receipt["runtime_GPU_acquisition_executed"] is True and receipt["runtime_GPU_acquisition_independently_validated"] is False and receipt["real_GPU_attention_proof"] is False and receipt["full_model_greedy_proof"] is False, "Unreviewed acquisition cannot promote itself")
    require(not any(r["event"] == "shadow_comparison_failure" for r in rows), "Recorded shadow fault")
    return {"status": "passed_complete_actual_acquisition_trace_pending_independent_raw_review214", "all48x511_actual_request_layer_steps": expected, "raw_index_and_payload_declared": True, "GPU_flags_used_as_proof": False, "shadow_verified": False, "actual_prefetch_score_buffer_direct_equality": False, "full_model_greedy_proof": False, "performance_result": False, "capacity_result": False, "original_fixed_reference_gates_still_required": True}


def compare_sample(target, ids, logprobs, lp_atol=0.02):
    require(len(target["rows"]) == len(ids) == len(logprobs), "Independent sampler count differs")
    largest = 0.0
    for expected, token, lp in zip(target["rows"], ids, logprobs):
        require(type(token) is int and token == expected["greedy_token_id"], "Independent baseline sampled greedy differs")
        require(type(lp) in (int, float) and math.isfinite(lp), "Missing/nonfinite independent baseline LP")
        error = abs(lp - expected["greedy_logprob"])
        require(error <= lp_atol, "Independent baseline sampled LP differs")
        largest = max(largest, error)
    return largest


def fence_ready_group(coordinator, expected_rids, synchronize, snapshot):
    """Reference-only FIFO release fence: only the recorded ready prefix is consumed.

    Later DMA completion may occur earlier in the independent process. Those
    completed acts stay in the deferred reference queue; original collect is
    called ONCE on the exact recorded prefix. Deferred request and mapping
    snapshots must remain unchanged. This never mutates the target scheduler.
    """
    queue = coordinator.ack_staging_queue
    require(expected_rids and [act[2].rid for act in queue[:len(expected_rids)]] == expected_rids, "Independent recorded ready group is not a queued FIFO prefix")
    selected, held = queue[:len(expected_rids)], queue[len(expected_rids):]
    before = [snapshot(act[2]) for act in held]
    synchronize()
    coordinator.ack_staging_queue = selected
    try:
        result = coordinator.collect_ready_reqs()
        require([r.rid for r in result] == expected_rids and not coordinator.ack_staging_queue, "Independent fenced original collect did not return exact ready group")
    finally:
        coordinator.ack_staging_queue = coordinator.ack_staging_queue + held
    after = [snapshot(act[2]) for act in held]
    require(before == after and coordinator.ack_staging_queue == held, "Deferred reference ready bank request/pool state changed")
    return result, {"recorded_released_rids": expected_rids, "deferred_acts": len(held), "deferred_rids": [act[2].rid for act in held], "deferred_state_unchanged": True}


class Source017Baseline:
    """Independent source017 resident-summary, separate-attention CPU-DDR baseline."""
    def __init__(self, proof, source_root, model_path, server_argv):
        source = Path(source_root).resolve()
        require(json.loads((source / ".mpu-source.json").read_text()) == MARKER, "Baseline source marker differs")
        for name, relative in target_modules(proof["config"]).items():
            require(hashlib.sha256((source / relative).read_bytes()).hexdigest() == proof["config"]["module_sha256"][name], "Baseline source differs")
        require(hashlib.sha256((Path(model_path) / "config.json").read_bytes()).hexdigest() == MODEL_CONFIG_SHA, "Baseline model config differs")
        require(not os.environ.get("XM_TRAJECTORY214_CONFIG"), "Baseline replay cannot reuse target recording hook")
        sys.path.insert(0, str(source / "python"))
        import torch
        from sglang.srt.server_args import ServerArgs, PortArgs
        from sglang.bench_one_batch import load_model, _set_envs_and_config
        from sglang.srt.utils import set_random_seed
        from sglang.srt.mem_cache.sparsity import parse_hisparse_config
        server_parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(server_parser)
        args = ServerArgs.from_cli_args(server_parser.parse_args(["--model-path", str(model_path), *server_argv]))
        require(args.tp_size == args.dp_size == args.ep_size == args.pp_size == 1, "Replay only supports Qwen one compute GPU")
        require(args.enable_hisparse and args.disable_radix_cache and args.disable_overlap_schedule, "Independent CPU HiSparse NoPD baseline required")
        require(args.disaggregation_mode == "null", "Replay supports NoPD only")
        require(args.decode_attention_backend == "flashinfer_hisparse" and args.prefill_attention_backend in (None, "flashinfer"), "Independent baseline attention backend differs")
        require(args.kv_cache_dtype == "bfloat16", "Replay requires BF16 KV")
        cfg = dataclasses.asdict(parse_hisparse_config(args))
        require(cfg.get("algorithm") == "quest" and cfg.get("backing_store", "cpu") == "cpu", "Independent baseline must rebuild CPU Quest")
        require(not cfg.get("xm_fused_retrieval_attention", False) and not cfg.get("xm_quest_bounds_offload", False), "Independent baseline cannot enable target mechanisms")
        require(cfg.get("top_k", 2048) == 2048 and cfg.get("quest_page_size", 64) == 64, "Baseline Quest recipe differs")
        require(args.disable_cuda_graph, "First replay driver is eager only; Graph baseline replay needs separate validation")
        require(args.random_seed == 1729, "Explicit independent seed1729 required")
        _set_envs_and_config(args)
        set_random_seed(1729)
        runner, _ = load_model(args, PortArgs.init_new(args), gpu_id=0, tp_rank=0)
        self.runner, self.torch, self.proof, self.reqs = runner.torch_runner, torch, proof, {}
        self.last_sample, self.pending_ready, self.ready_fences = None, [], []
        require(self.runner.hisparse_coordinator is not None, "Independent CPU backing unavailable")
        from sglang.bench_one_batch import TreeCacheNamespace
        from sglang.srt.mem_cache.radix_cache import RadixCache
        class ReleaseTree(TreeCacheNamespace):
            def cache_finished_req(self, req, is_insert=True):
                return RadixCache.cache_finished_req(self, req, is_insert)
        self.release_tree = ReleaseTree(disable=True, disable_finished_insert=False, req_to_token_pool=self.runner.req_to_token_pool, token_to_kv_pool_allocator=self.runner.token_to_kv_pool_allocator, page_size=args.page_size, device=self.runner.device)

    def allocate(self, row):
        from sglang.srt.managers.schedule_batch import Req
        from sglang.srt.sampling.sampling_params import SamplingParams
        params = SamplingParams(temperature=0, top_k=1, ignore_eos=True, max_new_tokens=512, sampling_seed=1729)
        params.normalize(None)
        req = Req(rid=row["rid"], origin_input_text="", origin_input_ids=row["prompt_ids"], sampling_params=params)
        req.return_logprob, req.top_logprobs_num, req.logprob_start_len = True, 0, -1
        self.reqs[row["rid"]] = req

    def forward(self, row):
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang.bench_one_batch import TreeCacheNamespace
        from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
        t, runner, target = self.torch, self.runner, row["forward_batch"]
        reqs = [self.reqs[m["rid"]] for m in row["members"]]
        actual_state = row["worker_batch"].get("request_state")
        require(actual_state is not None and [s["rid"] for s in actual_state] == [req.rid for req in reqs], "Missing actual prepared request state")
        tree = TreeCacheNamespace(page_size=runner.server_args.page_size, device=runner.device, token_to_kv_pool_allocator=runner.token_to_kv_pool_allocator)
        batch = ScheduleBatch.init_new(reqs, runner.req_to_token_pool, runner.token_to_kv_pool_allocator, tree, runner.model_config, False, SpeculativeAlgorithm.NONE)
        batch.hisparse_coordinator = runner.hisparse_coordinator
        if target["forward_mode"] == "extend":
            for i, req in enumerate(reqs):
                prefix = row["worker_batch"]["extend_prefix_lens"][i]
                length = target["seq_lens"][i]
                require(actual_state[i]["fill_ids"] == req.origin_input_ids[:length], "Recorded actual prefill fill_ids differs")
                req.fill_ids = actual_state[i]["fill_ids"]
                req.prefix_indices = runner.req_to_token_pool.req_to_token[req.req_pool_idx, :prefix].clone() if prefix else t.empty(0, dtype=t.int64, device=runner.device)
                req.is_chunked = actual_state[i]["is_chunked"]
                req.set_extend_input_len(length - prefix)
            batch.prepare_for_extend()
        else:
            slots = [req.req_pool_idx for req in reqs]
            require(all(s is not None for s in slots), "Decode has no independent slots")
            before = [length - 1 for length in target["seq_lens"]]
            batch.forward_mode = ForwardMode.DECODE
            batch.req_pool_indices = t.tensor(slots, dtype=t.int64, device=runner.device)
            batch.seq_lens = t.tensor(before, dtype=t.int64, device=runner.device)
            batch.seq_lens_cpu = t.tensor(before, dtype=t.int64)
            batch.orig_seq_lens = t.tensor(before, dtype=t.int32, device=runner.device)
            batch.seq_lens_sum = sum(before)
            batch.output_ids = t.tensor(target["input_ids"], dtype=t.int64, device=runner.device)
            batch.sampling_info = SamplingBatchInfo.from_schedule_batch(batch, runner.model_config.vocab_size)
            batch.prepare_for_decode()
        for req, state in zip(reqs, actual_state):
            for field in ("output_ids", "kv_allocated_len", "kv_committed_len", "is_chunked", "hisparse_staging", "decode_batch_idx", "extend_batch_idx"):
                require(cpu_value(getattr(req, field)) == state[field], "Independent prepared request state differs: " + field)
        worker = batch.get_model_worker_batch()
        forward = ForwardBatch.init_new(worker, runner)
        observed = batch_snapshot(forward, "ForwardBatch")
        for field in ("forward_mode", "input_ids", "seq_lens", "positions", "actual_batch"):
            require(observed[field] == target[field], "Independent rebuilt batch differs: " + field)
        with t.no_grad():
            output = runner.forward(forward).logits_output
            ids = runner.sample(output, forward)
            self.last_sample = (cpu_value(ids), cpu_value(output.next_token_logprobs))

    def event(self, row):
        event = row["event"]
        if event == "request_alloc":
            self.allocate(row)
        elif event == "forward_start":
            self.forward(row)
        elif event == "staging_admit_return":
            req = self.reqs[row["rid"]]
            require(req.kv_allocated_len == row["kv_allocated_len"] and req.fill_ids == row["fill_ids"], "Rebuilt prefill state differs at staging")
            self.runner.hisparse_coordinator.admit_request_into_staging(req)
        elif event == "staging_ready_group":
            coord = self.runner.hisparse_coordinator
            def snapshot(req):
                slot, length = req.req_pool_idx, req.kv_allocated_len
                logical = self.runner.req_to_token_pool.req_to_token[slot, :length]
                return {"rid": req.rid, "slot": slot, "allocated": length, "committed": req.kv_committed_len, "staging": req.hisparse_staging, "logical": cpu_value(logical), "physical": cpu_value(self.runner.token_to_kv_pool_allocator.full_to_hisparse_device_index_mapping[logical.long()]), "host": cpu_value(coord.req_to_host_pool[slot, :length]), "hot_size": cpu_value(coord.req_device_buffer_size[slot])}
            result, fence = fence_ready_group(coord, row["original_return_order"], self.torch.cuda.synchronize, snapshot)
            self.ready_fences.append(fence)
        elif event == "sample_return":
            require(self.last_sample is not None, "No independent sample")
            largest = compare_sample(row, *self.last_sample)
            for result in row["rows"]:
                if result["effective_output"]:
                    self.reqs[result["rid"]].output_ids.append(result["greedy_token_id"])
            self.last_sample = None
            return largest
        elif event == "lifecycle_request_finished_before":
            self.runner.hisparse_coordinator.request_finished(self.reqs[row["rid"]])
        elif event == "request_free":
            req = self.reqs[row["rid"]]
            from sglang.srt.mem_cache.common import release_kv_cache
            release_kv_cache(req, self.release_tree, is_insert=False)
            require(req.req_pool_idx is None, "Original release_kv_cache did not free independent slot")
        return 0.0


def replay(rows, baseline):
    proof = validate_trajectory(rows)
    largest, effective = 0.0, 0
    for row in rows[1:-1]:
        error = baseline.event(row)
        largest = max(largest, error or 0)
        if row["event"] == "sample_return":
            effective += sum(r["effective_output"] for r in row["rows"])
    require(effective == len(proof["config"]["request_rows"]) * 512, "Independent full512 sample coverage incomplete")
    return {"kind": "source017_independent_teacher_forced_baseline214", "status": "passed_independent_full512_teacher_forced_diagnostic", "sampled_greedy_exact": True, "sampled_LP_atol": 0.02, "max_sampled_LP_error": largest, "effective_output_tokens_compared": effective, "independent_backing_rebuilt": True, "target_physical_addresses_reused": False, "Graph_baseline_replay_validated": False, "full_model_greedy_proof": False, "original_fixed_reference_gates_still_required": True, "performance_result": False, "capacity_result": False, "MPU_P2P_proof": False}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute-gpu", action="store_true")
    parser.add_argument("--require-shadow", action="store_true")
    parser.add_argument("--source-root", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--baseline-server-argv-json", type=Path)
    args = parser.parse_args()
    rows = read_chain(args.record)
    proof = validate_trajectory(rows)
    shadow = validate_shadow_acquisition(rows) if args.require_shadow else None
    if args.execute_gpu:
        require(args.source_root and args.model_path and args.baseline_server_argv_json, "Explicit independent baseline paths/argv required")
        baseline = Source017Baseline(proof, args.source_root, args.model_path, json.loads(args.baseline_server_argv_json.read_text()))
        result = replay(rows, baseline)
        result["runtime_GPU_execution"] = True
    else:
        result = {k: v for k, v in proof.items() if k not in ("forwards", "returns", "samples", "generated", "config")}
        result["runtime_GPU_execution"] = False
    result["raw_record_sha256"] = hashlib.sha256(args.record.read_bytes()).hexdigest()
    result["shadow_acquisition_gate"] = shadow
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
