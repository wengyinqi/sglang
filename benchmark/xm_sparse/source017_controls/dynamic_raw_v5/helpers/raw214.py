"""Actual byte recording and independent STREAMING offline attention review.

Producer terminal is recording completeness only. Every successful step saves
actual Q/current prewrite K/V/output/position/location/live-epoch bytes; actual
hot KV and BF16 backing bounds are hashed BEFORE float conversion. The offline
review reconstructs independent history and hashes, never trusts GPU flags.
"""
import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import numpy as np
from shadow214 import Recipe, ShadowBook, bf16_bits, bf16_float, complete_bounds, independent_selection, canonical, digest, require, exact_int


def file_identity(path):
    path = Path(path); sha = hashlib.sha256(); size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block); size += len(block)
    return {"path": path.name, "bytes": size, "sha256": sha.hexdigest()}


def tensor_bytes(value, kind):
    a = np.asarray(value)
    require(kind in ("bf16", "i64"), "Unapproved raw tensor kind")
    if kind == "bf16":
        require(a.dtype == np.uint16, "Actual BF16 must be uint16 bits before float conversion")
        a = np.ascontiguousarray(a, dtype="<u2")
    else:
        require(np.issubdtype(a.dtype, np.integer), "Actual integer tensor required")
        a = np.ascontiguousarray(a, dtype="<i8")
    return a.tobytes(order="C"), {"shape": list(a.shape), "dtype": "bfloat16_uint16_bits" if kind == "bf16" else "int64", "storage_dtype": "<u2" if kind == "bf16" else "<i8", "order": "C", "endianness": "little"}


def tensor_hash(value, kind):
    data, metadata = tensor_bytes(value, kind)
    return {**metadata, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def check_hash(actual, expected, kind):
    require(actual == tensor_hash(expected, kind), "Actual tensor SHA/shape/dtype/order/endianness differs from independent bytes")


class RawWriter:
    def __init__(self, folder, recipe, request_rows, config, *, enforce_resources=True):
        self.folder, self.recipe, self.rows = Path(folder), recipe, request_rows
        self.budget = config["raw_evidence_budget"]
        for name in ("uncompressed_payload_budget_bytes", "disk_reserved_free_bytes", "CPU_record_transient_budget_bytes", "CPU_offline_transient_budget_bytes"):
            exact_int(self.budget.get(name), "raw budget " + name, 1)
        if enforce_resources:
            self.folder.parent.mkdir(parents=True, exist_ok=True)
            require(shutil.disk_usage(self.folder.parent).free >= self.budget["uncompressed_payload_budget_bytes"] + self.budget.get("index_and_trajectory_budget_bytes", 8 * 2**30) + self.budget["disk_reserved_free_bytes"], "Insufficient disk for worst-case raw payload/index/trajectory plus reserve")
        self.folder.mkdir(parents=True, exist_ok=False)
        self.index = gzip.open(self.folder / "proof214.ndjson.gz", "xt", encoding="utf-8", compresslevel=1, newline="\n")
        self.payload = gzip.open(self.folder / "payload214.bin.gz", "xb", compresslevel=1)
        self.offset, self.payload_sha, self.index_count, self.previous = 0, hashlib.sha256(), 0, "0" * 64
        self.opened, self.ready_rids, self.samples, self.coverage, self.closed = {}, set(), {r["rid"]: [] for r in request_rows}, set(), False
        self.active_forward, self.last_sequence, self.freed = None, -1, set()
        self.enforce_resources = enforce_resources
        self.emit("session", recipe=asdict(recipe), recipe_sha256=digest(asdict(recipe)), request_rows=request_rows, source_marker=config["source_marker"], model_config_sha256=config["model_config_sha256"], source_module_sha256=config["module_sha256"], config_sha256=digest(config), summary_observation_domain="actual Quest backing_bounds BF16 before float conversion", actual_prefetch_score_buffer_direct_equality=False, review_mode=recipe.numerical_review_mode, raw_evidence_budget=self.budget, proof=False, performance_result=False, capacity_result=False)

    def emit(self, event, **fields):
        require(not self.closed, "Record after raw terminal")
        row = {"event": event, "event_index": self.index_count, "monotonic_ns": time.monotonic_ns(), "previous_sha256": self.previous, **fields}
        row["sha256"] = digest(row); self.index.write(canonical(row).decode() + "\n")
        self.index_count += 1; self.previous = row["sha256"]

    def blob(self, value, kind):
        data, metadata = tensor_bytes(value, kind)
        require(len(data) <= self.budget["CPU_record_transient_budget_bytes"], "One actual record blob exceeds explicit CPU transient budget")
        require(self.offset + len(data) <= self.budget["uncompressed_payload_budget_bytes"], "Raw payload budget exhausted before write")
        if self.enforce_resources:
            require(shutil.disk_usage(self.folder).free >= len(data) + self.budget["disk_reserved_free_bytes"], "Actual free disk fell below raw write plus reserve")
        metadata.update(offset=self.offset, bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        self.payload.write(data); self.payload_sha.update(data); self.offset += len(data)
        return metadata

    def open_request(self, state):
        rid = state["rid"]; require(rid not in self.opened and rid in self.samples, "Duplicate/foreign raw allocation")
        self.opened[rid] = dict(state); self.emit("request_open", **state)

    def prefill(self, state, layer, start, tokens, k, v):
        require(self.opened.get(state["rid"]) == state and state["rid"] not in self.ready_rids, "Unbound/stale raw prefill")
        self.emit("prefill", **state, layer=layer, start=start, token_ids=tokens, k=self.blob(k, "bf16"), v=self.blob(v, "bf16"))

    def ready(self, rid, generation):
        require(rid in self.opened and self.opened[rid]["generation"] == generation and rid not in self.ready_rids, "Duplicate/stale raw ready")
        self.ready_rids.add(rid); self.emit("ready", rid=rid, generation=generation)

    def sampled(self, rows):
        for row in rows:
            if row["effective_output"]:
                require(row["output_ordinal"] == len(self.samples[row["rid"]]) < self.recipe.decode_ordinals + 1, "Missing/duplicate raw full512 sampled output")
                self.samples[row["rid"]].append(row["greedy_token_id"])
                self.emit("sample", rid=row["rid"], generation=row["generation"], output_ordinal=row["output_ordinal"], token_id=row["greedy_token_id"])

    def begin_forward(self, sequence, members, actual_batch, captured_batch, graph_used):
        require(self.active_forward is None and sequence > self.last_sequence and len(members) == actual_batch, "Duplicate/unbound raw actual forward")
        self.active_forward = {m["rid"]: m for m in members}
        self.last_sequence = sequence
        self.emit("forward", sequence=sequence, members=members, actual_batch=actual_batch, captured_graph_batch=captured_batch, graph_used=graph_used)

    def layer(self, member, layer, actual):
        require(self.active_forward is not None and self.active_forward.get(member["rid"]) == member, "Unbound actual raw layer")
        key = (member["rid"], member["ordinal"], layer)
        require(key not in self.coverage and layer in self.recipe.layers, "Duplicate/foreign actual raw layer")
        self.coverage.add(key)
        fields = {name: self.blob(actual[name], "bf16" if name in ("q", "k", "v", "output") else "i64") for name in ("q", "k", "v", "output", "positions", "locations", "live")}
        self.emit("layer", sequence=self.last_sequence, **member, layer=layer, **fields, selected_k=tensor_hash(actual["selected_k"], "bf16"), selected_v=tensor_hash(actual["selected_v"], "bf16"), backing_bounds=tensor_hash(actual["backing_bounds"], "bf16"), actual_len=min(member["seq_len"], self.recipe.top_k), provenance="actual_GPU_bank_and_actual_hot_gather_before_float", proof=False)

    def end_forward(self):
        require(self.active_forward is not None and all((m["rid"], m["ordinal"], layer) in self.coverage for m in self.active_forward.values() for layer in self.recipe.layers), "Missing actual raw all-layer coverage")
        self.emit("forward_end", sequence=self.last_sequence); self.active_forward = None

    def free(self, state):
        rid = state["rid"]
        require(self.opened.get(rid) == state and rid not in self.freed and len(self.samples[rid]) == self.recipe.decode_ordinals + 1 and all((rid, o, layer) in self.coverage for o in range(1, self.recipe.decode_ordinals + 1) for layer in self.recipe.layers), "Premature/stale raw free")
        self.freed.add(rid); self.emit("free", **state)

    def terminal(self):
        try:
            return self._terminal()
        finally:
            self.payload.close(); self.index.close(); self.closed = True

    def _terminal(self):
        expected = len(self.rows) * self.recipe.decode_ordinals * len(self.recipe.layers)
        require(self.freed == set(self.samples) and self.active_forward is None and len(self.coverage) == expected, "Incomplete raw recording cannot seal success")
        self.payload.close()
        with (self.folder / "payload214.bin.gz").open("r+b") as stream: os.fsync(stream.fileno())
        receipt = {"status": "passed_complete_raw_acquisition_pending_offline_review214", "recipe": asdict(self.recipe), "recipe_sha256": digest(asdict(self.recipe)), "expected_request_layer_steps": expected, "observed_request_layer_steps": len(self.coverage), "coverage_complete": True, "payload_uncompressed_bytes": self.offset, "payload_uncompressed_sha256": self.payload_sha.hexdigest(), "payload_file": file_identity(self.folder / "payload214.bin.gz"), "raw_numerical_proof": False, "runtime_GPU_acquisition_executed": True, "runtime_GPU_acquisition_independently_validated": False, "real_GPU_attention_proof": False, "full_model_greedy_proof": False, "performance_result": False, "capacity_result": False, "actual_prefetch_score_buffer_direct_equality": False}
        self.emit("terminal", receipt=receipt); self.index.close(); self.closed = True
        with (self.folder / "proof214.ndjson.gz").open("r+b") as stream: os.fsync(stream.fileno())
        return {**receipt, "index_file": file_identity(self.folder / "proof214.ndjson.gz")}


def iter_chain(path):
    previous, count, last_clock = "0" * 64, 0, 0
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            require(len(line) <= 8 * 2**20, "Raw event exceeds bounded streaming JSON event budget")
            row = json.loads(line); claimed = row.pop("sha256")
            require(row["event_index"] == count and row["previous_sha256"] == previous and digest(row) == claimed and type(row["monotonic_ns"]) is int and row["monotonic_ns"] >= last_clock, "Raw hashchain/index/clock mismatch")
            row["sha256"] = claimed; previous, count, last_clock = claimed, count + 1, row["monotonic_ns"]
            yield row


class PayloadReader:
    def __init__(self, path, max_blob):
        self.path, self.offset, self.sha, self.max_blob = Path(path), 0, hashlib.sha256(), max_blob
        self.stream = gzip.open(path, "rb")

    def blob(self, metadata, kind, shape):
        require(metadata.get("shape") == list(shape) and metadata.get("dtype") == ("bfloat16_uint16_bits" if kind == "bf16" else "int64") and metadata.get("storage_dtype") == ("<u2" if kind == "bf16" else "<i8") and metadata.get("endianness") == "little" and metadata.get("order") == "C", "Raw blob shape/dtype/order/endianness differs")
        nbytes = int(np.prod(shape)) * (2 if kind == "bf16" else 8)
        require(metadata.get("offset") == self.offset and metadata.get("bytes") == nbytes <= self.max_blob, "Raw missing/reordered/oversized payload blob")
        data = self.stream.read(nbytes)
        require(len(data) == nbytes and hashlib.sha256(data).hexdigest() == metadata.get("sha256"), "Actual raw payload bytes changed/truncated")
        self.offset += nbytes; self.sha.update(data)
        return np.frombuffer(data, dtype="<u2" if kind == "bf16" else "<i8").reshape(shape)

    def finish(self, receipt):
        require(not self.stream.read(1) and self.offset == receipt["payload_uncompressed_bytes"] and self.sha.hexdigest() == receipt["payload_uncompressed_sha256"] and file_identity(self.path) == receipt["payload_file"], "Raw payload terminal bytes/hash or trailing data differs")
        self.stream.close()

    def close(self):
        self.stream.close()


def trajectory_bindings(path, config):
    """Stream the original trace; retain only tiny decode/sample bindings.

    Whole hot mappings remain on disk and are parsed one event at a time. This
    supplements, and does not replace, the original complete trajectory gate.
    """
    rows = iter_chain(path); session = next(rows)
    require(session["event"] == "session" and canonical(session["config"]) == canonical(config), "Actual trajectory/config differs from frozen raw acquisition")
    expected = {r["rid"]: r for r in config["request_rows"]}
    active, generated, forwards, returns, samples, ready, frees = {}, {rid: [] for rid in expected}, {}, {}, [], set(), set()
    sequence_count, last_forward, terminal, shadow = 0, None, None, None
    for row in rows:
        require(terminal is None, "Actual trajectory data after terminal")
        event = row["event"]
        require(event not in ("observation_invalid", "forward_exception", "lifecycle_retract_req_before", "lifecycle_abort_staging_request_before", "shadow_comparison_failure"), "Actual trajectory recorded failure/unsupported lifecycle")
        if event == "request_alloc":
            require(row["rid"] in expected and row["rid"] not in active and row["prompt_ids"] == expected[row["rid"]]["prompt_ids"], "Actual allocation RID/prompt differs")
            active[row["rid"]] = {k: row[k] for k in ("rid", "slot", "generation", "input_row")}
        elif event == "forward_start":
            require(row["sequence"] == sequence_count, "Actual trajectory forward sequence missing"); sequence_count += 1
            last_forward = row
            fb, wb = row["forward_batch"], row["worker_batch"]
            require(fb["forward_mode"] == wb["forward_mode"] in ("extend", "decode") and len(row["members"]) == fb["actual_batch"] == wb["actual_batch"], "Actual batch/mode differs")
            if fb["forward_mode"] == "decode":
                bound = []
                for index, member in enumerate(row["members"]):
                    rid = member["rid"]; history = expected[rid]["prompt_ids"] + generated[rid]
                    require(all(member[k] == active[rid][k] for k in active[rid]) and rid in ready and member["decode_ordinal"] == len(generated[rid]) and member["token_history_sha256"] == digest(history), "Actual decode generation/history differs")
                    require(fb["seq_lens"][index] == len(history) and fb["positions"][index] == len(history) - 1 and fb["input_ids"][index] == history[-1], "Actual token/sequence position differs")
                    bound.append({**member, "ordinal": member["decode_ordinal"], "seq_len": len(history), "logical_position": len(history) - 1, "input_token_id": history[-1]})
                forwards[row["sequence"]] = {"members": bound, "actual_batch": fb["actual_batch"]}
        elif event == "forward_return":
            require(last_forward is not None and row["sequence"] == last_forward["sequence"] and row["success"] is True, "Actual forward return differs")
            if row["sequence"] in forwards:
                returns[row["sequence"]] = {"graph_used": row["graph_used"], "captured_graph_batch": row["captured_graph_batch"]}
        elif event == "sample_return":
            require(last_forward is not None and row["sequence"] == last_forward["sequence"] and row["raw_output_modified"] is False, "Actual original sample binding differs")
            for sample in row["rows"]:
                if sample["effective_output"]:
                    rid = sample["rid"]
                    require(sample["output_ordinal"] == len(generated[rid]) < 512 and all(sample[k] == active[rid][k] for k in active[rid]), "Actual full512 sample generation/ordinal differs")
                    generated[rid].append(sample["greedy_token_id"])
                    samples.append({"rid": rid, "generation": sample["generation"], "output_ordinal": sample["output_ordinal"], "token_id": sample["greedy_token_id"]})
            last_forward = None
        elif event == "staging_ready_return": ready.add(row["rid"])
        elif event == "request_free":
            require(row["rid"] in active and row["generated_tokens"] == len(generated[row["rid"]]) == 512, "Actual premature free")
            frees.add(row["rid"]); del active[row["rid"]]
        elif event == "shadow_terminal":
            require(shadow is None, "Duplicate actual raw-acquisition terminal"); shadow = row["receipt"]
        elif event == "session_terminal": terminal = row
    require(terminal is not None and terminal["recording_complete"] is True and terminal["invalid"] == [] and terminal["active_slots"] == [] and not active and frees == set(expected) and all(len(ids) == 512 for ids in generated.values()) and set(forwards) == set(returns) and shadow is not None, "Incomplete actual full512 trajectory/source acquisition")
    return {"forwards": forwards, "returns": returns, "samples": samples, "shadow": shadow, "terminal_hash": terminal["sha256"], "file": file_identity(path)}


def _replay_raw(folder, *, expected_recipe=Recipe(), expected_config=None, trajectory=None, enforce_resources=True, resources):
    folder = Path(folder); events = iter_chain(folder / "proof214.ndjson.gz")
    resources.append(events)
    session = next(events)
    require(session["event"] == "session" and canonical(session["recipe"]) == canonical(asdict(expected_recipe)) and session["recipe_sha256"] == digest(asdict(expected_recipe)) and session["review_mode"] == expected_recipe.numerical_review_mode and session["actual_prefetch_score_buffer_direct_equality"] is False, "Unapproved full raw recipe/review scope")
    from record214 import MARKER
    require(session["source_marker"] == MARKER and session["model_config_sha256"] == expected_recipe.model_config_sha256, "Raw source017/model identity differs")
    if expected_config is not None:
        from record214 import validate_config
        validate_config(expected_config)
        require(session["config_sha256"] == digest(expected_config) and session["request_rows"] == expected_config["request_rows"] and session["source_module_sha256"] == expected_config["module_sha256"] and session["raw_evidence_budget"] == expected_config["raw_evidence_budget"], "Raw exact frozen recording config/RID/source/budget binding differs")
    bound = trajectory_bindings(trajectory, expected_config) if trajectory is not None else None
    rows, budget = session["request_rows"], session["raw_evidence_budget"]
    backing = sum((len(r["prompt_ids"]) + expected_recipe.decode_ordinals) * len(expected_recipe.layers) * expected_recipe.kv_heads * expected_recipe.head_dim * 4 for r in rows)
    if enforce_resources and Path("/proc/meminfo").exists():
        fields = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line and len(line.split()) > 1 and line.split()[1].isdigit()}
        require(fields["MemAvailable"] >= backing + budget["CPU_offline_transient_budget_bytes"] + budget.get("CPU_offline_reserved_free_bytes", 12 * 2**30), "Insufficient CPU DDR for single independent history plus transient/reserve")
        import re
        mask = re.search(r"^Mems_allowed_list:\s*(\S+)", Path("/proc/self/status").read_text(), re.M)
        require(mask is not None, "Offline NUMA mask missing")
        nodes = []
        for part in mask.group(1).split(","):
            limits = [int(x) for x in part.split("-")]; nodes.extend(range(limits[0], limits[-1] + 1))
        require(nodes == budget.get("expected_offline_allowed_NUMA_nodes", [1]), "Offline NUMA allocation domain differs")
        free = sum(int(re.search(r"MemFree:\s*(\d+)\s*kB", Path(f"/sys/devices/system/node/node{node}/meminfo").read_text()).group(1)) * 1024 for node in nodes)
        require(free >= backing + budget["CPU_offline_transient_budget_bytes"] + budget.get("CPU_offline_reserved_free_bytes", 12 * 2**30), "Offline allowed-NUMA DDR lacks single history/transient/reserve")
    book = ShadowBook(expected_recipe, rows); payload = PayloadReader(folder / "payload214.bin.gz", budget["CPU_record_transient_budget_bytes"])
    resources.append(payload)
    terminal, observations, max_error, current, sample_index, decoded_sequences = None, 0, 0.0, None, 0, set()
    for row in events:
        require(terminal is None, "Raw events after terminal")
        event = row["event"]
        if event == "request_open":
            book.open_request(row["rid"], row["slot"], row["generation"])
        elif event == "prefill":
            n = len(row["token_ids"]); shape = (n, expected_recipe.kv_heads, expected_recipe.head_dim)
            k, v = payload.blob(row["k"], "bf16", shape), payload.blob(row["v"], "bf16", shape)
            book.prefill(row["rid"], row["generation"], row["layer"], row["start"], row["token_ids"], k, v, "projection_before_cache_write")
        elif event == "ready": book.ready(row["rid"], row["generation"])
        elif event == "sample":
            if bound is not None:
                require(sample_index < len(bound["samples"]) and {k: row[k] for k in bound["samples"][sample_index]} == bound["samples"][sample_index], "Raw sampled token differs from actual original trajectory")
                sample_index += 1
            require(book.active.get(row["rid"], (None, None))[1] == row["generation"], "Stale raw sampled generation")
            book.generated_token(row["rid"], row["output_ordinal"], row["token_id"])
        elif event == "forward":
            if bound is not None:
                expected = {**bound["forwards"].get(row["sequence"], {}), **bound["returns"].get(row["sequence"], {})}
                require(all(row.get(k) == value for k, value in expected.items()) and row["sequence"] in bound["forwards"] and row["sequence"] not in decoded_sequences, "Raw actual ordered batch/Graph differs from trajectory")
                decoded_sequences.add(row["sequence"])
            book.begin_forward(row["sequence"], row["members"], row["actual_batch"], row["captured_graph_batch"], row["graph_used"]); current = row["sequence"]
        elif event == "layer":
            require(row["sequence"] == current and book.forward is not None and row["rid"] in book.forward["members"], "Raw layer sequence/RID differs")
            member = book.forward["members"][row["rid"]]
            require(all(row[k] == member[k] for k in member), "Raw layer historical token/generation binding differs")
            require(row["provenance"] == "actual_GPU_bank_and_actual_hot_gather_before_float" and row["proof"] is False, "Raw acquisition self-promoted proof")
            qshape, kvshape = (expected_recipe.query_heads, expected_recipe.head_dim), (expected_recipe.kv_heads, expected_recipe.head_dim)
            q = payload.blob(row["q"], "bf16", qshape); k = payload.blob(row["k"], "bf16", kvshape); v = payload.blob(row["v"], "bf16", kvshape); output = payload.blob(row["output"], "bf16", qshape)
            count = min(row["seq_len"], expected_recipe.top_k)
            positions = payload.blob(row["positions"], "i64", (count,)); locations = payload.blob(row["locations"], "i64", (count,)); live = payload.blob(row["live"], "i64", (4,))
            require(live.tolist()[:2] == [row["slot"], row["seq_len"]] and live[3] == live[2] + 1 and (locations >= 0).all() and row["actual_len"] == count, "Raw actual slot/len/Graph epoch/location mismatch")
            store = book.histories[row["rid"]][row["layer"]]
            require(store.length == row["seq_len"] - 1 and store.buffers is not None, "Raw independent prewrite history incomplete")
            # Preview current-token bytes inside the preallocated single history;
            # no second 6GiB history and no whole-record list is constructed.
            for target, value in zip(store.buffers, (k, v)): target[store.length] = value
            fullk, fullv = [a[:store.length + 1] for a in store.buffers]
            pages = row["backing_bounds"]["shape"][0]
            require(type(pages) is int and pages >= (row["seq_len"] - 1) // expected_recipe.page_size, "Missing actual backing bounds capacity")
            bounds = complete_bounds(fullk, expected_recipe.page_size, row["seq_len"] - 1, pages)
            check_hash(row["backing_bounds"], bf16_bits(bounds), "bf16")
            from shadow214 import validate_target_selection
            expected_positions, _ = independent_selection(bf16_float(q), fullk, expected_recipe, max_pages=pages)
            positions = validate_target_selection(positions, expected_positions, row["seq_len"], expected_recipe)
            selectedk, selectedv = fullk[positions], fullv[positions]
            check_hash(row["selected_k"], selectedk, "bf16"); check_hash(row["selected_v"], selectedv, "bf16")
            result = book.verify_layer(row["rid"], row["layer"], bf16_float(q), k, v, {"actual_len": count, "published_bounds": bounds, "positions": positions, "selected_k": selectedk, "selected_v": selectedv, "output": bf16_float(output)})
            require(result["status"] == "passed_independent_attention_path_cpu", "Independent offline raw numerical comparison failed: " + str(result))
            observations += 1; max_error = max(max_error, result["max_abs_output_error"])
        elif event == "forward_end":
            require(row["sequence"] == current, "Raw forward terminal sequence differs"); book.end_forward(); current = None
        elif event == "free": book.close_request(row["rid"], row["generation"])
        elif event == "terminal": terminal = row
        else: require(False, "Unknown/uncovered raw proof event")
    require(terminal is not None and terminal["receipt"]["status"] == "passed_complete_raw_acquisition_pending_offline_review214" and terminal["receipt"]["raw_numerical_proof"] is False and terminal["receipt"]["full_model_greedy_proof"] is False, "Missing/unapproved raw terminal")
    producer = terminal["receipt"]
    require(canonical(producer["recipe"]) == canonical(asdict(expected_recipe)) and producer["recipe_sha256"] == digest(asdict(expected_recipe)), "Raw terminal recipe drift")
    expected = len(rows) * len(expected_recipe.layers) * expected_recipe.decode_ordinals
    require(producer["coverage_complete"] is True and producer["expected_request_layer_steps"] == producer["observed_request_layer_steps"] == observations == expected and book.receipt()["coverage_complete"] is True and book.receipt()["failure_count"] == 0, "Incomplete full actual raw numerical coverage")
    payload.finish(producer)
    if bound is not None:
        require(sample_index == len(bound["samples"]) and decoded_sequences == set(bound["forwards"]) and bound["shadow"]["index_file"] == file_identity(folder / "proof214.ndjson.gz") and bound["shadow"]["payload_file"] == file_identity(folder / "payload214.bin.gz"), "Raw complete actual trajectory coverage/sealed-byte binding differs")
    return {"kind": "source017_independent_streaming_raw_attention214_v1", "status": "passed_independent_full_raw_attention214", "recipe": asdict(expected_recipe), "recipe_sha256": digest(asdict(expected_recipe)), "actual_request_layer_steps": observations, "max_abs_attention_output_error": max_error, "single_independent_backing_bytes": backing, "proof_index": file_identity(folder / "proof214.ndjson.gz"), "proof_payload": file_identity(folder / "payload214.bin.gz"), "terminal_hash": terminal["sha256"], "actual_QKV_output_bytes_replayed": True, "actual_hot_KV_and_backing_bounds_sha_independently_rebuilt": True, "actual_original_trajectory_bound": bound is not None, "actual_trajectory": bound["file"] if bound else None, "actual_prefetch_score_buffer_direct_equality": False, "GPU_flags_used_as_proof": False, "full_model_greedy_proof": False, "performance_result": False, "capacity_result": False, "MPU_P2P_proof": False, "original_fixed_reference_gates_still_required": True, "scope": "Full raw attention/cache proof for actual acquired Q/prewrite KV and target observations only. Source/model/projection provenance still requires target-trajectory/config/source custody and independent full512 baseline greedy/LP; no MLP/logits/projection/P2P or performance proof."}


def replay_raw(folder, *, expected_recipe=Recipe(), expected_config=None, trajectory=None, enforce_resources=True):
    resources = []
    try:
        return _replay_raw(folder, expected_recipe=expected_recipe, expected_config=expected_config, trajectory=trajectory, enforce_resources=enforce_resources, resources=resources)
    finally:
        for resource in reversed(resources): resource.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(); parser.add_argument("--proof", type=Path, required=True); parser.add_argument("--recording-config", type=Path, required=True); parser.add_argument("--trajectory", type=Path, required=True); parser.add_argument("--output", type=Path, required=True); args = parser.parse_args()
    result = replay_raw(args.proof, expected_config=json.loads(args.recording_config.read_text(encoding="utf-8")), trajectory=args.trajectory)
    with args.output.open("x", encoding="utf-8") as stream: json.dump(result, stream, indent=2, allow_nan=False); stream.write("\n")
