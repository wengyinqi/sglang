"""Independent BF16 Quest/cache/attention shadow for a NON-TIMED validation pass.

This module imports no sglang/torch and never obtains oracle KV from the target
hot cache or target host pool. The external collector must pass projection K/V
before cache write; provenance labels alone do not validate that collector.
Source017 remains immutable. Full-model greedy and the old fixed-reference
gates remain outside this module, even when every shadow comparison passes.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
import math
import numpy as np

SOURCE_COMMIT = "3ca21f0089b30e13b254491f2b086f073ad11f10"
MODEL_CONFIG_SHA = "a1ee086a68d0cbfc87316da00ba4b8507bd1292978108e2496201a30a450f438"
# Source017 quest_algorithm.py uses FINITE torch.finfo(bfloat16).max/min.
# IEEE BF16 word 0x7f7f is the largest finite value, not +infinity 0x7f80.
BF16_FINITE_MAX = float(np.array([0x7f7f0000], dtype=np.uint32).view(np.float32)[0])


class Rejected(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise Rejected(message)


def exact_int(value, name, minimum=0):
    require(type(value) is int and value >= minimum, name + " is not an exact integer")
    return value


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def bf16_float(bits):
    bits = np.asarray(bits)
    require(bits.dtype == np.uint16, "Expected exact BF16 uint16 bits")
    return (bits.astype(np.uint32) << 16).view(np.float32)


def bf16_bits(value, *, exact=True):
    a = np.asarray(value)
    if a.dtype == np.uint16:
        out = np.array(a, copy=True)
    else:
        a = np.asarray(a, dtype=np.float32)
        require(np.isfinite(a).all(), "Nonfinite projection KV")
        word = a.view(np.uint32)
        rounded = word + np.uint32(0x7fff) + ((word >> 16) & np.uint32(1))
        out = (rounded >> 16).astype(np.uint16)
        if exact:
            require(np.array_equal(bf16_float(out), a), "Projection KV must already be BF16")
    require(np.isfinite(bf16_float(out)).all(), "Nonfinite projection BF16 KV")
    return out


@dataclass(frozen=True)
class Recipe:
    diagnostic_namespace: str = "same_trajectory214_v1"
    numerical_review_mode: str = "offline_streaming_after_model_stop"
    layers: tuple = tuple(range(48))
    decode_ordinals: int = 511
    query_heads: int = 32
    kv_heads: int = 4
    head_dim: int = 128
    page_size: int = 64
    top_k: int = 2048
    scaling: float = 1 / math.sqrt(128)
    logits_soft_cap: float = 0.0
    source_commit: str = SOURCE_COMMIT
    model_config_sha256: str = MODEL_CONFIG_SHA
    # These are explicit proposed ATTENTION diagnostic tolerances, not LP gates.
    output_atol: float = 0.02
    output_rtol: float = 0.02
    score_atol: float = 0.0001
    score_rtol: float = 0.00001

    def __post_init__(self):
        require(self.diagnostic_namespace == "same_trajectory214_v1" and self.numerical_review_mode == "offline_streaming_after_model_stop", "Changed diagnostic namespace/offline review mode")
        require(self.layers and len(set(self.layers)) == len(self.layers), "Duplicate/empty layers")
        require(all(type(x) is int and x >= 0 for x in self.layers), "Invalid absolute layer")
        for name in ("decode_ordinals", "query_heads", "kv_heads", "head_dim", "page_size", "top_k"):
            exact_int(getattr(self, name), name, 1)
        require(self.query_heads % self.kv_heads == 0, "GQA group mismatch")
        require(self.top_k % self.page_size == 0, "Partial topk page unsupported")
        for name in ("scaling", "output_atol", "output_rtol", "score_atol", "score_rtol", "logits_soft_cap"):
            require(math.isfinite(getattr(self, name)) and getattr(self, name) >= 0, "Invalid " + name)
        require(self.scaling > 0, "Zero scaling")


def complete_bounds(k_bits, page_size, published_tokens, max_pages):
    """Published summaries lag current token; invalid pages reverse finite BF16 extrema."""
    k = bf16_float(k_bits)
    require(0 <= published_tokens <= len(k), "Invalid published-token boundary")
    pages = published_tokens // page_size
    require(max_pages >= pages, "Summary capacity insufficient")
    result = np.empty((max_pages, *k.shape[1:], 2), dtype=np.float32)
    result[..., 0] = BF16_FINITE_MAX
    result[..., 1] = -BF16_FINITE_MAX
    if pages:
        full = k[:pages * page_size].reshape(pages, page_size, *k.shape[1:])
        result[:pages, ..., 0] = full.min(axis=1)
        result[:pages, ..., 1] = full.max(axis=1)
    return result


def independent_page_scores(q, bounds, recipe):
    """Split signs BEFORE GQA averaging. Never perform invalid-inf arithmetic."""
    q = np.asarray(q, dtype=np.float32)
    require(q.shape == (recipe.query_heads, recipe.head_dim) and np.isfinite(q).all(), "Invalid Q")
    bounds = np.asarray(bounds, dtype=np.float32)
    require(bounds.ndim == 4 and bounds.shape[1:] == (recipe.kv_heads, recipe.head_dim, 2), "Invalid bounds shape")
    grouped = q.astype(np.float64).reshape(recipe.kv_heads, -1, recipe.head_dim)
    positive = np.maximum(grouped, 0).mean(axis=1)
    negative = np.minimum(grouped, 0).mean(axis=1)
    valid = (bounds[..., 0] <= bounds[..., 1]).all(axis=(1, 2))
    safe = np.where(valid[:, None, None, None], bounds, 0).astype(np.float64)
    scores = (positive * safe[..., 1] + negative * safe[..., 0]).sum(axis=(1, 2))
    scores[~valid] = -np.inf
    return scores


def independent_selection(q, k_bits, recipe, *, max_pages=None):
    length = len(k_bits)
    require(length > 0, "Empty attention history")
    if length < recipe.top_k:
        return np.arange(length, dtype=np.int64), {"selection_boundary": "dense_short", "cutoff_gap": None}
    candidates = max(length - recipe.page_size, 0) // recipe.page_size
    take = recipe.top_k // recipe.page_size - 1
    max_pages = max_pages if max_pages is not None else max(math.ceil(length / recipe.page_size), 1)
    # Only pages before recent window matter, and every one excludes latest KV.
    bounds = complete_bounds(k_bits, recipe.page_size, length - 1, max_pages)
    scores = independent_page_scores(q, bounds, recipe)[:candidates]
    require(candidates >= take and np.isfinite(scores).all(), "Missing valid historical summary")
    order = np.argsort(-scores, kind="stable")
    gap = None
    if take and candidates > take:
        lower, upper = float(scores[order[take - 1]]), float(scores[order[take]])
        gap = lower - upper
        uncertainty = 2 * recipe.score_atol + recipe.score_rtol * (abs(lower) + abs(upper))
        require(gap > uncertainty, "Indeterminate selection cutoff: tie/near-tie is not an exact page proof")
    selected = (order[:take, None] * recipe.page_size + np.arange(recipe.page_size)).reshape(-1)
    recent = np.arange(length - recipe.page_size, length)
    return np.concatenate((selected, recent)).astype(np.int64), {"selection_boundary": "strict_cutoff", "cutoff_gap": gap}


def validate_target_selection(target, expected, length, recipe):
    positions = np.asarray(target)
    require(positions.ndim == 1 and np.issubdtype(positions.dtype, np.integer), "Selection must be exact integer positions")
    actual = min(length, recipe.top_k)
    require(len(positions) >= actual, "Missing actual selected tokens")
    positions = positions[:actual].astype(np.int64)
    require(len(set(positions.tolist())) == actual and ((positions >= 0) & (positions < length)).all(), "Duplicate/OOB selected token")
    if length < recipe.top_k:
        require(np.array_equal(positions, expected), "Short-context dense selection differs")
    else:
        p = recipe.page_size
        require(np.array_equal(positions[-p:], np.arange(length - p, length)), "Latest-token recent window differs")
        chunks = positions[:-p].reshape(-1, p)
        require(all(np.array_equal(row, np.arange(row[0], row[0] + p)) and row[0] % p == 0 for row in chunks), "Historical selection is not complete ordered pages")
        # Order among selected pages does not change mathematical attention.
        require(set(positions.tolist()) == set(expected.tolist()), "Independent Quest selected-page set differs")
    return positions


def independent_attention(q, selected_k, selected_v, recipe):
    q = np.asarray(q, dtype=np.float64)
    k, v = bf16_float(selected_k).astype(np.float64), bf16_float(selected_v).astype(np.float64)
    require(k.shape == v.shape and k.shape[1:] == (recipe.kv_heads, recipe.head_dim), "Independent attention KV shape")
    require(q.shape == (recipe.query_heads, recipe.head_dim), "Independent attention Q shape")
    require(np.isfinite(q).all() and len(k), "Nonfinite/empty attention")
    groups = recipe.query_heads // recipe.kv_heads
    output = np.empty_like(q)
    for h in range(recipe.query_heads):
        kv = h // groups
        scores = (k[:, kv] @ q[h]) * recipe.scaling
        if recipe.logits_soft_cap:
            scores = recipe.logits_soft_cap * np.tanh(scores / recipe.logits_soft_cap)
        scores -= scores.max()
        weights = np.exp(scores)
        weights /= weights.sum()
        output[h] = weights @ v[:, kv]
    return output


class IndependentBacking:
    """Append-only prewrite ingress; each append copies, never aliases target storage."""
    def __init__(self, recipe, capacity=None):
        self.recipe, self.chunks, self.length = recipe, [], 0
        self.buffers = tuple(np.empty((capacity, recipe.kv_heads, recipe.head_dim), dtype=np.uint16) for _ in range(2)) if capacity is not None else None

    def append(self, start, k, v, origin):
        require(origin == "projection_before_cache_write", "Target hot/host KV cannot establish oracle history")
        require(start == self.length, "Missing/duplicate/out-of-order independent KV")
        kb, vb = bf16_bits(k), bf16_bits(v)
        require(kb.shape == vb.shape and kb.ndim == 3 and kb.shape[1:] == (self.recipe.kv_heads, self.recipe.head_dim), "Projection KV shape")
        require(len(kb) > 0, "Empty projection ingress")
        if self.buffers is not None:
            require(self.length + len(kb) <= len(self.buffers[0]), "Independent backing capacity exceeded")
            for buffer, data in zip(self.buffers, (kb, vb)):
                buffer[self.length:self.length + len(kb)] = data
        else:
            self.chunks.append((kb, vb))
        self.length += len(kb)

    def arrays(self):
        require(self.length > 0, "No independent projection history")
        if self.buffers is not None:
            result = tuple(b[:self.length].view() for b in self.buffers)
            for array in result:
                array.flags.writeable = False
            return result
        return tuple(np.concatenate([chunk[i] for chunk in self.chunks], axis=0) for i in (0, 1))


class ShadowBook:
    def __init__(self, recipe, request_rows, *, runtime_acquisition_validated=False):
        require(runtime_acquisition_validated is False, "CPU library cannot assert runtime acquisition validation")
        self.recipe = recipe
        require(request_rows and len(set(r["rid"] for r in request_rows)) == len(request_rows), "Duplicate/empty RID cohort")
        require([r["input_row"] for r in request_rows] == list(range(len(request_rows))), "Missing input-row/RID binding")
        self.rows = {r["rid"]: dict(r) for r in request_rows}
        self.active, self.slot_generations, self.histories = {}, {}, {}
        self.generated = {rid: [] for rid in self.rows}
        self.coverage = np.zeros((len(request_rows), recipe.decode_ordinals, len(recipe.layers)), dtype=np.bool_)
        self.forward, self.last_sequence, self.failures, self.flags = None, -1, [], {}

    def open_request(self, rid, slot, generation):
        require(rid in self.rows and rid not in self.active, "Unknown/active RID")
        exact_int(slot, "slot"); exact_int(generation, "generation", 1)
        require(slot not in [s[0] for s in self.active.values()], "Slot shared by active RIDs")
        require(generation == self.slot_generations.get(slot, 0) + 1, "Stale/missing slot generation")
        require(rid not in self.histories, "Retract/recompute needs a separately reviewed history contract")
        self.slot_generations[slot] = generation
        self.active[rid] = (slot, generation, False)
        capacity = len(self.rows[rid]["prompt_ids"]) + self.recipe.decode_ordinals
        self.histories[rid] = {layer: IndependentBacking(self.recipe, capacity) for layer in self.recipe.layers}

    def prefill(self, rid, generation, layer, start, token_ids, k, v, origin):
        state = self.active.get(rid)
        require(state is not None and state[1] == generation and not state[2], "Stale/ready prefill lifecycle")
        require(layer in self.histories[rid], "Uncovered prefill layer")
        prompt = self.rows[rid]["prompt_ids"]
        require(token_ids and token_ids == prompt[start:start + len(token_ids)], "Prefill prompt/history mismatch")
        require(len(k) == len(token_ids) == len(v), "Prefill token/KV length differs")
        self.histories[rid][layer].append(start, k, v, origin)

    def ready(self, rid, generation):
        slot, gen, ready = self.active[rid]
        require(gen == generation and not ready, "Duplicate/stale staging ready")
        require(all(s.length == len(self.rows[rid]["prompt_ids"]) for s in self.histories[rid].values()), "Incomplete all-layer prefill before ready")
        self.active[rid] = (slot, gen, True)

    def generated_token(self, rid, output_ordinal, token_id):
        exact_int(output_ordinal, "output ordinal"); exact_int(token_id, "generated token")
        require(output_ordinal == len(self.generated[rid]) and output_ordinal <= self.recipe.decode_ordinals, "Missing/duplicate output token")
        self.generated[rid].append(token_id)

    def begin_forward(self, sequence, members, actual_batch, captured_graph_batch, graph_used):
        exact_int(sequence, "sequence")
        require(self.forward is None and sequence > self.last_sequence, "Nested/duplicate/out-of-order forward")
        require(type(actual_batch) is int and actual_batch == len(members) > 0, "Actual batch membership mismatch")
        require(type(graph_used) is bool, "Missing actual Graph outcome")
        if graph_used:
            exact_int(captured_graph_batch, "captured Graph B", actual_batch)
        else:
            require(captured_graph_batch is None, "Eager forward cannot claim captured B")
        require(len({m["rid"] for m in members}) == len(members), "Duplicate forward RID")
        for m in members:
            rid = m["rid"]
            require(rid in self.active and self.active[rid] == (m["slot"], m["generation"], True), "RID/slot/generation not ready")
            ordinal = exact_int(m["ordinal"], "decode ordinal", 1)
            require(ordinal <= self.recipe.decode_ordinals, "Uncovered ordinal")
            row = self.rows[rid]
            require(m["input_row"] == row["input_row"], "Input-row/RID changed")
            previous = self.coverage[row["input_row"], :ordinal - 1]
            require(previous.all() and not self.coverage[row["input_row"], ordinal - 1].any(), "Missing/duplicate ordinal coverage")
            history = row["prompt_ids"] + self.generated[rid][:ordinal]
            require(len(self.generated[rid]) == ordinal, "Missing target forced history token")
            require(m["seq_len"] == len(history) and m["logical_position"] == len(history) - 1 and m["input_token_id"] == history[-1], "Current input/position/seq_len differs from trajectory")
            require(m["token_history_sha256"] == digest(history), "Token history digest differs")
        self.forward = {"sequence": sequence, "members": {m["rid"]: dict(m) for m in members}, "actual_batch": actual_batch, "captured_graph_batch": captured_graph_batch}

    def verify_layer(self, rid, layer, q, current_k, current_v, target, origin="projection_before_cache_write"):
        require(self.forward is not None and rid in self.forward["members"] and layer in self.recipe.layers, "Unbound layer observation")
        m = self.forward["members"][rid]
        index = (m["input_row"], m["ordinal"] - 1, self.recipe.layers.index(layer))
        require(not self.coverage[index], "Duplicate layer/ordinal observation")
        store = self.histories[rid][layer]
        require(store.length == m["seq_len"] - 1, "Independent history does not end before current token")
        store.append(store.length, np.asarray(current_k)[None], np.asarray(current_v)[None], origin)
        k, v = store.arrays()
        status = {"sequence": self.forward["sequence"], "rid": rid, "slot": m["slot"], "generation": m["generation"], "ordinal": m["ordinal"], "layer": layer}
        try:
            require(target["actual_len"] == min(len(k), self.recipe.top_k), "Target actual_lens mismatch")
            bounds = np.asarray(target["published_bounds"], dtype=np.float32)
            expected_bounds = complete_bounds(k, self.recipe.page_size, len(k) - 1, len(bounds))
            require(np.array_equal(bounds, expected_bounds), "Independent published summary mismatch")
            expected, boundary = independent_selection(q, k, self.recipe, max_pages=len(bounds))
            positions = validate_target_selection(target["positions"], expected, len(k), self.recipe)
            require(np.array_equal(bf16_bits(target["selected_k"]), k[positions]), "Resolved hot K differs from independent backing")
            require(np.array_equal(bf16_bits(target["selected_v"]), v[positions]), "Resolved hot V differs from independent backing")
            output = independent_attention(q, k[positions], v[positions], self.recipe)
            observed = np.asarray(target["output"], dtype=np.float64).reshape(output.shape)
            require(np.isfinite(observed).all(), "Nonfinite target attention output")
            error = np.abs(observed - output)
            require((error <= self.recipe.output_atol + self.recipe.output_rtol * np.abs(output)).all(), "Independent attention output mismatch")
            status.update(status="passed_independent_attention_path_cpu", max_abs_output_error=float(error.max()), **boundary)
        except (Rejected, ValueError, KeyError) as e:
            status.update(status="failed_independent_attention_path", error=str(e))
            self.failures.append(status)
        self.coverage[index] = True
        self.flags[(rid, layer)] = self.flags.get((rid, layer), 0) | int(status["status"].startswith("failed"))
        return status

    def end_forward(self):
        require(self.forward is not None, "No active forward")
        for m in self.forward["members"].values():
            require(self.coverage[m["input_row"], m["ordinal"] - 1].all(), "Missing actual RID/layer coverage")
        self.last_sequence, self.forward = self.forward["sequence"], None

    def close_request(self, rid, generation, reason="completed"):
        require(reason == "completed", "Retract/free before full coverage is unsupported and invalidates proof")
        slot, gen, ready = self.active[rid]
        require(gen == generation and ready and self.coverage[self.rows[rid]["input_row"]].all(), "Premature/stale free")
        require(len(self.generated[rid]) == self.recipe.decode_ordinals + 1, "Missing full output trajectory")
        del self.active[rid]

    def receipt(self):
        complete = bool(self.coverage.all() and not self.active and self.forward is None)
        return {"kind": "source017_same_trajectory_independent_CPU_shadow214", "recipe": asdict(self.recipe), "recipe_sha256": digest(asdict(self.recipe)), "expected_request_layer_steps": int(self.coverage.size), "observed_request_layer_steps": int(self.coverage.sum()), "coverage_complete": complete, "comparison_failures": self.failures[:128], "failure_count": len(self.failures), "status": "passed_CPU_shadow_contract_and_comparisons" if complete and not self.failures else "incomplete_or_failed_CPU_shadow", "runtime_acquisition_validated": False, "real_GPU_attention_proof": False, "full_model_greedy_proof": False, "original_fixed_reference_gates_still_required": True, "performance_result": False, "capacity_result": False, "MPU_P2P_proof": False}


def estimated_cost(requests=14, prompt_tokens=16384, recipe=Recipe()):
    steps = requests * len(recipe.layers) * recipe.decode_ordinals
    kv_bytes = requests * (prompt_tokens + recipe.decode_ordinals) * len(recipe.layers) * recipe.kv_heads * recipe.head_dim * 2 * 2
    ops = steps * recipe.query_heads * recipe.top_k * recipe.head_dim * 4
    return {"request_layer_steps": steps, "independent_BF16_KV_bytes": kv_bytes, "independent_BF16_KV_GiB": kv_bytes / 2**30, "QK_plus_PV_FLOPs": ops, "notes": "Separate non-timed pass; CPU FLOPs omit softmax/bounds and are not a runtime prediction. The book preallocates BF16 backing, avoiding full-history concatenation at every ordinal."}
