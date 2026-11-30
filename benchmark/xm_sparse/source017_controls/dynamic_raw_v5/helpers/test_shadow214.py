import dataclasses
import copy
import json
from pathlib import Path
from types import SimpleNamespace as NS
import tempfile
import unittest
import numpy as np
from shadow214 import *
from record214 import *
from replay214 import read_chain, validate_trajectory, validate_shadow_acquisition, compare_sample, replay


def small_recipe(**kw):
    args = dict(layers=(0,), decode_ordinals=2, query_heads=2, kv_heads=1, head_dim=1, page_size=2, top_k=4, scaling=1)
    args.update(kw)
    return Recipe(**args)


def target_for(q, k, v, recipe):
    bounds = complete_bounds(k, recipe.page_size, len(k) - 1, max(1, math.ceil(len(k) / recipe.page_size)))
    positions, _ = independent_selection(q, k, recipe, max_pages=len(bounds))
    return {"actual_len": min(len(k), recipe.top_k), "published_bounds": bounds, "positions": positions, "selected_k": k[positions].copy(), "selected_v": v[positions].copy(), "output": independent_attention(q, k[positions], v[positions], recipe)}


class Bf16Tests(unittest.TestCase):
    def test_exact_bits_roundtrip(self):
        values = np.array([0, -0., 1, -2, 128, 1.5], np.float32)
        self.assertTrue(np.array_equal(bf16_float(bf16_bits(values)), values))
    def test_non_bf16_projection_rejected(self):
        with self.assertRaises(Rejected): bf16_bits([0.1])
    def test_nonfinite_bits_rejected(self):
        for a in ([np.nan], [np.inf], np.array([0x7f80], np.uint16)):
            with self.subTest(a=str(a)), self.assertRaises(Rejected): bf16_bits(a)
    def test_bitwise_negative_zero_preserved(self):
        self.assertEqual(int(bf16_bits(np.array([-0.], np.float32))[0]), 0x8000)


class QuestTests(unittest.TestCase):
    def test_gqa_sign_before_average(self):
        r = small_recipe(page_size=1, top_k=2)
        q = np.array([[1], [-1]], np.float32)
        bounds = np.array([[[[0, 8]]], [[[2, 2]]]], np.float32)
        self.assertEqual(independent_page_scores(q, bounds, r).tolist(), [4., 0.])
    def test_zero_query_invalid_sentinel_no_nan(self):
        r = small_recipe()
        b = np.array([[[[np.inf, -np.inf]]], [[[1, 1]]]], np.float32)
        scores = independent_page_scores(np.zeros((2, 1)), b, r)
        self.assertEqual(scores[0], -np.inf); self.assertEqual(scores[1], 0)
    def test_partial_page_not_published(self):
        k = bf16_bits(np.arange(5, dtype=np.float32).reshape(-1, 1, 1))
        b = complete_bounds(k, 2, 4, 3)
        self.assertEqual(b[:2, 0, 0].tolist(), [[0., 1.], [2., 3.]])
        self.assertEqual(b[2, 0, 0].tolist(), [BF16_FINITE_MAX, -BF16_FINITE_MAX])
    def test_current_completed_page_lags_one_token(self):
        k = bf16_bits(np.arange(6, dtype=np.float32).reshape(-1, 1, 1))
        b = complete_bounds(k, 2, 5, 3)
        self.assertEqual(b[2, 0, 0].tolist(), [BF16_FINITE_MAX, -BF16_FINITE_MAX])
    def test_real_source017_finite_bf16_sentinel_golden(self):
        # Golden is constructed from raw IEEE BF16 words, not oracle helper.
        golden = (np.array([0x7f7f, 0xff7f], dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)
        bounds = complete_bounds(np.array([[[0x3f80]]], np.uint16), 64, 0, 265)
        self.assertTrue(np.isfinite(bounds).all())
        self.assertTrue(np.array_equal(bounds[264, 0, 0], golden))
    def test_recent_crosses_two_pages_no_duplicates(self):
        r = small_recipe()
        k = bf16_bits(np.arange(7, dtype=np.float32).reshape(-1, 1, 1))
        p, _ = independent_selection(np.ones((2, 1)), k, r)
        self.assertEqual(p.tolist(), [2, 3, 5, 6])
    def test_latest_token_always_selected(self):
        r = small_recipe()
        k = bf16_bits(np.array([20, 21, 4, 5, 0], np.float32).reshape(-1, 1, 1))
        p, _ = independent_selection(np.ones((2, 1)), k, r)
        self.assertEqual(p[-1], 4)
    def test_short_context_uses_only_actual_prefix(self):
        r = small_recipe(); k = bf16_bits(np.zeros((3, 1, 1)))
        p, _ = independent_selection(np.ones((2, 1)), k, r)
        self.assertEqual(p.tolist(), [0, 1, 2])
        self.assertEqual(validate_target_selection([0, 1, 2, 2], p, 3, r).tolist(), [0, 1, 2])
    def test_exact_topk_no_cutoff_needed(self):
        r = small_recipe(); k = bf16_bits(np.zeros((4, 1, 1)))
        p, _ = independent_selection(np.ones((2, 1)), k, r)
        self.assertEqual(p.tolist(), [0, 1, 2, 3])
    def test_cutoff_tie_fails_closed(self):
        r = small_recipe(); k = bf16_bits(np.zeros((8, 1, 1)))
        with self.assertRaisesRegex(Rejected, "Indeterminate"): independent_selection(np.ones((2, 1)), k, r)
    def test_near_cutoff_fails_closed(self):
        r = small_recipe(score_atol=1); k = bf16_bits(np.arange(8, dtype=np.float32).reshape(-1, 1, 1))
        with self.assertRaisesRegex(Rejected, "Indeterminate"): independent_selection(np.ones((2, 1)) * 0.01, k, r)
    def test_duplicate_or_oob_positions_rejected(self):
        r = small_recipe()
        for target in ([0, 0, 2, 3], [0, 1, 2, 4]):
            with self.subTest(target=target), self.assertRaises(Rejected): validate_target_selection(target, np.arange(4), 4, r)
    def test_partial_historical_page_rejected(self):
        with self.assertRaises(Rejected): validate_target_selection([1, 2, 6, 7], np.array([0, 1, 6, 7]), 8, small_recipe())
    def test_wrong_recent_window_rejected(self):
        with self.assertRaises(Rejected): validate_target_selection([0, 1, 4, 5], np.array([0, 1, 6, 7]), 8, small_recipe())
    def test_soft_cap_and_gqa_attention(self):
        r = small_recipe(logits_soft_cap=0.5)
        k = bf16_bits(np.array([0, 1], np.float32).reshape(-1, 1, 1)); v = bf16_bits(np.array([2, 4], np.float32).reshape(-1, 1, 1))
        out = independent_attention(np.array([[1], [-1]]), k, v, r)
        self.assertGreater(out[0, 0], 3); self.assertLess(out[1, 0], 3)
    def test_reversed_page_invalid_in_every_dimension(self):
        r = small_recipe(head_dim=2)
        b = np.array([[[[1, 2], [3, 2]]]], np.float32)
        self.assertEqual(independent_page_scores(np.ones((2, 2)), b, r)[0], -np.inf)


class BackingTests(unittest.TestCase):
    def test_target_hot_or_host_self_proof_rejected(self):
        for origin in ("target_hot_cache", "target_host_pool", "unknown"):
            with self.subTest(origin=origin), self.assertRaises(Rejected): IndependentBacking(small_recipe()).append(0, np.ones((1, 1, 1)), np.ones((1, 1, 1)), origin)
    def test_ingress_copies_and_does_not_alias(self):
        k = np.ones((2, 1, 1)); store = IndependentBacking(small_recipe())
        store.append(0, k, k, "projection_before_cache_write"); k[:] = 8
        self.assertEqual(bf16_float(store.arrays()[0]).tolist(), [[[1.]], [[1.]]])
    def test_missing_duplicate_or_wrong_shape_ingress_rejected(self):
        store = IndependentBacking(small_recipe())
        for start, k in ((1, np.zeros((1, 1, 1))), (0, np.zeros((1, 2, 1))), (0, np.zeros((0, 1, 1)))):
            with self.subTest(start=start, shape=k.shape), self.assertRaises(Rejected): store.append(start, k, k, "projection_before_cache_write")


class BookTests(unittest.TestCase):
    def make_book(self, r=None, rid="a", input_row=0):
        r = r or small_recipe(); rows = [{"rid": rid, "input_row": input_row, "prompt_ids": [1, 2, 3, 4]}]
        b = ShadowBook(r, rows); b.open_request(rid, 2, 1)
        k = np.arange(4, dtype=np.float32).reshape(-1, 1, 1)
        for layer in r.layers: b.prefill(rid, 1, layer, 0, [1, 2, 3, 4], k, k, "projection_before_cache_write")
        b.ready(rid, 1); b.generated_token(rid, 0, 5)
        return b
    def member(self, b, ordinal=1):
        history = [1, 2, 3, 4] + b.generated["a"]
        return dict(rid="a", slot=2, generation=1, input_row=0, ordinal=ordinal, seq_len=len(history), logical_position=len(history) - 1, input_token_id=history[-1], token_history_sha256=digest(history))
    def step(self, b, ordinal=1, target_mutate=None):
        b.begin_forward(ordinal, [self.member(b, ordinal)], 1, None, False)
        k = bf16_bits(np.arange(4 + ordinal, dtype=np.float32).reshape(-1, 1, 1)); q = np.ones((2, 1))
        target = target_for(q, k, k, b.recipe)
        if target_mutate: target_mutate(target)
        result = b.verify_layer("a", 0, q, bf16_float(k[-1]), bf16_float(k[-1]), target)
        b.end_forward(); b.generated_token("a", ordinal, 5 + ordinal)
        return result
    def test_complete_small_book(self):
        b = self.make_book(); self.step(b); self.step(b, 2); b.close_request("a", 1)
        receipt = b.receipt(); self.assertTrue(receipt["coverage_complete"]); self.assertEqual(receipt["failure_count"], 0)
        for field in ("runtime_acquisition_validated", "real_GPU_attention_proof", "full_model_greedy_proof", "performance_result", "capacity_result", "MPU_P2P_proof"): self.assertIs(receipt[field], False)
        self.assertTrue(receipt["original_fixed_reference_gates_still_required"])
    def test_faults_summary_k_v_selection_and_output(self):
        faults = {
            "summary": lambda t: t["published_bounds"].__setitem__((0, 0, 0, 0), 9),
            "K": lambda t: t["selected_k"].__setitem__((0, 0, 0), int(bf16_bits([99])[0])),
            "V": lambda t: t["selected_v"].__setitem__((0, 0, 0), int(bf16_bits([99])[0])),
            "selection": lambda t: t["positions"].__setitem__(0, t["positions"][-1]),
            "output": lambda t: t["output"].__setitem__((0, 0), 99),
            "actual_len": lambda t: t.__setitem__("actual_len", 1),
        }
        for name, fault in faults.items():
            with self.subTest(name=name):
                b = self.make_book(); result = self.step(b, target_mutate=fault)
                self.assertEqual(result["status"], "failed_independent_attention_path"); self.assertEqual(b.receipt()["failure_count"], 1)
    def test_stale_generation_rejected(self):
        b = self.make_book(); m = self.member(b); m["generation"] = 2
        with self.assertRaises(Rejected): b.begin_forward(0, [m], 1, None, False)
    def test_wrong_row_history_token_or_position_rejected(self):
        for field, value in (("input_row", 1), ("token_history_sha256", "0" * 64), ("input_token_id", 99), ("logical_position", 3)):
            with self.subTest(field=field):
                b = self.make_book(); m = self.member(b); m[field] = value
                with self.assertRaises(Rejected): b.begin_forward(0, [m], 1, None, False)
    def test_missing_full48_layer_coverage_rejected(self):
        b = self.make_book(small_recipe(layers=tuple(range(48))))
        b.begin_forward(0, [self.member(b)], 1, 1, True)
        with self.assertRaisesRegex(Rejected, "coverage"): b.end_forward()
    def test_skip_ordinal_rejected(self):
        b = self.make_book(); b.generated_token("a", 1, 6)
        with self.assertRaises(Rejected): b.begin_forward(0, [self.member(b, 2)], 1, None, False)
    def test_duplicate_ordinal_rejected(self):
        b = self.make_book(); self.step(b)
        with self.assertRaises(Rejected): b.begin_forward(2, [self.member(b, 1)], 1, None, False)
    def test_wrong_actual_captured_B_rejected(self):
        for actual, captured, used in ((2, 2, True), (1, 0, True), (1, 1, False), (1, None, True)):
            with self.subTest(actual=actual, captured=captured, used=used):
                b = self.make_book()
                with self.assertRaises(Rejected): b.begin_forward(0, [self.member(b)], actual, captured, used)
    def test_duplicate_layer_rejected(self):
        b = self.make_book(); b.begin_forward(0, [self.member(b)], 1, None, False)
        k = bf16_bits(np.arange(5, dtype=np.float32).reshape(-1, 1, 1)); q = np.ones((2, 1)); target = target_for(q, k, k, b.recipe)
        b.verify_layer("a", 0, q, np.ones((1, 1)) * 4, np.ones((1, 1)) * 4, target)
        with self.assertRaises(Rejected): b.verify_layer("a", 0, q, np.ones((1, 1)) * 4, np.ones((1, 1)) * 4, target)
    def test_premature_free_or_retract_rejected(self):
        for reason in ("completed", "retract", "abort"):
            b = self.make_book()
            with self.subTest(reason=reason), self.assertRaises(Rejected): b.close_request("a", 1, reason)
    def test_ready_requires_all_prefill_layers(self):
        b = ShadowBook(small_recipe(layers=(0, 1)), [{"rid": "a", "input_row": 0, "prompt_ids": [1]}]); b.open_request("a", 0, 1)
        b.prefill("a", 1, 0, 0, [1], np.ones((1, 1, 1)), np.ones((1, 1, 1)), "projection_before_cache_write")
        with self.assertRaises(Rejected): b.ready("a", 1)
    def test_slot_generation_reuse_after_complete_RID(self):
        r = small_recipe(decode_ordinals=1)
        b = ShadowBook(r, [{"rid": "a", "input_row": 0, "prompt_ids": [1]}, {"rid": "b", "input_row": 1, "prompt_ids": [1]}]); b.open_request("a", 0, 1)
        b.coverage[0] = True; b.generated["a"] = [2, 3]; b.active["a"] = (0, 1, True); b.close_request("a", 1)
        with self.assertRaises(Rejected): b.open_request("b", 0, 1)
        b.open_request("b", 0, 2); self.assertEqual(b.active["b"], (0, 2, False))
    def test_CPU_cannot_claim_validated_runtime_acquisition(self):
        with self.assertRaises(Rejected): ShadowBook(small_recipe(), [{"rid": "a", "input_row": 0, "prompt_ids": [1]}], runtime_acquisition_validated=True)
    def test_full48x511_synthetic_coverage_requires_every_layer_ordinal(self):
        r = Recipe(layers=tuple(range(48)), decode_ordinals=511, query_heads=1, kv_heads=1, head_dim=1, page_size=1, top_k=1, scaling=1)
        b = ShadowBook(r, [{"rid": "a", "input_row": 0, "prompt_ids": [1]}]); b.open_request("a", 0, 1)
        for layer in r.layers: b.prefill("a", 1, layer, 0, [1], np.ones((1, 1, 1)), np.ones((1, 1, 1)), "projection_before_cache_write")
        b.ready("a", 1); b.generated_token("a", 0, 2)
        for ordinal in range(1, 512):
            history = [1] + b.generated["a"]
            member = dict(rid="a", slot=0, generation=1, input_row=0, ordinal=ordinal, seq_len=len(history), logical_position=len(history) - 1, input_token_id=history[-1], token_history_sha256=digest(history))
            b.begin_forward(ordinal, [member], 1, 1, True)
            k = bf16_bits(np.ones((len(history), 1, 1))); q = np.ones((1, 1)); target = target_for(q, k, k, r)
            for layer in r.layers:
                result = b.verify_layer("a", layer, q, np.ones((1, 1)), np.ones((1, 1)), target)
                self.assertEqual(result["status"], "passed_independent_attention_path_cpu")
            b.end_forward(); b.generated_token("a", ordinal, ordinal + 2)
        b.close_request("a", 1); receipt = b.receipt()
        self.assertEqual(receipt["observed_request_layer_steps"], 24528)
        self.assertTrue(receipt["coverage_complete"]); self.assertIs(receipt["real_GPU_attention_proof"], False)
    def test_cost_exact_full48x511_R14(self):
        c = estimated_cost(); self.assertEqual(c["request_layer_steps"], 343392); self.assertAlmostEqual(c["independent_BF16_KV_GiB"], 21.65496826171875)


def recording_config(root):
    prompt = [1, 2]
    return {"kind": "source017_non_timed_same_trajectory_recording214_v1", "source_marker": MARKER, "model_config_sha256": MODEL_CONFIG_SHA, "module_sha256": {k: "1" * 64 for k in TARGETS}, "request_rows": [{"rid": "a", "input_row": 0, "prompt_ids": prompt, "input_sha256": digest(prompt)}], "output_dir": str(root), "performance_result": False, "capacity_result": False, "expected_output_tokens": 512, "seed": 1729}


class RecorderTests(unittest.TestCase):
    def test_pool_original_called_once_returns_same_and_tracks_generation(self):
        calls = []
        class Pool:
            def alloc(self, reqs):
                calls.append("alloc")
                for req in reqs: req.req_pool_idx = 3
                return [3]
            def free(self, req): calls.append("free"); req.req_pool_idx = None; return sentinel
        sentinel = object()
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recorder(recording_config(Path(tmp) / "record"))
            patch_pool(Pool, rec); pool = Pool()
            req = NS(rid="a", origin_input_ids=[1, 2], req_pool_idx=None, sampling_params=NS())
            self.assertEqual(pool.alloc([req]), [3]); self.assertEqual(rec.active[3]["generation"], 1)
            self.assertIs(pool.free(req), sentinel); self.assertEqual(calls, ["alloc", "free"])
            rec.close()
            rows = read_chain(next((Path(tmp) / "record").glob("*/trajectory214.ndjson")))
            self.assertFalse(rows[-1]["recording_complete"])
    def test_observation_error_poisons_but_retains_original_return(self):
        class Pool:
            def alloc(self, reqs): reqs[0].req_pool_idx = 1; return [1]
            def free(self, req): req.req_pool_idx = None
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recorder(recording_config(Path(tmp) / "r")); patch_pool(Pool, rec)
            req = NS(rid="a", origin_input_ids=[999], req_pool_idx=None, sampling_params=NS())
            self.assertEqual(Pool().alloc([req]), [1]); self.assertTrue(rec.invalid); rec.close()
    def test_original_pool_exception_retained(self):
        class Pool:
            def alloc(self, reqs): raise OSError("original")
            def free(self, req): pass
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recorder(recording_config(Path(tmp) / "r")); patch_pool(Pool, rec)
            with self.assertRaisesRegex(OSError, "original"): Pool().alloc([NS(req_pool_idx=None)])
            rec.close()
    def test_raw_chain_tamper_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recorder(recording_config(Path(tmp) / "r")); rec.close(); path = next((Path(tmp) / "r").glob("*/trajectory214.ndjson"))
            data = path.read_text(); path.write_text(data.replace('"seed":1729', '"seed":1730'))
            with self.assertRaises(Rejected): read_chain(path)
    def test_CPU_recording_config_cannot_assert_performance(self):
        c = recording_config(Path("unused")); c["performance_result"] = True
        with self.assertRaises(Rejected): validate_config(c)
    def test_missing_final_terminal_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "r"; p.write_text("[]\n")
            with self.assertRaises((ValueError, KeyError, TypeError)): read_chain(p)
    def test_teacher_forced_ID_and_LP_faults_rejected(self):
        target = {"rows": [{"greedy_token_id": 2, "greedy_logprob": -0.4}]}
        self.assertEqual(compare_sample(target, [2], [-0.4]), 0)
        for ids, lp in (([3], [-0.4]), ([2], [-0.5]), ([2], [float("nan")]), ([], [])):
            with self.subTest(ids=ids, lp=lp), self.assertRaises(Rejected): compare_sample(target, ids, lp)
    def test_fresh_record_cannot_be_accepted_while_incomplete(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = Recorder(recording_config(Path(tmp) / "r")); rec.close()
            with self.assertRaises(Rejected): validate_trajectory(read_chain(next((Path(tmp) / "r").glob("*/trajectory214.ndjson"))))


def synthetic_full512(root):
    rec = Recorder(recording_config(root))
    identity = dict(rid="a", slot=0, generation=1, input_row=0)
    params = dict(top_k=1, ignore_eos=True, max_new_tokens=512, frequency_penalty=0, presence_penalty=0, repetition_penalty=1)
    rec.emit("request_alloc", **identity, prompt_ids=[1, 2], sampling_params=params)
    history = [1, 2]
    for ordinal in range(512):
        mode = "extend" if ordinal == 0 else "decode"
        ids = history if ordinal == 0 else history[-1:]
        positions = list(range(2)) if ordinal == 0 else [len(history) - 1]
        base = dict(input_ids=list(ids), req_pool_indices=[0], seq_lens=[len(history)], seq_lens_cpu=[len(history)], seq_lens_sum=len(history), out_cache_loc=list(range(1, len(ids) + 1)), forward_mode=mode, actual_batch=1, sampling_is_all_greedy=True)
        wb = {**base, "kind": "ModelWorkerBatch", "extend_prefix_lens": [0] if ordinal == 0 else None, "extend_seq_lens": [2] if ordinal == 0 else None}
        wb["request_state"] = [dict(rid="a", fill_ids=[1, 2], output_ids=history[2:], kv_allocated_len=len(history), kv_committed_len=len(history), is_chunked=0, hisparse_staging=False, decode_batch_idx=ordinal, extend_batch_idx=1)]
        fb = {**base, "kind": "ForwardBatch", "positions": positions}
        member = {**identity, **({"decode_ordinal": ordinal, "token_history_sha256": digest(history)} if ordinal else {})}
        mr = dict(slot=0, logical_token_locs=list(range(len(history))), logical_to_physical=list(range(len(history))), host_locs=list(range(len(history))), hot_token_positions_by_layer=[[0] for _ in range(48)], hot_buffer_locs=[0])
        rec.emit("forward_start", sequence=ordinal, members=[member], worker_batch=wb, forward_batch=fb, mappings={"request_rows": [mr]})
        rec.emit("forward_return", sequence=ordinal, graph_used=True, captured_graph_batch=1, actual_batch=1, success=True)
        token = ordinal + 3
        rec.emit("sample_return", sequence=ordinal, rows=[{**identity, "output_ordinal": ordinal, "effective_output": True, "greedy_token_id": token, "greedy_logprob": -0.25}], raw_output_modified=False)
        history.append(token)
        if ordinal == 0:
            rec.emit("staging_admit_return", **identity, hisparse_staging=True)
            rec.emit("staging_ready_return", **identity, hisparse_staging=False)
            rec.emit("staging_ready_group", rows=[identity], original_return_order=["a"])
    rec.emit("lifecycle_request_finished_before", **identity)
    rec.emit("lifecycle_request_finished_return", rid="a")
    rec.emit("request_free", **identity, generated_tokens=512)
    rec.generated["a"] = history[2:]
    rec.close()
    return read_chain(next(Path(root).glob("*/trajectory214.ndjson")))


class FullTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.rows = synthetic_full512(Path(self.tmp.name) / "record")
    def tearDown(self): self.tmp.cleanup()
    def test_complete_full512_record_and_CPU_callback_replay(self):
        proof = validate_trajectory(self.rows); self.assertEqual(len(proof["forwards"]), 512)
        class Baseline:
            def event(self, row):
                if row["event"] == "sample_return":
                    return compare_sample(row, [r["greedy_token_id"] for r in row["rows"]], [-0.25] * len(row["rows"]))
        result = replay(self.rows, Baseline())
        self.assertEqual(result["effective_output_tokens_compared"], 512)
        self.assertIs(result["full_model_greedy_proof"], False); self.assertIs(result["performance_result"], False)
    def test_full512_missing_position_or_generation_rejected(self):
        for field, value in (("positions", [0]), ("input_ids", [999]), ("seq_lens", [1]), ("out_cache_loc", [])):
            rows = copy.deepcopy(self.rows); fw = next(r for r in rows if r["event"] == "forward_start" and r["sequence"] == 10)
            fw["forward_batch"][field] = value
            with self.subTest(field=field), self.assertRaises(Rejected): validate_trajectory(rows)
    def test_stale_slot_generation_rejected(self):
        rows = copy.deepcopy(self.rows); next(r for r in rows if r["event"] == "forward_start" and r["sequence"] == 10)["members"][0]["generation"] = 2
        with self.assertRaises(Rejected): validate_trajectory(rows)
    def test_uncovered_retract_or_event_rejected(self):
        for event in ("lifecycle_retract_req_before", "unreviewed_event"):
            rows = copy.deepcopy(self.rows); rows.insert(20, {"event": event})
            with self.subTest(event=event), self.assertRaises(Rejected): validate_trajectory(rows)
    def test_missing_all48_hot_mapping_rejected(self):
        rows = copy.deepcopy(self.rows); fw = next(r for r in rows if r["event"] == "forward_start")
        fw["mappings"]["request_rows"][0]["hot_token_positions_by_layer"] = [[0]] * 47
        with self.assertRaises(Rejected): validate_trajectory(rows)
    def test_actual_graph_B_missing_rejected(self):
        rows = copy.deepcopy(self.rows); next(r for r in rows if r["event"] == "forward_return")["captured_graph_batch"] = None
        with self.assertRaises(Rejected): validate_trajectory(rows)
    def test_CPU_callback_teacherforcing_fault_stops_at_first_mismatch(self):
        class Baseline:
            def event(self, row):
                if row["event"] == "sample_return": return compare_sample(row, [999], [-0.25])
        with self.assertRaises(Rejected): replay(self.rows, Baseline())
    def test_511_outputs_cannot_claim_full512(self):
        rows = copy.deepcopy(self.rows); rows = [r for r in rows if not (r["event"] == "sample_return" and r["sequence"] == 511)]
        with self.assertRaises(Rejected): validate_trajectory(rows)
    def shadow_rows(self):
        rows = copy.deepcopy(self.rows); config = rows[0]["config"]
        config["enable_attention_shadow"] = True
        config["diagnostic_recipe"] = dataclasses.asdict(Recipe())
        config["diagnostic_recipe_sha256"] = digest(config["diagnostic_recipe"])
        config["raw_evidence_budget"] = {name: 2**30 for name in ("uncompressed_payload_budget_bytes", "index_and_trajectory_budget_bytes", "disk_reserved_free_bytes", "CPU_record_transient_budget_bytes", "CPU_offline_transient_budget_bytes", "CPU_offline_reserved_free_bytes")}
        config["module_sha256"] = {k: "1" * 64 for k in {**TARGETS, **ACQUISITION_TARGETS}}
        config["reference_budget"] = {"cpu_backing_budget_bytes": 2**30, "GPU_persistent_bank_budget_bytes": 512 * 2**20, "GPU_transient_workspace_budget_bytes": 128 * 2**20, "CPU_reserved_free_bytes": 2**30, "GPU_reserved_free_bytes": 2**30, "expected_allowed_NUMA_nodes": [0]}
        for seq in range(1, 512): rows.insert(-1, {"event": "shadow_forward_complete", "sequence": seq, "actual_batch": 1, "actual_request_layer_steps": 48, "captured_graph_batch": 1, "failures_this_run": 0, "performance_result": False, "capacity_result": False})
        recipe = json.loads(canonical(dataclasses.asdict(Recipe())))
        receipt = {"status": "passed_complete_raw_acquisition_pending_offline_review214", "coverage_complete": True, "raw_numerical_proof": False, "index_file": {"bytes": 1}, "payload_file": {"bytes": 1}, "expected_request_layer_steps": 24528, "observed_request_layer_steps": 24528, "recipe": recipe, "recipe_sha256": digest(recipe), "runtime_GPU_acquisition_executed": True, "runtime_GPU_acquisition_independently_validated": False, "real_GPU_attention_proof": False, "full_model_greedy_proof": False}
        rows.insert(-1, {"event": "shadow_terminal", "receipt": receipt}); return rows
    def test_raw_trajectory_never_promotes_shadow(self):
        rows = self.shadow_rows()
        self.assertFalse(validate_trajectory(rows)["shadow_verified"])
        receipt = validate_shadow_acquisition(rows); self.assertFalse(receipt["shadow_verified"]); self.assertFalse(receipt["full_model_greedy_proof"])
    def test_missing_shadow_events_fail_acquisition_gate(self):
        rows = self.shadow_rows(); rows = [r for r in rows if not r["event"].startswith("shadow_")]
        self.assertFalse(validate_trajectory(rows)["shadow_verified"])
        with self.assertRaises(Rejected): validate_shadow_acquisition(rows)
    def test_shadow_terminal_failure_missingflags_or_missinglayer_fails(self):
        for field, value in (("raw_numerical_proof", True), ("coverage_complete", False), ("accumulated_GPU_flags", [[0] * 47]), ("observed_request_layer_steps", 24527), ("real_GPU_attention_proof", True)):
            rows = self.shadow_rows(); next(r for r in rows if r["event"] == "shadow_terminal")["receipt"][field] = value
            with self.subTest(field=field), self.assertRaises(Rejected): validate_shadow_acquisition(rows)
    def test_shadow_changed_tolerance_even_with_matching_digest_rejected(self):
        for field in ("output_atol", "output_rtol", "score_atol", "score_rtol"):
            rows = self.shadow_rows(); receipt = next(r for r in rows if r["event"] == "shadow_terminal")["receipt"]
            receipt["recipe"][field] *= 10; receipt["recipe_sha256"] = digest(receipt["recipe"])
            with self.subTest(field=field), self.assertRaises(Rejected): validate_shadow_acquisition(rows)
    def test_shadow_changed_shape_source_or_scaling_even_with_matching_digest_rejected(self):
        for field, value in (("query_heads", 16), ("kv_heads", 2), ("head_dim", 64), ("page_size", 32), ("top_k", 1024), ("scaling", 1), ("logits_soft_cap", 1), ("source_commit", "0" * 40), ("model_config_sha256", "0" * 64)):
            rows = self.shadow_rows(); receipt = next(r for r in rows if r["event"] == "shadow_terminal")["receipt"]
            receipt["recipe"][field] = value; receipt["recipe_sha256"] = digest(receipt["recipe"])
            with self.subTest(field=field), self.assertRaises(Rejected): validate_shadow_acquisition(rows)
    def test_shadow_missing_extra_recipe_fields_rejected(self):
        for missing in (True, False):
            rows = self.shadow_rows(); receipt = next(r for r in rows if r["event"] == "shadow_terminal")["receipt"]
            if missing: del receipt["recipe"]["output_atol"]
            else: receipt["recipe"]["unreviewed_option"] = True
            receipt["recipe_sha256"] = digest(receipt["recipe"])
            with self.subTest(missing=missing), self.assertRaises(Rejected): validate_shadow_acquisition(rows)
    def test_shadow_missing_or_changed_recipe_digest_rejected(self):
        for value in (None, "0" * 64, digest({"layers": list(range(48)), "decode_ordinals": 511})):
            rows = self.shadow_rows(); receipt = next(r for r in rows if r["event"] == "shadow_terminal")["receipt"]
            if value is None: del receipt["recipe_sha256"]
            else: receipt["recipe_sha256"] = value
            with self.subTest(value=value), self.assertRaises(Rejected): validate_shadow_acquisition(rows)


if __name__ == "__main__":
    unittest.main(verbosity=2)
