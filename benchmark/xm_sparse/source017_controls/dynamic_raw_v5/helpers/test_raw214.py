"""Independent small-recipe tests; synthetic CPU bytes are not GPU evidence."""
import copy
import dataclasses
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import numpy as np

import raw214 as R
from shadow214 import Recipe, bf16_bits, bf16_float, complete_bounds, independent_attention, independent_selection, canonical, digest

SOURCE_MARKER = {"source_commit": "3ca21f0089b30e13b254491f2b086f073ad11f10", "source_archive_sha256": "0398ab41b5220aa08fc083a3668541483bd967638270cea31e06cd45a9368e84", "provenance": "git_archive"}


def small_recipe(**changes):
    fields = dict(layers=(0,), decode_ordinals=2, query_heads=2, kv_heads=1, head_dim=1, page_size=2, top_k=4, scaling=1)
    fields.update(changes)
    return Recipe(**fields)


def load_events(folder):
    with gzip.open(folder / "proof214.ndjson.gz", "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def save_events(folder, rows):
    previous = "0" * 64
    with gzip.open(folder / "proof214.ndjson.gz", "wt", encoding="utf-8") as stream:
        for index, original in enumerate(rows):
            row = copy.deepcopy(original)
            row.pop("sha256", None)
            row.update(event_index=index, previous_sha256=previous)
            row["sha256"] = digest(row)
            previous = row["sha256"]
            stream.write(canonical(row).decode() + "\n")


class StreamingRawTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.number = 0

    def fixture(self, *, recipe=None):
        recipe = recipe or small_recipe()
        folder = self.root / str(self.number)
        self.number += 1
        rows = [{"rid": "synthetic-a", "input_row": 0, "prompt_ids": [1, 2, 3, 4]}]
        config = {"source_marker": SOURCE_MARKER, "explicit_CPU_synthetic_fixture": True, "model_config_sha256": recipe.model_config_sha256, "module_sha256": {}, "raw_evidence_budget": {"uncompressed_payload_budget_bytes": 1 << 20, "disk_reserved_free_bytes": 1, "CPU_record_transient_budget_bytes": 1 << 20, "CPU_offline_transient_budget_bytes": 1 << 20}}
        state = {"rid": "synthetic-a", "slot": 0, "generation": 1}
        writer = R.RawWriter(folder, recipe, rows, config, enforce_resources=False)
        writer.open_request(state)
        initial_k = bf16_bits(np.arange(4, dtype=np.float32).reshape(4, 1, 1))
        initial_v = bf16_bits(np.full((4, 1, 1), 2, dtype=np.float32))
        for layer in recipe.layers:
            writer.prefill(state, layer, 0, [1, 2, 3, 4], initial_k, initial_v)
        writer.ready(state["rid"], state["generation"])
        writer.sampled([{**state, "effective_output": True, "output_ordinal": 0, "greedy_token_id": 11}])
        history_k, history_v = initial_k.copy(), initial_v.copy()
        for ordinal in range(1, recipe.decode_ordinals + 1):
            member = {**state, "input_row": 0, "ordinal": ordinal, "seq_len": 4 + ordinal, "logical_position": 3 + ordinal, "input_token_id": 10 + ordinal, "token_history_sha256": digest([1, 2, 3, 4] + list(range(11, 11 + ordinal)))}
            writer.begin_forward(ordinal, [member], 1, 1, True)
            current_k = bf16_bits(np.array([[3 + ordinal]], dtype=np.float32))
            current_v = bf16_bits(np.array([[2]], dtype=np.float32))
            history_k = np.concatenate([history_k, current_k[None]])
            history_v = np.concatenate([history_v, current_v[None]])
            q = bf16_bits(np.array([[1], [2]], dtype=np.float32))
            pages = (len(history_k) + recipe.page_size - 1) // recipe.page_size
            bounds = bf16_bits(complete_bounds(history_k, recipe.page_size, len(history_k) - 1, pages))
            positions, _ = independent_selection(bf16_float(q), history_k, recipe, max_pages=pages)
            selected_k, selected_v = history_k[positions], history_v[positions]
            output = bf16_bits(independent_attention(bf16_float(q), selected_k, selected_v, recipe), exact=False)
            actual = {"q": q, "k": current_k, "v": current_v, "output": output, "positions": positions, "locations": positions + 100, "live": np.array([0, 4 + ordinal, ordinal - 1, ordinal]), "selected_k": selected_k, "selected_v": selected_v, "backing_bounds": bounds}
            for layer in recipe.layers:
                writer.layer(member, layer, actual)
            writer.end_forward()
            writer.sampled([{**state, "effective_output": True, "output_ordinal": ordinal, "greedy_token_id": 11 + ordinal}])
        writer.free(state)
        receipt = writer.terminal()
        return folder, recipe, receipt

    def reject(self, folder, recipe):
        with self.assertRaises((ValueError, EOFError, gzip.BadGzipFile, KeyError, StopIteration)):
            R.replay_raw(folder, expected_recipe=recipe, enforce_resources=False)

    def test_complete_synthetic_small_recipe_streaming_proof(self):
        folder, recipe, _ = self.fixture()
        result = R.replay_raw(folder, expected_recipe=recipe, enforce_resources=False)
        self.assertEqual(result["actual_request_layer_steps"], 2)
        self.assertLess(result["max_abs_attention_output_error"], 1e-12)
        self.assertTrue(result["actual_QKV_output_bytes_replayed"])
        self.assertTrue(result["actual_hot_KV_and_backing_bounds_sha_independently_rebuilt"])
        self.assertFalse(result["GPU_flags_used_as_proof"])
        self.assertFalse(result["full_model_greedy_proof"])
        self.assertFalse(result["actual_prefetch_score_buffer_direct_equality"])

    def test_actual_q_k_v_output_each_payload_bitflip_rejected(self):
        for name in ("q", "k", "v", "output"):
            with self.subTest(name=name):
                folder, recipe, _ = self.fixture()
                row = next(z for z in load_events(folder) if z["event"] == "layer")
                data = bytearray(gzip.decompress((folder / "payload214.bin.gz").read_bytes()))
                data[row[name]["offset"]] ^= 1
                (folder / "payload214.bin.gz").write_bytes(gzip.compress(data))
                self.reject(folder, recipe)

    def test_rehashed_index_cannot_trust_selected_KV_or_bounds_hash(self):
        for field in ("selected_k", "selected_v", "backing_bounds"):
            with self.subTest(field=field):
                folder, recipe, _ = self.fixture()
                events = load_events(folder)
                next(z for z in events if z["event"] == "layer")[field]["sha256"] = "0" * 64
                save_events(folder, events)
                self.reject(folder, recipe)

    def test_output_numerical_error_rejected_even_after_payload_hash_repair(self):
        folder, recipe, _ = self.fixture()
        events = load_events(folder)
        row = next(z for z in events if z["event"] == "layer")
        data = bytearray(gzip.decompress((folder / "payload214.bin.gz").read_bytes()))
        metadata = row["output"]
        wrong = bf16_bits(np.full((2, 1), 4, dtype=np.float32)).astype("<u2").tobytes()
        data[metadata["offset"]:metadata["offset"] + metadata["bytes"]] = wrong
        metadata["sha256"] = hashlib.sha256(wrong).hexdigest()
        (folder / "payload214.bin.gz").write_bytes(gzip.compress(data))
        producer = events[-1]["receipt"]
        producer["payload_uncompressed_sha256"] = hashlib.sha256(data).hexdigest()
        producer["payload_file"] = R.file_identity(folder / "payload214.bin.gz")
        save_events(folder, events)
        self.reject(folder, recipe)

    def test_payload_uncompressed_truncation_and_trailing_bytes_rejected(self):
        for mode in ("truncate", "append"):
            with self.subTest(mode=mode):
                folder, recipe, _ = self.fixture()
                payload = gzip.decompress((folder / "payload214.bin.gz").read_bytes())
                (folder / "payload214.bin.gz").write_bytes(gzip.compress(payload[:-1] if mode == "truncate" else payload + b"x"))
                self.reject(folder, recipe)

    def test_gzip_truncation_rejected(self):
        folder, recipe, _ = self.fixture()
        payload = folder / "payload214.bin.gz"
        payload.write_bytes(payload.read_bytes()[:-8])
        self.reject(folder, recipe)

    def test_missing_layer_ordinal_and_generation_rejected_with_valid_chain(self):
        for mode in ("missing_layer", "missing_ordinal", "stale_generation"):
            with self.subTest(mode=mode):
                folder, recipe, _ = self.fixture()
                events = load_events(folder)
                if mode == "missing_layer":
                    layer = next(i for i,z in enumerate(events) if z["event"] == "layer")
                    events.pop(layer)
                elif mode == "missing_ordinal":
                    next(z for z in events if z["event"] == "forward")["members"][0]["ordinal"] = 2
                else:
                    next(z for z in events if z["event"] == "layer")["generation"] += 1
                save_events(folder, events)
                self.reject(folder, recipe)

    def test_dtype_storage_endian_order_offset_and_shape_rejected(self):
        changes = (("dtype", "float16"), ("storage_dtype", ">u2"), ("endianness", "big"), ("order", "F"), ("offset", 9999), ("shape", [1, 2]))
        for key, value in changes:
            with self.subTest(key=key):
                folder, recipe, _ = self.fixture()
                events = load_events(folder)
                next(z for z in events if z["event"] == "layer")["q"][key] = value
                save_events(folder, events)
                self.reject(folder, recipe)

    def test_modified_full_recipe_and_tolerance_rejected_even_with_new_digest(self):
        for key, value in (("query_heads", 3), ("decode_ordinals", 3), ("output_atol", 10), ("score_rtol", 1), ("numerical_review_mode", "online")):
            with self.subTest(key=key):
                folder, recipe, _ = self.fixture()
                events = load_events(folder)
                events[0]["recipe"][key] = value
                events[0]["recipe_sha256"] = digest(events[0]["recipe"])
                save_events(folder, events)
                self.reject(folder, recipe)

    def test_model_source_marker_and_archive_drift_rejected(self):
        for mode in ("model", "source_commit", "source_archive", "source_provenance"):
            with self.subTest(mode=mode):
                folder, recipe, _ = self.fixture()
                events = load_events(folder)
                if mode == "model":
                    events[0]["model_config_sha256"] = "0" * 64
                elif mode == "source_commit":
                    events[0]["source_marker"]["source_commit"] = "0" * 40
                elif mode == "source_archive":
                    events[0]["source_marker"]["source_archive_sha256"] = "0" * 64
                else:
                    events[0]["source_marker"]["provenance"] = "unbound"
                save_events(folder, events)
                self.reject(folder, recipe)

    def test_missing_or_extra_terminal_and_forged_coverage_rejected(self):
        for mode in ("missing", "extra", "coverage"):
            with self.subTest(mode=mode):
                folder, recipe, _ = self.fixture()
                events = load_events(folder)
                if mode == "missing":
                    events.pop()
                elif mode == "extra":
                    events.append(copy.deepcopy(events[-1]))
                else:
                    events[-1]["receipt"]["observed_request_layer_steps"] += 1
                save_events(folder, events)
                self.reject(folder, recipe)

    def test_actual_epoch_and_locations_rejected_even_with_repaired_hash(self):
        for field, replacement in (("live", [0, 5, 1, 1]), ("locations", [-1, 1, 2, 3])):
            with self.subTest(field=field):
                folder, recipe, _ = self.fixture()
                events = load_events(folder)
                row = next(z for z in events if z["event"] == "layer")
                data = bytearray(gzip.decompress((folder / "payload214.bin.gz").read_bytes()))
                metadata = row[field]
                wrong = np.array(replacement, dtype="<i8").tobytes()
                self.assertEqual(len(wrong), metadata["bytes"])
                data[metadata["offset"]:metadata["offset"] + metadata["bytes"]] = wrong
                metadata["sha256"] = hashlib.sha256(wrong).hexdigest()
                (folder / "payload214.bin.gz").write_bytes(gzip.compress(data))
                events[-1]["receipt"]["payload_uncompressed_sha256"] = hashlib.sha256(data).hexdigest()
                events[-1]["receipt"]["payload_file"] = R.file_identity(folder / "payload214.bin.gz")
                save_events(folder, events)
                self.reject(folder, recipe)


if __name__ == "__main__":
    unittest.main()
