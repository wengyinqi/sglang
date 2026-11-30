"""CPU fake-capture contract tests; these explicitly do NOT execute CUDA Graph."""
from types import SimpleNamespace as NS
import unittest
import numpy as np
from acquire214 import Acquisition, patch_backend
from replay214 import fence_ready_group
from shadow214 import Rejected


class FakeTensor:
    def __init__(self, a, dtype, engine): self.a, self.dtype, self.engine, self.device = np.asarray(a), dtype, engine, "cuda"
    def __getitem__(self, index): return FakeTensor(self.a[index], self.dtype, self.engine)
    def view(self, *shape): return FakeTensor(self.a.reshape(*shape), self.dtype, self.engine)
    def numel(self): return self.a.size
    def element_size(self): return 2 if self.dtype == "bf16" else 8
    def copy_(self, source):
        def copied(): self.a[:] = source.a
        if self.engine.capturing: self.engine.nodes.append(copied)
        else: copied()
        return self
    def add_(self, scalar):
        def added(): self.a[:] += scalar
        if self.engine.capturing: self.engine.nodes.append(added)
        else: added()
        return self


class FakeTorch:
    bfloat16, int64 = "bf16", "i64"
    def __init__(self):
        self.capturing, self.nodes = False, []
        self.cuda = NS(is_current_stream_capturing=lambda: self.capturing, mem_get_info=lambda: (2**40, 2**40))
    def zeros(self, shape, dtype, device): return FakeTensor(np.zeros(shape, np.float32 if dtype == "bf16" else np.int64), dtype, self)
    def replay(self):
        for node in self.nodes: node()


class GraphContractTests(unittest.TestCase):
    def acquisition(self):
        a = Acquisition.__new__(Acquisition); a.torch = FakeTorch(); a.banks = {}; a.reference_bytes = 0
        a.budget = {"GPU_persistent_bank_budget_bytes": 512 * 2**20, "GPU_reserved_free_bytes": 2**30, "GPU_transient_workspace_budget_bytes": 128 * 2**20}
        a.recorder = NS(emit=lambda *args, **kwargs: None); return a
    def test_captured_copy_nodes_refresh_all48_on_every_fake_replay(self):
        a = self.acquisition(); t = a.torch; bank = a.bank(1, "cuda"); calls = []
        class Backend:
            _current_bs = 1
            def __init__(self): self._kv_indices_buf = FakeTensor(np.arange(2048), "i64", t)
            def forward_decode(self, q, k, v, layer, batch, save_kv_cache=True):
                calls.append(layer.layer_id)
                return self._run_separate_attention(q, layer, batch, positions)
            def _run_separate_attention(self, q, layer, batch, positions): return q
            def _run_fused_attention(self, q, layer, batch, positions): return q
        patch_backend(Backend, a); backend = Backend()
        slots, lengths = FakeTensor(np.array([3]), "i64", t), FakeTensor(np.array([16385]), "i64", t)
        batch = NS(req_pool_indices=slots, seq_lens=lengths); positions = FakeTensor(np.arange(2048).reshape(1, -1), "i64", t)
        sources = []
        t.capturing = True
        for layer in range(48):
            q = FakeTensor(np.full((1, 32, 128), layer), "bf16", t); k = FakeTensor(np.full((1, 4, 128), layer), "bf16", t); v = FakeTensor(np.full((1, 4, 128), layer), "bf16", t)
            sources.append((q, k, v)); backend.forward_decode(q, k, v, NS(layer_id=layer), batch)
        t.capturing = False
        self.assertEqual(len(calls), 48); self.assertTrue((bank["epochs"].a == 0).all())
        for replay in (1, 2):
            for layer, source in enumerate(sources):
                for tensor in source: tensor.a[:] = layer + replay
            slots.a[:] = 3 + replay; lengths.a[:] = 16385 + replay
            t.replay()
            self.assertTrue((bank["epochs"].a == replay).all()); self.assertTrue((bank["slots"].a == 3 + replay).all()); self.assertTrue((bank["lengths"].a == 16385 + replay).all())
            for layer in range(48): self.assertEqual(bank["q"][layer].a[0, 0, 0], layer + replay)
        self.assertEqual(len(calls), 48, "Python original was capture-only; replays execute queued COPY/add nodes")
    def test_first_reference_bank_allocation_inside_capture_rejected(self):
        a = self.acquisition(); a.torch.capturing = True
        with self.assertRaisesRegex(Rejected, "allocation inside capture"): a.bank(1, "cuda")
    def test_reference_budget_checked_before_allocation(self):
        a = self.acquisition(); a.budget["GPU_persistent_bank_budget_bytes"] = 1
        with self.assertRaisesRegex(Rejected, "budget"): a.bank(14, "cuda")
        self.assertFalse(a.banks)


class ReadyFenceTests(unittest.TestCase):
    def test_later_completed_request_is_held_without_original_pool_release(self):
        a, b = NS(rid="a", staging=True, tokenmap=[1]), NS(rid="b", staging=True, tokenmap=[2])
        calls = []
        class Coordinator:
            ack_staging_queue = [(None, None, a), (None, None, b)]
            def collect_ready_reqs(self):
                calls.append("collect"); result = []
                while self.ack_staging_queue:
                    req = self.ack_staging_queue.pop(0)[2]; req.staging = False; result.append(req)
                return result
        c = Coordinator()
        result, receipt = fence_ready_group(c, ["a"], lambda: calls.append("sync"), lambda req: (req.rid, req.staging, tuple(req.tokenmap)))
        self.assertEqual([r.rid for r in result], ["a"]); self.assertTrue(b.staging); self.assertEqual(c.ack_staging_queue[0][2].rid, "b"); self.assertTrue(receipt["deferred_state_unchanged"]); self.assertEqual(calls, ["sync", "collect"])
    def test_nonprefix_ready_release_rejected(self):
        c = NS(ack_staging_queue=[(None, None, NS(rid="a")), (None, None, NS(rid="b"))])
        with self.assertRaises(Rejected): fence_ready_group(c, ["b"], lambda: None, lambda r: r.rid)


if __name__ == "__main__": unittest.main(verbosity=2)
