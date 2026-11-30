"""Opt-in source017 prewrite QKV acquisition, including CUDA Graph COPY nodes.

This is reference-only instrumentation, NEVER a timed/capacity arm. Per-B
static banks must be allocated in eager warmup before capture. At capture,
copy_/add_ nodes acquire fresh Q/K/V, positions, resolved locations, output,
live slot IDs and seq_lens on EACH replay. An outer actual-forward hook checks
epoch increments and live binding, then synchronously runs the CPU oracle.
214 records actual bytes and hashes, then performs numerical review OFFLINE
after the target model stops. No CPU FP64 oracle or full independent history
is allocated in the target process. GPU behavior remains unvalidated.
"""
import functools
import json
import os
import re
import threading
from pathlib import Path
import numpy as np
from shadow214 import Recipe, digest, require, bf16_float
from raw214 import RawWriter


class Acquisition:
    def __init__(self, recorder):
        import torch
        self.torch, self.recorder = torch, recorder
        self.recipe = Recipe()
        self.raw = RawWriter(recorder.output_root / "raw-proof214", self.recipe, recorder.config["request_rows"], recorder.config)
        self.banks, self.before, self.local, self.backend = {}, {}, threading.local(), None
        self.reference_bytes = 0
        self.budget = recorder.config["reference_budget"]
        t_free, _ = torch.cuda.mem_get_info()
        require(t_free >= self.budget["GPU_reserved_free_bytes"] + self.budget["GPU_transient_workspace_budget_bytes"], "Insufficient free GPU HBM for explicitly separate reference workspace/reserve")
        self.failed, self.layer_steps = 0, 0

    def cpu_bf16(self, tensor):
        t = self.torch
        require(tensor.dtype == t.bfloat16, "Acquisition requires exact BF16 projection/output")
        return tensor.detach().contiguous().view(t.int16).cpu().numpy().view(np.uint16)

    def bank(self, bs, device):
        if bs not in self.banks:
            t = self.torch
            require(not t.cuda.is_current_stream_capturing(), "Reference bank first allocation inside capture is forbidden; complete eager warmup required")
            shapes = {"q": (48, bs, 32, 128), "k": (48, bs, 4, 128), "v": (48, bs, 4, 128), "output": (48, bs, 32, 128), "positions": (48, bs, 2048), "locations": (48, bs, 2048), "slots": (48, bs), "lengths": (48, bs), "epochs": (48, bs)}
            nbytes = sum(int(np.prod(shape)) * (2 if name in ("q", "k", "v", "output") else 8) for name, shape in shapes.items())
            require(self.reference_bytes + nbytes <= self.budget["GPU_persistent_bank_budget_bytes"], "Reference Graph banks exceed explicit persistent budget")
            free, _ = t.cuda.mem_get_info()
            require(free >= nbytes + self.budget["GPU_reserved_free_bytes"] + self.budget["GPU_transient_workspace_budget_bytes"], "Insufficient GPU HBM for separate reference bank/workspace/reserve")
            bank = {name: t.zeros(shape, dtype=t.bfloat16 if name in ("q", "k", "v", "output") else t.int64, device=device) for name, shape in shapes.items()}
            require(nbytes == sum(a.numel() * a.element_size() for a in bank.values()), "Reference bank accounting dtype differs")
            self.reference_bytes += nbytes
            self.banks[bs] = bank
            self.recorder.emit("shadow_reference_bank_created", captured_batch=bs, allocated_bytes=nbytes, total_reference_only_GPU_bytes=self.reference_bytes, belongs_to_target_named8GiB_budget=False, performance_result=False, capacity_result=False)
        return self.banks[bs]

    def allocated(self, state):
        if Path("/proc/meminfo").exists():
            fields = {line.split(':')[0]: int(line.split()[1]) * 1024 for line in Path("/proc/meminfo").read_text().splitlines() if ':' in line and len(line.split()) >= 2 and line.split()[1].isdigit()}
            need = self.recorder.config["raw_evidence_budget"]["CPU_record_transient_budget_bytes"]
            require(fields.get("MemAvailable", 0) >= need + self.budget["CPU_reserved_free_bytes"], "Insufficient free CPU DDR for independent backing/reserve")
            status = Path("/proc/self/status").read_text()
            mask = re.search(r"^Mems_allowed_list:\s*(\S+)", status, re.M)
            require(mask is not None, "Original process NUMA mask unavailable")
            allowed = []
            for part in mask.group(1).split(','):
                ends = [int(x) for x in part.split('-')]
                allowed.extend(range(ends[0], ends[-1] + 1))
            require(allowed == self.budget["expected_allowed_NUMA_nodes"], "Original allowed NUMA nodes changed")
            free = 0
            for node in allowed:
                text = Path(f"/sys/devices/system/node/node{node}/meminfo").read_text()
                match = re.search(r"MemFree:\s*(\d+)\s*kB", text)
                require(match is not None, "Allowed NUMA free memory unavailable")
                free += int(match.group(1)) * 1024
            require(free >= need + self.budget["CPU_reserved_free_bytes"], "Insufficient allowed-NUMA DDR for separate reference backing/reserve")
        self.raw.open_request(state)

    def prewrite_prefill(self, layer, k, v):
        frame = getattr(self.recorder.local, "current", None)
        if frame is None or frame["forward_batch"]["forward_mode"] != "extend":
            return
        kb, vb = self.cpu_bf16(k), self.cpu_bf16(v)
        cursor = 0
        wb = frame["worker_batch"]
        for i, m in enumerate(frame["members"]):
            start, count = wb["extend_prefix_lens"][i], wb["extend_seq_lens"][i]
            tokens = frame["forward_batch"]["input_ids"][cursor:cursor + count]
            state = {name: m[name] for name in ("rid", "slot", "generation", "input_row")}
            self.raw.prefill(state, layer.layer_id, start, tokens, kb[cursor:cursor + count], vb[cursor:cursor + count])
            cursor += count
        require(cursor == len(kb), "Prefill projection/token segmentation differs")

    def forward_before(self):
        # Tiny CPU copies synchronize; this is a NON-TIMED diagnostic.
        self.before = {bs: bank["epochs"].detach().cpu().numpy().copy() for bs, bank in self.banks.items()}

    def forward_after(self, runner, frame, graph_used, captured_bs):
        if frame["forward_batch"]["forward_mode"] != "decode":
            return
        actual = len(frame["members"])
        bs = captured_bs if graph_used else actual
        require(bs in self.banks, "No captured/eager reference bank for actual forward")
        bank, t = self.banks[bs], self.torch
        observed = {name: (self.cpu_bf16(value) if name in ("q", "k", "v", "output") else value.detach().cpu().numpy()) for name, value in bank.items()}
        before = self.before.get(bs, np.zeros_like(observed["epochs"]))
        require(np.array_equal(observed["epochs"][:, :actual], before[:, :actual] + 1), "Missing/duplicate Graph replay COPY-node epoch for all48 actual rows")
        slots, lengths = frame["forward_batch"]["req_pool_indices"], frame["forward_batch"]["seq_lens"]
        require(np.array_equal(observed["slots"][:, :actual], np.broadcast_to(slots, (48, actual))) and np.array_equal(observed["lengths"][:, :actual], np.broadcast_to(lengths, (48, actual))), "Graph acquisition live RID-slot/seq_len buffers differ")
        require(min(lengths) >= 2048, "First acquisition implementation supports full-topk decode only")
        members = []
        for i, m in enumerate(frame["members"]):
            members.append({**m, "ordinal": m["decode_ordinal"], "seq_len": lengths[i], "logical_position": lengths[i] - 1, "input_token_id": frame["forward_batch"]["input_ids"][i]})
        self.raw.begin_forward(frame["sequence"], members, actual, captured_bs, graph_used)
        backend = self.backend
        require(backend is runner.decode_attn_backend, "Acquired backend differs from actual runner")
        for layer in range(48):
            # Target hot rows are OBSERVATIONS ONLY. Oracle history is prewrite.
            locs = bank["locations"][layer, :actual]
            raw_k, raw_v = runner.token_to_kv_pool.get_kv_buffer(layer)
            transient = actual * 2048 * 4 * 128 * 2 * 2
            require(transient <= self.budget["GPU_transient_workspace_budget_bytes"], "Reference selected-row gather exceeds explicit transient budget")
            hot_k, hot_v = self.cpu_bf16(raw_k[locs]), self.cpu_bf16(raw_v[locs])
            target_bounds = backend.quest.page_k_bounds[layer, slots]
            bounds = self.cpu_bf16(target_bounds)
            for i, m in enumerate(frame["members"]):
                actual_bytes = {"q": observed["q"][layer, i], "k": observed["k"][layer, i], "v": observed["v"][layer, i], "output": observed["output"][layer, i], "positions": observed["positions"][layer, i], "locations": observed["locations"][layer, i], "live": np.array([observed["slots"][layer, i], observed["lengths"][layer, i], before[layer, i], observed["epochs"][layer, i]], dtype=np.int64), "selected_k": hot_k[i], "selected_v": hot_v[i], "backing_bounds": bounds[i]}
                self.raw.layer(members[i], layer, actual_bytes); self.layer_steps += 1
        self.raw.end_forward()
        self.recorder.emit("shadow_forward_complete", sequence=frame["sequence"], actual_batch=actual, captured_graph_batch=captured_bs, actual_request_layer_steps=48 * actual, failures_this_run=self.failed, reference_only_GPU_bytes=self.reference_bytes, performance_result=False, capacity_result=False)

    def ready(self, rid, generation):
        self.raw.ready(rid, generation)

    def sampled(self, rows):
        self.raw.sampled(rows)

    def freed(self, state):
        self.raw.free(state)

    def terminal(self):
        receipt = self.raw.terminal()
        receipt.update(reference_only_GPU_bytes=self.reference_bytes, target_summary_observation_domain="Quest backing_bounds BF16 before float conversion (resident HBM or CPU offload backing)", coverage_scope="actual prewrite history/Q/output plus positions/locations/live epochs; actual hot KV/backing bounds SHA; numerical proof requires separate offline replay")
        self.recorder.emit("shadow_terminal", receipt=receipt)


def patch_pool(cls, acquisition):
    original = cls.set_kv_buffer
    @functools.wraps(original)
    def set_buffer(self, layer, loc, k, v, *args, **kwargs):
        acquisition.recorder.observe(lambda: acquisition.prewrite_prefill(layer, k, v))
        return original(self, layer, loc, k, v, *args, **kwargs)
    cls.set_kv_buffer = set_buffer


def patch_backend(cls, acquisition):
    original = cls.forward_decode
    @functools.wraps(original)
    def decode(self, q, k, v, layer, forward_batch, save_kv_cache=True):
        t = acquisition.torch
        require(save_kv_cache and k is not None and v is not None, "Missing independent current-token projection ingress")
        require(q.dtype == k.dtype == v.dtype == t.bfloat16, "Non-BF16 acquisition unsupported")
        require(getattr(layer, "k_scale_float", None) in (None, 1) and getattr(layer, "v_scale_float", None) in (None, 1), "Quantized scales unsupported")
        bs, lid = int(self._current_bs), layer.layer_id
        bank = acquisition.bank(bs, q.device)
        acquisition.backend = self
        bank["q"][lid].copy_(q.view(bs, 32, 128))
        bank["k"][lid].copy_(k.view(bs, 4, 128))
        bank["v"][lid].copy_(v.view(bs, 4, 128))
        bank["slots"][lid].copy_(forward_batch.req_pool_indices[:bs])
        bank["lengths"][lid].copy_(forward_batch.seq_lens[:bs])
        bank["epochs"][lid].add_(1)
        result = original(self, q, k, v, layer, forward_batch, save_kv_cache)
        bank["output"][lid].copy_(result.view(bs, 32, 128))
        return result
    cls.forward_decode = decode
    for method in ("_run_separate_attention", "_run_fused_attention"):
        attention = getattr(cls, method)
        def observed(self, q, layer, forward_batch, positions, _original=attention, _method=method):
            result = _original(self, q, layer, forward_batch, positions)
            bs, lid = int(self._current_bs), layer.layer_id
            bank = acquisition.bank(bs, q.device)
            bank["positions"][lid].copy_(positions[:bs])
            locs = self._fused_tma.device_locs[:bs] if _method == "_run_fused_attention" else self._kv_indices_buf[:bs * 2048].view(bs, 2048)
            bank["locations"][lid].copy_(locs)
            return result
        setattr(cls, method, functools.wraps(attention)(observed))
