# Batched Quest transfer acceptance — 2026-12-01

The GPU-descriptor / CPU-batch transport and its TMA attention combination
passed real Qwen3-30B-A3B-Thinking-2507 validation on one H800 PCIe.
Full KV resides in CPU pinned DDR; the serving configuration is NoPD.

Linux acceptance: **126 tests passed**, including **22 actual CUDA cases**
and 104 CPU protocol, configuration, memory-inventory and experiment checks.
CUDA 13 batch-copy and Graph memory-wait API probes also passed.

| Path | Source | Model groups | Main greedy token comparison | Maximum main logprob error |
|---|---|---:|---|---:|
| Resident Quest summaries / HiSparse baseline | source003 | 4 | exact | 0 |
| GPU descriptors + CPU batch publication + prefetch | source005 | 4 | exact | 0 |
| Batch prefetch + fused TMA attention | source005 | 4 | exact | 0 |

Each path covers CPU-DDR and HBM Quest, eager and CUDA Graph, two 16K
requests with 80 output tokens, a short-context round, and reuse of the
request slots for the long inputs. Main long inputs use frozen LongBench-v2
document token IDs. Short-context and fault cases use a fixed Record sequence.

All groups passed prefill abort, decode abort and real decode retract with
prefill recomputation and output recovery. Greedy tokens remained exact;
the largest lifecycle logprob difference was **9.84576363407541e-5**, within
the configured 0.02 tolerance.

At drained model-idle snapshots, GPU-generated batch counts equal successful
CPU `cudaMemcpyBatchAsync` calls and completed batches. Requested, submitted
and completed bytes agree. Every CPU-batch model group records future batches
and zero GPU/CPU transport errors. These cumulative counters cover warmup,
correctness rounds and lifecycle probes; [summary.json](summary.json) retains
their scope and values.

The CUDA tests verify sparse active request IDs, exact complete-page bytes,
zero-work batches, page-growth repair after future prefetch, generation reuse,
Graph replay, dummy-write filtering, two-entry queue pressure, close, and
stable synchronized snapshots while the CPU worker continues polling.

Source005 archive SHA256:
`62b2cdbd224ae66cbc9d433342f5fbc4f5c4d36c3370cab44286b36aaaa76429`.

Model-evidence archive SHA256:
`dae4040a5eab0f03b1819bfc10a06aca342172914b05b82bd83e371e8b04c9d1`.
