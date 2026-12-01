# Segmented CE priority acceptance — 2026-12-01

The GPU semaphore and attention / MoE dispatch / combine protection hooks
passed Linux/CUDA acceptance. Both protected Qwen/Quest paths passed real
model correctness and request-lifecycle validation on one H800 PCIe.

The transport remains GPU-produced complete-page descriptors with persistent
CPU batch publication. The publisher divides each logical list into segments
of at most **1 MiB**. Every segment queues a Driver
`cuStreamWaitValue32(mask, 0, EQ)` before `cuMemcpyBatchAsync`. GPU stage hooks
keep the mask closed through the protected operation's actual completion;
an in-flight segment completes, and later segments wait for release.

Independent stage nesting, fixed cross-stream completion events, and DeepEP
event / receive-hook / overlap completion preserve the release order.
Allocation, quantization and cold-shape setup precede gate closure. A mapped
CPU publication fence lets the worker append the forward's commands before
host-blocking output copies; the GPU payload and final compute tail continue
asynchronously.

Linux acceptance: **225 tests passed**, including **33 real CUDA cases**
and 192 host protocol, configuration, memory and experiment checks.
The 11 new CUDA cases cover each of the three stages, nested/overlapping
protection, Graph capture/replay, abandoned-gate close, the same-cap unprotected
control, fixed cross-stream boundaries, captured event reuse, and publication
completion before the gated payload and GPU tail complete. CPU hook tests
also check completion-before-release after a shared-expert hook failure.

| Protected path | Model groups | Main greedy tokens vs historical baseline | Maximum main logprob error |
|---|---:|---|---:|
| GPU descriptors + CPU batch prefetch + CE priority | 4 | exact | 0 |
| Batch prefetch + fused TMA attention + CE priority | 4 | exact | 0 |

Each path covers CPU-DDR and HBM Quest, eager and CUDA Graph. Main inputs are
two frozen LongBench-v2 16K requests, each with 80 output tokens. A short-input
round uses 65 and 4097 tokens, followed by reuse of the request slots for the
long inputs. Every group passes prefill abort, decode abort, and actual decode
retraction with prefill recomputation and output recovery. Greedy tokens remain
exact; maximum lifecycle logprob difference is **9.84576363407541e-5**
against the 0.02 acceptance threshold.

The independent raw audit passes **158 checks**, recalculating token/logprob
comparisons against the historical resident-summary HiSparse baseline,
request lifecycle facts from native forward traces, and transfer statistics
from drained capacity snapshots.

| CPU-DDR path | Logical GPU batches | Physical CE segments | Completed payload bytes | Attention pause / resume |
|---|---:|---:|---:|---:|
| Prefetch + priority, eager | 34,246 | 35,690 | 20,466,913,280 | 34,464 / 34,464 |
| Prefetch + priority, Graph | 34,294 | 35,738 | 20,492,079,104 | 34,704 / 34,704 |
| TMA + prefetch + priority, eager | 34,246 | 35,690 | 20,466,913,280 | 34,464 / 34,464 |
| TMA + prefetch + priority, Graph | 34,294 | 35,738 | 20,492,079,104 | 34,704 / 34,704 |

These are cumulative warmup, correctness-round and lifecycle counters at the
final drained idle snapshot. GPU-produced, CPU-submitted and completed logical
batches agree; submitted and completed physical segments agree with batch API
and checkpoint command counts. Requested, submitted and completed payload
bytes agree. All transport error counters are zero; maximum submitted segment
size is exactly 1,048,576 bytes. Three-stage hold/resume behavior is measured
in the CUDA protocol tests; these single-rank model records contain attention
protection counts.

The GPU control tensors occupy **204 + 44R bytes**, where R is the fixed
request-pool row count. This includes the 20-byte semaphore and seventeen
64-bit GPU counters. Mapped host control occupies 64 bytes and is included in
the separately reported descriptor-ring allocation.

[summary.json](summary.json) retains the configurations, native hashes,
per-group comparisons, lifecycle receipts and final transfer counters.
This record contains mechanism and correctness acceptance. The next
performance comparison pairs protected and unprotected arms at the same
1 MiB segment cap.

The exact tested runtime is retained in the source013 archive. Its fingerprint
is bound to the raw correctness campaign; use this archive for experiments
that reuse that campaign. The Git implementation is also checked against
2,313 runtime/test source files, allowing only CRLF/LF normalization.

Source013 archive SHA256:
`91a764dfc9ef7812bbda01a99312c7ed3a4ff3735f8798ece87af4345947e9ea`.

Evidence archive SHA256:
`bf9fea88ba9c77edacb0324b7530d3d2573ede440be84a878ffd2ec8e686f226`.
