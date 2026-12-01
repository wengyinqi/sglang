# GPU descriptors and CPU batch publication for Qwen/Quest

Branch: `research/qwen-quest-batched-dma-1gpu-0mpu`.
Parent: `5d1c8c55f2fe16733671165c76b3bd8d3bca2ddb`.

This backend uses one H800 PCIe, Qwen3-30B-A3B-Thinking-2507, NoPD,
CPU pinned DDR full KV, and BF16 Quest page min/max summaries.
The publication interface is CUDA 13 Driver `cuMemcpyBatchAsync`.

## Transfer path

```mermaid
flowchart LR
    G[GPU: active complete-page ranges] --> R[Mapped pinned descriptor ring]
    R --> C[Persistent C++ CPU publisher]
    C --> B[Byte-bounded cuMemcpyBatchAsync segments]
    B --> E[Copy stream: DDR to HBM stage]
    E --> W[Stream completion write]
    W --> A[Model Graph memory wait and Quest score]
```

The GPU produces source addresses, destination addresses and byte lengths.
Each request contributes one contiguous uncovered page range. A system fence
precedes publication of the host-visible readiness flag. The CPU worker reads
this list and divides the contiguous ranges into byte-bounded segments. Each
segment is submitted with one batch API call on a nonblocking copy stream.
The worker uses Driver API submission and event retirement on its own streams.
Eager consumers fence command publication before a dependent GPU wait. Model
decode takes a mapped-memory forward ticket before replay and fences its CPU
command publication after enqueue, before host-blocking output copies. These
fences poll host-visible GPU markers and worker atomics without CUDA calls;
they wait for submission, while payload movement and the MoE/logits tail remain
asynchronous. This keeps a blocking consumer API from holding the CUDA lock
while the publisher still needs to append CE commands.
The payload travels from pinned DDR to HBM through the copy operation.
CUDA Graph batch-memory-operation nodes express completion dependencies.
A small guard kernel propagates worker errors before the staged data is consumed.

The ring, worker, events, stage addresses and GPU metadata are initialized
before Graph capture. The model Graph captures producer and dependency nodes.
The new transport creates no child copy graphs or device GraphLaunch calls.

## CE priority at protected operation boundaries

`xm_prefetch_protect` enables copy-stream semaphore waits before every segment,
including the first segment of a logical GPU batch. The model's CUDA stream
queues a small GPU control kernel before and after attention, MoE dispatch and
MoE combine. Its semaphore mask remains nonzero while any protected stage is
active. The copy stream uses `cuStreamWaitValue32(mask, 0, EQ)` to wait at the
next checkpoint. An in-flight segment finishes normally; subsequent segments
resume after the model-stream release. The CPU publisher never polls this
semaphore to pause or resume transfers.

The semaphore has a mask, a control lock and independent nesting depths for
the three stages. Fused and separate attention paths protect their retrieval
and attention window after Quest's required summaries are ready. Standard,
FlashInfer and DeepEP dispatchers protect the communication windows while
leaving expert computation available for prefetch. DeepEP split a/b methods
retain the scope through the receive event or receive hook; overlap streams
wait for the gate write and join before release.

Cross-stream scopes record fixed CUDA events at their gate-write and completed
operation boundaries, so later work on an earlier stream cannot be pulled into
the release dependency. Cold dispatcher shapes complete one eager warmup with
the gate open before protected capture. Normal stage transitions are fully
GPU ordered. Close publishes a host-visible closing flag and releases CE waits
on an independent recovery stream before draining queued work.

The default segment limit is 1 MiB. Protected and unprotected CPU-batch arms
use the same limit, separating the priority effect from segmentation overhead.
`host_batch_api_calls` and `submitted_segments` count physical segments;
`gpu_batches`, `submitted_batches` and `completed_batches` count logical lists.
Requested, submitted and completed byte counts retain their common payload
scope. `checkpoint_commands` and per-stage pause/resume counters expose the
priority protocol. The fixed GPU control state is 204 + 44R bytes, including
the 20-byte semaphore state and 17 64-bit GPU counters. R is the fixed
request-pool row count. Stage pause/resume counters count GPU gate operations;
`checkpoint_commands` counts CE wait commands. `queue_wait_cycles` counts
descriptor-ring slot waits.

## Across-step scheduling and request lifetime

The first attention layer starts a GPU epoch and builds a stable-address
active request list. Graph padding, zero-length requests and unmapped warmup
write locations are excluded.
`running_page_idx[request]` supplies the number of complete pages.
Only those pages are transferred; partial-page bounds remain on the GPU.

Two HBM stages alternate between layers. After the final attention layer has
written its K, one fused all-layer update publishes the running min/max bounds
and finalizes completed pages. The GPU then produces the next step's layer
zero and layer one lists, before the final MoE and logits tail executes.
The original full-KV backup still runs; its duplicate summary update is skipped
for this backend.

A stage records its epoch, layer, request generation and page coverage.
The next step reuses covered early-layer pages, adds new requests, and copies
only newly completed pages for growing requests. Reordering does not change
coverage. Prefill rebuilding and request release invalidate the generation.
An older in-flight copy must finish before its stage semaphore is reset.
Statistics and close drain all published batches, including future batches.

## Configuration and acceptance

Add these fields to the CPU variant's `hisparse_config`:

```json
{
  "xm_quest_bounds_offload": true,
  "xm_quest_prefetch_mode": "lookahead",
  "xm_quest_transfer_backend": "cpu_batch",
  "xm_prefetch_protect": true,
  "xm_prefetch_segment_bytes": 1048576
}
```

`on_demand` provides the demand-only ablation. `lookahead` adds layer lookahead
and next-step early-layer prefetch. The default `device_graph` backend remains
available as the previous transport control.

```bash
bash benchmark/xm_sparse/run_h800.sh -m pytest -q \
  -o cache_dir=/results/cache/pytest \
  test/manual/xm_sparse/test_quest_bounds_batch_tier.py \
  test/manual/xm_sparse/test_xm_batch_protocol_cpu.py \
  test/manual/xm_sparse/test_quest_bounds_tier.py \
  test/manual/xm_sparse/test_ce_priority_gpu.py \
  test/manual/xm_sparse/test_ce_priority_protocol_cpu.py \
  test/manual/xm_sparse/test_prefetch_priority_hooks.py

bash benchmark/xm_sparse/run_h800.sh benchmark/xm_sparse/batched_dma_campaign.py \
  --phase correctness --arms batched-prefetch-protected batched-combined-protected \
  --model /models/qwen \
  --workload /data/frozen-xm-qwen-20261127/workload.json \
  --input-lens 16384 16384 --output-len 80 --max-total-tokens 40960 \
  --capacity-ratio 2 --port 31001 \
  --output-dir /results/results/batched-correctness --execute
```

The correctness campaign compares eager and Graph output with HBM Quest,
crosses a 64-token page boundary, and exercises abort and retract recovery.
Performance recipes bind the same source fingerprint, workload and mechanism
to their correctness evidence. Distinct arms are `baseline`,
`devicegraph-prefetch`, `batched-on-demand`, `batched-prefetch` and
`batched-combined`, `batched-prefetch-protected` and
`batched-combined-protected`. `--prefetch-segment-bytes` fixes the segment
limit in both correctness and performance recipes.

`statistics()` returns GPU descriptor, requested-byte, reuse and delta counts
with completed CPU batch counters. Synchronized capacity snapshots omit the
continuously changing CPU idle-poll count. `statistics(synchronize=False)` reads
CPU worker atomics without synchronizing the GPU. `get_server_info` exposes
this snapshot as `quest_summary_transfer`; `telemetry.py` retains it alongside
observed scheduler state. `current_reused_requests` includes repeated demand
calls after within-step lookahead; future batch and byte counters are separate.

The persistent-memory ledger includes the two stages, running bounds,
generation/coverage tensors and stable active-request buffers. The mapped
descriptor ring is reported separately as `mapped_queue_bytes`.

Real H800 acceptance results are retained in
[results/batched_dma_source005](results/batched_dma_source005/README.md).
The segmented CE priority and three-stage protection acceptance is retained in
[results/ce_priority_source013](results/ce_priority_source013/README.md).
