# Resident-first fused retrieval and attention

Branch: `research/qwen-quest-batched-dma-1gpu-0mpu`.

`xm_fused_resident_first=true` enables the resident-first traversal in the
Qwen BF16 Hopper fused kernel. It requires `xm_fused_retrieval_attention=true`.
The default selected-token traversal remains available for numerical and
performance comparison.

`xm_fused_resident_full_attention=true` adds the full single-kernel tile
pipeline. It has no global score workspace and uses canonical tile-frontier
resident priority. See [RESIDENT_FULL.md](RESIDENT_FULL.md) for its scheduling,
numerical groups and explicit comparison arms. The two-stage path described
below remains the `fused-resident-first` control.

After Quest selection and HiSparse PlanOnly Resolve, one GPU warp per request
builds a stable permutation of the complete selected KV list: valid hot-cache
hits first, then valid external-memory misses. The permutation stores indices
into the original source/destination plan. It preserves the selected token set,
hit destinations, miss victims and LRU decisions. All retrieval/QK heads and
Split-K CTAs consume the same permutation, and Split-K partitions that reordered sequence
into contiguous ranges.

The retrieval/QK producer uses two 32-row shared-memory K/V buffers. TMA
fetches directly from hot HBM or mapped DDR while BF16 Tensor Core QK consumes
the previous tile. Misses refill their planned hot slots. Raw FP32 QK scores
are written at their original selected positions.

The PV consumer reads these scores and fetches V from the existing hot slots.
It preserves the selected-order FA2 tile, warp, Split-K and BF16 intermediate
rounding operations. PV starts after all producer CTAs have completed. The
original merge combines the partials. Both stages run
on the same GPU stream and are captured by CUDA Graph; their kernel boundary
orders the QK writes and hot refill before PV. The producer's external retrieval
and QK traversal retain the whole-request resident-first ordering.

The fixed GPU `resident_order` and `resident_order_counts` buffers are allocated
before CUDA Graph capture and refreshed on every forward. They occupy
`4 * max_requests * (top_k + 1)` bytes, are included in the HBM budget and named
ledger, and are shared across layers, heads and splits. Padded requests and
unused order entries are cleared. The sorting pass transfers metadata only.

Here B is the preallocated request capacity. The fixed
`resident_logits[B,32,top_k]` FP32 score workspace occupies
`4 * B * 32 * top_k` bytes. `resident_split_qk_mean[B,4,16]` records the
producer's actual first-query-head score mean for each split and occupies
`4 * B * 4 * 16` bytes. These attention workspaces have their own named ledger
categories, separate from Quest bounds and order metadata. At B=2 and TopK=2048
they occupy 512 KiB and 512 bytes; the order/count metadata occupies 16,392 bytes.

Explicit experiment arms:

- `fused`: selected-token-order fused reference.
- `fused-resident-first`: resident-first fused kernel with resident Quest bounds.
- `gpucommand-combined-resident-first`: resident-first plus GPU-authored DMA
  summary prefetch.
- `gpucommand-combined-resident-first-protected`: the same combination with the
  existing attention/dispatch/combine semaphore protection.

Use `benchmark/xm_sparse/batched_dma_campaign.py` for all four arms. Correctness
uses the existing exact greedy-token and maximum logprob-error gates, including
the independent HBM Quest reference, eager/Graph, slot reuse and lifecycle
recovery. The CUDA regression suite inspects producer split means: with Q=1,
resident K=+1 and backing K=-1, the first eight means are +128 and the last eight
are -128. A local partition inside each old split would produce zero. A V=0
probe then verifies that the canonical PV partials remain identical to the
selected-order reference.

## H800 acceptance, 2026-12-02

The real H800 PCIe CUDA suite passed 667 tests and 26 subtests; one test was
skipped. The portable Windows suite passed 522 tests.

Qwen3-30B-A3B-Thinking-2507 BF16 acceptance covered `fused`,
`fused-resident-first`, and `gpucommand-combined-resident-first-protected`, each
against independent HBM Quest in eager and CUDA Graph modes. All 12 groups and
eight direct cross-arm comparisons passed: greedy tokens matched exactly and
the main maximum absolute logprob difference was zero. All 36 lifecycle cases
passed; their recovery/resume maximum logprob difference was 0.000098458 under
the unchanged 0.02 gate.

Long requests use the frozen 16K document workload. Short `[65,4097]` probes,
repeated long requests, prefill/decode aborts and decode retractions exercise
cache reuse. The experiment uses NoPD, TopK2048, hot4096, page64, 40,960 requested
physical slots, requested DDR backing ratio2 and 80 output tokens per request.

Evidence bundle: `2026-12-02-quest-resident-first-001`, snapshot `resident005`.
The tested 1,982-file core source fingerprint is
`7fafcca03db80a13aa5ff7165224c3332fea8934e0f517ca548aee20ab6ef768`.
