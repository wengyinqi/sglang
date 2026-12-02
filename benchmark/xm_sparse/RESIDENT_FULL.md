# Resident-priority full retrieval and attention

The `fused-resident-full` arm enables all three configuration fields:

```json
{
  "xm_fused_retrieval_attention": true,
  "xm_fused_resident_first": true,
  "xm_fused_resident_full_attention": true
}
```

One attention kernel performs direct TMA K/V retrieval, BF16 Tensor Core QK,
online softmax, BF16 Tensor Core PV and raw miss refill. A separate Split-K
merge combines the normalized partials. The two-stage `fused-resident-first`
arm remains available as a control.

## Tile scheduling and numerical grouping

The full path preserves the original selected-token Split-K boundaries,
valid-row compression, 32-row tiles and four compute-warp groups. Each warp
keeps its canonical tile sequence (`w`, `w+4`, ...). The producer chooses among
the four next tiles: fully resident tiles first, then the tile with most hit
rows, with earlier canonical tile IDs breaking ties. Within a tile, hit-row TMA
commands precede miss-row commands; both write the original shared-memory row
positions. QK, softmax and PV consume those positions directly.

This tile-frontier priority preserves the FA2 BF16 rounding and online-softmax
recurrence while putting resident work ahead of missing work whenever the warp
dependencies allow. The paper sorts hit/miss entries globally before Split-K;
the retained two-stage control uses that order. The full Qwen adaptation uses
canonical tile-frontier priority instead of changing those numerical groups.

The producer issues the next tile into the second shared-memory buffer before
the current tile's QK/softmax/PV. Buffer selection and mbarrier parity follow
issue iteration, independently of canonical tile ID. A buffer is reused only
after attention and refill finish consuming it. There is no CPU synchronization,
no separate payload swap-in and no intermediate score write to HBM. PV reads V
from the same TMA tile that supplied K, including miss data. The existing
PlanOnly access plan, victim slots, selected tokens and LRU decisions are kept.

## Owners and execution evidence

The full workspace allocates order/count metadata and
`resident_pipeline_stats[B,4,16,4]` int32 diagnostics. Each CTA records its first
canonical tile, its resident-row count, total tiles and frontier reorder count.
Empty and padded CTAs record `[-1,0,0,0]`. B is the preallocated request capacity.
The diagnostic is attention workspace, separate from cache metadata.

At B=2 and TopK=2048, order/count uses 16,392 bytes and diagnostics use 2,048
bytes. The two-stage 512-KiB FP32 score workspace and 512-byte QK diagnostic
are absent. Both full and control paths retain the existing Split-K partial
and output owners.

`benchmark/xm_sparse/resident_fusion_probe.py --output-dir <directory>` records
actual CUDA kernel launches and validates the full phase, resident scheduling,
exact output and absence of global scores. It exports a Chrome CUDA trace and
a machine-readable structure receipt. On the accepted H800 runtime use
`--nsys-path <nsys executable>` to capture CUDA activities directly with Nsight
Systems. Model acceptance uses the frozen Qwen
workload, exact greedy-token equality and unchanged logprob tolerance 0.02,
with eager/Graph, slot reuse and lifecycle recovery.

## H800 acceptance, 2026-12-02

Snapshot `fusion003` passed 720 Linux/H800 tests and 26 subtests, with one
test skipped. Windows portable regression passed 560 tests. Twelve additional
high-Q-gain/mixed-cache probes retained detailed numerical receipts; full output
and canonical partials were bit-exact against the selected-order fused path.

BF16 Qwen3-30B-A3B-Thinking-2507 ran four arms: `fused`,
`fused-resident-first`, `fused-resident-full` and
`gpucommand-combined-resident-full-protected`. All 16 CPU/HBM eager/Graph
groups and 16 direct raw-output cross-arm comparisons passed. Greedy tokens
matched exactly and the maximum main/slot-reuse/cross-arm logprob difference
was zero. All 48 unique abort/retract recovery cases passed; their maximum
recovery/resume logprob difference was 0.000098458 under the unchanged 0.02 gate.

The actual Nsight CUDA capture contains one phase-3 attention kernel and one
Split-K merge. Runtime diagnostics show tile 1 (32 resident rows) executed
before missing tile 0. The captured workspace has no global QK scores.

Long requests use the frozen 16K document workload; short `[65,4097]` probes
and repeated long requests cover reuse. The run uses NoPD, one H800 PCIe,
TopK2048, hot4096, page64, 40,960 requested physical slots, requested DDR
backing ratio2 and 80 output tokens. At B=2 the full path removes the
two-stage 512-KiB score owner and replaces its 512-byte QK diagnostic with a
2,048-byte pipeline diagnostic, reducing named attention workspace by
510.5 KiB; both retain the same 16,392-byte order/count metadata.

Evidence bundle: `2026-12-02-quest-resident-fusion-001`, snapshot `fusion003`.
Its 1,982-file core source fingerprint is
`3ad194df754e4bed642bad99f952ac9d796678ac67c75399908b4178d7d40641`.
