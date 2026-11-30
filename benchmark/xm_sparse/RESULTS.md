# Qwen Quest adaptation of XM-Sparse software mechanisms

This research branch extends stage 01 at
`b61d8c7f1529ff1971026ae68dcc42af80e7a592`. Experiments use one H800 PCIe,
BF16 Qwen3-30B-A3B-Thinking-2507, full historical KV in CPU pinned DDR,
and frozen LongBench-v2 document inputs. It is a Qwen adaptation: the offloaded
index is Quest page min/max bounds, not the paper's trained DeepSeek/GLM K-index.
There is no MPU fabric, P2P or expert-parallel performance evidence here.

## Current source017 controlled B4 results

The full 16K x 4 / 128-output model gate passed all six arms, CPU-DDR and
independent HBM Quest, eager and Graph, with exact greedy tokens and zero
selected-token logprob difference. The separate timing campaign used 512
outputs, three paired repeats, CUDA Graph, client concurrency C4 and actual B4
through all 511 decode forwards. It used 98,304 usable physical GPU KV slots
(9 GiB logical KV), with actual GPU buffers allocating 9.005859 GiB after
64-token page padding. Ratio-8 DDR backing allocates 72.000092 GiB including
one extra token slot. These are different padding units. This controlled cohort
experiment retains prefill, staging, admission and synchronization effects in
TTFT and complete HTTP gaps, including waits after the first token. Output
throughput below includes prefill and completion, and is not decode-only
throughput.

| Arm | Complete HTTP mean TBT (ms) | TPOT (ms) | Cohort TTFT (ms) | Complete output (tokens/s) |
|---|---:|---:|---:|---:|
| baseline | 22.030 | 22.030 | 2521.12 | 148.43 |
| fused | 25.123 | 25.123 | 2581.67 | 132.64 |
| bounds-on-demand | 25.352 | 25.352 | 2529.46 | 132.08 |
| bounds-prefetch | 23.760 | 23.760 | 2530.38 | 139.40 |
| combined | 27.027 | 27.027 | 2593.97 | 124.69 |
| combined-protected | 27.149 | 27.149 | 2526.13 | 124.73 |

- Fused versus baseline: complete HTTP mean TBT increased 14.04%; the paired
  reduction 95% interval is [-15.11%, -12.97%]. Fusion saves named HBM storage
  but does not improve latency at this tested context/batch.
- Lookahead versus on-demand: mean TBT decreased 6.28%, interval
  [5.36%, 7.20%]. This isolates cross-layer overlap under the same GPU-initiated
  copy mechanism. The offloaded lookahead path still trails resident bounds.
- Combined versus baseline: mean TBT increased 22.68%, interval
  [-24.45%, -20.92%]. The checkpoint's added effect remains unresolved:
  reduction -0.45%, interval [-1.41%, 0.50%], with no EP-traffic experiment.

All 18 raw HTTP samples were replayed, including the four complete 512-token
streams per run, singleton token frames and generated texts. The independent
canonical analysis SHA256 is
`f4b81786074e109d899da37aa2c00bdc7fdfca46ae9f5e16326ac2dff62c1f22`;
complete HTTP paired-effects SHA256 is
`fbe45e22d7260c87a34417838742ce263b82711f5888521209f940f4011510a2`.
Intervals use three paired-repeat percentages, df=2; token intervals are not
independent repeats. These are source017 B4 results, separate from the older
source006 B1 measurements below. No larger-batch or capacity benefit follows
from the latency measurements or saved allocation bytes.

The separate matched stable windows retain 502 scheduler launch intervals per
run after edge trimming. Their mean gaps are 19.031 / 22.113 / 22.320 / 20.731 /
23.922 / 24.125 ms in the table's arm order. Fusion increases this gap by
16.19%; lookahead reduces it by 7.12% versus on-demand. These are sustained
same-batch/cohort costs, including scheduling and device waits, and are
different from full-request HTTP TBT or individual kernel durations.

The three repeats per arm have identical alias-deduplicated named inventories
before and after their requests. Under this B4 allocation, storage deltas are:

| Path versus baseline | Named cache/backend HBM reduction (MiB) | Added DDR summary backing (MiB) |
|---|---:|---:|
| fused | 382.859371 | 0 |
| summary offload, on-demand or lookahead | 95.234264 | 99.375000 |
| fused plus summary offload | 478.093636 | 99.375000 |

The original backend workspace is 384 MiB. The B4 fused output and split
workspace total 1.046875 MiB, with its 98,308-byte plan counted only once in
the cache inventory. Offloaded bounds retain 4.140625 MiB of layer staging
plus running/control state. Named inventory excludes model weights,
activations, private Graph/driver allocations and NVML process-total sampling.
Idle allocator allocated/reserved snapshots are retained separately and are
not a complete phase-by-phase memory attribution. The larger B4 summary delta
must not be confused with the older B1 delta below.

## Mechanisms and attribution

Six arms separately enable fused retrieval/attention, summary offload, cross-layer
lookahead and a CUDA checkpoint gate. Fused attention consumes the cache plan
without gathering selected KV into a separate HBM tensor. A double-buffered TMA
pipeline retrieves hot or mapped-DDR KV to shared memory; BF16 MMA implements
QK/PV and row sums with FP32 accumulation, online softmax and split reduction.
Original selected-token order is preserved to match the FlashInfer reference.

Historical BF16 min/max summaries have layout `[layers, requests, pages, 4, 128, 2]`.
GPU running bounds and two layer stages remain resident. Both the on-demand and
lookahead arms use GPU-launched device child memcpy graphs: their difference
isolates cross-layer lookahead, not GPU submission versus CPU submission.
Copies currently cover preallocated request/page rows. They do not implement
budget-driven page eviction, cross-step early-layer prefetch, or the paper's
native CE semaphore. The checkpoint gate is a CUDA adaptation with no EP proof.

## Retained source006 B1 results

Model source `226df0df3808d529b1123d4e32b2430d4b935b40` (source006) passed
24 real-model groups: six arms, CPU-DDR and independent HBM Quest, eager and
CUDA Graph, with mixed 16K/32K submitted inputs and 80 output tokens.
Actual traces observed B2 windows on both CPU and HBM. Some CPU reuse rounds
also contained B1 forwards; this older protocol did not require a complete,
synchronized cohort from the first decode forward. Per-request output matching
and observed B2 windows do not imply that every decode forward was B2.
All greedy tokens and selected-token logprobs matched exactly; reuse,
abort and retract checks passed. This does not establish larger-batch coverage.

The separate formal timing experiment used 16K input, actual B1 / client
concurrency C1, 128 output tokens, and three paired repetitions per arm.
Complete HTTP mean TBT uses 127 single-token arrival intervals; TPOT includes
the completion endpoint tail. Stable scheduler intervals use a shorter,
explicitly selected decode window and are a separate metric.

| Arm | Complete HTTP mean TBT (ms) | TPOT (ms) | Stable scheduler interval (ms) |
|---|---:|---:|---:|
| baseline | 13.112 | 13.114 | 12.571 |
| fused | 16.103 | 16.104 | 15.652 |
| bounds-on-demand | 14.535 | 14.536 | 13.964 |
| bounds-prefetch | 13.908 | 13.909 | 13.335 |
| combined | 16.834 | 16.836 | 16.386 |
| combined-protected | 17.008 | 17.010 | 16.535 |

- Fused versus baseline: complete HTTP mean TBT increased 22.81%; the paired
  reduction interval is [-24.90%, -20.71%]. This implementation is slower at B1.
- Lookahead versus on-demand: complete HTTP mean TBT decreased 4.31%; paired
  95% interval [3.67%, 4.95%]. Offloaded lookahead still trails the original
  resident-summary baseline in this experiment.
- The checkpoint effect's confidence interval crosses zero; benefit or cost
  is unresolved. There is no measured EP traffic-protection effect.

Intervals use three paired-repeat percentages and a df=2 t interval. Token
gaps are not independent repetitions. Execution order was not position-balanced
and no multiple-comparison correction was applied. These are hardware/model-
specific measurements, not reproduction of the paper's numeric results.

Independent source006 Nsight decode captures support the timing direction.
The following activities are cross-layer aggregates averaged over parent/main
decode Graphs, not a single layer's latency: fused attention activity is
4.134 ms plus 0.204 ms split merge, versus
baseline 0.572 plus 0.134 ms. Saved plan/swap and packing activity is about
0.586 and 0.074 ms and does not offset this regression. Lookahead reduces
summary wait activity from 0.883 to 0.089 ms; its main graph envelope changes
from 13.089 to 12.429 ms. Activity sums are not a critical-path sum. Child-DMA
events and CE bandwidth counters were unavailable, so CE bandwidth is unknown.

The fixed physical GPU KV pool is 6.005859 GiB; full CPU KV backing is
48.000092 GiB. Named cache/backend allocations give the following net HBM
storage reductions, with aliases deduplicated:

| Path versus baseline | Named HBM reduction (MiB) | Added DDR summary backing (MiB) |
|---|---:|---:|
| fused | 383.714840 | 0 |
| summary offload, on-demand or lookahead | 23.269421 | 24.281250 |
| fused plus summary offload | 406.984261 | 24.281250 |

The baseline's 384 MiB backend workspace becomes 0.261719 MiB plus a 24,580-byte
plan already counted in cache inventory. These are named storage deltas,
not NVML process-total savings, a live-hot-KV measurement or demonstrated
admission/concurrency gains. Phase-specific temporary/Graph memory attribution
is not yet complete. SLO limits and hourly hardware costs remain unspecified.

## B4 numerical repair and evidence boundary

Controlled source014 (`e3e8aa08e303665f39461966c0e6c3f2e56630a4`) baseline
passed full 16K B4 CPU/HBM eager/Graph. Fusion failed the independent HBM
comparison: first greedy divergences were zero-based output indices 42, 59,
50 and 105 (generated tokens 43, 60, 51 and 106);
same-history maximum logprob errors were 0.0947, 0.0798, 0.1175 and 0.1405,
above the unchanged 0.02 gate. Both paths had complete synchronized B4 from
the first decode-forward ordinal 1 (the first generated token comes from
prefill). This was an actual numerical failure; its performance and
capacity campaigns were not run.

The repaired kernel preserves the reference FA2 empty-warp rescaling in the
last 128-row iteration: a rounded FMUL followed by FFMA and approximate EX2
is not necessarily an exact identity. The retained worst-layer36 snapshot
had six BF16 output differences before the repair; frozen source016 replay
eliminated them. Four real layer snapshots (0/23/36/47), a local-HBM selected-KV
arithmetic reference, zero-hot DDR retrieval and Graph replay all matched
bitwise. This snapshot reference is not a full HBM Quest model experiment.

Source017 (`3ca21f0089b30e13b254491f2b086f073ad11f10`) changes only an outdated
CPU profiling fixture relative to source016. Their 1,973-file production-core
fingerprint is identical:
`d763476a8bc735c8197a9c0208a49493e0c4a66eb9c34974b46ccd5615fcade0`.
The complete source017 Linux/H800 suite passed 328 tests and 26 subtests with
no skips, including the four real snapshots and B4/B8/B12 dynamic partitions.
Source016's earlier fixture failure and skipped fixture-dependent suite test
remain recorded rather than relabelled as passed.

The source017 full 16K B4 model campaign completed all 24 groups: six arms,
CPU-DDR/independent HBM Quest, eager/Graph, long/short/reuse and lifecycle.
All greedy token IDs match and maximum selected-token logprob error is zero,
including independent cross-arm comparison to the original baseline.
Raw replay verified 127 synchronized B4 decode forwards per long round in
every group, starting at decode ordinal 1. The 325-member evidence archive
was restored and every payload size and SHA256 verified. Its SHA256 is
`f036e4409a3b35a4415f0572b73fea897947e05f39739312e102f085554d10ad`;
the independent full raw/cohort/cross-arm acceptance SHA256 is
`fdf607609871d9eeb69cc2656a25c0597e98b82e203b1eb25941a5210be5c1fc`.
This establishes the declared 16K x 4 / 128-output model gate.

The separate source017 controlled timing campaign completed all 18 native runs:
six arms, three repetitions, 16K input, client concurrency C4, actual B4,
512 output tokens, a 98,304-slot physical pool, ratio 8 and CUDA Graph.
The external watcher verified 511 complete, synchronized B4 decode forwards
per run, starting at ordinal 1. The 290-payload archive was restored to D and
every size and SHA256 verified; its SHA256 is
`90e518a0798baa7e14c12960718970b260fbfed0867657e4ace3d2d61fa3761b`.
Full HTTP paired-repeat replay and independent canonical analysis passed.
This timing experiment does not extend the 128-output selected-token logprob
proof to 512 outputs. Source006 B1 measurements remain historical results and
must not be relabelled as source017 B4 performance.

| Source017 arm | Complete HTTP mean TBT (ms) | Stable scheduler interval (ms) | Named cache + backend (MiB) |
|---|---:|---:|---:|
| baseline | 22.029824 | 19.031 | 9720.441841 |
| fused | 25.123049 | 22.113 | 9337.582470 |
| bounds-on-demand | 25.352181 | 22.320 | 9625.207577 |
| bounds-prefetch | 23.759868 | 20.731 | 9625.207577 |
| combined | 27.027065 | 23.922 | 9242.348206 |
| combined-protected | 27.149111 | 24.125 | 9242.348206 |

Fusion increases complete HTTP mean TBT by 14.04134%; its paired reduction
95% interval is [-15.10833%, -12.97435%]. Lookahead reduces mean TBT relative
to on-demand by 6.28020%, interval [5.36162%, 7.19878%]. These percentages use
three paired repetitions, not token gaps as independent samples. The reported
P99 is calculated from the 2,044 gaps pooled across the four requests in each
case, then averaged over three case P99 values; it is neither the mean of
per-request P99s nor a single P99 pooled over all repetitions.

Unique named cache/backend savings are 382.859371 MiB for fusion,
95.234264 MiB for summary offload and 478.093636 MiB for both. Offload adds
99.375 MiB pinned-DDR summaries and retains 4.140625 MiB for two GPU layer
stages. The 384 MiB separate backend workspace becomes 1.046875 MiB; its
98,308-byte plan is already in the cache ledger and is counted once. The
98,304 usable GPU slots are 9 GiB of logical KV; the actual GPU buffers occupy
9.005859 GiB including a 64-token padding page. DDR KV occupies
72.000092 GiB including one extra token slot. Named storage savings do not
establish NVML total-memory reductions or an admission/concurrency frontier.

## Independent source017 B4 Nsight diagnosis

All six captures and independent raw SQLite reviews completed. Each uses
16K input, four requests, 256 output tokens, a 67,072-slot pool, ratio 8,
Graph and a complete cohort. The capture contains 33 main decode Graphs:
32 requested steps plus one capture-boundary step. Each original producer
retains its failed post-validator/exit 2, caused by the frozen scope recipe
omitting the declared cohort flag. A separately frozen, CPU-only adapter
supplied the proven flag to that one recipe call and reran every original
source, native, input, ordinal, SQLite and role gate on the unchanged capture.
The corrected receipts do not overwrite the original failed receipts.

| Arm | Main Graph envelope (ms) | Layer23 score-start to attention-end span (us) |
|---|---:|---:|
| baseline | 17.129 | 124.538 |
| fused | 20.309 | 189.329 |
| bounds-on-demand | 20.536 | 122.622 |
| bounds-prefetch | 19.220 | 138.487 |
| combined | 22.334 | 203.103 |
| combined-protected | 22.553 | 203.915 |

Baseline layer23 contains 51.978 us selection, 44.034 us plan/swap,
5.127 us packing and 23.400 us attention including merge. Fused layer23 contains 53.914 us
selection, 20.360 us plan-only and 115.056 us fused retrieval/TMA,
attention and merge. In fused arms, the similarly named
`load_cache_to_device_buffer_kernel` only builds the plan: it is not a KV
copy. The fused 115.056 us includes retrieval and cannot be compared to
baseline's 23.400 us attention/merge span as a pure attention-compute ratio.

On-demand summary wait kernels have 48 invocations per main Graph and
2,816.819 us summed activity; lookahead has the same count and 127.616 us.
Their launch activity is 440.590 us across 49 invocations and 484.808 us
across 96 invocations respectively. The score-to-attention span omits
dependencies before score start, so that local span alone does not determine
the offload/lookahead direction. Kernel activity sums are not exclusive
critical-path components. Explicit memcpy events are a whole-capture
inventory, not identified summary-DMA latency or fabric bandwidth.

These are single independent diagnostic captures, not repeats of the formal
98,304-slot / 512-output timing experiment. Their 33 Graphs do not constitute
33 independent repetitions. Full kernel symbols and distributions, Graph
union/idle intervals, and layer23/38 boundaries remain in the evidence files.

The mixed 16K/32K B2 campaign failed its 32K retract invariance check with a
65,536-slot physical pool. A separate original-baseline diagnostic reproduced
the fused path's selected-token logprob difference of 0.0695258975 at
zero-based output index 90, above the unchanged 0.02 threshold. All 128 greedy
tokens matched. Original baseline and fused outputs/logprobs were exactly equal
to each other, including the recovered request; a fresh post-recovery request
also matched its uninterrupted reference. These observations do not pass the
failed invariance gate or prove full 32K B4 correctness.

The retained trace has a 32,768-token dense prefill, two sparse decode forwards,
then a 32,771-token dense re-prefill and 124 sparse decode forwards. Three
generated tokens were retained, including the prefill-generated first token.
The original lifecycle package did not save the actual submitted prompt IDs.
The new diagnostic saved those IDs before submission and compared the
recovered tail with a fresh original-baseline run using the identical
recomputed prompt plus three retained tokens. Both baseline and fused paths
matched all 125 tail token IDs and selected-token logprobs exactly, including
the first output generated by the 32,771-token dense re-prefill. The fresh
reference used original FlashInfer attention, CPU-DDR KV and resident Quest
bounds; its trace had 124 subsequent sparse decode forwards at actual B1.
The independent raw audit did not import the protocol's result calculator.

This establishes same-history path equivalence only. The original
uninterrupted-to-retracted invariance check still fails at index 90 in both
paths. The new experiment does not pass full 32K model, performance or capacity
gates. The 2,046-payload archive SHA256 is
`7d2bc2d459e02994546a1af075250b11d16cbd16f918878a5e384abbd9a4d0a6`;
independent actual raw audit SHA256 is
`0619aec6770d5c34026e5f7c8684649b2034f3020cd4c7b83d771b914de68c57`.
Every payload size/SHA256, the 1,973-file POSIX-ordered source fingerprint,
ten dependencies and raw replay passed after restoration to D. The earlier
Windows path-sort verification failure remains recorded separately.

Full 32K B4, maximum concurrency and capacity-benefit measurements remain
unestablished. The next capacity controls use the passed 16K scenario and
explicitly distinguish a named cache-plus-backend 8 GiB budget from total
GPU memory. Per-forward actual Graph outcomes and complete pressure-run
token/logprob evidence are required before admitting a capacity result.

The first full R14/B14 capacity-control attempt (external owner039) failed
before its baseline Graph server could start: the fresh NUMA0 estimate was
50,208,985,088 bytes, below the unchanged 90,200,604,672-byte minimum. Its
baseline eager group completed the original three 512-output rounds and
lifecycle checks, with exact self-reference and slot-reuse comparisons.
It supplied no completed cross-arm comparison, local-HBM tensor replay or
capacity result. The failure-time process census was not captured; the
memory recovery after whole-container exit does not identify a specific
residual process or prove a leak. The failed original manifests and raw
evidence remain retained. All 2,389 restored payload sizes/SHA256 values
were checked, and an independent raw review covered 4,777 native forwards,
the eight saved QKV snapshots and their RID/ordinal bindings.

A separate external owner043 preserves source017, every original numerical
and cohort gate, and the NUMA budget. It records start-time process ownership,
calls the original stop routine once, then waits for owned non-zombie
descendants to exit, the GPU to become empty and the original NUMA capacity
gate to pass. Its 31 Linux CPU checks include two real small process-group
cases; their GPU query was explicitly mocked, so these tests do not prove
model-memory release. A fresh R14/B14 six-mode run completed the original
033/036 gates and its twelve comparisons. Independent review067 accepted
all six modes, eighteen rounds, twelve comparisons, complete 14-by-512
generated IDs and finite logprobs, slot reuse, lifecycle faults, Graph/native
joins, six owned teardowns and eight QKV captures. All cross-arm greedy IDs
matched, with maximum selected-token logprob error zero. The restored
2,658-file package also passed size/SHA256 custody. Independent review078
then accepted the separate eight-snapshot same-QKV replay: all five
FI/MMA/hot/mapped eager-and-Graph comparisons were bitwise equal, with zero
unequal elements, maximum error and RMS error. K/V refill and Graph address
stability checks also passed. The original replay exit code was zero and
source/capture/tool bytes matched before and after. Docker create/start/die/
destroy events and empty-GPU observations were retained; its short-lived
container's live inspect was missed and remains explicitly unavailable.
This is a local-attention supplement, not complete large-batch HBM model
generation, capacity, performance or MPU/P2P proof.

The independently frozen pressure client/output binding passed 43 Linux CPU
tests, and the initial calibration/orchestration runner passed 27 Linux CPU
tests with independent D byte custody. These checks validate tooling only.
Runner052 fixes a subsequently found start-proof capture/persistence
cleanup gap in the retained historical runner041. It passed 36 Windows and
36 Linux CPU methods, with independent D byte custody; the numerical, Graph,
budget and ordinary NoPD gates are unchanged. A separate startup trace
mismatch was then reproduced: the default server's I6/O8 warmup and I1/O1
health forwards were rejected as foreign by 052. The frozen runner060
preserves and separately validates those startup rows before all pressure
forwards, without including them in C*511 counts or timings. It passed 45
Windows and 45 Linux CPU methods with independent D custody. Historical
041/052 bytes and their failure evidence remain retained.
The strict capacity raw-review042/report-append043 v2 interfaces passed 82
CPU methods on Windows and Linux. Independent custody068 checked 37 remote
and D files and the removed no-GPU Linux container. These interfaces require
the actual original control, full pressure SSE/numeric/native/Graph records,
process ownership and immutable source/tool provenance; CPU fixtures cannot
be submitted as measured data. No capacity point has yet been accepted.
Pressure runs remain gated on the complete R14 control, independent raw and
same-QKV audits, final orchestration review and the exact frozen launch plan.
The configured cache budget is 8 GiB minus the control's measured
maximum backend allocation. Each observed point must separately satisfy
cache, backend and total limits; this is an observed registered-owner budget,
not an active-phase peak or a whole-GPU/NVML memory limit.

The first actual pressure060 launch failed before the benchmark client. Its
fused path allocated 8,588,468,494 cache bytes and 3,842,048 backend bytes,
exceeding the unchanged 8 GiB total by 2,375,950 bytes (about 2.266 MiB).
Backend allocation matched the control. The independently reproduced cause
was an additional 64-token KV padding page not fully reserved by the automatic
capacity estimate. The original failed point and the eight unstarted points
remain unavailable as performance or capacity data. Independent review084
accepted the failure's raw custody, ownership, NUMA and source postconditions;
it did not accept a capacity point.

The new external physical-cap path keeps source017 and every original budget
and numerical gate. Candidate physical KV limits are 79,104 slots for baseline,
83,136 for fused and 86,720 for combined. Independent review099 accepted
fresh three-arm initialization/health allocations at exactly those limits.
Their actual cache-plus-backend totals were 8,587,857,674, 8,586,014,918 and
8,589,058,298 bytes; the respective headrooms were 2,076,918, 3,919,674 and
876,294 bytes. All nine idle snapshots matched the predictions and passed
the unchanged budgets, actual Graph, NUMA and owned teardown checks.
Allocation-only runs contain no benchmark workload and cannot establish
request capacity or throughput. The new raw reviewer also handles
the original compact ownership probe separately from its full group member;
the historical 042 v2 reviewer cannot accept that actual schema unchanged.

The first physical-cap pressure launch (external owner108) passed baseline
initialization at that same 8 GiB ledger, then failed all fourteen formal
requests. The frozen numeric034 wrapper sent `sampling_params.seed`, but the
actual source017 `SamplingParams` constructor accepts `sampling_seed`.
The incomplete SSE responses caused a later empty-metrics error in the
native benchmark. The original queue stopped, leaving eight points unstarted;
there is no accepted full-output numerical, capacity or performance result.
The failed raw logs, Docker events/inspect, source and dependency identities
are preserved in a separate package. An isolated client adapter uses
`sampling_seed=1729`; eighteen Windows and eighteen real Linux CPU checks
validated the actual source constructor, normalization and frozen model
configuration. This is API compatibility evidence. The original 034 and
073 tools and failed evidence remain unchanged.

The subsequent pressure115 execution126 saved fourteen complete 512-token
streams, but the historical output reader rejected the native benchmark's
top-level `request_rate=Infinity` configuration. Independent review133
reopened all saved SSE records and eleven native detail fields. Only that
configuration value was nonfinite; all other 29,078 native numerical values
were finite. The failed attempt and its eight unstarted points remain failed,
with zero accepted capacity or performance points.

The same replay exposed a separate reference mismatch: eleven of fourteen
greedy output sequences differed from the original fixed-B14 CPU reference.
One of the three identical sequences still exceeded the 0.02 logprob gate
(maximum difference 0.0212400). Inputs and their order were identical. The
reference used physical cap 98,304 and a cohort barrier, while execution126
used cap 79,104 and ordinary NoPD admission, including early B10/B11/B12/B13
and a shrinking tail. These are confounded settings, so the mismatch cannot
be attributed to either software mechanism or to batch alone. A separate
same-cap, barrier-on baseline diagnostic (original152/execution173) completed
at cap79,104 and the unchanged 8 GiB named-owner budget. Independent181 and
independent184 reopened all 2,361 raw files and accepted fourteen complete
512-token greedy sequences, with maximum selected-token logprob error zero.
All fourteen original staging-ready returns preceded decode; all 511 decode
forwards retained ordered request membership, ordinals, and actual/captured
Graph batch14. Five named-owner observations stayed within 8 GiB, with
maximum total8,587,857,674 bytes and headroom2,076,918 bytes. Source, NUMA,
owned stop and empty-GPU/container postconditions were checked.

This accepts one controlled baseline diagnostic, not dynamic NoPD performance
or request capacity. The original126 failure remains unchanged. It shows
that the cap79,104 matched-cohort baseline can reproduce the old cap98,304
reference; it does not identify batch as the sole cause of the dynamic
failure. The successful fixed-cohort controls and local QKV replay retain
their original, independent scope.

A fresh comparison uses the same cap79,104 for baseline, fused and combined,
with three independent repeats, barrier on, and complete dual references
from original067 and same-cap173. This separates same-batch software cost
and named-owner memory differences from a later dynamic capacity scan.
Prepared tools or allocation-only points cannot enter the measured tables;
dynamic NoPD acceptance still requires corresponding trajectory evidence.

The first controlled nine-point execution (outer202) stopped at its seventh
point. Six production terminals passed their original point gates;
repeat2 combined failed the unchanged 60-second owned-teardown gate, and
repeat2 baseline/fused were not launched. The original failed status and
all raw evidence are retained. Post-stop GPU and non-zombie owned processes
were empty, but the conservative NUMA0 available-memory estimate remained
below the original 90,566,688,768-byte minimum. At the last observation it
was 84,061,102,080 bytes; active file pages were excluded from the estimate.
Final empty GPU/container observations do not retrospectively pass the
failed point. A partial campaign cannot produce the planned nine-point
manifest, three-repeat mean/std table, or a dynamic-capacity conclusion.

Independent diagnosis subsequently replayed all seven complete point
records. Every point had exact 14x512 greedy IDs against both references,
maximum selected-token LP error zero, 511 ordered actual/capturedB14 forwards,
complete original staging-return joins and the unchanged named-owner budget.
The first six owned teardowns passed; the seventh still failed. The strict
completed-campaign reviewer was invoked and rejected each point because
the campaign did not complete. No controlled campaign or capacity point
was accepted by these diagnostic reviews.

The independently reopened idle/control-plane owner observations were
constant within each arm in this incomplete execution:

| Arm | Cache bytes | Backend bytes | Total bytes |
| --- | ---: | ---: | ---: |
| baseline | 8,185,204,490 | 402,653,184 | 8,587,857,674 |
| fused | 8,185,548,558 | 3,842,048 | 8,189,390,606 |
| combined | 7,836,036,994 | 3,842,048 | 7,839,879,042 |

These are actual named persistent owners, not total HBM/active-phase peaks,
request capacity or a completed three-repeat mechanism-performance result.

The original205 archive and seal were restored in a fresh short-path D207
directory after a retained Windows long-path extraction failure in D206.
All 378 payload/seal and 2,176 canonical parent files were checked by SHA.
The next collector must use a fresh namespace and CPU-validated cleanup,
preserving the original NUMA and teardown gates rather than retrying or
reclassifying these seven points.

A separate cleanup-only experiment subsequently advised the sixteen pinned
Qwen weight-file FDs with POSIX_FADV_DONTNEED after the old model container
had been removed and the GPU was empty. No weight payload was read or
deleted and no global drop_caches operation was used. The file page-cache
residency changed from 61,066,612,736 bytes to zero; the original NUMA0
estimate rose from 84,655,579,136 to 128,426,688,512 bytes in 6.541 seconds,
with the original 90,566,688,768-byte minimum intact. This independent
recovery diagnostic does not reclassify the old seventh point. New collector
tools apply the same stop-only advice to every arm; model loading may then
be cold but remains outside measured HTTP TTFT.

Dynamic raw tool214 passed 84 Windows and 84 real Linux CPU methods with
unchanged 5,251-file source identity. Unlike tool202, it persists every
successful actual Q/current K/V/output/position/location/live-epoch record
and typed BF16 fingerprints of selected KV and backing summaries. Its
independent streaming reviewer reconstructs a single prewrite history and
requires all 48 layers across all 511 ordinals. Recording completeness and
GPU flags cannot constitute numerical acceptance. The first prepared target
is fresh clientR4 with the original CPU DDR baseline, poolR14/cap79104 and
the barrier off; no tool214 GPU/model proof is claimed. It cannot establish
the two new mechanisms, direct prefetch-buffer byte equality, R14 capacity,
or a performance result. Full-model sampled IDs/logprobs and the original
GPU bitwise gates remain additional requirements.

Kernel snapshots, native instructions and synthetic batch tests do not prove
full greedy generation at other declared contexts/batches.
Subsequent measurements must retain the exact greedy-token
and 0.02 logprob gate, record actual batch/cohort and separate source revisions.
Controlled-cohort TTFT and complete HTTP gaps retain prefill, staging,
admission and synchronization effects; capacity scans use ordinary NoPD
admission with the barrier off. Subtracting prefill time does not remove
admission, queue or cold-prefill memory effects.


## Source017: accepted same-cap B14 three-repeat comparison

The fresh scoped239/227 campaign completed nine real GPU points and passed
independent244/245 review plus full raw replays. All fourteen512-token greedy
sequences match both original067 and same-cap173 references, max selected
token logprob error0. All511 forwards have actual/capturedB14 and complete
staging joins. Each arm uses cap79,104 and the same8GiB named-owner ceiling.
The old190 seventh-point teardown failure remains unchanged.

| Path | Stable HTTP TBT ms (mean±sample std) | Complete output token/s | Named net saving MiB | Paired TBT increase % | Paired throughput decrease % |
| --- | ---: | ---: | ---: | ---: | ---: |
| baseline | 40.605±0.061 | 205.456±0.343 | 0 | - | - |
| fused | 53.538±0.586 | 172.609±1.267 | 380.008 | 31.850±1.377 | 15.988±0.535 |
| combined | 57.271±0.062 | 164.580±0.687 | 713.328 | 41.045±0.134 | 19.895±0.289 |

This controlled CPU-DDR adaptation saves named persistent memory while
slowing decode and full requests. CUDA-forward sums increase from18.668s
to25.096s/27.244s; these windows are not single attention-kernel timings.
Paired percentages are computed within repeat before aggregation. The
stable HTTP window excludes only the first boundary interval per request.
Full mean TBT may exceed P99 because14 long first boundaries are only0.196%
of7154 intervals. All original full-request metrics remain available.

The fused backend replaces384MiB FlashInfer workspace with3.664MiB while
adding0.328MiB registered cache/plan space. Combined moves347.813MiB summary
storage to CPU with14.492MiB HBM staging, net333.320MiB beyond fused. These
are persistent named owners, not total allocator/reserved/NVML peaks.
Combined changes both summary residency and prefetch; its difference from
fused is not a pure-prefetch effect. No dynamic NoPD capacity, sustainedQPS,
MPU/P2P or economic optimum is accepted. Profile this sameB14 path before
attributing the slowdown to a particular kernel or transfer mechanism.

Reviewed JSON/CSV/figure: [same-cap result](results/source017_controlled_samecap_r14/README.md).
Frozen code and external-evidence prerequisites:
[scoped cleanup/review capsule](source017_controls/scoped_cleanup_v6/README.md).
The104-page PDF stays onD; original97 pages are pixel-identical. New249 and
old043 raw-reference closures are separate, explicitly checked assets.
