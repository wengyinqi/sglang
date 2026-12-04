# Qwen Quest native DMA and resident-first attention: 2026-12-04

## Fixed configuration

Qwen3-30B-A3B-Thinking-2507, one H800 PCIe, NoPD, CPU pinned DDR backing,
BF16 KV, 16,384 input tokens, 512 output tokens, physical KV capacity 98,304,
backing ratio 2, Quest top-k 2,048, hot capacity 4,096, page size 64 and CUDA
Graph. Formal timing uses the same four real LongBench-v2 requests and actual
decode batch 4, with three paired repeats per arm.

The model/kernel core is pinned to `7d894e9baaacacabe0165d824473a782bf6d25a2`:
1,982 core files, SHA256
`424ac2987567aaa5c0cb86c5d4032d6a560443b69073cf926c78a62b77f25fad`.
The frozen workload revision is `2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9`.

## Formal results

All six arms passed eager, Graph and request-lifecycle output comparisons:
159 exact-greedy comparison objects; maximum log-probability difference
`9.84576363407541e-05`. There are 18 formal performance samples.

| Arm | Mean stable scheduler interval (ms) | Stable throughput (tokens/s) |
| --- | ---: | ---: |
| HiSparse baseline | 19.079 | 209.652 |
| Full resident-first fused attention | 24.411 | 163.862 |
| GPU command, on-demand | 22.495 | 177.817 |
| GPU command, lookahead prefetch | 20.194 | 198.080 |
| GPU command + fused attention | 25.602 | 156.236 |
| GPU command + fused attention + protection | 26.363 | 151.725 |

Lookahead reduces the stable interval by **10.23%** relative to on-demand DMA.
Adding fusion under the same prefetch transport increases the interval by
**26.78%**; adding stage protection increases it by a further **2.97%**.

Each request streams its first token at its own prefill completion. Waiting
for the rest of the cohort appears in the first-to-second-token gap. For
baseline repeat 0, this gap contributes 2.989337 ms per output interval beyond
the later-token mean. The formal HTTP TPOT/TBT and stable scheduler interval
are therefore reported as separate measured columns.

## Independent Nsight attribution

Each arm has a separate 96-step diagnostic capture: 97 actual Graph forwards
including the boundary forward, 48 attention layers and actual batch 4.
The per-step kernel totals use the observed 97 forwards.

- Resident ordering: approximately 2.034 ms per step.
- GPU command production: approximately 0.543 ms per on-demand step and
  0.907 ms per prefetch/combined step.
- Protection kernels: approximately 0.782 ms per protected-combined step.

These diagnostic captures are separate from the 18 formal timing samples.
The compact summary preserves the seven original CSVs byte for byte.

## Four-phase memory capture

All eight paths were measured at initialization, Graph warmup, complete real
16K prefill and stable decode. The two short serving warmups are recorded
separately. The complete matrix has 56 phase/boundary rows, with storage aliases
deduplicated and Graph pools joined to their actual pool IDs.

Stable-decode values below are MiB. The named column is unique Torch storage;
native RM allocations have a separate column. Allocator and NVML phase values
are retained in the matrix.

| Path | Named Torch | Torch allocated | Torch peak allocated | Named minus Dense | Native RM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 68028.629 | 68164.358 | 68164.361 | 0 | 0 |
| HBM Quest | 68149.828 | 68253.471 | 68254.039 | +121.199 | 0 |
| CPU DDR baseline | 68519.299 | 68623.782 | 68623.879 | +490.670 | 0 |
| Fused resident-first | 68112.475 | 68217.192 | 68217.289 | +83.846 | 0 |
| GPU command on-demand | 68426.581 | 68532.022 | 68532.120 | +397.952 | 2 |
| GPU command prefetch | 68426.581 | 68532.022 | 68532.120 | +397.952 | 2 |
| Combined | 68019.756 | 68126.120 | 68126.217 | -8.872 | 2 |
| Protected combined | 68019.756 | 68126.120 | 68126.217 | -8.872 | 2 |

Fusion releases **406.824 MiB** of named Torch storage relative to the CPU DDR
baseline. The combination releases **499.543 MiB**, or **497.543 MiB** after
including its 2 MiB native RM allocation.

## Evidence and rerun entry points

- Formal correctness/performance/profile archive SHA256:
  `52d91568308f209eddf498bda7f446d25634b4c703836e321fcf506554d82488`.
- Eight-path raw memory archive SHA256:
  `2b8c00f30f28e7f805ecc6acfe59c7769526bf6508db02871b88d7c745d40549`.
- Independently restored memory matrix SHA256:
  `820d6922f59716e9998b361a1531c7cfdf285ded0edd2ec248794a68780602e2`.
- `phase1_campaign.py`: source/workload-pinned six-arm timing plan.
- `phase1_review.py`: correctness, actual-batch and formal-result review.
- `phase1_diagnostics.py`: independent profile aggregation and kernel owners.
- `memory_capture.py`, `memory_review.py`, `memory_matrix.py`: independent
  boundary capture, complete prefill classification and Dense deltas.
- `phase1_capacity.py`: actual-owner calibration and a 32K, ratio-8 capacity
  scan under a common 8 GiB named cache plus unique backend budget.

Portable verification: 259 new experiment/configuration tests and177 existing
analysis/client/report regression tests passed. The old report test's cohort
TTFT assertion was updated to the measured first-to-second-token semantics.
Ruff and `git diff --check` passed.

## 32K capacity scan under an 8 GiB owner budget

The scan completed all **27/27** points: three mechanisms, client concurrency
8/16/24 and three paired repeats. Each point used the same 32 real frozen
LongBench-v2 requests, 32,768 input tokens and 512 output tokens per request,
CPU DDR backing ratio 8, top-k 2,048, hot capacity 4,096, page size 64,
prefill chunks of 4,096 and one prefill request at a time.

Client concurrency C controls outstanding client requests. Server max C is
the observed scheduler request limit from both server configuration and its
runtime state. Both use 8/16/24 in this scan. Actual batch is the number of
request IDs in each observed decode forward; its full distribution is
reported per repeat below.

The common **8 GiB = 8,589,934,592 bytes** owner budget includes physical KV,
Quest summaries/staging, request maps, HiSparse hot/LRU state, unique
attention workspace and native RM control storage. Storage aliases are
deduplicated; the protected-combined 2 MiB native RM owner is counted once.
All **54/54** initialized/idle target owner snapshots passed the budget check;
the highest measured total is **8191.839 MiB**.

The table averages the three raw-replayed client runs. Output throughput is
the output-token rate over each complete 32-request run. TPOT is the mean
request token interval; TTFT is the mean client time to first token.
Per-arm constant-request stable decode windows are retained in the
independent decode analysis.

| Client C | Server max C | Arm | Physical slots | Maximum owner MiB | Mean output tokens/s | Mean TPOT ms | Mean TTFT ms | Actual batch range |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 8 | 8 | Baseline | 78,784 | 8191.039 | 114.364 | 46.809 | 11866.644 | 1–8 |
| 8 | 8 | Fused | 82,816 | 8187.641 | 101.376 | 58.498 | 10455.072 | 1–8 |
| 8 | 8 | Protected combined | 86,784 | 8187.420 | 98.239 | 61.470 | 10238.192 | 1–8 |
| 16 | 16 | Baseline | 74,368 | 8186.881 | 112.342 | 67.437 | 30808.503 | 1–10 |
| 16 | 16 | Fused | 78,464 | 8191.839 | 105.154 | 84.048 | 29735.711 | 1–11 |
| 16 | 16 | Protected combined | 86,400 | 8189.395 | 102.322 | 94.688 | 25728.138 | 1–13 |
| 24 | 24 | Baseline | 70,016 | 8188.727 | 110.510 | 62.485 | 55368.747 | 1–9 |
| 24 | 24 | Fused | 74,048 | 8190.032 | 99.107 | 79.534 | 57610.889 | 1–10 |
| 24 | 24 | Protected combined | 86,016 | 8191.370 | 102.257 | 95.418 | 51409.698 | 1–13 |

Under the same owner budget, measured physical-slot gains are:

| Client C | Fused over baseline | Protected combined over fused | Protected combined over baseline |
| ---: | ---: | ---: | ---: |
| 8 | **5.12%** | **4.79%** | **10.15%** |
| 16 | **5.51%** | **10.11%** | **16.18%** |
| 24 | **5.76%** | **16.16%** | **22.85%** |

At C24, summary offload and prefetch in the fused pipeline increase physical
slots by **16.16%**, and the largest three-repeat stable batch rises from
**10 to 13**. Complete-request output throughput increases from **99.107 to
102.257 tokens/s (+3.18%)**, while mean TTFT decreases from **57.611 to
51.410 s (-10.76%)**. Mean request TPOT changes from **79.534 to 95.418 ms**.
At C8 and C16, protected combined output throughput is 3.09% and 2.69% lower
than fused. The C24 capacity gain produces the positive throughput response.

Relative to baseline at C24, protected combined provides **22.85%** more
physical slots and a stable batch of **13 versus 9**. Baseline complete-request
throughput is **110.510 tokens/s**, and protected combined is **102.257
tokens/s**. The measured capacity benefit and the existing kernel timing
results jointly identify the next optimization target: reduce fused attention
and command/protection costs while retaining the larger working set.

### Stable windows at the largest observed batch

Each row uses the largest constant-request decode batch observed in all three
repeats, with the existing 16-step minimum and four-step edge trimming.
The stable interval and token rate are computed from that arm's raw scheduler
trace.
At C24, every fused repeat contains 1,321 qualifying B10 intervals, and every
protected-combined repeat contains 725 qualifying B13 intervals. B10 and B13
are the largest observed stable batches present in all three respective repeats.

| Client C | Arm | Actual stable batch | Mean stable interval ms | Stable tokens/s |
| ---: | --- | ---: | ---: | ---: |
| 8 | Baseline | 8 | 24.692 | 323.993 |
| 8 | Fused | 8 | 33.777 | 236.845 |
| 8 | Protected combined | 8 | 36.415 | 219.690 |
| 16 | Baseline | 10 | 28.888 | 346.168 |
| 16 | Fused | 11 | 41.289 | 266.418 |
| 16 | Protected combined | 13 | 49.021 | 265.191 |
| 24 | Baseline | 9 | 27.829 | 323.407 |
| 24 | Fused | 10 | 40.660 | 245.944 |
| 24 | Protected combined | 13 | 49.002 | 265.298 |

### Three-repeat client metrics and actual decode batches

The batch column records `actual batch: number of decode forwards` for the
measured request set. Repeat IDs are the campaign paired-repeat IDs 0/1/2.

| Client C | Server max C | Arm | Repeat | Output tokens/s | TPOT ms | TTFT ms | Actual batch: forwards |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 8 | 8 | Baseline | 0 | 114.391 | 46.811 | 11857.175 | 1:1, 2:4, 3:5, 4:11, 5:8, 6:4, 7:4, 8:2024 |
| 8 | 8 | Baseline | 1 | 114.371 | 46.774 | 11882.942 | 1:1, 2:4, 3:5, 4:11, 5:8, 6:4, 7:4, 8:2024 |
| 8 | 8 | Baseline | 2 | 114.329 | 46.843 | 11859.813 | 1:1, 2:4, 3:5, 4:11, 5:8, 6:4, 7:4, 8:2024 |
| 8 | 8 | Fused | 0 | 101.317 | 58.563 | 10444.721 | 1:3, 2:4, 3:5, 4:8, 5:23, 6:10, 7:9, 8:2007 |
| 8 | 8 | Fused | 1 | 101.393 | 58.441 | 10477.705 | 1:2, 2:4, 3:5, 4:7, 5:24, 6:10, 7:9, 8:2007 |
| 8 | 8 | Fused | 2 | 101.418 | 58.489 | 10442.791 | 1:2, 2:4, 3:5, 4:7, 5:24, 6:10, 7:9, 8:2007 |
| 8 | 8 | Protected combined | 0 | 98.218 | 61.206 | 10387.076 | 1:1, 2:5, 3:5, 4:2, 5:1, 6:13, 7:5, 8:2025 |
| 8 | 8 | Protected combined | 1 | 98.316 | 61.135 | 10376.189 | 1:1, 2:5, 3:5, 4:2, 5:1, 6:13, 7:5, 8:2025 |
| 8 | 8 | Protected combined | 2 | 98.185 | 62.068 | 9951.312 | 1:2, 2:5, 3:7, 4:3, 5:1, 6:17, 7:8, 8:2018 |
| 16 | 16 | Baseline | 0 | 112.301 | 67.475 | 30816.750 | 1:1, 2:415, 3:92, 4:2, 5:2, 6:2, 7:9, 8:14, 9:100, 10:1414 |
| 16 | 16 | Baseline | 1 | 112.462 | 67.374 | 30768.296 | 1:1, 2:415, 3:92, 4:2, 5:2, 6:2, 7:9, 8:14, 9:100, 10:1414 |
| 16 | 16 | Baseline | 2 | 112.264 | 67.462 | 30840.462 | 1:1, 2:415, 3:92, 4:2, 5:2, 6:2, 7:9, 8:14, 9:100, 10:1414 |
| 16 | 16 | Fused | 0 | 105.236 | 84.021 | 29689.802 | 1:2, 2:2, 3:3, 4:4, 5:3, 6:5, 7:15, 8:8, 9:5, 10:526, 11:982 |
| 16 | 16 | Fused | 1 | 105.211 | 84.052 | 29690.970 | 1:2, 2:2, 3:3, 4:4, 5:3, 6:5, 7:15, 8:8, 9:5, 10:526, 11:982 |
| 16 | 16 | Fused | 2 | 105.015 | 84.072 | 29826.361 | 1:2, 2:2, 3:3, 4:4, 5:3, 6:5, 7:15, 8:8, 9:5, 10:526, 11:982 |
| 16 | 16 | Protected combined | 0 | 102.391 | 94.323 | 25864.474 | 1:1, 2:1, 3:1, 4:1, 5:2, 6:286, 7:218, 8:4, 9:9, 10:3, 11:3, 12:229, 13:782 |
| 16 | 16 | Protected combined | 1 | 102.323 | 95.269 | 25433.861 | 1:1, 2:1, 3:1, 4:1, 5:2, 6:286, 7:219, 8:4, 9:4, 10:8, 11:3, 12:228, 13:782 |
| 16 | 16 | Protected combined | 2 | 102.253 | 94.471 | 25886.078 | 1:1, 2:1, 3:1, 4:1, 5:2, 6:286, 7:218, 8:4, 9:9, 10:3, 11:3, 12:229, 13:782 |
| 24 | 24 | Baseline | 0 | 110.610 | 62.474 | 55271.053 | 1:1, 2:2, 3:2, 4:2, 5:440, 6:74, 7:16, 8:76, 9:1441 |
| 24 | 24 | Baseline | 1 | 110.382 | 62.467 | 55517.578 | 1:1, 2:2, 3:2, 4:2, 5:440, 6:74, 7:16, 8:76, 9:1441 |
| 24 | 24 | Baseline | 2 | 110.537 | 62.514 | 55317.609 | 1:1, 2:2, 3:2, 4:2, 5:440, 6:74, 7:16, 8:76, 9:1441 |
| 24 | 24 | Fused | 0 | 99.180 | 79.480 | 57574.022 | 1:2, 2:383, 3:116, 4:4, 5:3, 6:8, 7:13, 8:7, 9:150, 10:1366 |
| 24 | 24 | Fused | 1 | 99.055 | 79.572 | 57653.362 | 1:2, 2:383, 3:116, 4:4, 5:3, 6:8, 7:13, 8:7, 9:150, 10:1366 |
| 24 | 24 | Fused | 2 | 99.086 | 79.550 | 57605.281 | 1:2, 2:383, 3:116, 4:4, 5:3, 6:8, 7:13, 8:7, 9:150, 10:1366 |
| 24 | 24 | Protected combined | 0 | 102.357 | 95.061 | 51373.498 | 1:1, 2:1, 3:1, 4:1, 5:2, 6:256, 7:249, 8:4, 9:4, 10:8, 11:3, 12:258, 13:752 |
| 24 | 24 | Protected combined | 1 | 102.269 | 95.164 | 51411.077 | 1:1, 2:1, 3:1, 4:1, 5:2, 6:256, 7:249, 8:4, 9:4, 10:8, 11:3, 12:258, 13:752 |
| 24 | 24 | Protected combined | 2 | 102.145 | 96.029 | 51444.518 | 1:1, 2:1, 3:1, 4:1, 5:2, 6:256, 7:249, 8:5, 9:4, 10:4, 11:7, 12:257, 13:752 |

### Independent recovery and 32K output replay

The 32K correctness recovery passed **3/3 arms**,
**12 eager/Graph CPU/HBM groups**,
**36 raw long/short/reuse rounds** and
**24 token/logprob comparison objects**.
The maximum absolute log-probability difference is `0`.

Recovery replay verified all 9 owner-calibration points, all 27 target points,
all 27 actual server envelopes and the raw result/timing/steady-decode files.
Every restored raw file retains its remote byte count and SHA256.

- Restored raw capacity campaign:
  `D:/skyler/mpu-h800-validation/p1-capacity002/raw/capacity/campaign.json`.
- Calibration campaign:
  `D:/skyler/mpu-h800-validation/p1-capacity002/raw/capacity-calibration/campaign.json`.
- 32K raw correctness campaign:
  `D:/skyler/mpu-h800-validation/p1-capacity002/raw/correctness32k/campaign.json`.
- Budget recovery:
  `D:/skyler/mpu-h800-validation/2026-12-04-mechanisms-index-kpool-001/phase1/capacity-restored-review/capacity-recovery-review.json`.
- Raw correctness replay:
  `D:/skyler/mpu-h800-validation/2026-12-04-mechanisms-index-kpool-001/phase1/capacity-restored-review/correctness-recovery-review.json`.
- Raw-replayed decode analysis and 27-point CSVs:
  `D:/skyler/mpu-h800-validation/2026-12-04-mechanisms-index-kpool-001/phase1/capacity-restored-review/decode-analysis/analysis.json`,
  `D:/skyler/mpu-h800-validation/2026-12-04-mechanisms-index-kpool-001/phase1/capacity-restored-review/actual-budget.csv`,
  `D:/skyler/mpu-h800-validation/2026-12-04-mechanisms-index-kpool-001/phase1/capacity-restored-review/actual-client-decode.csv`.
- Recovery custody receipt:
  `D:/skyler/mpu-h800-validation/p1-capacity002/restore-receipt.json`.
- Capacity/correctness/calibration archive SHA256: `767e750ffa924a7ea301c23d156131242302824adf3111735568351f4c5141ee`.
