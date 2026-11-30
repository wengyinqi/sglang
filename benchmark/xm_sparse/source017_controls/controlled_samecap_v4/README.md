# Controlled same-cap Qwen/Quest experiment

Runtime identity remains source017,
`3ca21f0089b30e13b254491f2b086f073ad11f10`, archive SHA256
`0398ab41b5220aa08fc083a3668541483bd967638270cea31e06cd45a9368e84`.
The current Git revision records control/report tools; it is not the model
runtime identity used by these experiments.

The original ordinary-NoPD execution126 remains failed: eleven of fourteen
greedy sequences differed from the fixed-B14 reference; an additional request
exceeded the selected-token logprob tolerance despite identical IDs.
Same-cap diagnostic173 subsequently passed independent181 and184:
14 complete512-token sequences were exact, maximum LP difference was0,
all original staging-ready returns preceded decode, and all511 decode
forwards used ordered actual/capturedB14. Its cap was79,104. Five registered
owner observations had maximum8,587,857,674B and minimum2,076,918B headroom.
This is a controlled baseline diagnostic, not dynamic capacity/performance.

The fresh190 collector uses three arms and three balanced independent repeats:

| Setting | Value |
| --- | --- |
| Arms | baseline, fused, combined |
| Physical KV slots | 79,104 in every arm |
| Named cache plus backend ceiling | 8 GiB |
| Client concurrency / request slots | 14 / 14 |
| Actual and captured decode batch | 14 for all511 forwards |
| Input / output | 16,384 / 512 tokens per request |
| Prefill | chunk4,096, prefill-max-requests1 |
| Cohort barrier / timeout | on / original30seconds |
| Numerical proof | complete IDs exact; selected-token LP abs≤0.02 |
| References | original067 and independent same-cap173 |

No fresh model point is accepted by CPU preparation. Final raw review must
reopen original SSE, native detail output, immutable source, Graph/staging
joins, named-owner allocations, exact authorization, NUMA and teardown.
The collector stops on the first failure and does not retry a failed point.
The first execution stopped at repeat2 combined: six production-passed
points passed their original gates, the seventh failed the original 60-second
teardown/NUMA gate, and the final two points were not started. This frozen
collector and its consumed authorization must not be reused. The failed
campaign cannot enter a successful nine-point manifest or three-repeat table.
Independent diagnostics replayed all seven complete output/trajectory/budget
records and found exact dual-reference IDs and max LP error0. This retains
the seventh teardown failure and does not accept the incomplete campaign.
The stable HTTP decode window removes only the first of each request's511
singleton intervals; all original intervals and complete metrics remain.
This leaves14×510 actual intervals and does not create a pure-kernel timer.

The controlled comparison answers software cost and registered memory at
the same batch, request histories and physical capacity. Ordinary dynamic
NoPD throughput, sustained-QPS, maximum request capacity, MPU/P2P and the
economic optimum remain separate. Historical cap83,136/86,720 allocation
points are allocation-only. Combined is the Qwen/Quest min/max summary
offload/prefetch adaptation, not the paper's trained DeepSeek/GLM K-index.

The source017 frozen source/toolkit and previous controls are prerequisites;
this directory does not contain weights or claim to be a standalone model
environment. All restored raw packages and the full PDF remain on D:.
The report appender preserves current022's97pages and requires a final
controlled manifest, explicit frozen raw-reviewer SHA and visual QA.

## Reproduce the CPU contract checks

With Python and pytest installed, run from this directory:

```bash
python helpers/controlled_samecap_CPU_run197.py \
  --freeze controlled-samecap190-CPU-freeze196-v2.json \
  --output /path/to/a/fresh/cpu-output-directory
```

The included original freeze196v2 is 25,468 bytes, SHA256
`f83512e17ddeae7186f33972b27013bb49101dfb794f457f6f8a48be7e3c2da5`.
Its `files` dictionary binds all 21 helper/fixture identities and the 162
expected test methods. `CPU-CAPSULE.json` has a delivery `files` list and is
not a replacement for this runner input. The original 69/161 counts in
frozen runner comments predate the final 162-method suite; the checked
freeze and actual XML determine the test count. Helper bytes are preserved.

CPU checks use synthetic fixtures and do not run CUDA, a model or serving.
The historical D: and `/home/user/Workspace` paths in provenance records
identify external original assets; they are not portable runtime defaults.
Model execution additionally requires the original source017 archive,
frozen references, model configuration/weights and Linux CUDA environment.
The old consumed190 execution cannot be resumed as a new campaign.
