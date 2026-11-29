# Frozen source017 capacity controls

These independent benchmark controls supplement the Qwen adaptation. They do
not change the model, attention kernel, cache core or an earlier raw result.
They execute against archived source017, commit
`3ca21f0089b30e13b254491f2b086f073ad11f10`, with the exact archive marker and
production-source fingerprint. A current checkout is not an accepted substitute
for that frozen runtime.

`graph_observer031/` records the actual returned
`ModelRunnerOutput.can_run_graph` and replay batch, joined to native scheduler
sequence and ordered request IDs. It adds CPU metadata buffering during
forward and writes `graphmode-*.ndjson` after the original idle flush. The
original `forward-*.jsonl` trace is unchanged. Missing flags, incomplete traces,
wrong source bytes and changed observer identities fail validation.

`source017_large_cpu_control033.py` compares original FlashInfer CPU-DDR
Quest, fused retrieval/attention, and fused retrieval/attention with summary
offload/lookahead. Request layout R and actual cohort B are separate arguments.
The reference uses a 98,304-slot pool, 16K prompts, 512 output tokens,
context 16,898, 265 summary pages, explicit Graph shapes 1 through R, and the
original 30-second cohort timeout. It preserves full actual input payloads
before HTTP submission and compares all generated IDs and logprobs with the
original reference, with exact greedy IDs and an unchanged 0.02 logprob limit.

The control defaults to planning. `--execute` requires the frozen source,
original completed 16K/B4 CPU/HBM precursor, model, workload and observer.
This larger comparison is CPU-DDR mechanism equivalence; it is not a complete
large-batch HBM model proof or a measured capacity benefit. Equal named
cache-plus-backend 8 GiB pressure tests require additional per-point backend
calibration, complete numeric streaming evidence and independent raw review.

The archived copies here match the separately frozen experimental tools.
Observer CPU tests passed on Windows and Linux, including an independent Linux
multiprocessing-spawn mock-worker check. The large-control CPU suite passed
21 tests on Windows and Linux. These checks do not establish a GPU model result
at R14 or a capacity frontier.

`source017_large_cpu_qkv_control036.py` wraps the same frozen 033 control and
adds an explicit baseline-eager diagnostic. It captures the actual selected
QKV and original FlashInfer output at decode ordinals 1 and 65, for layers
0, 23, 38 and 47. The original model output is returned unchanged. The extra
GPU gathers and CPU tensor copies are diagnostic overhead; this run is not a
performance sample. `source017_local_qkv_replay035.py` separately checks those
same snapshots against local-HBM FlashInfer and hot/mapped-DDR fused attention,
including Graph replay and exact refill/address checks. It does not establish
complete large-batch HBM model generation.

Use `--qkv-bootstrap-dir <controls-directory>/local_qkv037` with 036. The 037
bootstrap exits with code 78 if its installation fails, preventing Python's
site initialization from suppressing an observer failure and continuing
unobserved. The shared QKV core in `local_qkv034/` is retained only because the
frozen validators import that path; its original bootstrap is not shipped.
The 037 startup and shared-core CPU suites passed 47 tests on both Windows
and Linux, with no skips. The package identity retains an older compatibility
count; the 47-test scope is defined by the two included CPU test files and
their experimental acceptance receipts. These CPU results do not prove a new
GPU attention or model result.

For CPU validation, explicitly set `XM_GRAPH_OBSERVER_TEST_TIMER_SOURCE` to the
frozen `python/sglang/srt/observability/mpu_stage_timing.py`,
`XM_FROZEN_SOURCE_ROOT` to the frozen source directory, and
`XM_FROZEN_B4_SERVER_INFO` to the preserved B4 server-info fixture. The latter
fixture has SHA256
`483fbc31b760fba35cbdaecd09b0303cf4affe50c35f076def9d48764eaebeb9`.
The external observer activation and required runtime path are recorded in
`graph_observer031/identity.json`; its source must remain read-only.
