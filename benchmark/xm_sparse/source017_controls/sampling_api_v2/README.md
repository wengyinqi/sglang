# Source017 sampling API compatibility

The first real R14 physical-cap pressure attempt passed initialization at the
fixed 8 GiB registered cache-plus-backend budget, then failed all fourteen
requests before generation. The historical numeric034 client sent
`sampling_params.seed`; the actual source017 constructor accepts
`sampling_seed`. Its HTTP 200 headers were incomplete streams, not model
success. The failed original attempt and old tools remain preserved.

This capsule changes the request field to `sampling_seed=1729`. Input order,
native benchmark seed, server seed, temperature-zero greedy selection,
512-token output budget, logprob threshold, full SSE capture, native eleven
fields, clocks and failure recording retain their original definitions.
The model runtime stays source017, commit
`3ca21f0089b30e13b254491f2b086f073ad11f10`; this checkout's HEAD does not replace
the archived runtime.

Windows and actual Linux CPU each passed eighteen checks. They instantiate
the actual frozen `SamplingParams`, call `normalize` and `verify` with the
frozen Qwen vocabulary, and execute the actual native payload construction.
All fourteen original failed bodies still reproduce the TypeError; all
fourteen corrected bodies pass the real constructor. Linux ran with runc,
no GPU or network, read-only source/config fixtures and a 4 GiB limit. These
checks prove request API compatibility, not generated-output correctness,
request capacity, throughput or an MPU data path.

The entry requires `--xm-source-root` and `--xm-model-config`, and saves an
actual source/config API probe before collecting requests. Its subsequent
115/116 pressure execution126 generated full streams but stopped when the
historical reader rejected `request_rate=Infinity`. Independent raw replay
also found a mismatch against the old fixed-B14 reference. The 115 plan and
113/114 acceptance interface remain historical artifacts, not a retry entry.
The next diagnostic uses a separately frozen metadata reader and a same-cap
cohort control. Full-output, Graph, numerical, budget, NUMA and ownership
evidence must retain its declared scope; CPU compatibility is not GPU proof.

The copied code and CPU receipts are preserved byte for byte in
`frozen-delivery.json`. CPU tests also need external frozen fixtures; they
are not duplicated in Git. Set `XM_SOURCE017`, `XM_MODEL_CONFIG`,
`XM_INPUT16384` and `XM_FAILED108_BEFORE` to those original files, then run
pytest on `helpers/test_source017_sampling_seed_client112.py`. The saved
receipts retain their original D/Linux paths and hashes. The source archive,
model weights, complete original control, failed raw capture and GPU reports
remain separate evidence artifacts on D and the H800 server.
