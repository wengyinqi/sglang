# Dynamic same-trajectory raw evidence

This capsule records source017 Qwen/Quest baseline trajectories and independently
reconstructs attention/cache values offline. The frozen helper README explains
the exact byte, Graph epoch, numerical, resource and evidence boundaries.

Windows and real Linux CPU suites passed 84 methods; every helper copied here
matches the tested byte identity in CPU-CAPSULE.json. This is not GPU/model
correctness, a new software mechanism result, or dynamic capacity evidence.
The source017 runtime archive, existing067/152 control evidence and model config
are external prerequisites. No model weights or measured raw payloads are here.

For CPU preparation, use `helpers/build_cpu214.py --source-root <source017>
--model-config <config.json> --reference067 <frozen-reference.json>
--original-plan152 <frozen-plan152.json> --output-dir <fresh-directory>`.
The source and model configuration must match their frozen hashes; a current
Git HEAD is not a replacement for source017. The prepared R4 runtime plan
requires a separate exact one-use authorization, fresh resources and owned
teardown before any GPU execution. Never reuse a consumed campaign token.

Actual successful-step bytes are saved in sequential gzip payload/index files.
The independent streaming reviewer checks all 48 layers and 511 ordinals, actual
selected-KV/backing-summary fingerprints and output tolerances. It does not
trust GPU flags. Complete-model proof additionally requires full512 original
baseline greedy IDs/logprobs and the original GPU bitwise checks. Quest backing
summary equality is not direct equality of DMA prefetch score-buffer bytes.

The first target uses fresh clientR4 with a poolR14/cap79104, barrier off. It
cannot establish R14 capacity. Reserve at least60GiB on the server and D: for
raw/archive/restore coexistence; no C: staging. The full payload is10.681GiB
uncompressed, while actual model compression remains unknown. CPU oracle
timing is diagnostic work only and must not enter performance tables.
