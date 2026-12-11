# GigaChat4 HiSparse 1+1 experiment

This recipe keeps GigaChat4's BF16 FA3 sparse-attention path and moves only the
full-history 576-wide DSA KV rows from CPU pinned memory to peer-accessible GPU
memory. The compute GPU remains CUDA ordinal 0. The storage GPU is ordinal 1;
it allocates KV bytes but performs no model compute. Index K/scales and GDN state
stay in compute HBM.

The experiment uses NoPD, TP1, page size 64, top-k 2048, and a 4096-token hot
window. The CPU reference uses a fixed 8:1 backing/address ratio. The 1+1
recipe scans MPU capacity at 1:1 and 2:1 while retaining that same address
budget. The 1+4 branch can scan 1:1, 2:1, 4:1, and 8:1 because its total
storage is spread over four cards. This
keeps the selector, hot buffer, and index-address allocation fixed as MPU KV
capacity changes.

## Hardware and commands

Expose the compute and storage GPUs to the container in that order. The runner
defaults to `CUDA_VISIBLE_DEVICES=0,1`; override it with
`GIGACHAT_CUDA_VISIBLE_DEVICES` if the host ordinals differ.

```bash
GIGACHAT_CUDA_VISIBLE_DEVICES=0,1 \
  benchmark/gigachat4/run_h800.sh \
  benchmark/mpu_stages/run.py \
  --stage benchmark/gigachat4/stage.json \
  --mpu-device-ids 1 \
  --capacity-ratios 1 2 \
  --output-dir /results/results/gigachat4-1plus1-run01
```

The first invocation plans only. Add `--execute` to start the paired CPU-DDR
and MPU runs. `--mpu-device-ids 1 2 3 4` plans the same one-compute/four-storage
layout when used on a checkout with five visible GPUs; the 1+4 hardware path
has a dedicated opt-in test in `test_gigachat4_mpu_gpu.py`.

Run the CPU-side contracts from the repository root with:

```bash
python -m unittest discover -s test/manual/mpu_stages \
  -p 'test_gigachat4_mpu_cpu.py' -v
```

## GPU acceptance

With compute plus storage GPUs visible as ordinals `0,1` for 1+1, or `0,1,2,3,4`
for 1+4:

```bash
SGLANG_TEST_GIGACHAT4_MPU=1 \
SGLANG_MPU_TEST_STORAGE_DEVICES=1 \
python -m unittest discover -s test/manual/mpu_stages -p 'test_gigachat4_mpu_gpu.py'
```

Use `SGLANG_MPU_TEST_STORAGE_DEVICES=1,2,3,4` for 1+4. This acceptance checks
cross-shard slot routing, all-layer backup, per-layer restore, and miss replay
before running the model-level correctness and capacity campaign.
