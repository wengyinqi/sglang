# GigaChat4 HiSparse 1+4 experiment

This recipe keeps GigaChat4's BF16 FA3 sparse-attention path and moves only the
full-history 576-wide DSA KV rows from CPU pinned memory to peer-accessible GPU
memory. Compute runs on CUDA ordinal 0. Storage GPUs 1–4 hold KV shards and do
no model compute. Index K/scales and GDN state stay in compute HBM.

The experiment uses NoPD, TP1, page size 64, top-k 2048, and a 4096-token hot
window. The CPU reference uses a fixed 8:1 backing/address ratio. MPU capacity
scans 1:1, 2:1, 4:1, and 8:1 while retaining that same address budget. This
keeps the selector, hot buffer, and index-address allocation fixed as total
MPU KV capacity changes.

## Hardware and commands

Expose the compute and four storage GPUs to the container in that order. The
runner defaults to `CUDA_VISIBLE_DEVICES=0,1,2,3,4`; override it with
`GIGACHAT_CUDA_VISIBLE_DEVICES` if the host ordinals differ.

```bash
GIGACHAT_CUDA_VISIBLE_DEVICES=0,1,2,3,4 \
  benchmark/gigachat4/run_h800.sh \
  benchmark/mpu_stages/run.py \
  --stage benchmark/gigachat4/stage.json \
  --mpu-device-ids 1 2 3 4 \
  --capacity-ratios 1 2 4 8
```

The first invocation plans only. Add `--execute` to start the paired CPU-DDR
and MPU runs. Results go to the task's writable output directory, while the
source and model mounts stay read-only.

## GPU acceptance

With compute and storage GPUs visible as ordinals `0,1,2,3,4`:

```bash
SGLANG_TEST_GIGACHAT4_MPU=1 \
SGLANG_MPU_TEST_STORAGE_DEVICES=1,2,3,4 \
python -m unittest discover -s test/manual/mpu_stages -p 'test_gigachat4_mpu_gpu.py'
```

This checks cross-shard slot routing, all-layer backup, per-layer restore, and
miss replay before running the model-level correctness and capacity campaign.