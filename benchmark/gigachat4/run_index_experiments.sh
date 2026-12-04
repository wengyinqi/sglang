#!/usr/bin/env bash
set -Eeuo pipefail
SOURCE_ROOT=${GIGACHAT_SOURCE_ROOT:?Set the frozen experimental source directory}
TASK_ROOT=${GIGACHAT_TASK_ROOT:?Set the independent index experiment directory}
WORKLOAD=${GIGA_INDEX_WORKLOAD:?Set the container path of the frozen16K/32K workload}
MODEL_MANIFEST=${GIGA_INDEX_MODEL_MANIFEST:?Set the container path of the full model snapshot manifest}
PYTHON=/opt/mpu/ci-stage05/runtime/bin/python
CUDA_ROOT=/opt/mpu/ci-stage05/toolchain/lib/python3.12/site-packages/nvidia/cu13
OUTPUT=${GIGA_INDEX_OUTPUT:-/results/results/index-001}
ENTRY=(test/manual/gigachat/build_index_pages.py
  --nvidia-source /results/provider/nvidia-595.99.02
  --cuda-root "$CUDA_ROOT" --output /results/provider/native-build --exec "$PYTHON")
run() { bash "$SOURCE_ROOT/benchmark/gigachat4/run_h800.sh" "${ENTRY[@]}" "$@"; }
run benchmark/gigachat4/kindex_campaign.py --model /models/gigachat4 \
  --model-manifest "$MODEL_MANIFEST" --workload "$WORKLOAD" \
  --output-dir "$OUTPUT/formal" --execute
run benchmark/gigachat4/kindex_review.py --campaign "$OUTPUT/formal/campaign.json" \
  --output "$OUTPUT/formal/accepted.json"
run benchmark/gigachat4/kindex_capacity.py calibrate --model /models/gigachat4 \
  --model-manifest "$MODEL_MANIFEST" --workload "$WORKLOAD" \
  --output-dir "$OUTPUT/calibration" --execute
run benchmark/gigachat4/kindex_capacity.py plan \
  --calibration "$OUTPUT/calibration/campaign.json" \
  --output-dir "$OUTPUT/capacity" --named-budget-bytes 3221225472 --execute
run benchmark/gigachat4/kindex_capacity.py review \
  --campaign "$OUTPUT/capacity/campaign.json" --output "$OUTPUT/capacity/accepted.json"
for arm in resident on-demand lookahead; do
  run benchmark/gigachat4/kindex_diagnostics.py \
    --profile-dir "$OUTPUT/formal/diagnostics/$arm/profile" \
    --output "$OUTPUT/formal/$arm-attribution.json"
done
run benchmark/gigachat4/kindex_report.py --campaign "$OUTPUT/formal/campaign.json" \
  --capacity-review "$OUTPUT/capacity/accepted.json" --output-dir "$OUTPUT/report"
