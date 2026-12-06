#!/usr/bin/env bash
set -Eeuo pipefail
SOURCE_ROOT=${GIGACHAT_SOURCE_ROOT:?Set the frozen XM source directory}
TASK_ROOT=${GIGACHAT_TASK_ROOT:?Set the independent XM experiment directory}
RUNTIME=/opt/mpu/ci-stage05
PYTHON=$RUNTIME/runtime/bin/python
CUDA_ROOT=$RUNTIME/toolchain/lib/python3.12/site-packages/nvidia/cu13
WORKLOAD=${GIGA_INDEX_WORKLOAD:-/results/workload32/workload.json}
MODEL_MANIFEST=${GIGA_INDEX_MODEL_MANIFEST:-/results/model-snapshot.json}
OUTPUT=${GIGA_INDEX_OUTPUT:-/results/results/xm-001}
MODE=${1:?Use smoke, b4-trial, logprob, budget-trial, profile-pair, b1, b4, capacity, or report}
[[ "$OUTPUT" == /results/results/* && "$OUTPUT" != */../* ]]
HOST_OUTPUT=$TASK_ROOT/${OUTPUT#/results/}
mkdir -p "$HOST_OUTPUT"
exec 9>"$TASK_ROOT/gpu.lock"
flock -n 9
trap 'rc=$?; printf "%s\n" "$rc" > "$HOST_OUTPUT/$MODE.exit"' EXIT

run() {
  bash "$SOURCE_ROOT/benchmark/gigachat4/run_h800.sh" \
    test/manual/gigachat/build_index_pages.py \
    --nvidia-source /results/provider/nvidia-595.99.02 --cuda-root "$CUDA_ROOT" \
    --output /results/provider/native-build --exec "$PYTHON" "$@"
}
workload=(--model /models/gigachat4 --model-manifest "$MODEL_MANIFEST" --workload "$WORKLOAD")
case "$MODE" in
  smoke)
    run benchmark/gigachat4/xm_smoke.py "${workload[@]}" --output-dir "$OUTPUT/smoke"
    ;;
  b4-trial)
    run benchmark/gigachat4/xm_b4_trial.py "${workload[@]}" --output-dir "$OUTPUT/b4-trial"
    ;;
  logprob)
    run benchmark/gigachat4/xm_logprob_probe.py "${workload[@]}" --output-dir "$OUTPUT/logprob"
    ;;
  budget-trial)
    run benchmark/gigachat4/xm_budget_trial.py "${workload[@]}" --output-dir "$OUTPUT/budget-trial" --execute
    ;;
  profile-pair)
    run benchmark/gigachat4/xm_profile_pair.py "${workload[@]}" --output-dir "$OUTPUT/profile-pair" --execute
    ;;
  b1|b4)
    if [[ "$MODE" == b1 ]]; then opts=(--fusion-pair --formal-batch 1); arms=(resident fused-resident)
    else opts=(--xm); arms=(resident on-demand lookahead fused-resident fused-on-demand fused-lookahead); fi
    run benchmark/gigachat4/kindex_campaign.py "${workload[@]}" "${opts[@]}" \
      --output-dir "$OUTPUT/$MODE" --execute
    run benchmark/gigachat4/kindex_review.py --campaign "$OUTPUT/$MODE/campaign.json" \
      --output "$OUTPUT/$MODE/accepted.json"
    for arm in "${arms[@]}"; do
      run benchmark/gigachat4/kindex_diagnostics.py \
        --profile-dir "$OUTPUT/$MODE/diagnostics/$arm/profile" \
        --dependency-spans \
        --output "$OUTPUT/$MODE/$arm-attribution.json"
    done
    ;;
  capacity)
    run benchmark/gigachat4/kindex_capacity.py calibrate "${workload[@]}" \
      --xm-capacity --output-dir "$OUTPUT/calibration" --execute
    run benchmark/gigachat4/kindex_capacity.py plan \
      --calibration "$OUTPUT/calibration/campaign.json" \
      --output-dir "$OUTPUT/capacity" --named-budget-bytes 3221225472 --execute
    run benchmark/gigachat4/kindex_capacity.py review --campaign "$OUTPUT/capacity/campaign.json" \
      --output "$OUTPUT/capacity/accepted.json"
    ;;
  report)
    run benchmark/gigachat4/kindex_report.py --campaign "$OUTPUT/b4/campaign.json" \
      --capacity-review "$OUTPUT/capacity/accepted.json" --output-dir "$OUTPUT/report"
    ;;
  *) exit 2 ;;
esac
