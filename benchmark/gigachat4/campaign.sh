#!/usr/bin/env bash
# One experiment job: wait for verified target delivery, then run the baseline.
set -Eeuo pipefail
TASK_ROOT=${GIGACHAT_TASK_ROOT:-/home/user/Workspace/mpu/gigachat4-hisparse-20261202-001}
SOURCE_ROOT=${GIGACHAT_SOURCE_ROOT:-$TASK_ROOT/source}
MODEL_ROOT=${GIGACHAT_MODEL_ROOT:-/home/user/Workspace/mpu/models/GigaChat4-37B-A4B-af4aac63}
RESULT_NAME=${GIGACHAT_CAMPAIGN_RESULT:-baseline-001}
RESULT_ROOT=$TASK_ROOT/results/$RESULT_NAME
CONTAINER_RESULT_ROOT=/results/results/$RESULT_NAME
mkdir -p "$RESULT_ROOT"
exec 9>"$TASK_ROOT/campaign.lock"
flock -n 9
cd "$SOURCE_ROOT"
CURRENT_STAGE=waiting_for_verified_weights
progress() {
  python3 - "$TASK_ROOT/campaign-status.json" "$CURRENT_STAGE" "$1" <<'PY'
import datetime, json, pathlib, sys
p = pathlib.Path(sys.argv[1])
t = p.with_suffix('.tmp')
t.write_text(json.dumps({'stage': sys.argv[2], 'status': sys.argv[3],
                        'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}, indent=2) + '\n')
t.replace(p)
PY
}
trap 'rc=$?; if ((rc != 0)); then progress failed; fi' EXIT
progress running
successful_json() {
  python3 - "$1" <<'PY'
import json, pathlib, sys
try:
    report = json.loads(pathlib.Path(sys.argv[1]).read_text())
except (OSError, ValueError):
    sys.exit(1)
sys.exit(0 if report.get('status') == 'success' else 1)
PY
}
while [[ ! -f "$MODEL_ROOT/checkpoint-verified.ready" ]]; do
  sleep 15
done
CURRENT_STAGE=waiting_for_idle_gpu
progress running
while [[ "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" =~ [0-9] ]]; do
  sleep 15
done
CURRENT_STAGE=verify_target
progress running
bash benchmark/gigachat4/run_h800.sh benchmark/gigachat4/verify_checkpoint.py \
  /models/gigachat4 --output "$CONTAINER_RESULT_ROOT/checkpoint-verified.json"
CURRENT_STAGE=full_model_snapshot
progress running
if [[ -f "$RESULT_ROOT/model-snapshot.json" ]]; then
  bash benchmark/gigachat4/run_h800.sh benchmark/mpu_stages/model_snapshot.py verify \
    --stage benchmark/gigachat4/stage.json --model /models/gigachat4 \
    --manifest "$CONTAINER_RESULT_ROOT/model-snapshot.json" \
    --reference benchmark/gigachat4/model-reference.json --require-full-checksum \
    --output "$CONTAINER_RESULT_ROOT/model-snapshot-validation.json" > "$RESULT_ROOT/model-snapshot.log"
else
  bash benchmark/gigachat4/run_h800.sh benchmark/mpu_stages/model_snapshot.py create \
    --stage benchmark/gigachat4/stage.json --model /models/gigachat4 \
    --reference benchmark/gigachat4/model-reference.json --full-checksum \
    --output "$CONTAINER_RESULT_ROOT/model-snapshot.json" > "$RESULT_ROOT/model-snapshot.log"
fi
CURRENT_STAGE=native_hbm_smoke
progress running
if ! successful_json "$RESULT_ROOT/native-smoke/native-smoke.json"; then
  bash benchmark/gigachat4/run_h800.sh benchmark/gigachat4/native_smoke.py \
    --stage benchmark/gigachat4/stage.json --model /models/gigachat4 \
    --input-lens 8192 --output-len 32 --concurrencies 1 --max-total-tokens 16384 \
    --disable-cuda-graph --execute --output-dir "$CONTAINER_RESULT_ROOT/native-smoke"
fi
CURRENT_STAGE=storage_correctness_and_lifecycle
progress running
CORRECTNESS_ROOT=$RESULT_ROOT/correctness
if [[ -f "$RESULT_ROOT/correctness-result.path" ]]; then
  CORRECTNESS_ROOT=$(cat "$RESULT_ROOT/correctness-result.path")
fi
if ! successful_json "$CORRECTNESS_ROOT/manifest.json"; then
  if [[ -e "$CORRECTNESS_ROOT" ]]; then
    CORRECTNESS_ROOT=$RESULT_ROOT/correctness-retry-$(date -u +%Y%m%dT%H%M%SZ)
  fi
  printf '%s\n' "$CORRECTNESS_ROOT" > "$RESULT_ROOT/correctness-result.path"
  bash benchmark/gigachat4/run_h800.sh benchmark/gigachat4/correctness.py \
    --stage benchmark/gigachat4/stage.json --model /models/gigachat4 \
    --include-hbm --lifecycle --execute --output-dir "/results/${CORRECTNESS_ROOT#"$TASK_ROOT"/}"
fi
CURRENT_STAGE=freeze_real_workload
progress running
if [[ ! -f "$TASK_ROOT/workload/workload.json" ]]; then
  bash benchmark/gigachat4/run_h800.sh benchmark/gigachat4/freeze_workload.py \
    --source-json /data/source/data.json \
    --source-sha256 15d61c22d92c96900b3c4948b6aeea218d3214b676a65df48e7b8555604c7fe2 \
    --source-repo zai-org/LongBench-v2 --source-revision 2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9 \
    --source-license apache-2.0 --tokenizer /models/gigachat4 \
    --input-lens 8192 32768 --num-prompts 8 --seed 1729 --output-dir /results/workload
fi
bash benchmark/gigachat4/run_h800.sh benchmark/gigachat4/verify_workload.py \
  /results/workload/workload.json --model /models/gigachat4
CURRENT_STAGE=real_workload_correctness
progress running
REAL_CORRECTNESS_ROOT=$RESULT_ROOT/real-workload-correctness
if [[ -f "$RESULT_ROOT/real-workload-correctness-result.path" ]]; then
  REAL_CORRECTNESS_ROOT=$(cat "$RESULT_ROOT/real-workload-correctness-result.path")
fi
if ! successful_json "$REAL_CORRECTNESS_ROOT/manifest.json" || \
  ! bash benchmark/gigachat4/run_h800.sh benchmark/gigachat4/real_workload_correctness.py \
    --validate-results "/results/${REAL_CORRECTNESS_ROOT#"$TASK_ROOT"/}/manifest.json" \
    --stage benchmark/gigachat4/stage.json --model /models/gigachat4 \
    --model-manifest "$CONTAINER_RESULT_ROOT/model-snapshot.json" \
    --include-hbm --workload /results/workload/workload.json \
    --input-lens 8192 32768 --concurrencies 1 2 --num-prompts 8 --repeats 3 \
    --output-len 32 > "$RESULT_ROOT/real-workload-correctness-reuse-validation.log" 2>&1; then
  if [[ -e "$REAL_CORRECTNESS_ROOT" ]]; then
    REAL_CORRECTNESS_ROOT=$RESULT_ROOT/real-workload-correctness-retry-$(date -u +%Y%m%dT%H%M%SZ)
  fi
  printf '%s\n' "$REAL_CORRECTNESS_ROOT" > "$RESULT_ROOT/real-workload-correctness-result.path"
  bash benchmark/gigachat4/run_h800.sh benchmark/gigachat4/real_workload_correctness.py \
    --stage benchmark/gigachat4/stage.json --model /models/gigachat4 \
    --model-manifest "$CONTAINER_RESULT_ROOT/model-snapshot.json" \
    --include-hbm --workload /results/workload/workload.json \
    --input-lens 8192 32768 --concurrencies 1 2 --num-prompts 8 --repeats 3 \
    --output-len 32 --execute --output-dir "/results/${REAL_CORRECTNESS_ROOT#"$TASK_ROOT"/}"
fi
CURRENT_STAGE=paired_real_workload
progress running
RESUME=()
if [[ -f "$RESULT_ROOT/performance/manifest.json" ]]; then
  RESUME=(--resume)
fi
bash benchmark/gigachat4/run_h800.sh benchmark/mpu_stages/paired_run.py "${RESUME[@]}" \
  --stage benchmark/gigachat4/stage.json --model /models/gigachat4 \
  --model-manifest "$CONTAINER_RESULT_ROOT/model-snapshot.json" \
  --include-hbm --workload /results/workload/workload.json \
  --input-lens 8192 32768 --concurrencies 1 2 --num-prompts 8 --repeats 3 \
  --execute --output-dir "$CONTAINER_RESULT_ROOT/performance"
CURRENT_STAGE=completed
progress success
