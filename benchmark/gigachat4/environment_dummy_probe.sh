#!/usr/bin/env bash
# Exercise the complete GDN/DSA cache path with bounded random weights.
set -Eeuo pipefail
TASK_ROOT=${GIGACHAT_TASK_ROOT:-/home/user/Workspace/mpu/gigachat4-hisparse-20261202-001}
SOURCE_ROOT=${GIGACHAT_SOURCE_ROOT:-$TASK_ROOT/source}
RESULT_NAME=${GIGACHAT_DUMMY_RESULT:-dummy-stage05-acceptance}
cd "$SOURCE_ROOT"
bash benchmark/gigachat4/run_h800.sh benchmark/gigachat4/correctness.py \
 --stage benchmark/gigachat4/dummy_stage.json --model /models/gigachat4 \
 --output-len 256 --include-hbm --lifecycle --execute --output-dir "/results/results/$RESULT_NAME" \
 2>&1 | tee "$TASK_ROOT/environment/$RESULT_NAME.log"
python3 - "$TASK_ROOT/results/$RESULT_NAME/manifest.json" <<'PY'
import json, pathlib, sys
report = json.loads(pathlib.Path(sys.argv[1]).read_text())
assert report["status"] == "success", report
assert len(report["groups"]) == 4, report["groups"]
assert all(group["status"] == "success" for group in report["groups"])
print("GIGACHAT_DUMMY_CACHE_ACCEPTANCE_PASSED")
PY
