#!/usr/bin/env bash
set -Eeuo pipefail
TASK_ROOT=${GIGACHAT_TASK_ROOT:-/home/user/Workspace/mpu/gigachat4-hisparse-20261202-001}
export GIGACHAT_IMAGE_ID=sha256:11ea9dc41949973106269f086e091e94438098fa9603a97091b01284473a25cb
export GIGACHAT_RUNTIME_PREFIX=/opt/mpu/ci-stage05
ENV_ROOT=$TASK_ROOT/environment
bash "$ENV_ROOT/environment_prepare.sh"
GIGACHAT_PROBE_RESULT=stage05-image-inventory.json bash "$ENV_ROOT/environment_probe.sh"
GIGACHAT_PROBE_RESULT=stage05-fa3-geometry-probe.json bash "$ENV_ROOT/environment_kernel_probe.sh"
GIGACHAT_PROBE_RESULT=stage05-deepgemm-indexer-probe.json bash "$ENV_ROOT/environment_deepgemm_probe.sh"
GIGACHAT_PROBE_RESULT=stage05-gdn-geometry-probe.json bash "$ENV_ROOT/environment_gdn_probe.sh"
GIGACHAT_PROBE_SCRIPT=/evidence/environment_model_import_probe.py \
 GIGACHAT_PROBE_RESULT=stage05-model-import-probe.json bash "$ENV_ROOT/environment_gdn_probe.sh"
bash "$ENV_ROOT/environment_source_probe.sh"
echo "DSA_STAGE05_ENVIRONMENT_VALIDATED"
