#!/usr/bin/env bash
set -Eeuo pipefail
TASK_ROOT=${GIGACHAT_TASK_ROOT:-/home/user/Workspace/mpu/gigachat4-hisparse-20261202-001}
IMAGE_ID=${GIGACHAT_IMAGE_ID:-sha256:11ea9dc41949973106269f086e091e94438098fa9603a97091b01284473a25cb}
PREFIX=${GIGACHAT_RUNTIME_PREFIX:-/opt/mpu/ci-stage05}
mkdir -p "$TASK_ROOT/environment"
docker run --rm --pull never --gpus all --network none \
 -e LD_LIBRARY_PATH=$PREFIX/runtime/lib/python3.12/site-packages/nvidia/cu13/lib:$PREFIX/toolchain/lib/python3.12/site-packages/nvidia/cu13/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
 --mount "type=bind,src=$TASK_ROOT/environment,dst=/evidence" \
 --entrypoint "$PREFIX/runtime/bin/python" "$IMAGE_ID" \
 /evidence/environment_probe.py | tee "$TASK_ROOT/environment/${GIGACHAT_PROBE_RESULT:-base-image-inventory.json}"
