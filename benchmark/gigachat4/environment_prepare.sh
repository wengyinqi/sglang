#!/usr/bin/env bash
# Restore the symbol inspector and cuRAND headers beside the experiment.
set -Eeuo pipefail
TASK_ROOT=${GIGACHAT_TASK_ROOT:-/home/user/Workspace/mpu/gigachat4-hisparse-20261202-001}
IMAGE_ID=${GIGACHAT_IMAGE_ID:-sha256:11ea9dc41949973106269f086e091e94438098fa9603a97091b01284473a25cb}
PREFIX=${GIGACHAT_RUNTIME_PREFIX:-/opt/mpu/ci-stage05}
mkdir -p "$TASK_ROOT/environment"
docker run --rm --pull never --network none \
 --mount "type=bind,src=$TASK_ROOT/environment,dst=/evidence" \
 -e PREFIX="$PREFIX" --entrypoint /bin/bash "$IMAGE_ID" -c '
 set -Eeuo pipefail
 cp "$PREFIX/runtime/lib/python3.12/site-packages/triton/backends/nvidia/bin/cuobjdump" /evidence/cuobjdump
 chmod 755 /evidence/cuobjdump
 sha256sum /evidence/cuobjdump | tee /evidence/cuobjdump.sha256
 /evidence/cuobjdump --version | tee /evidence/cuobjdump-version.txt
 mkdir -p /evidence/curand_include
 cp "$PREFIX/runtime/lib/python3.12/site-packages/nvidia/cu13/include/"curand*.h /evidence/curand_include/
 sha256sum /evidence/curand_include/curand*.h | tee /evidence/curand-headers.sha256
 '
