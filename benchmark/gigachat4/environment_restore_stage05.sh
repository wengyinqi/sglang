#!/usr/bin/env bash
# Load the tested offline GLM runtime as an independent GigaChat image.
set -Eeuo pipefail
TASK_ROOT=${GIGACHAT_TASK_ROOT:-/home/user/Workspace/mpu/gigachat4-hisparse-20261202-001}
ARCHIVE=$TASK_ROOT/environment/dsa-stage05-image.tar.gz
EXPECTED_ARCHIVE_SHA=1a29a289a1f324da8a3a61c3574b318114e996610e3daf0e92817801487340ab
EXPECTED_IMAGE=sha256:11ea9dc41949973106269f086e091e94438098fa9603a97091b01284473a25cb
printf '%s  %s\n' "$EXPECTED_ARCHIVE_SHA" "$ARCHIVE" | sha256sum --check --status
docker load --input "$ARCHIVE" | tee "$TASK_ROOT/environment/dsa-image-load.log"
test "$(docker image inspect "$EXPECTED_IMAGE" --format '{{.Id}}')" = "$EXPECTED_IMAGE"
docker image inspect "$EXPECTED_IMAGE" > "$TASK_ROOT/environment/dsa-image-inspect.json"
printf '%s\n' "$EXPECTED_IMAGE" > "$TASK_ROOT/environment/selected-image.txt"
