#!/usr/bin/env bash
set -Eeuo pipefail
TASK_ROOT=${GIGACHAT_TASK_ROOT:-/home/user/Workspace/mpu/gigachat4-hisparse-20261202-001}
SOURCE_ROOT=${GIGACHAT_SOURCE_ROOT:-$TASK_ROOT/source}
IMAGE_ID=${GIGACHAT_IMAGE_ID:-sha256:11ea9dc41949973106269f086e091e94438098fa9603a97091b01284473a25cb}
PREFIX=${GIGACHAT_RUNTIME_PREFIX:-/opt/mpu/ci-stage05}
CUDA_ROOT=$PREFIX/toolchain/lib/python3.12/site-packages/nvidia/cu13
docker run --rm --pull never --gpus all --network none \
 -e LD_LIBRARY_PATH=$PREFIX/runtime/lib/python3.12/site-packages/nvidia/cu13/lib:$CUDA_ROOT/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
 -e CUDA_HOME=$CUDA_ROOT -e PYTHONPATH=$PREFIX/source/python \
 -e PATH=$CUDA_ROOT/bin:$PREFIX/runtime/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
 -e CC=/usr/bin/gcc-13 -e CXX=/usr/bin/g++-13 -e NVCC_PREPEND_FLAGS=-ccbin=/usr/bin/g++-13 \
 --mount "type=bind,src=$SOURCE_ROOT,dst=$PREFIX/source,readonly" \
 --mount "type=bind,src=$TASK_ROOT/environment,dst=/evidence" \
 --mount "type=bind,src=$TASK_ROOT/environment/cuobjdump,dst=$CUDA_ROOT/bin/cuobjdump,readonly" \
 -w "$PREFIX/source" --entrypoint "$PREFIX/runtime/bin/python" "$IMAGE_ID" \
 -m pytest -q -p no:cacheprovider test/manual/gigachat/test_gigachat4_cpu.py \
 --basetemp=/evidence/pytest-tmp --junitxml=/evidence/linux-config-tests.xml \
 2>&1 | tee "$TASK_ROOT/environment/linux-config-tests.log"
