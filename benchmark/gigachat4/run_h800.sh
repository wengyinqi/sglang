#!/usr/bin/env bash
set -Eeuo pipefail
TASK_ROOT=${GIGACHAT_TASK_ROOT:-/home/user/Workspace/mpu/gigachat4-hisparse-20261202-001}
SOURCE_ROOT=${GIGACHAT_SOURCE_ROOT:-$TASK_ROOT/source}
MPU_ROOT=${GIGACHAT_MPU_ROOT:-/home/user/Workspace/mpu}
MODEL_ROOT=${GIGACHAT_MODEL_ROOT:-$MPU_ROOT/models/GigaChat4-37B-A4B-af4aac63}
IMAGE_ID=${GIGACHAT_IMAGE_ID:-sha256:11ea9dc41949973106269f086e091e94438098fa9603a97091b01284473a25cb}
RUNTIME_PREFIX=${GIGACHAT_RUNTIME_PREFIX:-/opt/mpu/ci-stage05}
CUDA_ROOT=$RUNTIME_PREFIX/toolchain/lib/python3.12/site-packages/nvidia/cu13
mkdir -p "$TASK_ROOT/results" "$TASK_ROOT/cache/torch_extensions" "$TASK_ROOT/cache/triton" "$TASK_ROOT/cache/jit" "$TASK_ROOT/cache/flashinfer-stage05"
test -d "$SOURCE_ROOT/python/sglang"
test -f "$MODEL_ROOT/config.json"
if [[ ! -f "$TASK_ROOT/environment/curand_include/curand.h" ]]; then
  bash "$SOURCE_ROOT/benchmark/gigachat4/environment_prepare.sh"
fi
test -x "$TASK_ROOT/environment/cuobjdump"
profile_args=()
if [[ -n ${GIGACHAT_NSYS_DIR:-} ]]; then
  test -L "$GIGACHAT_NSYS_DIR/bin/nsys"
  test -x "$GIGACHAT_NSYS_DIR/bin/nsys"
  profile_args+=(--mount "type=bind,src=$GIGACHAT_NSYS_DIR,dst=/opt/giga-nsys,readonly")
  profile_args+=(-e PATH=/opt/giga-nsys/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin)
fi
docker run --rm --pull never --gpus all --network host --ipc=host \
  "${profile_args[@]}" \
  --cpuset-cpus 0-31,64-95 --cpuset-mems 0 \
  --ulimit memlock=-1 --ulimit stack=67108864 \
  -e NVIDIA_DRIVER_CAPABILITIES=compute,utility \
  -e "LD_LIBRARY_PATH=$RUNTIME_PREFIX/runtime/lib/python3.12/site-packages/nvidia/cu13/lib:$CUDA_ROOT/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64" \
  -e CUDA_MODULE_LOADING=EAGER -e CUDA_VISIBLE_DEVICES=0 \
  -e CC=/usr/bin/gcc-13 -e CXX=/usr/bin/g++-13 \
  -e NVCC_PREPEND_FLAGS=-ccbin=/usr/bin/g++-13 \
  -e "CUDA_HOME=$CUDA_ROOT" \
  -e "SGLANG_XM_NVCC=$CUDA_ROOT/bin/nvcc" \
  -e SGLANG_XM_NATIVE_CACHE=/results/cache/xm-native \
  -e CPATH=/results/environment/curand_include \
  -e MAX_JOBS=8 -e TORCH_EXTENSIONS_DIR=/results/cache/torch_extensions \
  -e TRITON_CACHE_DIR=/root/.cache/triton -e SGLANG_JIT_CACHE_DIR=/results/cache/jit \
  -e FLASHINFER_WORKSPACE_BASE=/root \
  -e DG_JIT_CACHE_DIR=/results/cache/deepgemm \
  -e SGLANG_DG_CACHE_DIR=/results/cache/deepgemm \
  -e SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD=0 \
  -e SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC=1 \
  -e SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK=small \
  -e SGLANG_ENABLE_DETERMINISTIC_INFERENCE=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=backend:native,expandable_segments:False \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 \
  -e "PYTHONPATH=$RUNTIME_PREFIX/source/python" \
  --mount "type=bind,src=$SOURCE_ROOT,dst=$RUNTIME_PREFIX/source,readonly" \
  --mount "type=bind,src=$MODEL_ROOT,dst=/models/gigachat4,readonly" \
  --mount "type=bind,src=$MPU_ROOT/data/longbench-qwen-20261119/source,dst=/data/source,readonly" \
  --mount "type=bind,src=$TASK_ROOT,dst=/results" \
  --mount "type=bind,src=$TASK_ROOT/cache/flashinfer-stage05,dst=/root/.cache/flashinfer" \
  --mount "type=bind,src=$TASK_ROOT/cache/triton,dst=/root/.cache/triton" \
  --mount "type=bind,src=$TASK_ROOT/environment/cuobjdump,dst=$CUDA_ROOT/bin/cuobjdump,readonly" \
  -w "$RUNTIME_PREFIX/source" --entrypoint "$RUNTIME_PREFIX/runtime/bin/python" \
  "$IMAGE_ID" "$@"
