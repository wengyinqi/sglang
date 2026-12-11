from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from sglang.srt.arg_groups.overrides import (
    model_config_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.runtime_context import get_platform

if TYPE_CHECKING:
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

HISPARSE_CUDA_DSA_BACKENDS_BY_DTYPE = {
    "bfloat16": {"flashmla_sparse"},
    "fp8_e4m3": {"flashmla_kv", "flashinfer_sparse_mla"},
}
HISPARSE_ROCM_DSA_BACKENDS = {"tilelang", "triton", "aiter"}
HISPARSE_KV_CACHE_DTYPES = ("bfloat16", "fp8_e4m3")


def _hisparse_default_backend(kv_cache_dtype: str) -> str:
    if get_platform().is_hip:
        return "tilelang"
    return "flashmla_kv" if kv_cache_dtype == "fp8_e4m3" else "flashmla_sparse"


def _hisparse_allowed_backends(kv_cache_dtype: str) -> set[str]:
    if get_platform().is_hip:
        return HISPARSE_ROCM_DSA_BACKENDS
    return HISPARSE_CUDA_DSA_BACKENDS_BY_DTYPE.get(
        kv_cache_dtype, {"flashmla_sparse", "flashmla_kv", "flashinfer_sparse_mla"}
    )


# The hisparse DSA backend defaults moved to the resolution pipeline
# (arg_groups/overrides.py: _dsa_split_backend_resolution, hisparse arm).


def validate_hisparse_dsa_backend(
    server_args: ServerArgs, attr: str, label: str
) -> None:

    # Invoked after the DSA kv-cache-dtype / split-backend declarations:
    # read the resolving state through the view.
    view = resolved_view(server_args)
    backend = getattr(view, attr)
    kv_cache_dtype = view.kv_cache_dtype
    allowed_backends = _hisparse_allowed_backends(kv_cache_dtype)
    if (
        backend == "fa3"
        and kv_cache_dtype == "bfloat16"
        and not get_platform().is_hip
        and getattr(model_config_of(server_args).hf_config, "model_type", None)
        == "gigachat4"
    ):
        # GigaChat4 uses the BF16 sparse FA3 path with 576-wide MLA rows.
        allowed_backends = allowed_backends | {"fa3"}
    if backend is not None and backend not in allowed_backends:
        raise ValueError(
            f"HiSparse supports DSA {label} backend(s) {sorted(allowed_backends)} "
            f"on this platform with --kv-cache-dtype={kv_cache_dtype}, "
            f"but got --dsa-{label}-backend={backend}. "
            f"Please use one of {sorted(allowed_backends)}, or omit the option "
            "to let SGLang pick a backend for this platform."
        )


def validate_hisparse_kv_cache_dtype(server_args: ServerArgs) -> None:

    kv_cache_dtype = resolved_view(server_args).kv_cache_dtype
    if kv_cache_dtype in HISPARSE_KV_CACHE_DTYPES:
        return

    choices = " or ".join(
        f"--kv-cache-dtype={dtype}" for dtype in HISPARSE_KV_CACHE_DTYPES
    )
    raise ValueError(
        f"HiSparse requires one of {HISPARSE_KV_CACHE_DTYPES} KV cache dtypes, "
        f"but got --kv-cache-dtype={kv_cache_dtype}. Please use {choices}."
    )


def validate_hisparse_feature_combos(server_args: ServerArgs) -> None:

    cfg = resolving_view(server_args)
    # A mixed batch cannot merge the HiSparse decode batch.
    if cfg.enable_mixed_chunk:
        raise ValueError("--enable-hisparse does not support --enable-mixed-chunk yet.")


def validate_glm_hisparse_scope(cfg) -> None:
    """Scope the hybrid DSA/KDA path to colocated, non-speculative serving."""
    import json

    from sglang.srt.mem_cache.mpu_glm import glm_backing_options

    glm_backing_options(
        json.loads(cfg.hisparse_config or "{}"),
        tp_size=cfg.tp_size,
        compute_device=0,
    )
    if cfg.disaggregation_mode != "null":
        raise ValueError("GLM hybrid HiSparse currently requires NoPD serving")
    if cfg.speculative_algorithm not in (None, "NONE"):
        raise ValueError("GLM hybrid HiSparse does not support speculative decoding")
    for name in (
        "pp_size",
        "dp_size",
        "attn_cp_size",
        "dcp_size",
        "moe_dp_size",
        "nnodes",
    ):
        if getattr(cfg, name) != 1:
            raise ValueError(
                f"GLM hybrid HiSparse requires --{name.replace('_', '-')} 1"
            )
    if cfg.attn_dp_size > 1:
        if cfg.attn_dp_size != 4:
            raise ValueError("GLM MPU experiments require Attention-DP4 + EP4")
        from sglang.srt.observability.mpu_parallel import parallel_metadata

        parallel_metadata(cfg, 0)
    if cfg.enable_prefill_cp or cfg.enable_pdmux or cfg.enable_two_batch_overlap:
        raise ValueError(
            "GLM hybrid HiSparse requires a single colocated attention stream"
        )
    if cfg.kv_cache_dtype != "bfloat16":
        raise ValueError("GLM hybrid HiSparse currently requires bfloat16 KV cache")
    if cfg.enable_hierarchical_cache or cfg.enable_lmcache:
        raise ValueError(
            "GLM hybrid HiSparse owns its backing store; disable HiCache/LMCache"
        )


def validate_gigachat4_hisparse_scope(cfg, hf_config) -> None:
    """Validate the supported GigaChat4 CPU-DDR and peer-MPU experiment paths."""
    import json

    from sglang.srt.mem_cache.mpu_gigachat4 import gigachat4_backing_options

    extra = json.loads(cfg.hisparse_config or "{}")
    mode, _, _, _ = gigachat4_backing_options(
        extra,
        tp_size=cfg.tp_size,
        compute_device=cfg.base_gpu_id,
    )
    if cfg.disaggregation_mode != "null":
        raise ValueError("GigaChat4 HiSparse currently requires NoPD serving")
    if cfg.speculative_algorithm not in (None, "NONE"):
        raise ValueError("GigaChat4 HiSparse does not support speculative decoding")
    for name in (
        "pp_size",
        "dp_size",
        "attn_cp_size",
        "attn_dp_size",
        "dcp_size",
        "moe_dp_size",
        "ep_size",
        "nnodes",
    ):
        if getattr(cfg, name) != 1:
            raise ValueError(
                f"GigaChat4 HiSparse requires --{name.replace('_', '-')} 1"
            )
    if cfg.enable_prefill_cp or cfg.enable_pdmux or cfg.enable_two_batch_overlap:
        raise ValueError(
            "GigaChat4 HiSparse requires a single colocated attention stream"
        )
    if cfg.kv_cache_dtype != "bfloat16":
        raise ValueError("GigaChat4 HiSparse currently requires bfloat16 KV cache")
    if cfg.enable_hierarchical_cache or cfg.enable_lmcache:
        raise ValueError(
            "GigaChat4 HiSparse owns its backing store; disable HiCache/LMCache"
        )
    if mode == "mpu":
        if cfg.page_size != 64:
            raise ValueError("GigaChat4 MPU currently requires --page-size 64")
        full_attention_layers = getattr(hf_config, "full_attention_layer_ids", None)
        if full_attention_layers is None:
            raise ValueError(
                "GigaChat4 MPU requires full_attention_layer_ids in the model config"
            )
        kv_dim = getattr(hf_config, "kv_lora_rank", None)
        rope_dim = getattr(hf_config, "qk_rope_head_dim", None)
        if (
            len(full_attention_layers) != 8
            or kv_dim is None
            or rope_dim is None
            or kv_dim + rope_dim != 576
            or getattr(hf_config, "index_kpool", 1) != 1
        ):
            raise ValueError(
                "GigaChat4 MPU requires 8 DSA layers, BF16 576-wide MLA rows, "
                "and index_kpool=1"
            )


def validate_hisparse(server_args: ServerArgs) -> None:
    """Validate --enable-hisparse constraints (model class, radix cache, DSA backend)."""

    cfg = resolving_view(server_args)
    if not cfg.enable_hisparse:
        return

    from sglang.srt.configs.model_config import (
        is_deepseek_dsa,
        is_deepseek_v4,
        is_minimax_sparse,
    )

    hf_config = model_config_of(server_args).hf_config
    model_type = getattr(hf_config, "model_type", None)
    if model_type == "gigachat4":
        validate_gigachat4_hisparse_scope(cfg, hf_config)
    elif model_type == "glm5_next":
        validate_glm_hisparse_scope(cfg)
    is_v4_hisparse = is_deepseek_v4(hf_config)
    is_m3_hisparse = is_minimax_sparse(hf_config)
    is_hip = get_platform().is_hip
    assert is_deepseek_dsa(hf_config) or is_v4_hisparse or is_m3_hisparse, (
        "--enable-hisparse is only supported for DSA (DeepSeek Sparse Attention) "
        "models (e.g., DeepSeek V3.2, GLM-5), DeepSeek V4, and MiniMax M3 now. "
    )

    assert cfg.disable_radix_cache, (
        "Hierarchical sparse attention currently requires --disable-radix-cache."
    )
    validate_hisparse_feature_combos(server_args)

    enable_spec = (
        cfg.speculative_algorithm is not None
        and cfg.speculative_algorithm.upper() != "NONE"
    )
    if enable_spec and (cfg.speculative_eagle_topk or 1) != 1:
        raise ValueError(
            "The minimal HiSparse spec integration supports linear speculation "
            "only; use --speculative-eagle-topk 1."
        )
    if enable_spec and cfg.speculative_adaptive:
        raise ValueError(
            "HiSparse speculative decoding uses statically sized swap state; "
            "--speculative-adaptive is not supported."
        )

    # DSv4 hisparse handles its own dtype/backend pairing elsewhere; the dtype-
    # aware checks below only apply to the DSA hisparse path.
    if is_hip and is_v4_hisparse:
        # TEMPORARY GUARD: DSv4 HiSparse is not supported on the unified-KV path.
        # In unified-KV mode c4_kv_pool is None, so DeepSeekV4HiSparseTokenToKVPoolAllocator
        # cannot attach and pool init dies with a cryptic AssertionError. Fail fast
        # at startup with a clear message instead. Remove once unified-KV HiSparse lands.
        from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
            is_unified_kv_triton,
        )

        if is_unified_kv_triton():
            raise ValueError(
                "--enable-hisparse is not supported with the unified-KV path on ROCm"
                "(SGLANG_HACK_FLASHMLA_BACKEND=unified_kv_triton) for DeepSeek-V4: "
                "HiSparse currently requires the separate packed KV layout. "
                "Either set SGLANG_HACK_FLASHMLA_BACKEND=triton, or run without "
                "--enable-hisparse."
            )
        return

    # MiniMax M3 uses its own Triton sparse kernels.
    if is_m3_hisparse:
        return

    if resolved_view(server_args).kv_cache_dtype not in (
        "bfloat16",
        "auto",
        "fp8_e4m3",
    ):
        validate_hisparse_kv_cache_dtype(server_args)

    for attr, label in [
        ("dsa_prefill_backend", "prefill"),
        ("dsa_decode_backend", "decode"),
    ]:
        validate_hisparse_dsa_backend(server_args, attr, label)
