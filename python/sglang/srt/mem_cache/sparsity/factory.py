import json
import logging
import math
from typing import Optional

import torch

from sglang.srt.mem_cache.sparsity.algorithms.base_algorithm import BaseSparseAlgorithm
from sglang.srt.mem_cache.sparsity.algorithms.deepseek_nsa import DeepSeekNSAAlgorithm
from sglang.srt.mem_cache.sparsity.algorithms.quest_algorithm import QuestAlgorithm
from sglang.srt.mem_cache.sparsity.backend.backend_adaptor import (
    FlashAttentionAdaptor,
    NSABackendAdaptor,
)
from sglang.srt.mem_cache.sparsity.core.sparse_coordinator import (
    SparseConfig,
    SparseCoordinator,
)

logger = logging.getLogger(__name__)

_global_sparse_coordinator: Optional[SparseCoordinator] = None

_ALGORITHM_REGISTRY = {
    "quest": lambda config, device, **kw: QuestAlgorithm(config, device, **kw),
    "deepseek_nsa": lambda config, device, **kw: DeepSeekNSAAlgorithm(
        config, device, **kw
    ),
}


def _create_sparse_algorithm(
    config: SparseConfig,
    device: torch.device,
    **kwargs,
) -> BaseSparseAlgorithm:
    algorithm_name = config.algorithm.lower()
    factory = _ALGORITHM_REGISTRY.get(algorithm_name)

    if factory is None:
        raise ValueError(f"Unknown sparse algorithm: {algorithm_name}")

    return factory(config, device, **kwargs)


def _create_backend_adaptor(
    backend: str,
    device: torch.device,
    sparse_algorithm: BaseSparseAlgorithm,
    req_to_token_pool,
):
    """Create backend adaptor."""
    if isinstance(sparse_algorithm, DeepSeekNSAAlgorithm):
        return NSABackendAdaptor(device, req_to_token_pool)

    if backend in ["fa3", "flashattention"]:
        return FlashAttentionAdaptor(device)

    raise ValueError(f"Unknown attention backend: {backend}")


def _parse_sparse_config(server_args) -> SparseConfig:
    """Parse hierarchical sparse config from JSON string.

    Required fields with defaults: top_k (2048), device_buffer_size (2*top_k),
    host_to_device_ratio (2).
    Optional fields (default None): algorithm, backend, min_sparse_prompt_len,
    page_size. All remaining fields go to sparse_extra_config.
    """
    extra_config_str = server_args.hisparse_config
    if extra_config_str is not None:
        try:
            extra_config = json.loads(extra_config_str)
        except json.JSONDecodeError as e:
            raise ValueError(f"Failed to parse hisparse_config: {e}") from e
    else:
        extra_config = {}

    if not isinstance(extra_config, dict):
        raise ValueError("hisparse_config must be a JSON object")

    backing_store = extra_config.pop("backing_store", "cpu")
    if backing_store not in ("cpu", "mpu"):
        raise ValueError("hisparse_config: backing_store must be 'cpu' or 'mpu'")
    mpu_keys = {
        "mpu_device_ids",
        "mpu_capacity_ratio",
        "mpu_memory_reserve_bytes",
    }
    if backing_store == "cpu" and mpu_keys.intersection(extra_config):
        raise ValueError("hisparse_config: MPU options require backing_store='mpu'")
    mpu_device_ids = extra_config.pop("mpu_device_ids", [1])
    mpu_capacity_ratio = extra_config.pop("mpu_capacity_ratio", 2.0)
    mpu_memory_reserve_bytes = extra_config.pop("mpu_memory_reserve_bytes", 1 << 30)
    if backing_store == "mpu":
        if not getattr(server_args, "enable_hisparse", False):
            raise ValueError("MPU backing storage requires --enable-hisparse")
        if (
            not isinstance(mpu_device_ids, list)
            or not 1 <= len(mpu_device_ids) <= 4
            or any(type(i) is not int or i < 0 for i in mpu_device_ids)
            or len(set(mpu_device_ids)) != len(mpu_device_ids)
        ):
            raise ValueError(
                "hisparse_config: mpu_device_ids must contain 1 to 4 unique "
                "nonnegative CUDA-visible ordinals"
            )
        if getattr(server_args, "base_gpu_id", 0) in mpu_device_ids:
            raise ValueError("MPU storage devices must differ from --base-gpu-id")
        if (
            isinstance(mpu_capacity_ratio, bool)
            or not isinstance(mpu_capacity_ratio, (int, float))
            or not math.isfinite(mpu_capacity_ratio)
            or mpu_capacity_ratio <= 0
        ):
            raise ValueError("mpu_capacity_ratio must be finite and positive")
        if type(mpu_memory_reserve_bytes) is not int or mpu_memory_reserve_bytes < 0:
            raise ValueError("mpu_memory_reserve_bytes must be a nonnegative integer")

    top_k = extra_config.pop("top_k", 2048)
    device_buffer_size = extra_config.pop("device_buffer_size", 2 * top_k)
    host_to_device_ratio = extra_config.pop("host_to_device_ratio", 2)
    if type(host_to_device_ratio) is not int or host_to_device_ratio <= 0:
        raise ValueError("host_to_device_ratio must be a positive integer")

    if device_buffer_size < top_k:
        raise ValueError(
            f"device_buffer_size ({device_buffer_size}) must be no smaller than top_k ({top_k})"
        )

    algorithm = extra_config.pop("algorithm", None)
    if backing_store == "mpu" and algorithm != "quest":
        raise ValueError("MPU backing storage requires algorithm='quest'")
    backend = extra_config.pop("backend", None)
    min_sparse_prompt_len = extra_config.pop("min_sparse_prompt_len", None)
    page_size = extra_config.pop("page_size", None)
    # Quest-specific knob; defaulted below when algorithm == "quest".
    quest_page_size = extra_config.pop("quest_page_size", None)
    xm_fused = extra_config.pop("xm_fused_retrieval_attention", False)
    xm_resident_first = extra_config.pop("xm_fused_resident_first", False)
    xm_resident_full = extra_config.pop("xm_fused_resident_full_attention", False)
    xm_offload = extra_config.pop("xm_quest_bounds_offload", False)
    xm_mode = extra_config.pop("xm_quest_prefetch_mode", "none")
    xm_transfer = extra_config.pop("xm_quest_transfer_backend", "device_graph")
    xm_protect = extra_config.pop("xm_prefetch_protect", False)
    xm_segment_bytes = extra_config.pop("xm_prefetch_segment_bytes", 1 << 20)
    xm_command_producer = extra_config.pop("xm_prefetch_command_producer", "cpu_ranges")
    if type(xm_segment_bytes) is not int or not 0 < xm_segment_bytes <= (1 << 63) - 1:
        raise ValueError("xm_prefetch_segment_bytes must be a positive integer")
    xm_budget = extra_config.pop("xm_cache_hbm_budget_bytes", None)
    if xm_budget is not None and (type(xm_budget) is not int or xm_budget <= 0):
        raise ValueError("xm_cache_hbm_budget_bytes must be a positive integer")
    for name, value in (
        ("xm_fused_retrieval_attention", xm_fused),
        ("xm_fused_resident_first", xm_resident_first),
        ("xm_fused_resident_full_attention", xm_resident_full),
        ("xm_quest_bounds_offload", xm_offload),
        ("xm_prefetch_protect", xm_protect),
    ):
        if type(value) is not bool:
            raise ValueError(f"hisparse_config: {name} must be a boolean")
    if xm_resident_first and not xm_fused:
        raise ValueError("xm_fused_resident_first requires fused retrieval attention")
    if xm_resident_full and not (xm_resident_first and xm_fused):
        raise ValueError(
            "xm_fused_resident_full_attention requires xm_fused_resident_first "
            "and fused retrieval attention"
        )
    if xm_mode not in ("none", "on_demand", "lookahead"):
        raise ValueError("xm_quest_prefetch_mode must be none, on_demand or lookahead")
    if xm_offload != (xm_mode != "none"):
        raise ValueError(
            "Quest bounds offload requires on_demand or lookahead prefetch"
        )
    if xm_transfer not in ("device_graph", "cpu_batch"):
        raise ValueError("xm_quest_transfer_backend must be device_graph or cpu_batch")
    if xm_transfer == "cpu_batch" and not xm_offload:
        raise ValueError("cpu_batch requires xm_quest_bounds_offload")
    if xm_command_producer not in ("cpu_ranges", "gpu_commands"):
        raise ValueError(
            "xm_prefetch_command_producer must be cpu_ranges or gpu_commands"
        )
    if xm_command_producer == "gpu_commands" and xm_transfer != "cpu_batch":
        raise ValueError("gpu_commands requires cpu_batch transfer")
    if xm_command_producer == "gpu_commands" and xm_segment_bytes > 0x7FFFFFFF:
        raise ValueError("gpu_commands segment bytes must fit a positive int32")
    if xm_protect and not (xm_offload and xm_mode == "lookahead"):
        raise ValueError("xm_prefetch_protect requires lookahead bounds offload")
    if xm_fused or xm_offload or xm_budget is not None:
        if algorithm != "quest" or backing_store != "cpu":
            raise ValueError(
                "XM-Sparse Qwen adaptation requires Quest with CPU backing"
            )
        if not getattr(server_args, "enable_hisparse", False):
            raise ValueError("XM-Sparse adaptation requires --enable-hisparse")
        if getattr(server_args, "tp_size", 1) != 1:
            raise ValueError(
                "XM-Sparse Qwen adaptation currently requires one compute GPU"
            )

    if algorithm == "quest":
        if quest_page_size is None:
            quest_page_size = 64
        if top_k % quest_page_size != 0:
            raise ValueError(
                f"hisparse_config: top_k ({top_k}) must be divisible by "
                f"quest_page_size ({quest_page_size}) for algorithm='quest'."
            )

    return SparseConfig(
        top_k=top_k,
        device_buffer_size=device_buffer_size,
        host_to_device_ratio=host_to_device_ratio,
        backing_store=backing_store,
        mpu_device_ids=mpu_device_ids,
        mpu_capacity_ratio=float(mpu_capacity_ratio),
        mpu_memory_reserve_bytes=mpu_memory_reserve_bytes,
        algorithm=algorithm,
        backend=backend,
        page_size=page_size,
        min_sparse_prompt_len=min_sparse_prompt_len,
        quest_page_size=quest_page_size,
        xm_fused_retrieval_attention=xm_fused,
        xm_fused_resident_first=xm_resident_first,
        xm_fused_resident_full_attention=xm_resident_full,
        xm_quest_bounds_offload=xm_offload,
        xm_quest_prefetch_mode=xm_mode,
        xm_quest_transfer_backend=xm_transfer,
        xm_prefetch_protect=xm_protect,
        xm_prefetch_segment_bytes=xm_segment_bytes,
        xm_prefetch_command_producer=xm_command_producer,
        xm_cache_hbm_budget_bytes=xm_budget,
        sparse_extra_config=extra_config,
    )


def parse_hisparse_config(server_args) -> SparseConfig:
    """Parse hisparse config from server_args, returning defaults if no config provided."""
    return _parse_sparse_config(server_args)


def create_sparse_coordinator(
    device: torch.device,
    req_to_token_pool,
    token_to_kv_pool,
    start_layer: int,
    end_layer: int,
    server_args,
    **kwargs,
) -> SparseCoordinator:
    config = _parse_sparse_config(server_args)
    algorithm = _create_sparse_algorithm(config, device, **kwargs)
    backend_adaptor = _create_backend_adaptor(
        config.backend, device, algorithm, req_to_token_pool
    )

    coordinator = SparseCoordinator(
        config=config,
        algorithm=algorithm,
        backend_adaptor=backend_adaptor,
        req_to_token_pool=req_to_token_pool,
        token_to_kv_pool=token_to_kv_pool,
        start_layer=start_layer,
        end_layer=end_layer,
        device=device,
    )
    register_sparse_coordinator(coordinator)
    return coordinator


def register_sparse_coordinator(coordinator: SparseCoordinator) -> None:
    global _global_sparse_coordinator
    _global_sparse_coordinator = coordinator


def get_sparse_coordinator() -> Optional[SparseCoordinator]:
    return _global_sparse_coordinator
