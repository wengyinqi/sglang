"""Hopper resident-first absorbed BF16 MLA for GigaChat4 HiSparse decode."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Iterable

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


_HEADS = 32
_LATENT = 512
_ROPE = 64
_RECORD = _LATENT + _ROPE
_STATE_SIZE = _LATENT + 2
_TILE = 16
_MAX_TOP_K = 2048


@cache_once
def _jit_gigachat_mla_fused() -> Module:
    return load_jit(
        "gigachat_mla_fused",
        cuda_files=["attention/gigachat_mla_fused.cuh"],
        cuda_wrappers=[
            ("mapped_source", "sglang::gigachat_mla_fused::mapped_source"),
            ("forward", "sglang::gigachat_mla_fused::forward"),
        ],
        extra_cuda_cflags=["-O3"],
    )


def _splits(batch: int) -> int:
    return 16 if batch <= 4 else 8 if batch <= 12 else 4


def _check_kv(tensor: torch.Tensor, device: torch.device) -> bool:
    return (
        tensor.device == device
        and tensor.dtype == torch.bfloat16
        and tensor.ndim == 3
        and tensor.shape[0] > 0
        and tensor.shape[1:] == (1, _RECORD)
        and tensor.is_contiguous()
        and tensor.data_ptr() % 16 == 0
    )


class GigaChatMLAFusedWorkspace:
    """Own pinned source mappings and reusable device scratch for CUDA Graph."""

    def __init__(
        self,
        *,
        host_layers: Iterable[torch.Tensor],
        device: torch.device | str,
        max_bs: int,
        num_q_heads: int,
        top_k: int,
    ) -> None:
        dev = torch.device(device)
        if dev.type != "cuda" or torch.version.hip:
            raise ValueError("GigaChat MLA fusion requires NVIDIA CUDA")
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.get_device_capability(dev)[0] != 9:
            raise ValueError("GigaChat MLA fusion requires Hopper SM90")
        if (
            num_q_heads != _HEADS
            or not 0 < top_k <= _MAX_TOP_K
            or top_k % _TILE
            or max_bs <= 0
        ):
            raise ValueError("Invalid GigaChat MLA head count, top-k, or batch capacity")
        self.device = dev
        self.max_bs = max_bs
        self.top_k = top_k
        self.host_layers = tuple(host_layers)
        if not self.host_layers:
            raise ValueError("GigaChat MLA requires at least one pinned backing layer")
        with torch.cuda.device(dev):
            self.module = _jit_gigachat_mla_fused()
            self._host_sources = {}
            for layer in self.host_layers:
                if not _check_kv(layer, torch.device("cpu")) or not layer.is_pinned():
                    raise ValueError("GigaChat MLA requires pinned linear BF16 KV backing")
                self._host_sources[layer.data_ptr()] = (
                    self.module.mapped_source(layer),
                    layer.shape[0],
                )
            split_rows = max(b * _splits(b) for b in range(1, max_bs + 1))
            self.states = torch.empty(
                split_rows * _HEADS * _STATE_SIZE, dtype=torch.float32, device=dev
            )
            self.output = torch.empty(
                (max_bs, _HEADS, _LATENT), dtype=torch.bfloat16, device=dev
            )

    def buffers(self) -> dict[str, torch.Tensor]:
        return {"split_states": self.states, "output": self.output}

    def forward(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        device_kv: torch.Tensor,
        host_layer: torch.Tensor,
        top_k_device_locs: torch.Tensor,
        top_k_host_locs: torch.Tensor,
        cache_seqlens: torch.Tensor,
        num_real_reqs: torch.Tensor,
        sm_scale: float,
    ) -> torch.Tensor:
        batch = q_nope.shape[0]
        if not 0 < batch <= self.max_bs:
            raise ValueError("GigaChat MLA query batch exceeds the allocated workspace")
        for q, width in ((q_nope, _LATENT), (q_rope, _ROPE)):
            if (
                q.shape != (batch, _HEADS, width)
                or q.dtype != torch.bfloat16
                or q.device != self.device
                or q.stride(2) != 1
                or q.stride(1) % 2
                or q.stride(0) % 2
                or q.data_ptr() % 4
            ):
                raise ValueError("GigaChat MLA requires aligned BF16 query heads")
        if not _check_kv(device_kv, self.device):
            raise ValueError("GigaChat MLA requires linear BF16 HBM KV records")
        source = self._host_sources.get(host_layer.data_ptr())
        if source is None or not _check_kv(host_layer, torch.device("cpu")):
            raise ValueError("GigaChat MLA host source has no registered device alias")
        for plan, dtype in (
            (top_k_device_locs, torch.int32),
            (top_k_host_locs, torch.int64),
        ):
            if (
                plan.shape != (batch, self.top_k)
                or plan.dtype != dtype
                or plan.device != self.device
                or plan.stride(1) != 1
            ):
                raise ValueError("GigaChat MLA requires aligned host and hot top-k plans")
        for vector, count in ((cache_seqlens, batch), (num_real_reqs, 1)):
            if (
                vector.shape != (count,)
                or vector.dtype != torch.int32
                or vector.device != self.device
                or not vector.is_contiguous()
            ):
                raise ValueError("GigaChat MLA requires contiguous int32 lengths/count")
        if not math.isfinite(sm_scale) or sm_scale <= 0:
            raise ValueError("GigaChat MLA requires a finite positive attention scale")
        out = self.output[:batch]
        self.module.forward(
            q_nope,
            q_rope,
            device_kv,
            source[0],
            source[1],
            top_k_device_locs,
            top_k_host_locs,
            cache_seqlens,
            num_real_reqs,
            self.states,
            out,
            _splits(batch),
            sm_scale,
        )
        return out
