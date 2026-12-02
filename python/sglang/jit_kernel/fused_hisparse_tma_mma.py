"""Opt-in SM90 BF16 MMA retrieval-attention over mapped CPU DDR KV."""

from __future__ import annotations

import functools
import hashlib
from pathlib import Path
from typing import Sequence

import torch

from sglang.jit_kernel.fused_hisparse_tma import (
    NUM_KV_HEADS,
    NUM_Q_HEADS,
    NUM_SPLITS,
    TILE_ROWS,
    FusedHiSparseTMAWorkspace,
)
from sglang.jit_kernel.hisparse import _xm_build_directory
from sglang.jit_kernel.utils import load_jit, make_cpp_args


@functools.cache
def _jit_mma_attention(top_k: int):
    args = make_cpp_args(top_k, NUM_SPLITS, TILE_ROWS)
    shared_header = Path(__file__).parent / "csrc/fused_hisparse_tma.cuh"
    dependency_hash = hashlib.sha256(shared_header.read_bytes()).hexdigest()
    return load_jit(
        "fused_hisparse_tma_mma_bf16_gqa",
        *args,
        cuda_files=["fused_hisparse_tma_mma.cuh"],
        cuda_wrappers=[
            ("mapped_source_pointer", "xm_hisparse_tma::mapped_source_pointer"),
            (
                "fused_retrieval_attention",
                f"xm_hisparse_tma_mma::fused_retrieval_attention<{args}>",
            ),
            (
                "build_resident_order",
                f"xm_hisparse_tma_mma::build_resident_order<{top_k}>",
            ),
            (
                "fused_retrieval_attention_resident_first",
                f"xm_hisparse_tma_mma::fused_retrieval_attention_resident_first<{args}>",
            ),
            (
                "fused_retrieval_attention_resident_full",
                f"xm_hisparse_tma_mma::fused_retrieval_attention_resident_full<{args}>",
            ),
        ],
        extra_cuda_cflags=["-lineinfo"],
        build_directory=_xm_build_directory(
            "fused_hisparse_tma_mma_bf16_gqa",
            "fused_hisparse_tma_mma.cuh",
            *args,
            dependency_hash,
        ),
    )


class FusedHiSparseTMAMMAWorkspace(FusedHiSparseTMAWorkspace):
    """Reuse validated owners/planning for MMA retrieval and attention.

    The parent prepares the mapped-pointer owners and plan ABI using this
    module from construction; this class never runs a scalar or
    FlashInfer fallback and never copies the selected KV before attention.
    ``resident_first`` retains the two-stage global-order control. With
    ``resident_full_attention`` it instead prioritizes resident canonical
    tile frontiers and fuses retrieval, QK, online softmax and PV without a
    global score workspace, preserving the reference FA2 numerical groups.
    The default executes the original selected-token fused traversal.
    """

    def __init__(
        self,
        *,
        device: torch.device,
        max_bs: int,
        top_k: int,
        hot_buffer_size: int,
        item_size_bytes: int,
        host_k_layers: Sequence[torch.Tensor],
        host_v_layers: Sequence[torch.Tensor],
        collect_metrics: bool = False,
        resident_first: bool = False,
        resident_full_attention: bool = False,
    ) -> None:
        if type(resident_first) is not bool:
            raise ValueError("TMA resident-first traversal must be a boolean")
        if type(resident_full_attention) is not bool:
            raise ValueError("TMA resident full attention must be a boolean")
        if resident_full_attention and not resident_first:
            raise ValueError("Resident full attention requires resident-first traversal")
        self.resident_first = resident_first
        self.resident_full_attention = resident_full_attention
        super().__init__(
            device=device,
            max_bs=max_bs,
            top_k=top_k,
            hot_buffer_size=hot_buffer_size,
            item_size_bytes=item_size_bytes,
            host_k_layers=host_k_layers,
            host_v_layers=host_v_layers,
            collect_metrics=collect_metrics,
        )
        self.resident_order = None
        self.resident_order_counts = None
        self.resident_logits = None
        self.resident_split_qk_mean = None
        self.resident_pipeline_stats = None
        if resident_first:
            self.resident_order = torch.full(
                (max_bs, top_k), -1, dtype=torch.int32, device=self.device
            )
            self.resident_order_counts = torch.zeros(
                (max_bs,), dtype=torch.int32, device=self.device
            )
            if resident_full_attention:
                self.resident_pipeline_stats = torch.empty(
                    (max_bs, NUM_KV_HEADS, NUM_SPLITS, 4),
                    dtype=torch.int32,
                    device=self.device,
                )
            else:
                self.resident_logits = torch.empty(
                    (max_bs, NUM_Q_HEADS, top_k),
                    dtype=torch.float32,
                    device=self.device,
                )
                self.resident_split_qk_mean = torch.zeros(
                    (max_bs, NUM_KV_HEADS, NUM_SPLITS),
                    dtype=torch.float32,
                    device=self.device,
                )

    def _load_module(self, top_k: int):
        return _jit_mma_attention(top_k)

    def memory_usage(self) -> dict[str, int]:
        usage = super().memory_usage()
        if self.resident_first:
            usage["resident_order_indices_bytes"] = self.resident_order.numel() * 4
            usage["resident_order_counts_bytes"] = self.resident_order_counts.numel() * 4
            if self.resident_full_attention:
                usage["resident_pipeline_stats_bytes"] = self.resident_pipeline_stats.numel() * 4
            else:
                usage["resident_logits_workspace_bytes"] = self.resident_logits.numel() * 4
                usage["resident_split_qk_mean_bytes"] = self.resident_split_qk_mean.numel() * 4
        return usage

    def _execute_attention(self, *args) -> None:
        if not self.resident_first:
            super()._execute_attention(*args)
            return
        bs = args[0].shape[0]
        if self.resident_full_attention:
            self._module.fused_retrieval_attention_resident_full(
                *args,
                self.resident_order[:bs],
                self.resident_order_counts[:bs],
                self.resident_pipeline_stats[:bs],
            )
            return
        self._module.fused_retrieval_attention_resident_first(
            *args,
            self.resident_order[:bs],
            self.resident_order_counts[:bs],
            self.resident_logits[:bs],
            self.resident_split_qk_mean[:bs],
        )
