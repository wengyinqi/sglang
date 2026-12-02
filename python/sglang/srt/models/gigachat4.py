"""GigaChat 4 target model using the upstream GDN and trained DSA path.

Backported from sgl-project/sglang #50613 (7f00b8e55b). The baseline uses
colocated single-rank serving without MTP or DFlash.
"""

from __future__ import annotations

import torch

from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.models.gigachat35 import (
    GigaChat35DecoderLayer,
    GigaChat35ForCausalLM,
    GigaChat35Model,
)
from sglang.srt.utils import BumpAllocator


class GigaChat4DecoderLayer(GigaChat35DecoderLayer):
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: BumpAllocator,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = self.attn_boundary.prepare(hidden_states, forward_batch)
        if self.use_linear_attn:
            hidden_states = self.self_attn(
                hidden_states=hidden_states,
                forward_batch=forward_batch,
            )
        else:
            hidden_states = self.self_attn(
                positions=positions,
                hidden_states=hidden_states,
                forward_batch=forward_batch,
                zero_allocator=zero_allocator,
                input_on_attn_tp_slices=self.attn_boundary.input_on_attn_tp_slices,
            )
            # The trained DSA path returns its selection alongside the output.
            if isinstance(hidden_states, tuple):
                hidden_states = hidden_states[0]
        get_attn_tp_context().clear_attn_inputs()

        hidden_states = self.attn_boundary.finish(hidden_states, forward_batch)
        hidden_states = self.ffn_boundary.prepare(hidden_states, forward_batch)
        with self.ffn_boundary.exit(forward_batch) as ffn_exit:
            hidden_states = self.mlp(hidden_states, forward_batch)
        return ffn_exit.finish(hidden_states)


class GigaChat4Model(GigaChat35Model):
    decoder_layer_cls = GigaChat4DecoderLayer


class GigaChat4ForCausalLM(GigaChat35ForCausalLM):
    model_cls = GigaChat4Model

    def get_input_embeddings(self):
        return self.model.embed_tokens


EntryClass = [GigaChat4ForCausalLM]
