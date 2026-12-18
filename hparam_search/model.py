"""Reference decoder-only Transformer used to validate μP scaling.

This implementation intentionally favors clarity over throughput. The local
attention and attention-sink paths build explicit attention matrices, so this
module is appropriate for coordinate checks and short proxy runs, not 32K full
pretraining. The production model must be checked against this reference.
"""

from __future__ import annotations

import math
from typing import Callable

import torch
from mup import MuReadout
from torch import Tensor, nn
from torch.nn import functional as F

from .config import ModelShape


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, inputs: Tensor) -> Tensor:
        variance = inputs.float().pow(2).mean(dim=-1, keepdim=True)
        normalized = inputs * torch.rsqrt(variance + self.eps).to(inputs.dtype)
        return normalized * self.weight.to(inputs.dtype)


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, theta: float) -> None:
        super().__init__()
        if head_dim % 2:
            raise ValueError("head_dim must be even for RoPE")
        exponent = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
        self.register_buffer("inv_freq", theta**-exponent, persistent=False)

    def forward(self, inputs: Tensor) -> Tensor:
        sequence_length = inputs.shape[-2]
        positions = torch.arange(
            sequence_length,
            device=inputs.device,
            dtype=self.inv_freq.dtype,
        )
        angles = torch.outer(positions, self.inv_freq)
        cosine = angles.cos().to(inputs.dtype)[None, None, :, :]
        sine = angles.sin().to(inputs.dtype)[None, None, :, :]
        even = inputs[..., 0::2]
        odd = inputs[..., 1::2]
        rotated = torch.stack(
            (even * cosine - odd * sine, even * sine + odd * cosine),
            dim=-1,
        )
        return rotated.flatten(-2)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelShape, *, attention_type: str) -> None:
        super().__init__()
        if attention_type not in {"local", "global"}:
            raise ValueError(f"unsupported attention type: {attention_type}")
        self.d_model = config.d_model
        self.head_dim = config.head_dim
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.kv_groups = config.query_heads_per_kv_head
        self.local_window = config.local_window
        self.attention_type = attention_type
        self.attn_mult = config.attn_mult
        self.dropout = config.dropout

        kv_width = self.n_kv_heads * self.head_dim
        self.q_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.k_proj = nn.Linear(config.d_model, kv_width, bias=False)
        self.v_proj = nn.Linear(config.d_model, kv_width, bias=False)
        self.o_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.sink_logit = nn.Parameter(torch.zeros(config.n_heads))
        self.rope = RotaryEmbedding(config.head_dim, config.rope_theta)

        if config.zero_query:
            nn.init.zeros_(self.q_proj.weight)

    def _split_heads(self, inputs: Tensor, heads: int) -> Tensor:
        batch, sequence_length, _ = inputs.shape
        return inputs.view(batch, sequence_length, heads, self.head_dim).transpose(1, 2)

    def _causal_mask(self, sequence_length: int, device: torch.device) -> Tensor:
        query_position = torch.arange(sequence_length, device=device)[:, None]
        key_position = torch.arange(sequence_length, device=device)[None, :]
        allowed = key_position <= query_position
        if self.attention_type == "local":
            allowed &= key_position > query_position - self.local_window
        return allowed

    def forward(self, hidden_states: Tensor) -> Tensor:
        batch, sequence_length, _ = hidden_states.shape
        query = self.rope(self._split_heads(self.q_proj(hidden_states), self.n_heads))
        key = self.rope(self._split_heads(self.k_proj(hidden_states), self.n_kv_heads))
        value = self._split_heads(self.v_proj(hidden_states), self.n_kv_heads)

        key = key.repeat_interleave(self.kv_groups, dim=1)
        value = value.repeat_interleave(self.kv_groups, dim=1)

        # head_dim is deliberately finite (128) across this width family. Thus
        # sqrt(attn_mult / head_dim) is constant as width grows. If head_dim is
        # ever scaled, this must become the μP 1/head_dim rule instead.
        scale = math.sqrt(self.attn_mult / self.head_dim)
        scores = torch.matmul(query, key.transpose(-2, -1)) * scale
        mask = self._causal_mask(sequence_length, hidden_states.device)
        scores = scores.masked_fill(~mask[None, None, :, :], torch.finfo(scores.dtype).min)

        sink = self.sink_logit.to(scores.dtype).view(1, self.n_heads, 1, 1)
        sink = sink.expand(batch, self.n_heads, sequence_length, 1)
        probabilities = torch.softmax(
            torch.cat((scores, sink), dim=-1),
            dim=-1,
            dtype=torch.float32,
        ).to(query.dtype)
        probabilities = probabilities[..., :-1]
        probabilities = F.dropout(probabilities, p=self.dropout, training=self.training)

        context = torch.matmul(probabilities, value)
        context = context.transpose(1, 2).contiguous().view(batch, sequence_length, self.d_model)
        return self.o_proj(context)


class SwiGLU(nn.Module):
    def __init__(self, config: ModelShape) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.up_proj = nn.Linear(config.d_model, config.d_ff, bias=False)
        self.down_proj = nn.Linear(config.d_ff, config.d_model, bias=False)
        self.dropout = config.dropout

    def forward(self, inputs: Tensor) -> Tensor:
        hidden = F.silu(self.gate_proj(inputs)) * self.up_proj(inputs)
        hidden = F.dropout(hidden, p=self.dropout, training=self.training)
        return self.down_proj(hidden)


class DecoderBlock(nn.Module):
    def __init__(self, config: ModelShape, *, attention_type: str) -> None:
        super().__init__()
        self.attention_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.attention = GroupedQueryAttention(config, attention_type=attention_type)
        self.ffn_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.feed_forward = SwiGLU(config)

    def forward(self, hidden_states: Tensor) -> Tensor:
        hidden_states = hidden_states + self.attention(self.attention_norm(hidden_states))
        return hidden_states + self.feed_forward(self.ffn_norm(hidden_states))


class OutputScaledTiedReadout(nn.Module):
    """Tied vocabulary readout with scaling isolated to the output path.

    Microsoft ``MuSharedReadout`` rescales its shared weight by
    ``sqrt(width_mult)`` when base shapes are applied. That also rescales the
    input embedding because both modules own the same parameter. A tied
    language model instead keeps the embedding initialization independent of
    width and applies the μP ``1 / width_mult`` rule only when producing
    logits, as done by the tied implementations in GPT-NeoX and nanoGPT-mup.
    """

    def __init__(self, weight: nn.Parameter, *, output_mult: float = 1.0) -> None:
        super().__init__()
        if weight.ndim != 2:
            raise ValueError("tied readout weight must be a matrix")
        if output_mult <= 0:
            raise ValueError("output_mult must be positive")
        self.weight = weight
        self.output_mult = float(output_mult)

    def width_mult(self) -> float:
        if not hasattr(self.weight, "infshape"):
            raise RuntimeError(
                "tied readout weight is missing μP infshape; call "
                "set_base_shapes before the forward pass"
            )
        width_mult = float(self.weight.infshape.width_mult())
        if width_mult <= 0:
            raise RuntimeError("tied readout width multiplier must be positive")
        return width_mult

    def forward(self, hidden_states: Tensor) -> Tensor:
        output_scale = self.output_mult / self.width_mult()
        return F.linear(hidden_states * output_scale, self.weight)


class MuPDecoderLM(nn.Module):
    """Reference model with a configurable μP vocabulary readout."""

    def __init__(
        self,
        config: ModelShape,
        *,
        block_factory: Callable[..., nn.Module] = DecoderBlock,
    ) -> None:
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.d_model)
        self.layers = nn.ModuleList(
            block_factory(config, attention_type=attention_type)
            for attention_type in config.attention_pattern
        )
        self.final_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        if config.readout_mode == "tied":
            self.readout = OutputScaledTiedReadout(
                self.token_embedding.weight,
                output_mult=config.output_mult,
            )
        else:
            self.readout = MuReadout(
                config.d_model,
                config.vocab_size,
                bias=False,
                output_mult=config.output_mult,
                readout_zero_init=config.readout_zero_init,
            )

    def forward(
        self,
        input_ids: Tensor,
        labels: Tensor | None = None,
    ) -> dict[str, Tensor]:
        if input_ids.ndim != 2:
            raise ValueError("input_ids must have shape [batch, sequence]")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("input sequence exceeds max_seq_len")

        hidden_states = self.token_embedding(input_ids) * self.config.input_mult
        for layer in self.layers:
            hidden_states = layer(hidden_states)
        logits = self.readout(self.final_norm(hidden_states))

        output = {"logits": logits}
        if labels is not None:
            if labels.shape != input_ids.shape:
                raise ValueError("labels must have the same shape as input_ids")
            output["loss"] = F.cross_entropy(
                logits.reshape(-1, self.config.vocab_size),
                labels.reshape(-1),
                ignore_index=-100,
            )
        return output
