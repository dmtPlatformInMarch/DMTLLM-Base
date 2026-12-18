"""μP-compatible training decoder with activation and loss recomputation."""

from __future__ import annotations

from functools import partial

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from hparam_search.config import ModelShape
from hparam_search.model import MuPDecoderLM, RMSNorm, SwiGLU
from .attention import TrainingAttention


class TrainingBlock(nn.Module):
    def __init__(
        self, config: ModelShape, *, attention_type: str,
        attention_class: type[nn.Module] = TrainingAttention,
    ) -> None:
        super().__init__()
        # Initialization order and names deliberately match DecoderBlock.
        self.attention_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.attention = attention_class(config, attention_type=attention_type)
        self.ffn_norm = RMSNorm(config.d_model, config.rms_norm_eps)
        self.feed_forward = SwiGLU(config)

    def forward(self, hidden: Tensor) -> Tensor:
        hidden = hidden + self.attention(self.attention_norm(hidden))
        return hidden + self.feed_forward(self.ffn_norm(hidden))


class TrainingDecoderLM(MuPDecoderLM):
    def __init__(
        self, config: ModelShape, *, attention_backend: str = "flex",
        activation_checkpointing: bool = True, loss_chunk_tokens: int = 128,
    ) -> None:
        if attention_backend not in {"flex", "flex-test", "flex-lse", "flex-lse-test", "reference"}:
            raise ValueError("attention_backend must be flex, flex-lse or reference")
        if loss_chunk_tokens <= 0:
            raise ValueError("loss_chunk_tokens must be positive")
        attention_class = TrainingAttention
        if attention_backend in {"flex-lse", "flex-lse-test"}:
            from .sink_lse import LSEAttention

            attention_class = LSEAttention
        # Select the class before constructing parameters: replacing initialized
        # layers would consume extra RNG and change the baseline initialization.
        super().__init__(config, block_factory=partial(TrainingBlock, attention_class=attention_class))
        self.activation_checkpointing = activation_checkpointing
        self.loss_chunk_tokens = loss_chunk_tokens
        for layer in self.layers:
            layer.attention.backend = {
                "flex-lse": "flex", "flex-lse-test": "flex-test",
            }.get(attention_backend, attention_backend)

    def forward(self, input_ids: Tensor, labels: Tensor | None = None) -> dict[str, Tensor]:
        if input_ids.ndim != 2 or input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("input_ids must be [batch, sequence] within max_seq_len")
        hidden = self.token_embedding(input_ids) * self.config.input_mult
        for layer in self.layers:
            if self.activation_checkpointing and self.training and torch.is_grad_enabled():
                hidden = checkpoint(layer, hidden, use_reentrant=False)
            else:
                hidden = layer(hidden)
        hidden = self.final_norm(hidden)
        if labels is None:
            return {"logits": self.readout(hidden)}
        if labels.shape != input_ids.shape:
            raise ValueError("labels must have the same shape as input_ids")
        flat_hidden = hidden.reshape(-1, self.config.d_model)
        flat_labels = labels.reshape(-1)

        def chunk_loss(states: Tensor, targets: Tensor) -> Tensor:
            # FP32 CE and recomputation bound retained vocabulary activations to
            # one chunk, instead of batch * sequence * 128K logits.
            return F.cross_entropy(
                self.readout(states).float(), targets, reduction="sum", ignore_index=-100,
            )

        losses = []
        for start in range(0, flat_labels.numel(), self.loss_chunk_tokens):
            states = flat_hidden[start:start + self.loss_chunk_tokens]
            targets = flat_labels[start:start + self.loss_chunk_tokens]
            if torch.is_grad_enabled():
                losses.append(checkpoint(chunk_loss, states, targets, use_reentrant=False))
            else:
                losses.append(chunk_loss(states, targets))
        count = flat_labels.ne(-100).sum().clamp_min(1)
        return {"loss": torch.stack(losses).sum() / count}
