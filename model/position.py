"""Position interpolation for training and exported inference models."""

from __future__ import annotations

import math

import torch
from torch import nn


class InterpolatedRotaryEmbedding(nn.Module):
    def __init__(self, inv_freq, factor=1.0):
        super().__init__()
        self.register_buffer("inv_freq", inv_freq.detach().float().clone(), persistent=False)
        self.set_factor(factor)

    def set_factor(self, factor):
        if not math.isfinite(float(factor)) or factor < 1:
            raise ValueError("PI factor must be finite and >= 1")
        self.factor = float(factor)

    def forward(self, inputs):
        positions = torch.arange(inputs.shape[-2], device=inputs.device, dtype=torch.float32)
        if self.factor != 1:
            positions = positions / self.factor
        angles = torch.outer(positions, self.inv_freq.float())
        cosine = angles.cos().to(inputs.dtype)[None, None]
        sine = angles.sin().to(inputs.dtype)[None, None]
        even, odd = inputs[..., 0::2], inputs[..., 1::2]
        return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), -1).flatten(-2)


def set_position_scale(model, factor):
    """Change no parameters, RNG, state-dict keys, attention masks, or sink rules."""
    for layer in model.layers:
        rope = layer.attention.rope
        if not isinstance(rope, InterpolatedRotaryEmbedding):
            rope = InterpolatedRotaryEmbedding(rope.inv_freq, factor)
            layer.attention.rope = rope
        else:
            rope.set_factor(factor)

