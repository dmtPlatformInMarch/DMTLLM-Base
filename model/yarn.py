"""Static YaRN for staged context extension; no learned or persistent state.

See training/YARN_CONTINUATION.md for the temperature convention with sinks.
The existing factor-one PI path remains the exact 4K implementation.
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .position import InterpolatedRotaryEmbedding, set_position_scale


def yarn_parameters(*, dim, theta, original_context_length, factor, beta_fast=32.0, beta_slow=1.0):
    values = (theta, factor, beta_fast, beta_slow)
    if (type(dim) is not int or dim <= 0 or dim % 2
            or type(original_context_length) is not int or original_context_length <= 0
            or not all(math.isfinite(float(v)) for v in values)
            or theta <= 1 or factor < 1 or not beta_fast > beta_slow > 0):
        raise ValueError("invalid YaRN dimensions, context, theta, factor or beta range")
    def boundary(rotations):
        return dim * math.log(original_context_length / (2 * math.pi * rotations)) / (2 * math.log(theta))
    low, high = max(0, math.floor(boundary(beta_fast))), min(dim - 1, math.ceil(boundary(beta_slow)))
    # Tiny test contexts can put the whole band below index zero.
    high = max(low + 0.001, high)
    indices = torch.arange(dim // 2, dtype=torch.float32)
    ramp = ((indices - low) / (high - low)).clamp(0, 1)
    # Match the original model's construction in the unmodified frequency band.
    base = theta ** -(torch.arange(0, dim, 2, dtype=torch.float32) / dim)
    if factor == 1:
        return base, 1.0
    frequencies = base * (1 - ramp) + (base / factor) * ramp
    return frequencies, 1.0 + 0.1 * math.log(factor)


class YarnRotaryEmbedding(nn.Module):
    def __init__(self, *, dim, theta, original_context_length, factor, beta_fast=32.0, beta_slow=1.0):
        super().__init__()
        self.settings = dict(dim=dim, theta=theta, original_context_length=original_context_length,
                             factor=factor, beta_fast=beta_fast, beta_slow=beta_slow)
        frequencies, self.attention_factor = yarn_parameters(**self.settings)
        self.register_buffer("inv_freq", frequencies, persistent=False)

    def forward(self, inputs):
        positions = torch.arange(inputs.shape[-2], device=inputs.device, dtype=torch.float32)
        angles = torch.outer(positions, self.inv_freq.float())
        cosine = (angles.cos() * self.attention_factor).to(inputs.dtype)[None, None]
        sine = (angles.sin() * self.attention_factor).to(inputs.dtype)[None, None]
        even, odd = inputs[..., 0::2], inputs[..., 1::2]
        return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), -1).flatten(-2)


def set_stage_rope(model, stage):
    rope = stage["rope"]
    factor = rope["position_scale"]
    if factor == 1:
        # A model is only advanced forwards in training. Reconstructing from
        # theta also makes switching back from a profiled YaRN stage unambiguous.
        for layer in model.layers:
            if isinstance(layer.attention.rope, YarnRotaryEmbedding):
                settings = layer.attention.rope.settings
                base = settings["theta"] ** -(torch.arange(
                    0, settings["dim"], 2, dtype=torch.float32,
                    device=layer.attention.rope.inv_freq.device) / settings["dim"])
                layer.attention.rope = InterpolatedRotaryEmbedding(base, 1.0)
        set_position_scale(model, 1.0)
        return
    if (rope.get("type") != "yarn"
            or rope.get("sink_temperature_policy") != "scale-real-qk-only"):
        raise ValueError("extension stage must select YaRN with real-QK-only sink temperature")
    settings = {"dim": model.config.head_dim, "theta": rope["theta"],
                "original_context_length": rope["original_context_length"], "factor": factor,
                "beta_fast": rope["beta_fast"], "beta_slow": rope["beta_slow"]}
    _, expected = yarn_parameters(**settings)
    if rope["attention_factor"] != expected:
        raise ValueError("YaRN attention scaling does not match the stage factor")
    for layer in model.layers:
        current = layer.attention.rope
        if not isinstance(current, YarnRotaryEmbedding) or current.settings != settings:
            layer.attention.rope = YarnRotaryEmbedding(**settings).to(current.inv_freq.device)
