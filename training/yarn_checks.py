"""Independent frequency/complex-rotation oracle and fused attention gradients."""

from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path
import tempfile

import torch
from torch import nn
from mup import set_base_shapes

from hparam_search.model import MuPDecoderLM
from hparam_search.mup_utils import write_base_shapes
from model.decoder import TrainingDecoderLM
from model.yarn import YarnRotaryEmbedding, set_stage_rope
from .main_training import autocast, device_for
from .yarn_config import load_plan


def oracle_frequencies(dim, theta, original, factor, fast, slow):
    """Scalar formula evaluated independently from the vectorized implementation."""
    a = max(0, math.floor(dim * math.log(original / (2 * math.pi * fast)) / (2 * math.log(theta))))
    b = min(dim - 1, math.ceil(dim * math.log(original / (2 * math.pi * slow)) / (2 * math.log(theta))))
    b = max(a + .001, b)
    return torch.tensor([theta ** (-2 * i / dim) *
                         (1 - min(1, max(0, (i - a) / (b - a))) * (1 - 1 / factor))
                         for i in range(dim // 2)], dtype=torch.float32)


class YarnOracle(nn.Module):
    def __init__(self, frequencies, magnitude):
        super().__init__()
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.magnitude = magnitude

    def forward(self, value):
        positions = torch.arange(value.shape[-2], device=value.device, dtype=torch.float32)
        angles = positions[:, None] * self.frequencies[None]
        pairs = torch.view_as_complex(value.float().reshape(*value.shape[:-1], -1, 2).contiguous())
        phase = torch.polar(torch.full_like(angles, self.magnitude), angles)
        return torch.view_as_real(pairs * phase).flatten(-2).to(value.dtype)


def check_yarn_model(config, *, device="cuda"):
    plan, reference, source = load_plan(config)
    selected = device_for(device, reference)
    family = replace(source, vocab_size=128, n_layers=4, dropout=0.0)
    length = min(source.max_seq_len, source.local_window + 17)
    shape = family.shape(family.base_width, output_mult=reference.output_mult)
    results = []
    torch.manual_seed(config.seed)
    with tempfile.TemporaryDirectory() as temporary:
        base = write_base_shapes(family, Path(temporary) / "base.bsh")
        expected = set_base_shapes(MuPDecoderLM(shape), str(base)).to(selected)
        with torch.no_grad():
            for layer in expected.layers:
                layer.attention.q_proj.weight.normal_(std=.02)
                layer.attention.sink_logit.uniform_(-1, 1)
        actual = set_base_shapes(TrainingDecoderLM(shape, attention_backend=reference.attention_backend,
                                 activation_checkpointing=True, loss_chunk_tokens=32), str(base),
                                 rescale_params=False).to(selected)
        actual.load_state_dict(expected.state_dict())
        tokens = torch.randint(0, 128, (1, length + 1), device=selected)
        for stage in plan["stages"][1:]:
            rope = stage["rope"]
            frequencies = oracle_frequencies(source.head_dim, source.rope_theta, rope["original_context_length"],
                                             rope["position_scale"], rope["beta_fast"], rope["beta_slow"]).to(selected)
            for layer in expected.layers:
                layer.attention.rope = YarnOracle(frequencies, rope["attention_factor"])
            set_stage_rope(actual, stage)
            torch.testing.assert_close(actual.layers[0].attention.rope.inv_freq, frequencies, atol=2e-7, rtol=2e-6)
            expected.zero_grad(set_to_none=True)
            actual.zero_grad(set_to_none=True)
            with autocast(reference, selected):
                gold = expected(tokens[:, :-1], tokens[:, 1:])["loss"]
                observed = actual(tokens[:, :-1], tokens[:, 1:])["loss"]
            gold.backward()
            observed.backward()
            atol, rtol = (3e-3, .08) if reference.precision == "bf16" else (2e-5, 2e-3)
            torch.testing.assert_close(observed, gold, atol=atol, rtol=rtol)
            largest = 0.0
            for name, parameter in expected.named_parameters():
                other = dict(actual.named_parameters())[name]
                if parameter.grad is None or other.grad is None:
                    raise AssertionError(f"missing YaRN gradient: {name}")
                torch.testing.assert_close(other.grad, parameter.grad, atol=atol, rtol=rtol, msg=name)
                largest = max(largest, float((other.grad - parameter.grad).abs().max()))
            sinks = [float(layer.attention.sink_logit.grad.abs().sum()) for layer in actual.layers]
            if not all(v > 0 for v in sinks):
                raise AssertionError("YaRN sink gradients must remain nonzero")
            # Full position range without a quadratic 32K attention allocation.
            inputs = torch.randn(1, 1, stage["sequence_length"], source.head_dim, device=selected, requires_grad=True)
            other_inputs = inputs.detach().clone().requires_grad_()
            output = actual.layers[0].attention.rope(inputs)
            # Use the production FP32 frequencies for the rotation-only oracle:
            # independent frequencies above are checked before phase expansion.
            target = YarnOracle(actual.layers[0].attention.rope.inv_freq, rope["attention_factor"])(other_inputs)
            torch.testing.assert_close(output, target, atol=3e-6, rtol=3e-6)
            weight = torch.randn_like(inputs)
            (output * weight).sum().backward()
            (target * weight).sum().backward()
            torch.testing.assert_close(inputs.grad, other_inputs.grad, atol=3e-6, rtol=3e-6)
            results.append({"stage": stage["name"], "factor": rope["position_scale"],
                            "attention_factor": rope["attention_factor"], "position_range": stage["sequence_length"],
                            "reference_loss": float(gold.detach()), "training_loss": float(observed.detach()),
                            "max_gradient_absolute_error": largest, "sink_gradient_l1": sinks})
    return {"result": "PASS", "device": str(selected), "precision": reference.precision,
            "attention_backend": reference.attention_backend, "attention_check_length": length, "stages": results,
            "scope": "Independent frequencies, complex rotation, sink-aware attention loss/backward; not a quality benchmark."}
