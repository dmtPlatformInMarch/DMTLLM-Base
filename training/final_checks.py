"""Independent complex-valued PI oracle and actual attention backward check."""

from __future__ import annotations

import tempfile
from dataclasses import replace
from pathlib import Path

import torch
from mup import set_base_shapes
from torch import nn

from hparam_search.model import MuPDecoderLM
from hparam_search.mup_utils import write_base_shapes
from model.decoder import TrainingDecoderLM
from model.position import InterpolatedRotaryEmbedding, set_position_scale
from .final_config import load_plan
from .main_training import autocast, device_for


class ComplexRotaryOracle(nn.Module):
    def __init__(self, frequencies, factor):
        super().__init__()
        self.register_buffer("frequencies", frequencies.detach().float().clone(), persistent=False)
        self.factor = factor

    def forward(self, value):
        positions = torch.arange(value.shape[-2], device=value.device, dtype=torch.float32) / self.factor
        angle = positions[:, None] * self.frequencies[None]
        pairs = torch.view_as_complex(value.float().reshape(*value.shape[:-1], -1, 2).contiguous())
        phase = torch.polar(torch.ones_like(angle), angle)
        return torch.view_as_real(pairs * phase).flatten(-2).to(value.dtype)


def check_final_model(config, *, device="cuda"):
    plan, reference, source = load_plan(config)
    device = device_for(device, reference)
    family = replace(source, vocab_size=128, n_layers=4, dropout=0.0)
    length = family.local_window + min(17, family.max_seq_len - family.local_window)
    if length <= family.local_window:
        raise ValueError("model check needs a context beyond the local-window boundary")
    factor = plan["stages"][-1]["rope"]["position_scale"]
    shape = family.shape(family.base_width, output_mult=reference.output_mult)
    torch.manual_seed(config.seed)
    with tempfile.TemporaryDirectory() as temporary:
        base = write_base_shapes(family, Path(temporary) / "base.bsh")
        expected = set_base_shapes(MuPDecoderLM(shape), str(base)).to(device)
        with torch.no_grad():
            for layer in expected.layers:
                layer.attention.q_proj.weight.normal_(std=0.02)
                layer.attention.sink_logit.uniform_(-1, 1)
        actual = set_base_shapes(TrainingDecoderLM(shape, attention_backend=reference.attention_backend,
                                 activation_checkpointing=True, loss_chunk_tokens=32), str(base), rescale_params=False).to(device)
        actual.load_state_dict(expected.state_dict())
        for layer in expected.layers:
            layer.attention.rope = ComplexRotaryOracle(layer.attention.rope.inv_freq, factor)
        set_position_scale(actual, factor)
        tokens = torch.randint(0, 128, (1, length + 1), device=device)
        with autocast(reference, device):
            gold = expected(tokens[:, :-1], tokens[:, 1:])["loss"]
            observed = actual(tokens[:, :-1], tokens[:, 1:])["loss"]
        gold.backward()
        observed.backward()
        atol, rtol = (3e-3, 0.08) if reference.precision == "bf16" else (2e-5, 2e-3)
        torch.testing.assert_close(observed, gold, atol=atol, rtol=rtol)
        largest, count = 0.0, 0
        for name, parameter in expected.named_parameters():
            other = dict(actual.named_parameters())[name]
            if parameter.grad is None or other.grad is None:
                raise AssertionError(f"missing PI model gradient: {name}")
            torch.testing.assert_close(other.grad, parameter.grad, atol=atol, rtol=rtol, msg=name)
            largest = max(largest, float((other.grad - parameter.grad).abs().max()))
            count += 1
        sinks = [float(layer.attention.sink_logit.grad.abs().sum()) for layer in actual.layers]
        if not all(x > 0 for x in sinks):
            raise AssertionError("PI attention has no learned sink gradient")
        frequencies = actual.layers[0].attention.rope.inv_freq
        # Full target position range without constructing a 32K dense attention matrix.
        inputs = torch.randn(1, 1, source.max_seq_len, source.head_dim, device=device, requires_grad=True)
        oracle_inputs = inputs.detach().clone().requires_grad_()
        pi = InterpolatedRotaryEmbedding(frequencies, factor)
        oracle = ComplexRotaryOracle(frequencies, factor)
        output, target = pi(inputs), oracle(oracle_inputs)
        torch.testing.assert_close(output, target, atol=2e-6, rtol=2e-6)
        weight = torch.randn_like(output)
        (output * weight).sum().backward()
        (target * weight).sum().backward()
        torch.testing.assert_close(inputs.grad, oracle_inputs.grad, atol=2e-6, rtol=2e-6)
    return {"result": "PASS", "device": str(device), "precision": reference.precision,
            "attention_backend": reference.attention_backend, "pi_factor": factor,
            "position_range_checked": source.max_seq_len, "attention_check_length": length,
            "local_window": family.local_window, "reference_loss": float(gold.detach()),
            "training_loss": float(observed.detach()), "compared_gradients": count,
            "max_gradient_absolute_error": largest, "sink_gradient_l1": sinks,
            "scope": "Independent PI oracle over all positions and small-model fused attention boundary/backward; not a quality benchmark."}
