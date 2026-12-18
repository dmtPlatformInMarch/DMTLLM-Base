"""Numerical gate for the actual GPU attention backend, including sink grads."""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch
from mup import set_base_shapes

from hparam_search.config import WidthFamily
from hparam_search.model import MuPDecoderLM
from hparam_search.mup_utils import write_base_shapes
from model.decoder import TrainingDecoderLM


def check_model(
    *, device="cuda", sequence_length=2065, local_window=2048, precision="bf16",
    attention_backend="flex",
) -> dict:
    if sequence_length <= local_window or local_window <= 0:
        raise ValueError("check length must exceed the positive local window to test its boundary")
    device = torch.device(device)
    if device.type == "cpu" and precision != "fp32":
        raise ValueError("CPU check requires fp32")
    if attention_backend not in {"flex", "flex-lse", "reference"}:
        raise ValueError("attention_backend must be flex, flex-lse or reference")
    backend = attention_backend
    if device.type == "cpu" and backend != "reference":
        backend += "-test"
    family = WidthFamily(
        vocab_size=128, n_layers=4, max_seq_len=sequence_length, local_window=local_window,
        base_width=384, delta_width=768, proxy_widths=(384, 768), target_width=768,
    )
    shape = family.shape(384, output_mult=0.05)
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as temporary:
        base = write_base_shapes(family, Path(temporary) / "base.bsh")
        reference = set_base_shapes(MuPDecoderLM(shape), str(base)).to(device)
        # Non-zero Q and sink avoid a parity test that only exercises uniform attention.
        with torch.no_grad():
            for layer in reference.layers:
                layer.attention.q_proj.weight.normal_(std=0.02)
                layer.attention.sink_logit.uniform_(-1.0, 1.0)
        training = TrainingDecoderLM(
            shape, attention_backend=backend,
            activation_checkpointing=True, loss_chunk_tokens=32,
        )
        training = set_base_shapes(training, str(base), rescale_params=False).to(device)
        training.load_state_dict(reference.state_dict())
        tokens = torch.randint(0, shape.vocab_size, (1, sequence_length + 1), device=device)
        inputs, labels = tokens[:, :-1], tokens[:, 1:]
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            expected = reference(inputs, labels)["loss"]
            actual = training(inputs, labels)["loss"]
        expected.backward()
        actual.backward()
        atol, rtol = (3e-3, 0.08) if precision == "bf16" else (2e-5, 2e-3)
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
        largest = 0.0
        compared = 0
        for name, parameter in reference.named_parameters():
            observed = dict(training.named_parameters())[name]
            if parameter.grad is None or observed.grad is None:
                raise AssertionError(f"missing gradient: {name}")
            torch.testing.assert_close(observed.grad, parameter.grad, atol=atol, rtol=rtol, msg=name)
            largest = max(largest, float((observed.grad - parameter.grad).abs().max()))
            compared += 1
        sink_grads = [float(layer.attention.sink_logit.grad.abs().sum()) for layer in training.layers]
        if not all(value > 0 for value in sink_grads):
            raise AssertionError("sink gradients must be non-zero")
    return {
        "result": "PASS", "device": str(device), "precision": precision,
        "attention_backend": attention_backend,
        "sequence_length": sequence_length, "local_window": local_window,
        "reference_loss": float(expected.detach()), "training_loss": float(actual.detach()),
        "compared_parameter_gradients": compared, "max_gradient_absolute_error": largest,
        "sink_gradient_l1": sink_grads,
    }
