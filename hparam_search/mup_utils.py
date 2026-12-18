"""Construction helpers that enforce the order required by Microsoft μP."""

from __future__ import annotations

from pathlib import Path

import torch
from mup import get_shapes, make_base_shapes, set_base_shapes
from torch.optim import AdamW

from .config import ModelShape, WidthFamily
from .model import MuPDecoderLM


def _apply_initialization_multiplier(model: MuPDecoderLM) -> MuPDecoderLM:
    if model.config.init_mult == 1.0:
        return model
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.ndim >= 2:
                parameter.mul_(model.config.init_mult)
    return model


def write_base_shapes(family: WidthFamily, output_path: Path) -> Path:
    """Create a `.bsh` file without allocating base and delta model storage."""

    output_path = Path(output_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.device("meta"):
        base_model = MuPDecoderLM(family.shape(family.base_width))
        delta_model = MuPDecoderLM(family.shape(family.delta_width))
    make_base_shapes(
        get_shapes(base_model),
        get_shapes(delta_model),
        savefile=str(output_path),
    )
    return output_path


def build_mup_model(config: ModelShape, base_shapes: Path) -> MuPDecoderLM:
    """Build a fresh model and immediately apply its μP base shapes."""

    base_shapes = Path(base_shapes).expanduser().resolve()
    if not base_shapes.is_file():
        raise FileNotFoundError(f"base-shape file does not exist: {base_shapes}")
    model = MuPDecoderLM(config)
    model = set_base_shapes(model, str(base_shapes))
    return _apply_initialization_multiplier(model)


def build_standard_model(config: ModelShape) -> MuPDecoderLM:
    """Build an SP control model with width multiplier one."""

    model = MuPDecoderLM(config)
    model = set_base_shapes(model, None)
    return _apply_initialization_multiplier(model)


def build_muadamw(
    model: MuPDecoderLM,
    *,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
) -> torch.optim.Optimizer:
    """Create AdamW with μP LR scaling and width-independent weight decay.

    One-dimensional parameters such as RMSNorm weights and attention-sink
    logits are excluded from weight decay. Matrix-like parameters with two
    infinite dimensions use ``base_lr / width_mult``; vector-like and fixed
    parameters keep the base learning rate.

    PyPI ``mup==1.0.0`` scales weight decay together with the learning rate and
    does not accept the newer ``decoupled_wd`` argument. Build the refined
    groups here so AdamW's decoupled weight decay stays constant across widths.
    """

    refined: dict[tuple[float, float], dict[str, object]] = {}
    for parameter in model.parameters():
        if not parameter.requires_grad:
            continue
        if not hasattr(parameter, "infshape"):
            raise RuntimeError(
                "parameter is missing μP infshape; call set_base_shapes before "
                "building the optimizer"
            )
        infinite_dimensions = parameter.infshape.ninf()
        if infinite_dimensions > 2:
            raise NotImplementedError(
                "MuAdamW does not support parameters with more than two "
                "infinite dimensions"
            )
        width_multiplier = (
            float(parameter.infshape.width_mult())
            if infinite_dimensions == 2
            else 1.0
        )
        parameter_lr = learning_rate / width_multiplier
        parameter_weight_decay = weight_decay if parameter.ndim >= 2 else 0.0
        key = (parameter_lr, parameter_weight_decay)
        group = refined.setdefault(
            key,
            {
                "params": [],
                "lr": parameter_lr,
                "weight_decay": parameter_weight_decay,
            },
        )
        group["params"].append(parameter)

    if not refined:
        raise ValueError("cannot build an optimizer without trainable parameters")
    return AdamW(
        list(refined.values()),
        lr=learning_rate,
        betas=betas,
        eps=eps,
    )
