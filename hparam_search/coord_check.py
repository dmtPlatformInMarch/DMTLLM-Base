"""Coordinate checks for the width-scaled reference Transformer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import torch
from mup.coord_check import _get_coord_data, plot_coord_data

from .config import WidthFamily
from .mup_utils import build_muadamw, build_mup_model, build_standard_model


def _make_causal_batch(
    *,
    vocab_size: int,
    batch_size: int,
    sequence_length: int,
    generator: torch.Generator,
) -> dict[str, torch.Tensor]:
    """Create next-token inputs and labels from one deterministic token stream."""

    if vocab_size <= 0:
        raise ValueError("vocab_size must be positive")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    tokens = torch.randint(
        vocab_size,
        (batch_size, sequence_length + 1),
        generator=generator,
    )
    return {
        "input_ids": tokens[:, :-1].contiguous(),
        "labels": tokens[:, 1:].contiguous(),
    }


def _record_module(name: str) -> bool:
    if not name:
        return False
    if name in {"token_embedding", "final_norm", "readout"}:
        return True
    parts = name.split(".")
    if len(parts) == 2 and parts[0] == "layers" and parts[1].isdigit():
        return True
    return any(
        marker in name
        for marker in ("attention_norm", "attention", "ffn_norm", "feed_forward")
    )


def _record_module_and_root(name: str) -> bool:
    """Record selected activations plus the root output that contains loss."""

    return not name or _record_module(name)


def _optimizer_factory(
    *,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
) -> Callable[[torch.nn.Module], torch.optim.Optimizer]:
    def build(model: torch.nn.Module) -> torch.optim.Optimizer:
        return build_muadamw(
            model,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
        )

    return build


def _split_loss_history(data, *, optimizer_name: str):
    """Separate root loss hooks from activation-coordinate records."""

    root_mask = data["module"].str.startswith(":out[")
    loss_data = data[data["module"] == ":out[loss]"].copy()
    if loss_data.empty:
        raise RuntimeError("coordinate check did not record root loss values")
    loss_data = loss_data[["width", "t", "l1"]].rename(columns={"l1": "loss"})
    loss_data["seed"] = loss_data.groupby(["width", "t"]).cumcount()
    loss_data["optimizer"] = optimizer_name
    return data[~root_mask].copy(), loss_data[
        ["width", "t", "seed", "loss", "optimizer"]
    ]


def _plot_loss_history(loss_data, output_path: Path, *, title: str) -> None:
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 5))
    color_map = plt.get_cmap("tab10")
    for color_index, width in enumerate(sorted(loss_data["width"].unique())):
        color = color_map(color_index % 10)
        width_data = loss_data[loss_data["width"] == width]
        for _, seed_data in width_data.groupby("seed"):
            axis.plot(
                seed_data["t"],
                seed_data["loss"],
                color=color,
                alpha=0.2,
                linewidth=1,
            )
        mean_loss = width_data.groupby("t", as_index=False)["loss"].mean()
        axis.plot(
            mean_loss["t"],
            mean_loss["loss"],
            color=color,
            linewidth=2,
            label=f"width {int(width)}",
        )
    axis.set_xlabel("step")
    axis.set_ylabel("cross-entropy loss")
    axis.set_title(title)
    axis.legend()
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_path)
    plt.close(figure)


def _run_coordinate_data(
    models,
    batch: dict[str, torch.Tensor],
    *,
    optimizer_factory: Callable[[torch.nn.Module], torch.optim.Optimizer],
    optimizer_name: str,
    learning_rate: float,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    steps: int,
    seeds: int,
    use_cuda: bool,
):
    data = _get_coord_data(
        models,
        [batch],
        optimizer_factory,
        nsteps=steps,
        nseeds=seeds,
        dict_in_out=True,
        output_name="loss",
        filter_module_by_name=_record_module_and_root,
        cuda=use_cuda,
    )
    data["optimizer"] = optimizer_name
    data["lr"] = learning_rate
    data["weight_decay"] = weight_decay
    data["beta1"] = betas[0]
    data["beta2"] = betas[1]
    data["eps"] = eps
    return _split_loss_history(data, optimizer_name=optimizer_name)


def run_coord_check(
    family: WidthFamily,
    *,
    base_shapes: Path,
    output_dir: Path,
    widths: tuple[int, ...] | None = None,
    sequence_length: int = 128,
    batch_size: int = 2,
    steps: int = 3,
    seeds: int = 3,
    learning_rate: float = 1e-2,
    weight_decay: float = 0.0,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    output_mult: float = 1.0,
    device: str = "cuda",
    include_standard_parameterization: bool = True,
) -> None:
    widths = widths or family.proxy_widths
    if steps <= 0 or seeds <= 0:
        raise ValueError("steps and seeds must be positive")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be positive")
    if weight_decay < 0:
        raise ValueError("weight_decay must be non-negative")
    if len(betas) != 2 or not all(0.0 <= beta < 1.0 for beta in betas):
        raise ValueError("betas must contain two values in [0, 1)")
    if eps <= 0:
        raise ValueError("eps must be positive")
    if output_mult <= 0:
        raise ValueError("output_mult must be positive")
    base_shapes = Path(base_shapes).expanduser().resolve()
    use_cuda = device.startswith("cuda")
    if use_cuda and not torch.cuda.is_available():
        raise RuntimeError("CUDA coordinate check requested but CUDA is unavailable")

    token_seed = 42
    generator = torch.Generator().manual_seed(token_seed)
    batch = _make_causal_batch(
        vocab_size=family.vocab_size,
        batch_size=batch_size,
        sequence_length=sequence_length,
        generator=generator,
    )
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": "dmt-mup-coordinate-check",
        "version": 3,
        "family": family.to_dict(),
        "base_shapes": str(base_shapes),
        "widths": list(widths),
        "sequence_length": sequence_length,
        "batch_size": batch_size,
        "batch_mode": "causal-next-token-shift",
        "token_seed": token_seed,
        "steps": steps,
        "seeds": seeds,
        "shape_multipliers": {
            "output_mult": output_mult,
        },
        "optimizer": {
            "implementation": "hparam_search.mup_utils.build_muadamw",
            "learning_rate": learning_rate,
            "weight_decay": weight_decay,
            "betas": list(betas),
            "eps": eps,
            "scheduler": "constant",
        },
        "device": device,
        "include_standard_parameterization": include_standard_parameterization,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    mup_models = {
        width: (
            lambda width=width: build_mup_model(
                family.shape(
                    width,
                    max_seq_len=sequence_length,
                    output_mult=output_mult,
                ),
                base_shapes,
            )
        )
        for width in widths
    }
    optimizer_factory = _optimizer_factory(
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
    )
    mup_data, mup_loss = _run_coordinate_data(
        mup_models,
        batch,
        optimizer_factory=optimizer_factory,
        optimizer_name="dmt-muadamw",
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        betas=betas,
        eps=eps,
        steps=steps,
        seeds=seeds,
        use_cuda=use_cuda,
    )
    mup_data.to_csv(output_dir / "mup_coordinates.csv", index=False)
    mup_loss.to_csv(output_dir / "mup_loss_history.csv", index=False)
    _plot_loss_history(
        mup_loss,
        output_dir / "mup_loss_history.png",
        title="μP coordinate-check training loss",
    )
    plot_coord_data(
        mup_data,
        save_to=output_dir / "mup_coordinates.png",
        suptitle="μP Transformer coordinate check",
        legend=False,
    )

    if include_standard_parameterization:
        sp_models = {
            width: (
                lambda width=width: build_standard_model(
                    family.shape(
                        width,
                        max_seq_len=sequence_length,
                        output_mult=output_mult,
                    )
                )
            )
            for width in widths
        }
        sp_data, sp_loss = _run_coordinate_data(
            sp_models,
            batch,
            optimizer_factory=optimizer_factory,
            optimizer_name="dmt-adamw-sp",
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            betas=betas,
            eps=eps,
            steps=steps,
            seeds=seeds,
            use_cuda=use_cuda,
        )
        sp_data.to_csv(output_dir / "sp_coordinates.csv", index=False)
        sp_loss.to_csv(output_dir / "sp_loss_history.csv", index=False)
        _plot_loss_history(
            sp_loss,
            output_dir / "sp_loss_history.png",
            title="Standard-parametrization coordinate-check training loss",
        )
        plot_coord_data(
            sp_data,
            save_to=output_dir / "sp_coordinates.png",
            suptitle="Standard parametrization coordinate check",
            legend=False,
        )
