"""Single-GPU pilot configuration, importable without Torch."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class TrainingConfig:
    experiment_number: int = 12
    model_config: str = "configs/exp11_mup_width_3072.json"
    dataset_root: str = "data/corpora/packed/v1"
    base_shapes: str = "hparam_search/artifacts/base_384_delta_768.bsh"
    output_dir: str = "training/runs/exp12_b200_pilot"
    groups: tuple[str, ...] | None = None
    width: int = 3072
    sequence_length: int = 4096
    micro_batch_size: int = 1
    gradient_accumulation_steps: int = 32
    train_tokens: int = 1_000_000_000
    warmup_tokens: int = 16_777_216
    learning_rate: float = 6e-4
    output_mult: float = 0.05
    weight_decay: float = 0.1
    embedding_weight_decay: float | None = None
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    min_lr_ratio: float = 0.1
    max_grad_norm: float | None = 1.0
    init_mult: float = 1.0
    input_mult: float = 1.0
    attn_mult: float = 1.0
    precision: str = "bf16"
    attention_backend: str = "flex"
    activation_checkpointing: bool = True
    loss_chunk_tokens: int = 128
    seed: int = 42
    validation_seed: int = 10042
    log_interval: int = 10
    eval_interval: int = 100
    eval_tokens: int = 1_048_576
    group_eval_interval: int = 1000
    group_eval_tokens: int = 32_768
    checkpoint_interval: int = 250
    keep_checkpoints: int = 2

    def __post_init__(self) -> None:
        for name in (
            "experiment_number", "width", "sequence_length", "micro_batch_size",
            "gradient_accumulation_steps", "train_tokens", "loss_chunk_tokens",
            "log_interval", "eval_interval", "eval_tokens", "group_eval_interval",
            "checkpoint_interval", "keep_checkpoints",
        ):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        for name in ("warmup_tokens", "seed", "validation_seed", "group_eval_tokens"):
            value = getattr(self, name)
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.warmup_tokens >= self.train_tokens or self.warmup_steps >= self.total_steps:
            raise ValueError("warmup must be shorter than training")
        for name in ("learning_rate", "output_mult", "eps", "init_mult", "input_mult", "attn_mult"):
            value = getattr(self, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not math.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and non-negative")
        if self.embedding_weight_decay is not None and (
            type(self.embedding_weight_decay) not in (int, float)
            or not math.isfinite(self.embedding_weight_decay)
            or self.embedding_weight_decay < 0
        ):
            raise ValueError("embedding_weight_decay must be null or finite and non-negative")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("Adam betas must be in [0, 1)")
        if not 0 <= self.min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be in [0, 1]")
        if self.max_grad_norm is not None and (
            not math.isfinite(self.max_grad_norm) or self.max_grad_norm <= 0
        ):
            raise ValueError("max_grad_norm must be null or finite and positive")
        if self.precision not in {"bf16", "fp32"}:
            raise ValueError("precision must be bf16 or fp32")
        if self.attention_backend not in {"flex", "flex-lse", "reference"}:
            raise ValueError("attention_backend must be flex, flex-lse or reference")
        if type(self.activation_checkpointing) is not bool:
            raise ValueError("activation_checkpointing must be boolean")
        if self.groups is not None and (
            not self.groups or any(not isinstance(g, str) or not g for g in self.groups)
            or len(set(self.groups)) != len(self.groups)
        ):
            raise ValueError("groups must be distinct non-empty strings")

    @property
    def tokens_per_update(self) -> int:
        return self.sequence_length * self.micro_batch_size * self.gradient_accumulation_steps

    @property
    def total_steps(self) -> int:
        return (self.train_tokens + self.tokens_per_update - 1) // self.tokens_per_update

    @property
    def warmup_steps(self) -> int:
        return (self.warmup_tokens + self.tokens_per_update - 1) // self.tokens_per_update

    def to_dict(self) -> dict:
        payload = asdict(self)
        if self.groups is not None:
            payload["groups"] = list(self.groups)
        if self.embedding_weight_decay is None:
            payload.pop("embedding_weight_decay")
        return payload

    @classmethod
    def from_json(cls, path: Path) -> "TrainingConfig":
        data = json.loads(Path(path).read_text())
        if not isinstance(data, dict):
            raise ValueError("training config must be an object")
        unknown = set(data) - {field.name for field in fields(cls)}
        if unknown:
            raise ValueError(f"unknown training options: {sorted(unknown)}")
        if data.get("groups") is not None:
            if not isinstance(data["groups"], list):
                raise ValueError("groups must be an array or null")
            data["groups"] = tuple(data["groups"])
        return cls(**data)


def schedule_multiplier(step: int, *, warmup_steps: int, total_steps: int, minimum: float) -> float:
    """step is the zero-based optimizer-update index, never a microbatch index."""
    if warmup_steps and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return minimum + (1 - minimum) * 0.5 * (1 + math.cos(math.pi * progress))
