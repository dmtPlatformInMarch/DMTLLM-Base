"""Validated architecture and search configuration for μTransfer.

Only width dimensions change across the model family. Depth, vocabulary,
head dimension, context policy, and the local/global attention pattern remain
fixed so that base, delta, proxy, and target models describe one architecture.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


TIED_READOUT_IMPLEMENTATION = "output-scaled-v1"

# Preserve commands that reference the original, unnumbered config filenames.
CONFIG_FILENAME_ALIASES = {
    "mup_width_search.json": "exp01_mup_width_search.json",
    "mup_lr_output_coarse.json": "exp02_mup_lr_output_coarse.json",
    "mup_lr_output_refine.json": "exp03_mup_lr_output_refine.json",
    "mup_lr_output_fine.json": "exp04_mup_lr_output_fine.json",
    "mup_lr_output_low_lr.json": "exp05_mup_lr_output_low_lr.json",
}


@dataclass(frozen=True)
class ModelShape:
    vocab_size: int
    n_layers: int
    d_model: int
    head_dim: int
    n_heads: int
    n_kv_heads: int
    d_ff: int
    max_seq_len: int
    local_window: int
    rope_theta: float
    rms_norm_eps: float
    dropout: float
    attention_pattern: tuple[str, ...]
    init_mult: float = 1.0
    input_mult: float = 1.0
    attn_mult: float = 1.0
    output_mult: float = 1.0
    zero_query: bool = True
    readout_mode: str = "tied"
    readout_zero_init: bool = False
    tied_readout_implementation: str = TIED_READOUT_IMPLEMENTATION

    def __post_init__(self) -> None:
        positive = {
            "vocab_size": self.vocab_size,
            "n_layers": self.n_layers,
            "d_model": self.d_model,
            "head_dim": self.head_dim,
            "n_heads": self.n_heads,
            "n_kv_heads": self.n_kv_heads,
            "d_ff": self.d_ff,
            "max_seq_len": self.max_seq_len,
            "local_window": self.local_window,
        }
        invalid = [name for name, value in positive.items() if value <= 0]
        if invalid:
            raise ValueError("values must be positive: " + ", ".join(invalid))
        if self.d_model != self.n_heads * self.head_dim:
            raise ValueError("d_model must equal n_heads * head_dim")
        if self.n_heads % self.n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.d_ff % 256:
            raise ValueError("d_ff must be a multiple of 256")
        if len(self.attention_pattern) != self.n_layers:
            raise ValueError("attention_pattern must contain one entry per layer")
        if set(self.attention_pattern) - {"local", "global"}:
            raise ValueError("attention_pattern entries must be local or global")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if min(self.init_mult, self.input_mult, self.attn_mult, self.output_mult) <= 0:
            raise ValueError("init/input/attn/output multipliers must be positive")
        if self.rope_theta <= 0 or self.rms_norm_eps <= 0:
            raise ValueError("rope_theta and rms_norm_eps must be positive")
        if self.readout_mode not in {"tied", "untied"}:
            raise ValueError("readout_mode must be tied or untied")
        if self.tied_readout_implementation != TIED_READOUT_IMPLEMENTATION:
            raise ValueError(
                "unsupported tied_readout_implementation: "
                f"{self.tied_readout_implementation}"
            )
        if self.readout_mode == "tied" and self.readout_zero_init:
            raise ValueError(
                "readout_zero_init requires untied readout; zeroing a tied "
                "readout would also zero the input embedding"
            )

    @property
    def query_heads_per_kv_head(self) -> int:
        return self.n_heads // self.n_kv_heads

    @property
    def estimated_parameters(self) -> int:
        """Estimate parameters for the configured bias-free reference model."""

        kv_width = self.n_kv_heads * self.head_dim
        embedding = self.vocab_size * self.d_model
        attention = (
            self.d_model * self.d_model
            + 2 * self.d_model * kv_width
            + self.d_model * self.d_model
            + self.n_heads
        )
        feed_forward = 3 * self.d_model * self.d_ff
        norms = 2 * self.d_model
        readout = embedding if self.readout_mode == "untied" else 0
        return (
            embedding
            + readout
            + self.n_layers * (attention + feed_forward + norms)
            + self.d_model
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["attention_pattern"] = list(self.attention_pattern)
        payload["estimated_parameters"] = self.estimated_parameters
        return payload


@dataclass(frozen=True)
class WidthFamily:
    vocab_size: int = 128_128
    n_layers: int = 28
    head_dim: int = 128
    query_heads_per_kv_head: int = 3
    ffn_numerator: int = 8
    ffn_denominator: int = 3
    max_seq_len: int = 32_768
    local_window: int = 2_048
    rope_theta: float = 10_000.0
    rms_norm_eps: float = 1e-5
    dropout: float = 0.0
    pattern: tuple[str, ...] = ("local", "local", "local", "global")
    base_width: int = 384
    delta_width: int = 768
    proxy_widths: tuple[int, ...] = (384, 768, 1_536)
    target_width: int = 3_072
    readout_mode: str = "tied"
    readout_zero_init: bool = False
    tied_readout_implementation: str = TIED_READOUT_IMPLEMENTATION

    def __post_init__(self) -> None:
        if not self.pattern:
            raise ValueError("attention pattern must not be empty")
        if self.query_heads_per_kv_head <= 0:
            raise ValueError("query_heads_per_kv_head must be positive")
        if self.ffn_numerator <= 0 or self.ffn_denominator <= 0:
            raise ValueError("FFN ratio must be positive")
        if self.readout_mode not in {"tied", "untied"}:
            raise ValueError("readout_mode must be tied or untied")
        if self.tied_readout_implementation != TIED_READOUT_IMPLEMENTATION:
            raise ValueError(
                "unsupported tied_readout_implementation: "
                f"{self.tied_readout_implementation}"
            )
        if self.readout_mode == "tied" and self.readout_zero_init:
            raise ValueError(
                "readout_zero_init requires untied readout; zeroing a tied "
                "readout would also zero the input embedding"
            )
        if self.base_width == self.delta_width:
            raise ValueError("base_width and delta_width must differ")
        if self.n_layers % len(self.pattern):
            raise ValueError("n_layers must be divisible by the attention pattern length")
        widths = (self.base_width, self.delta_width, *self.proxy_widths, self.target_width)
        for width in widths:
            self._validate_width(width)

    def _validate_width(self, width: int) -> None:
        if width <= 0 or width % self.head_dim:
            raise ValueError(f"width {width} must be a positive multiple of head_dim")
        n_heads = width // self.head_dim
        if n_heads % self.query_heads_per_kv_head:
            raise ValueError(
                f"width {width} produces {n_heads} heads, which is incompatible "
                f"with the {self.query_heads_per_kv_head}:1 GQA ratio"
            )
        if width * self.ffn_numerator % self.ffn_denominator:
            raise ValueError(f"width {width} does not produce an integral FFN width")
        d_ff = width * self.ffn_numerator // self.ffn_denominator
        if d_ff % 256:
            raise ValueError(f"width {width} produces d_ff={d_ff}, not a multiple of 256")

    def shape(
        self,
        width: int,
        *,
        max_seq_len: int | None = None,
        init_mult: float = 1.0,
        input_mult: float = 1.0,
        attn_mult: float = 1.0,
        output_mult: float = 1.0,
        zero_query: bool = True,
    ) -> ModelShape:
        self._validate_width(width)
        n_heads = width // self.head_dim
        repeated_pattern = self.pattern * (self.n_layers // len(self.pattern))
        return ModelShape(
            vocab_size=self.vocab_size,
            n_layers=self.n_layers,
            d_model=width,
            head_dim=self.head_dim,
            n_heads=n_heads,
            n_kv_heads=n_heads // self.query_heads_per_kv_head,
            d_ff=width * self.ffn_numerator // self.ffn_denominator,
            max_seq_len=max_seq_len or self.max_seq_len,
            local_window=self.local_window,
            rope_theta=self.rope_theta,
            rms_norm_eps=self.rms_norm_eps,
            dropout=self.dropout,
            attention_pattern=repeated_pattern,
            init_mult=init_mult,
            input_mult=input_mult,
            attn_mult=attn_mult,
            output_mult=output_mult,
            zero_query=zero_query,
            readout_mode=self.readout_mode,
            readout_zero_init=self.readout_zero_init,
            tied_readout_implementation=self.tied_readout_implementation,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["pattern"] = list(self.pattern)
        payload["proxy_widths"] = list(self.proxy_widths)
        return payload


@dataclass(frozen=True)
class SearchConfig:
    family: WidthFamily
    learning_rates: tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3)
    weight_decays: tuple[float, ...] = (0.0, 0.1)
    init_mults: tuple[float, ...] = (1.0,)
    input_mults: tuple[float, ...] = (1.0,)
    attn_mults: tuple[float, ...] = (1.0,)
    output_mults: tuple[float, ...] = (1.0,)
    train_widths: tuple[int, ...] = (384,)
    steps: int = 1_000
    warmup_steps: int = 100
    eval_interval: int = 100
    eval_batches: int = 8
    batch_size: int = 4
    sequence_length: int = 512
    beta1: float = 0.9
    beta2: float = 0.95
    eps: float = 1e-8
    seed: int = 42
    experiment_number: int | None = None
    seeds: tuple[int, ...] | None = None
    validation_seed: int | None = None
    lr_output_pairs: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        if self.experiment_number is not None and (
            type(self.experiment_number) is not int or self.experiment_number <= 0
        ):
            raise ValueError("experiment_number must be a positive integer")
        for width in self.train_widths:
            self.family._validate_width(width)
        if not self.learning_rates or min(self.learning_rates) <= 0:
            raise ValueError("learning_rates must contain positive values")
        if not self.weight_decays or min(self.weight_decays) < 0:
            raise ValueError("weight_decays must contain non-negative values")
        multiplier_groups = (
            self.init_mults,
            self.input_mults,
            self.attn_mults,
            self.output_mults,
        )
        if any(not values or min(values) <= 0 for values in multiplier_groups):
            raise ValueError("all multiplier grids must contain positive values")
        if self.seeds is not None and (
            not self.seeds
            or any(type(seed) is not int or seed < 0 for seed in self.seeds)
            or len(set(self.seeds)) != len(self.seeds)
        ):
            raise ValueError("seeds must contain distinct non-negative integers")
        if self.validation_seed is not None and (
            type(self.validation_seed) is not int or self.validation_seed < 0
        ):
            raise ValueError("validation_seed must be a non-negative integer")
        if self.lr_output_pairs is not None:
            if not self.lr_output_pairs:
                raise ValueError("lr_output_pairs must not be empty")
            for pair in self.lr_output_pairs:
                if len(pair) != 2 or any(
                    isinstance(value, bool)
                    or not isinstance(value, (int, float))
                    or not math.isfinite(value)
                    or value <= 0
                    for value in pair
                ):
                    raise ValueError("lr_output_pairs must contain positive finite LR/output pairs")
                if pair[0] not in self.learning_rates or pair[1] not in self.output_mults:
                    raise ValueError("lr_output_pairs must select values from the LR/output grids")
            if len(set(self.lr_output_pairs)) != len(self.lr_output_pairs):
                raise ValueError("lr_output_pairs must not contain duplicates")
        if not 0 <= self.beta1 < 1 or not 0 <= self.beta2 < 1:
            raise ValueError("Adam beta values must be in [0, 1)")
        if self.eps <= 0:
            raise ValueError("optimizer epsilon must be positive")
        positive = (self.steps, self.eval_interval, self.eval_batches, self.batch_size, self.sequence_length)
        if any(value <= 0 for value in positive):
            raise ValueError("search step, batch, and sequence values must be positive")
        if not 0 <= self.warmup_steps < self.steps:
            raise ValueError("warmup_steps must be in [0, steps)")

    @property
    def trial_seeds(self) -> tuple[int, ...]:
        return (self.seed,) if self.seeds is None else self.seeds

    @property
    def effective_validation_seed(self) -> int:
        return self.seed + 10_000 if self.validation_seed is None else self.validation_seed

    @classmethod
    def from_json(cls, path: Path) -> "SearchConfig":
        path = Path(path).expanduser()
        if not path.exists() and path.name in CONFIG_FILENAME_ALIASES:
            path = path.with_name(CONFIG_FILENAME_ALIASES[path.name])
        with path.open("r", encoding="utf-8") as source:
            payload = json.load(source)
        family_payload = payload["family"]
        family = WidthFamily(
            **{
                **family_payload,
                "pattern": tuple(family_payload["pattern"]),
                "proxy_widths": tuple(family_payload["proxy_widths"]),
            }
        )
        search = payload["search"]
        tuple_fields = {
            "learning_rates",
            "weight_decays",
            "init_mults",
            "input_mults",
            "attn_mults",
            "output_mults",
            "train_widths",
            "seeds",
        }
        normalized = {
            key: tuple(value) if key in tuple_fields and value is not None else value
            for key, value in search.items()
        }
        if normalized.get("lr_output_pairs") is not None:
            normalized["lr_output_pairs"] = tuple(
                tuple(pair) for pair in normalized["lr_output_pairs"]
            )
        return cls(
            family=family,
            experiment_number=payload.get("experiment_number"),
            **normalized,
        )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["family"] = self.family.to_dict()
        # Numbering is metadata: keep optimizer/run-spec identity identical to
        # existing searches so adding a label does not invalidate resume.
        payload.pop("experiment_number")
        # Omit unset extensions to keep old result run specs resumable.
        for key in ("seeds", "validation_seed", "lr_output_pairs"):
            if payload[key] is None:
                payload.pop(key)
        return payload
