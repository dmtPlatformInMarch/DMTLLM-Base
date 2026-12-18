"""Settings for equal-token continuations from one frozen main checkpoint."""

from __future__ import annotations

import json
import hashlib
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from .main_config import MainConfig, load_plan


SEARCH_SOURCES = ("training/batch_search.py", "training/batch_search_config.py",
                  "training/batch_search_cli.py", "training/main_profile.py")


def request_identity(config, batch, device_type):
    root = Path(__file__).resolve().parents[1]
    sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
    options = config.to_dict()
    options.pop("output_dir")
    value = {"settings": options, "batch_tokens": batch, "device_type": device_type,
             "main_config_sha256": sha(config.main_config),
             "sources": {name: sha(root / name) for name in SEARCH_SOURCES}}
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


@dataclass(frozen=True)
class BatchSearchConfig:
    experiment_number: int = 17
    main_config: str = "configs/exp16_pretraining.json"
    source_checkpoint: str = "training/runs/exp16_64b_32k/checkpoints/step-000001000.pt"
    expected_source_step: int = 1000
    output_dir: str = "training/runs/exp17_batch_512k_1m"
    batch_tokens: tuple[int, ...] = (524288, 1048576)
    additional_tokens: int = 134217728
    micro_batch_size: int = 4
    activation_checkpointing: bool = False
    learning_rate: float = 6e-4
    eval_interval_tokens: int = 33554432
    checkpoint_interval_tokens: int = 33554432
    keep_checkpoints: int = 1
    timing_excluded_updates: int = 1

    def __post_init__(self):
        if not isinstance(self.batch_tokens, (list, tuple)):
            raise ValueError("batch_tokens must be a list or tuple")
        object.__setattr__(self, "batch_tokens", tuple(self.batch_tokens))
        for key in ("experiment_number", "expected_source_step", "additional_tokens", "micro_batch_size",
                    "eval_interval_tokens", "checkpoint_interval_tokens", "keep_checkpoints"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        if type(self.timing_excluded_updates) is not int or self.timing_excluded_updates < 0:
            raise ValueError("timing_excluded_updates must be nonnegative")
        if type(self.activation_checkpointing) is not bool:
            raise ValueError("activation_checkpointing must be boolean")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if (not self.batch_tokens or len(set(self.batch_tokens)) != len(self.batch_tokens)
                or any(type(b) is not int or b <= 0 for b in self.batch_tokens)):
            raise ValueError("batch_tokens must contain distinct positive integers")
        for batch in self.batch_tokens:
            if any(value % batch for value in (self.additional_tokens, self.eval_interval_tokens,
                                               self.checkpoint_interval_tokens)):
                raise ValueError("token budgets and intervals must be divisible by every candidate batch")
            if self.additional_tokens // batch <= self.timing_excluded_updates:
                raise ValueError("each candidate needs a timed update after timing exclusions")

    @classmethod
    def from_json(cls, path):
        value = json.loads(Path(path).read_text())
        if not isinstance(value, dict) or set(value) - {f.name for f in fields(cls)}:
            raise ValueError("unknown or invalid batch-search config fields")
        return cls(**value)

    def to_dict(self):
        value = asdict(self)
        value["batch_tokens"] = list(self.batch_tokens)
        return value


def describe_search(config):
    main = MainConfig.from_json(config.main_config)
    plan, reference, _ = load_plan(main)
    base, unit = plan["stages"][0], plan["budget"]["tokens_per_update"]
    length = base["sequence_length"]
    if config.expected_source_step >= base["updates"]:
        raise ValueError("batch search must start within the base stage")
    if config.expected_source_step < base["lr"]["warmup_updates"]:
        raise ValueError("batch search expects a checkpoint after the base warmup")
    source_tokens = config.expected_source_step * unit
    if source_tokens + config.additional_tokens > base["planned_tokens"]:
        raise ValueError("batch search must not cross the base-stage boundary")
    output = Path(config.output_dir).resolve()
    protected = [Path(getattr(main, key)).resolve() for key in ("dataset_root", "prepared_root", "output_dir")]
    if any(output == path or output in path.parents or path in output.parents for path in protected):
        raise ValueError("batch-search output must be separate from main/data/orders")
    source = Path(config.source_checkpoint).resolve()
    if source.parent != Path(main.output_dir).resolve() / "checkpoints":
        raise ValueError("source checkpoint must belong to the configured main run")
    candidates = []
    for batch in config.batch_tokens:
        if batch % unit or batch % (length * config.micro_batch_size):
            raise ValueError("candidate batches must contain complete source updates and microbatches")
        candidates.append({"batch_tokens": batch, "micro_batch_size": config.micro_batch_size,
                           "gradient_accumulation_steps": batch // (length * config.micro_batch_size),
                           "updates": config.additional_tokens // batch,
                           "output_dir": str(Path(config.output_dir) / f"batch_{batch}")})
    return {"config": config.to_dict(), "source_tokens_seen": source_tokens,
            "final_tokens_seen": source_tokens + config.additional_tokens,
            "sequence_length": length, "output_mult": reference.output_mult,
            "schedule": "Constant LR during comparison; parent model/Adam/RNG/cursors are restored; no new warmup.",
            "candidates": candidates}
