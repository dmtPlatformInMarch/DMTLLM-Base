"""Strict multi-stage run settings and frozen schedule, importable without Torch."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from hparam_search.config import SearchConfig
from .config import TrainingConfig
from .data_budget import data_percent, plan_with_data_percent


@dataclass(frozen=True)
class MainConfig:
    experiment_number: int = 16
    design_plan: str = "training/pretraining_64b_32k_plan.json"
    reference_config: str = "configs/exp15_b200_lse_mb8_chunk1024_pilot.json"
    dataset_root: str = "data/corpora/packed/v1"
    prepared_root: str = "training/artifacts/exp16_64b_32k"
    output_dir: str = "training/runs/exp16_64b_32k"
    data_percent: str | None = None
    seed: int = 42
    validation_seed: int = 10042
    log_interval: int = 10
    eval_interval: int = 2000
    group_eval_interval: int = 10000
    eval_tokens: int = 1048576
    group_eval_tokens: int = 131072
    long_eval_tokens: int = 1048576
    checkpoint_interval: int = 1000
    keep_checkpoints: int = 2
    export_stages: bool = True

    def __post_init__(self):
        for key in ("experiment_number", "log_interval", "eval_interval", "group_eval_interval",
                    "eval_tokens", "long_eval_tokens", "checkpoint_interval", "keep_checkpoints"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("seed", "validation_seed", "group_eval_tokens"):
            if type(getattr(self, key)) is not int or getattr(self, key) < 0:
                raise ValueError(f"{key} must be a nonnegative integer")
        if type(self.export_stages) is not bool:
            raise ValueError("export_stages must be boolean")
        if self.data_percent is not None:
            object.__setattr__(self, "data_percent", format(data_percent(self.data_percent), "f"))
        paths = [Path(getattr(self, k)).resolve() for k in ("dataset_root", "prepared_root", "output_dir")]
        for i, path in enumerate(paths):
            for other in paths[i + 1:]:
                if path == other or path in other.parents or other in path.parents:
                    raise ValueError("dataset, prepared data and run output must be disjoint directories")

    @classmethod
    def from_json(cls, path):
        value = json.loads(Path(path).read_text())
        if not isinstance(value, dict) or set(value) - {f.name for f in fields(cls)}:
            raise ValueError("unknown or invalid main config fields")
        return cls(**value)

    def to_dict(self):
        return asdict(self)


def load_plan(config):
    plan = json.loads(Path(config.design_plan).read_text())
    if (plan.get("format"), plan.get("version")) != ("dmt-pretraining-design", 1):
        raise ValueError("unsupported design plan")
    if config.data_percent is not None:
        plan = plan_with_data_percent(plan, config.data_percent)
        plan["data_selection"]["scope"] = (
            "training exposures; fixed unique windows per channel, with source overlap allowed across stages"
        )
    reference = TrainingConfig.from_json(Path(config.reference_config))
    family = SearchConfig.from_json(Path(reference.model_config)).family
    if family.to_dict() != plan["model"]["family"] or reference.width != family.target_width:
        raise ValueError("reference family/target width differs from the plan")
    if reference.groups is not None:
        raise ValueError("main training uses all frozen design groups")
    for key in ("precision", "attention_backend", "activation_checkpointing", "loss_chunk_tokens"):
        if getattr(reference, key) != plan["model"][key]:
            raise ValueError(f"reference {key} differs from the plan")
    for key, planned in (("learning_rate", "base_phase_peak_lr"), ("output_mult", "output_mult"),
                         ("weight_decay", "weight_decay_matrices"), ("beta1", "beta1"),
                         ("beta2", "beta2"), ("eps", "eps"), ("max_grad_norm", "max_grad_norm")):
        if getattr(reference, key) != plan["optimizer"][planned]:
            raise ValueError(f"reference {key} differs from the plan")
    unit = plan["budget"]["tokens_per_update"]
    stages = plan["stages"]
    if (unit != reference.tokens_per_update or stages[0]["sequence_length"] != reference.sequence_length
            or stages[0]["long_micro_batch_size"] != reference.micro_batch_size):
        raise ValueError("main base batch/context must match the accepted reference")
    if family.readout_mode != "tied":
        raise ValueError("main export currently requires the accepted tied readout")
    if len(stages) != 4 or len({s["name"] for s in stages}) != 4:
        raise ValueError("expected four distinct context stages")
    if not plan["budget"]["planned_tokens"]:
        return plan, reference, family
    for index, stage in enumerate(stages):
        for key in ("sequence_length", "long_micro_batch_size", "short_micro_batch_size"):
            if type(stage[key]) is not int or stage[key] <= 0:
                raise ValueError(f"stage {key} must be a positive integer")
        if (type(stage["updates"]) is not int or stage["updates"] <= 0
                or stage["planned_tokens"] != stage["updates"] * unit):
            raise ValueError("each stage must contain positive complete updates")
        contexts = stage["microbatch_contexts_per_update"]
        expected = [stage["sequence_length"]] * (4 if index == 0 else 3)
        if index:
            expected += [stages[0]["sequence_length"]]
        if contexts != expected or stage["gradient_accumulation_steps"] != 4:
            raise ValueError("expected four base microbatches or 3-long/1-short")
        micro = stage["sequence_length"] * stage["long_micro_batch_size"]
        if unit != micro * 4 or micro != stages[0]["sequence_length"] * stage["short_micro_batch_size"]:
            raise ValueError("every microbatch must have equal token weight")
        if stage["long_channel_tokens"] != micro * (4 if index == 0 else 3) * stage["updates"]:
            raise ValueError("invalid long-channel token accounting")
        if stage["short_channel_tokens"] != (0 if index == 0 else micro * stage["updates"]):
            raise ValueError("invalid short-channel token accounting")
        if stage["sequence_length"] > family.max_seq_len:
            raise ValueError("context exceeds model family maximum")
        if stage["sequence_length"] != stages[0]["sequence_length"] * 2**index:
            raise ValueError("expected successive 1x/2x/4x/8x contexts")
        if stage["rope"].get("theta", family.rope_theta) != family.rope_theta:
            raise ValueError("stage theta differs from the accepted model family")
        if stage["rope"]["position_scale"] != stage["sequence_length"] / stages[0]["sequence_length"]:
            raise ValueError("PI factor must match the stage context ratio")
        lr = stage["lr"]
        if (lr["type"] not in {"linear-warmup-cosine", "constant", "cosine"}
                or not math.isfinite(lr["peak_base_lr"]) or lr["peak_base_lr"] <= 0
                or not 0 <= lr["minimum_ratio"] <= 1
                or not 0 <= lr["warmup_updates"] < stage["updates"]):
            raise ValueError("invalid stage LR schedule or warmup")
    if sum(s["planned_tokens"] for s in stages) != plan["budget"]["planned_tokens"]:
        raise ValueError("stage budgets do not sum to the run budget")
    if sum(s["updates"] for s in stages) != plan["budget"]["total_updates"]:
        raise ValueError("stage updates do not sum to the run update count")
    plan["data"]["sampler_seed"] = config.seed
    plan["model"]["seed"] = config.seed
    return plan, reference, family


def stage_position(plan, completed_updates):
    if type(completed_updates) is not int or not 0 <= completed_updates <= plan["budget"]["total_updates"]:
        raise ValueError("invalid completed update counter")
    before = 0
    for index, stage in enumerate(plan["stages"]):
        if completed_updates < before + stage["updates"]:
            return index, completed_updates - before
        before += stage["updates"]
    return len(plan["stages"]), 0


def stage_learning_rate(stage, update):
    lr = stage["lr"]
    if not 0 <= update < stage["updates"]:
        raise ValueError("update outside the stage schedule")
    warmup = lr["warmup_updates"]
    if update < warmup:
        return lr["peak_base_lr"] * (update + 1) / warmup
    if lr["type"] == "constant":
        return lr["peak_base_lr"]
    progress = (update - warmup) / max(1, stage["updates"] - warmup - 1)
    return lr["peak_base_lr"] * (lr["minimum_ratio"] + (1 - lr["minimum_ratio"]) * (1 + math.cos(math.pi * progress)) / 2)
