"""100B recipe and variable accumulation without changing the frozen v1 runner."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from hparam_search.config import SearchConfig
from .config import TrainingConfig
from .data_budget import plan_with_data_percent
from .main_config import MainConfig, stage_learning_rate, stage_position


RUNTIME_SOURCES = (
    "training/main_training.py", "training/main_config.py", "training/main_export.py",
    "training/ordered_data.py", "training/data_budget.py", "training/data.py", "training/checkpoint.py",
    "training/long_document_audit.py", "model/decoder.py", "model/attention.py", "model/sink_lse.py",
    "model/position.py", "hparam_search/model.py", "hparam_search/mup_utils.py", "hparam_search/config.py",
    "training/config.py", "hparam_search/optimizer_policy.py", "training/final_config.py",
    "training/final_data.py", "training/final_training.py",
)


@dataclass(frozen=True)
class FinalConfig(MainConfig):
    experiment_number: int = 20
    design_plan: str = "training/pretraining_100b_32k_plan.json"
    reference_config: str = "configs/exp20_pretraining_100b_reference.json"
    data_reference_config: str = "configs/exp15_b200_lse_mb8_chunk1024_pilot.json"
    prepared_root: str = "training/artifacts/exp20_100b_32k"
    output_dir: str = "training/runs/exp20_100b_32k"
    log_interval: int = 1
    eval_interval: int = 256
    group_eval_interval: int = 1024
    checkpoint_interval: int = 128


def microbatches(plan, index):
    stage = plan["stages"][index]
    return [(row["channel"], row["batch_size"])
            for _ in range(stage["cycles_per_update"])
            for row in stage["microbatch_pattern"] for _ in range(row["repeat"])]


def channel_length(plan, channel):
    return plan["stages"][0]["sequence_length"] if channel in {"base4k", "short4k"} else int(channel[4:])


def expected_cursors(plan, completed_updates):
    if type(completed_updates) is not int or not 0 <= completed_updates <= plan["budget"]["total_updates"]:
        raise ValueError("invalid completed update count")
    result = {"base4k": 0, "short4k": 0,
              **{f"long{s['sequence_length']}": 0 for s in plan["stages"][1:]}}
    remaining = completed_updates
    for index, stage in enumerate(plan["stages"]):
        count = min(remaining, stage["updates"])
        for channel, batch in microbatches(plan, index):
            result[channel] += count * batch
        remaining -= count
    return result


def load_plan(config):
    plan = json.loads(Path(config.design_plan).read_text())
    if (plan.get("format"), plan.get("version")) != ("dmt-final-pretraining-design", 1):
        raise ValueError("expected a final pretraining design")
    if config.data_percent is not None:
        plan = plan_with_data_percent(plan, config.data_percent)
    reference = TrainingConfig.from_json(Path(config.reference_config))
    family = SearchConfig.from_json(Path(reference.model_config)).family
    if family.to_dict() != plan["model"]["family"] or reference.width != family.target_width:
        raise ValueError("final model family/width differs from the design")
    if reference.groups is not None or family.readout_mode != "tied":
        raise ValueError("final training requires all groups and tied readout")
    if reference.embedding_weight_decay is None or plan["optimizer"]["weight_decay_vectors"] != 0:
        raise ValueError("final training needs explicit embedding decay and zero vector decay")
    for key in ("precision", "attention_backend", "activation_checkpointing", "loss_chunk_tokens"):
        if getattr(reference, key) != plan["model"][key]:
            raise ValueError(f"reference {key} differs from the final design")
    for key, planned in (("learning_rate", "base_phase_peak_lr"), ("output_mult", "output_mult"),
                         ("weight_decay", "weight_decay_matrices"), ("embedding_weight_decay", "embedding_weight_decay"),
                         ("beta1", "beta1"), ("beta2", "beta2"), ("eps", "eps"), ("max_grad_norm", "max_grad_norm")):
        if getattr(reference, key) != plan["optimizer"][planned]:
            raise ValueError(f"reference {key} differs from the final optimizer")
    unit = plan["budget"]["tokens_per_update"]
    stages = plan["stages"]
    if (len(stages) != 4 or len({s["name"] for s in stages}) != 4
            or unit != reference.tokens_per_update
            or stages[0]["sequence_length"] != reference.sequence_length
            or stages[0]["long_micro_batch_size"] != reference.micro_batch_size):
        raise ValueError("invalid final base batch or context stages")
    if (stages[0]["lr"]["peak_base_lr"] != reference.learning_rate
            or stages[0]["activation_checkpointing"] != reference.activation_checkpointing
            or stages[0]["lr"]["warmup_updates"] != reference.warmup_steps
            or stages[0]["lr"]["minimum_ratio"] != reference.min_lr_ratio):
        raise ValueError("final base stage differs from its reference")
    fraction = plan["budget"]["planning_train_fraction_of_wall_time"]
    days = plan["budget"].get("deadline_planning_days")
    if (not math.isfinite(fraction) or not 0 < fraction <= 1
            or (days is not None and (not math.isfinite(days) or days <= 0))):
        raise ValueError("invalid final timeline assumptions")
    rates = plan["planning"].get("rates_tokens_per_second")
    if rates is not None:
        if any(not math.isfinite(rates[s["name"]]) or rates[s["name"]] <= 0 for s in stages):
            raise ValueError("invalid provisional stage throughput")
        train_days = sum(s["planned_tokens"] / rates[s["name"]] for s in stages) / 86400
        plan["planning"].update(train_only_days=train_days, wall_days_at_80percent=train_days / fraction)
    if not plan["budget"]["planned_tokens"]:
        return plan, reference, family
    for index, stage in enumerate(stages):
        length = stage["sequence_length"]
        if (type(stage["updates"]) is not int or stage["updates"] <= 0
                or stage["planned_tokens"] != stage["updates"] * unit
                or length != stages[0]["sequence_length"] * 2**index or length > family.max_seq_len
                or type(stage["activation_checkpointing"]) is not bool
                or type(stage["cycles_per_update"]) is not int or stage["cycles_per_update"] <= 0):
            raise ValueError("invalid final stage budget, context or checkpointing")
        allowed = {"base4k"} if index == 0 else {f"long{length}", "short4k"}
        for row in stage["microbatch_pattern"]:
            if (set(row) != {"channel", "batch_size", "repeat"} or row["channel"] not in allowed
                    or any(type(row[k]) is not int or row[k] <= 0 for k in ("batch_size", "repeat"))):
                raise ValueError("invalid final microbatch pattern")
        schedule = microbatches(plan, index)
        amounts = {channel: sum(batch * channel_length(plan, channel) for name, batch in schedule if name == channel)
                   for channel in allowed}
        if (sum(amounts.values()) != unit or len(schedule) != stage["gradient_accumulation_steps"]
                or amounts.get("short4k", 0) != (0 if index == 0 else unit // 4)
                or stage["long_channel_tokens"] != (unit if index == 0 else unit * 3 // 4) * stage["updates"]
                or stage["short_channel_tokens"] != amounts.get("short4k", 0) * stage["updates"]):
            raise ValueError("final microbatches must preserve target count and the 3:1 mixture")
        long_name = "base4k" if index == 0 else f"long{length}"
        if (any(batch != stage["long_micro_batch_size"] for name, batch in schedule if name == long_name)
                or any(batch != stage["short_micro_batch_size"] for name, batch in schedule if name == "short4k")):
            raise ValueError("stage batch metadata differs from the actual microbatches")
        if (stage["rope"]["position_scale"] != length / stages[0]["sequence_length"]
                or stage["rope"].get("theta", family.rope_theta) != family.rope_theta):
            raise ValueError("invalid final position interpolation")
        lr = stage["lr"]
        if (lr["type"] not in {"linear-warmup-cosine", "constant", "cosine"}
                or not math.isfinite(lr["peak_base_lr"]) or lr["peak_base_lr"] <= 0
                or not 0 <= lr["minimum_ratio"] <= 1
                or type(lr["warmup_updates"]) is not int or not 0 <= lr["warmup_updates"] < stage["updates"]):
            raise ValueError("invalid final stage LR schedule")
    if (sum(s["planned_tokens"] for s in stages) != plan["budget"]["planned_tokens"]
            or sum(s["updates"] for s in stages) != plan["budget"]["total_updates"]):
        raise ValueError("final stage budgets do not sum to the run budget")
    groups = plan["data"]["groups"]
    length = stages[0]["sequence_length"]
    if (sum(g["base4k_target_windows"] for g in groups.values()) * length != stages[0]["planned_tokens"]
            or sum(g["extension_short_target_windows"] for g in groups.values()) * length
                != sum(s["short_channel_tokens"] for s in stages[1:])
            or any(g["base4k_target_windows"] + g["extension_short_target_windows"] > g["source_4k_windows"]
                   for g in groups.values())):
        raise ValueError("final data quotas differ from stage budgets or exceed source capacity")
    plan["data"]["sampler_seed"] = config.seed
    plan["model"]["seed"] = config.seed
    return plan, reference, family


def describe(config):
    plan, reference, _ = load_plan(config)
    return {"experiment_number": config.experiment_number, "config": config.to_dict(),
            "initialization": "fresh model; strict resume only within this final run",
            "budget": plan["budget"], "optimizer": plan["optimizer"], "planning": plan["planning"],
            "stages": plan["stages"],
            "model": plan["model"], "reference": reference.to_dict()}
