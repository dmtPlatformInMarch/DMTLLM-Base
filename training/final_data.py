"""Use the proven v1 order builder through an explicit data-only plan adapter."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import fields
import fcntl
import json
from pathlib import Path

from .config import TrainingConfig
from .final_config import load_plan, expected_cursors
from .main_config import MainConfig, load_plan as load_v1_plan
from .long_document_audit import write_json


def data_plan(config):
    final, _, _ = load_plan(config)
    reference = TrainingConfig.from_json(Path(config.data_reference_config))
    # Training LR, checkpointing and timing do not change selected windows.
    # Keep them out of this data-only identity so pre-launch profile adjustments
    # can reuse the same verified orders.
    result = {"format": "dmt-pretraining-design", "version": 1, "execution_ready": False,
              "execution_role": "order-preparation-only; use training.final_main for training",
              "budget": {k: final["budget"][k] for k in ("requested_tokens", "planned_tokens")},
              "data": deepcopy(final["data"]), "model": {"family": final["model"]["family"], "seed": config.seed},
              "optimizer": {}, "stages": [], "planning": {}}
    micro = reference.micro_batch_size * reference.sequence_length
    unit = reference.tokens_per_update
    if reference.sequence_length != final["stages"][0]["sequence_length"] or unit != micro * 4:
        raise ValueError("data reference must use the v1 four-microbatch contract")
    result["budget"].update(tokens_per_update=unit, total_updates=final["budget"]["planned_tokens"] // unit)
    for key in ("precision", "attention_backend", "activation_checkpointing", "loss_chunk_tokens"):
        result["model"][key] = getattr(reference, key)
    for key, target in (("learning_rate", "base_phase_peak_lr"), ("output_mult", "output_mult"),
                        ("weight_decay", "weight_decay_matrices"), ("beta1", "beta1"),
                        ("beta2", "beta2"), ("eps", "eps"), ("max_grad_norm", "max_grad_norm")):
        result["optimizer"][target] = getattr(reference, key)
    for index, original in enumerate(final["stages"]):
        stage = {key: deepcopy(original[key]) for key in (
            "name", "sequence_length", "planned_tokens", "requested_tokens",
            "long_channel_tokens", "short_channel_tokens", "rope")}
        length = stage["sequence_length"]
        if stage["planned_tokens"] % unit or micro % length:
            raise ValueError("final quota is not aligned to the v1 preparation unit")
        stage.update(updates=stage["planned_tokens"] // unit, long_micro_batch_size=micro // length,
                     short_micro_batch_size=reference.micro_batch_size, gradient_accumulation_steps=4,
                     microbatch_contexts_per_update=[length] * (4 if index == 0 else 3)
                         + ([] if index == 0 else [reference.sequence_length]))
        stage["lr"] = {"type": "constant", "peak_base_lr": reference.learning_rate,
                       "minimum_ratio": 1.0, "warmup_updates": 0}
        result["stages"].append(stage)
    return result


def data_config(config, *, write=False):
    expected = data_plan(config)
    path = Path(config.prepared_root).resolve() / "data-plan.json"
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError("prepared data plan differs; use a new prepared root")
    elif write:
        write_json(path, expected)
    else:
        raise FileNotFoundError("final orders are not prepared; run prepare first")
    values = {field.name: getattr(config, field.name) for field in fields(MainConfig)}
    values.update(design_plan=str(path), reference_config=config.data_reference_config, data_percent=None)
    adapted = MainConfig(**values)
    parsed, _, _ = load_v1_plan(adapted)
    if parsed != expected:
        raise ValueError("data-only adapter must preserve the complete preparation plan")
    return adapted


def prepare(config, *, resume=False):
    plan, _, _ = load_plan(config)
    if not plan["budget"]["planned_tokens"]:
        return {"status": "disabled", "plan": plan}
    root = Path(config.prepared_root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "final-prepare.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another final preparation owns this directory") from error
        from .ordered_data import prepare_main
        return prepare_main(data_config(config, write=True), resume=resume)


def load_data(config):
    from .ordered_data import OrderedData
    data = OrderedData(data_config(config))
    plan, _, _ = load_plan(config)
    for channel, count in expected_cursors(plan, plan["budget"]["total_updates"]).items():
        if len(data.orders[channel]) != count:
            raise ValueError("data-only adapter changed the final channel quotas")
    return data
