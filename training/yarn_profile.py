"""Profile complete final-recipe updates, retaining a receipt on CUDA failures."""

from __future__ import annotations

from copy import deepcopy
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from hparam_search.mup_utils import build_muadamw
from hparam_search.optimizer_policy import decay_summary, set_embedding_weight_decay
from .yarn_config import load_plan, microbatches
from .final_data import load_data
from .yarn_training import RUNTIME_SOURCES, train_update
from .long_document_audit import PROJECT_ROOT, file_hash, write_json
from .main_profile import _exception_chain, _failure_status, _profile_memory
from .main_training import build_model, device_for, synchronize


def profile(config, *, stage_name, device="cuda", warmup_updates=2, measure_updates=3,
            output=None, activation_checkpointing=None):
    if (type(warmup_updates) is not int or warmup_updates < 0
            or type(measure_updates) is not int or measure_updates < 1):
        raise ValueError("invalid profile update counts")
    if activation_checkpointing is not None and type(activation_checkpointing) is not bool:
        raise ValueError("checkpointing override must be boolean or None")
    plan, reference, family = load_plan(config)
    names = [s["name"] for s in plan["stages"]]
    if stage_name not in names:
        raise ValueError(f"unknown stage; choose from {names}")
    index = names.index(stage_name)
    effective = deepcopy(plan)
    if activation_checkpointing is not None:
        effective["stages"][index]["activation_checkpointing"] = activation_checkpointing
    stage = effective["stages"][index]
    schedule = microbatches(effective, index)
    output = Path(output or f"training/profiles/exp{config.experiment_number:02d}_yarn_{stage_name}").resolve()
    for protected in (Path(config.dataset_root).resolve(), Path(config.prepared_root).resolve(), Path(config.output_dir).resolve()):
        if output == protected or output in protected.parents or protected in output.parents:
            raise ValueError("profile output must be separate from data, orders and training")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("profile output exists; choose a new --profile-output")
    metadata = {"format": "dmt-yarn-profile", "version": 1, "stage": stage_name,
                "config": config.to_dict(), "plan": plan, "pid": os.getpid(),
                "tokens_per_update": plan["budget"]["tokens_per_update"],
                "microbatch_schedule": schedule, "activation_checkpointing": stage["activation_checkpointing"],
                "checkpointing_override": activation_checkpointing, "warmup_updates": warmup_updates,
                "measure_updates": measure_updates, "optimizer_policy": None,
                "input_hashes": {key: file_hash(Path(value)) for key, value in (
                    ("reference_config", config.reference_config), ("model_config", reference.model_config),
                    ("base_shapes", reference.base_shapes), ("data_reference_config", config.data_reference_config))},
                "source_sha256": {n: file_hash(PROJECT_ROOT / n) for n in (*RUNTIME_SOURCES, "training/yarn_profile.py")},
                "runtime": {"device": str(device), "torch_version": str(torch.__version__), "gpu_name": None},
                "notes": ["Fresh full target; real accumulated updates at stage peak LR.",
                          "Measured updates exclude initial compilation and Adam allocation.",
                          "If warmup-updates is zero, compilation/state allocation can be included in measurements.",
                          "Evaluation/checkpoint/export I/O and long-context quality are not measured."]}
    selected, phase, completed, rows = None, "device_setup", 0, []

    def receipt(status, **extra):
        result = {**metadata, "status": status, "phase": phase, "completed_updates": completed,
                  "measurements": list(rows), **_profile_memory(selected), **extra}
        write_json(output / "summary.json", result)
        return result

    receipt("RUNNING")
    try:
        selected = device_for(device, reference)
        metadata["runtime"].update(device=str(selected), gpu_name=torch.cuda.get_device_name(selected)
                                   if selected.type == "cuda" else None,
                                   total_memory_bytes=torch.cuda.get_device_properties(selected).total_memory
                                   if selected.type == "cuda" else None)
        phase = "data_loading"
        receipt("RUNNING")
        data = load_data(config)
        cursors = data.cursors()
        metadata["orders_sha256"] = data.order_sha256
        needed = {}
        for channel, batch in schedule:
            needed[channel] = needed.get(channel, 0) + batch * (warmup_updates + measure_updates)
        if any(count > len(data.orders[channel]) for channel, count in needed.items()):
            raise ValueError("prepared orders cannot supply the requested profile length")
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        if selected.type == "cuda":
            torch.cuda.manual_seed_all(config.seed)
        phase = "model_initialization"
        receipt("RUNNING")
        model = build_model(plan, reference, family, selected).train()
        optimizer = build_muadamw(model, learning_rate=reference.learning_rate, weight_decay=reference.weight_decay,
                                 betas=(reference.beta1, reference.beta2), eps=reference.eps)
        set_embedding_weight_decay(optimizer, model, reference.embedding_weight_decay)
        scales = [g["lr"] / reference.learning_rate for g in optimizer.param_groups]
        metadata["optimizer_policy"] = decay_summary(optimizer, model)
        for iteration in range(warmup_updates + measure_updates):
            phase = "warmup_update" if iteration < warmup_updates else "measured_update"
            if iteration == warmup_updates and selected.type == "cuda":
                torch.cuda.reset_peak_memory_stats(selected)
            receipt("RUNNING")
            synchronize(selected)
            began = time.perf_counter()
            cursors, loss, norm = train_update(model, optimizer, data, cursors, effective, index, reference,
                                              selected, base_lr=stage["lr"]["peak_base_lr"], lr_scales=scales)
            synchronize(selected)
            row = {"update": iteration + 1, "warmup": iteration < warmup_updates,
                   "wall_seconds": time.perf_counter() - began, "loss": loss, "grad_norm_before_clip": norm}
            print(json.dumps(row), flush=True)
            if iteration >= warmup_updates:
                rows.append(row)
            completed += 1
            receipt("RUNNING")
        phase = "complete"
        seconds = sum(r["wall_seconds"] for r in rows)
        return receipt("MEASURED", seconds_per_update=seconds / len(rows),
                       tokens_per_second=len(rows) * plan["budget"]["tokens_per_update"] / seconds)
    except BaseException as error:
        chain = _exception_chain(error)
        receipt(_failure_status(chain), last_error=f"{type(error).__name__}: {error}",
                exception_chain=[f"{type(e).__name__}: {e}" for e in chain])
        raise
