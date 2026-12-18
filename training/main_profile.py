"""Measure complete mixed updates using the actual main sampler and PI path."""

from __future__ import annotations

import json
import os
import random
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from hparam_search.mup_utils import build_muadamw
from model.position import set_position_scale
from .long_document_audit import PROJECT_ROOT, file_hash, write_json
from .main_config import load_plan
from .main_training import RUNTIME_SOURCES, autocast, build_model, device_for, microbatches, synchronize, train_update
from .ordered_data import OrderedData


def _profile_schedule(plan, index, micro_batch_size, gradient_accumulation_steps):
    if micro_batch_size is None and gradient_accumulation_steps is None:
        return microbatches(plan, index)
    for name, value in (("micro_batch_size", micro_batch_size),
                        ("gradient_accumulation_steps", gradient_accumulation_steps)):
        if value is not None and (type(value) is not int or value <= 0):
            raise ValueError(f"{name} must be a positive integer")
    stage = plan["stages"][index]
    length, unit = stage["sequence_length"], plan["budget"]["tokens_per_update"]
    if micro_batch_size is None:
        micro_batch_size = unit // (length * gradient_accumulation_steps)
    if gradient_accumulation_steps is None:
        gradient_accumulation_steps = unit // (length * micro_batch_size)
    if micro_batch_size * length * gradient_accumulation_steps != unit:
        raise ValueError("profile batch overrides must preserve tokens_per_update")
    if index == 0:
        return [("base4k", micro_batch_size)] * gradient_accumulation_steps
    if gradient_accumulation_steps % 4:
        raise ValueError("mixed profile accumulation must be a multiple of four for the 3:1 ratio")
    short_length = plan["stages"][0]["sequence_length"]
    short_batch, remainder = divmod(length * micro_batch_size, short_length)
    if remainder:
        raise ValueError("long/short microbatches must contain equal token counts")
    quarter = gradient_accumulation_steps // 4
    return [(f"long{length}", micro_batch_size)] * (3 * quarter) + [("short4k", short_batch)] * quarter


def _profile_update(model, optimizer, data, cursors, plan, index, reference, device, *,
                    base_lr, lr_scales, schedule):
    """Repartition the same ordered windows, weighting gradients by target count."""
    set_position_scale(model, plan["stages"][index]["rope"]["position_scale"])
    for group, scale in zip(optimizer.param_groups, lr_scales):
        group["lr"] = base_lr * scale
    optimizer.zero_grad(set_to_none=True)
    pending, losses, targets = dict(cursors), [], 0
    unit = plan["budget"]["tokens_per_update"]
    for name, count in schedule:
        inputs, labels = data.batch(name, pending[name], count, device)
        with autocast(reference, device):
            loss = model(inputs, labels)["loss"]
        if not torch.isfinite(loss).item():
            raise FloatingPointError("non-finite profiling loss; this update was not committed")
        weight = labels.numel() / unit
        (loss * weight).backward()
        pending[name] += count
        targets += labels.numel()
        losses.append(loss.detach() * weight)
    if targets != unit:
        raise ValueError("profile update did not contain the planned target count")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), reference.max_grad_norm or float("inf"),
                                         error_if_nonfinite=True)
    optimizer.step()
    return pending, float(torch.stack(losses).sum().item()), float(norm.item())


def _exception_chain(error):
    pending, seen, result = [error], set(), []
    while pending:
        current = pending.pop()
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        seen.add(id(current))
        result.append(current)
        pending.extend(getattr(current, name, None) for name in ("__cause__", "__context__", "inner_exception"))
    return result


def _failure_status(chain):
    if any(isinstance(error, (torch.OutOfMemoryError, MemoryError)) or
           any(term in str(error).lower() for term in ("out of memory", "outofmemory", "cublas_status_alloc_failed"))
           for error in chain):
        return "OOM"
    return "INTERRUPTED" if isinstance(chain[0], (KeyboardInterrupt, SystemExit)) else "ERROR"


def _profile_memory(device):
    result, errors = {}, {}
    for key, function in (("peak_allocated_bytes", torch.cuda.max_memory_allocated),
                          ("peak_reserved_bytes", torch.cuda.max_memory_reserved)):
        result[key] = None
        if device is not None and device.type == "cuda":
            try:
                result[key] = function(device)
            except Exception as error:
                errors[key] = f"{type(error).__name__}: {error}"
    if errors:
        result["memory_stats_errors"] = errors
    return result


def profile_mixed(config, *, stage_name, device="cuda", warmup_updates=2, measure_updates=3, output=None,
                  activation_checkpointing=None, micro_batch_size=None, gradient_accumulation_steps=None):
    if type(warmup_updates) is not int or warmup_updates < 0 or type(measure_updates) is not int or measure_updates < 1:
        raise ValueError("warmup must be nonnegative and measurement count positive")
    if activation_checkpointing is not None and type(activation_checkpointing) is not bool:
        raise ValueError("activation_checkpointing must be boolean or None")
    plan, reference, family = load_plan(config)
    # The prepared identity stays frozen. Only this scratch model's execution
    # setting changes; main training continues to use the validated reference.
    if activation_checkpointing is not None:
        reference = replace(reference, activation_checkpointing=activation_checkpointing)
    names = [stage["name"] for stage in plan["stages"]]
    if stage_name not in names:
        raise ValueError(f"unknown stage {stage_name}; choose from {names}")
    index = names.index(stage_name)
    stage = plan["stages"][index]
    schedule = _profile_schedule(plan, index, micro_batch_size, gradient_accumulation_steps)
    batch_override = micro_batch_size is not None or gradient_accumulation_steps is not None
    output = Path(output or f"training/profiles/exp16_mixed_{stage_name}").resolve()
    for protected in (Path(config.dataset_root).resolve(), Path(config.prepared_root).resolve(), Path(config.output_dir).resolve()):
        if output == protected or output in protected.parents or protected in output.parents:
            raise ValueError("mixed profile output must be separate from data/orders/training")
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError("mixed profile output exists; use a new --profile-output")
    metadata = {
        "format": "dmt-main-mixed-profile", "version": 1,
        "stage": stage_name, "position_scale": stage["rope"]["position_scale"],
        "microbatch_schedule": schedule, "warmup_updates": warmup_updates,
        "measure_updates": measure_updates, "tokens_per_update": plan["budget"]["tokens_per_update"],
        "profile_overrides": {"activation_checkpointing": activation_checkpointing,
                              "micro_batch_size": micro_batch_size,
                              "gradient_accumulation_steps": gradient_accumulation_steps},
        "effective_batch_settings": {"micro_batch_size": schedule[0][1],
                                     "gradient_accumulation_steps": len(schedule),
                                     "tokens_per_microbatch": stage["sequence_length"] * schedule[0][1],
                                     "tokens_per_update": plan["budget"]["tokens_per_update"]},
        "effective_model_settings": {
            "activation_checkpointing": reference.activation_checkpointing,
            "loss_chunk_tokens": reference.loss_chunk_tokens,
            "loss_checkpointing": True, "attention_backend": reference.attention_backend,
        },
        "orders_sha256": None, "config": config.to_dict(), "pid": os.getpid(),
        "profile_source_sha256": file_hash(Path(__file__)),
        "source_sha256": {name: file_hash(PROJECT_ROOT / name) for name in RUNTIME_SOURCES},
        "runtime": {"device": str(device), "torch_version": str(torch.__version__), "gpu_name": None},
        "notes": ["Fresh model, real accumulated optimizer updates; no training checkpoints.",
                  "Includes PI, real document windows and mixed-length gradient accumulation.",
                  "Batch overrides preserve full-update targets and the long/short token ratio.",
                  "Profile overrides apply only to this scratch model; prepared orders/config stay frozen.",
                  "RUNNING after process termination is incomplete, not proof of OOM or completion.",
                  "Progress receipt I/O is outside measured update time.",
                  "Does not measure evaluation/export/checkpoint I/O or long-context quality."],
    }
    selected, cursors, rows, completed = None, None, [], 0
    phase, attempted_update = "device_setup", None

    def receipt(status, **values):
        result = {**metadata, **_profile_memory(selected), "status": status, "phase": phase,
                  "attempted_update": attempted_update, "completed_updates": completed,
                  "cursors": cursors, "measurements": list(rows),
                  "tokens_per_second": None, "seconds_per_update": None, **values}
        write_json(output / "summary.json", result)
        return result

    # Persist before CUDA, data loading or compilation. SIGKILL cannot run an
    # exception handler; the last RUNNING receipt still identifies the attempt.
    receipt("RUNNING")
    print(json.dumps({"stage": stage_name, **metadata["effective_model_settings"], **metadata["effective_batch_settings"],
                      "warmup_updates": warmup_updates, "measure_updates": measure_updates}), flush=True)
    try:
        selected = device_for(device, reference)
        metadata["runtime"]["device"] = str(selected)
        if selected.type == "cuda":
            metadata["runtime"]["gpu_name"] = torch.cuda.get_device_name(selected)
        phase = "data_loading"
        receipt("RUNNING")
        data = OrderedData(config)
        cursors = data.cursors()
        metadata["orders_sha256"] = data.order_sha256
        needed = {}
        for name, count in schedule:
            needed[name] = needed.get(name, 0) + count * (warmup_updates + measure_updates)
        if any(count > len(data.orders[name]) for name, count in needed.items()):
            raise ValueError("prepared orders cannot supply this many profile updates")
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)
        if selected.type == "cuda":
            torch.cuda.manual_seed_all(config.seed)
        phase = "model_initialization"
        receipt("RUNNING")
        model = build_model(plan, reference, family, selected).train()
        phase = "optimizer_initialization"
        receipt("RUNNING")
        optimizer = build_muadamw(model, learning_rate=reference.learning_rate, weight_decay=reference.weight_decay,
                                 betas=(reference.beta1, reference.beta2), eps=reference.eps)
        scales = [g["lr"] / reference.learning_rate for g in optimizer.param_groups]
        for iteration in range(warmup_updates + measure_updates):
            phase = "warmup_update" if iteration < warmup_updates else "measured_update"
            attempted_update = iteration + 1
            if iteration == warmup_updates and selected.type == "cuda":
                torch.cuda.reset_peak_memory_stats(selected)
            receipt("RUNNING")
            synchronize(selected)
            began = time.perf_counter()
            options = {"base_lr": stage["lr"]["peak_base_lr"], "lr_scales": scales}
            if batch_override:
                cursors, loss, norm = _profile_update(model, optimizer, data, cursors, plan, index, reference,
                                                     selected, schedule=schedule, **options)
            else:
                cursors, loss, norm = train_update(model, optimizer, data, cursors, plan, index, reference,
                                                 selected, **options)
            synchronize(selected)
            seconds = time.perf_counter() - began
            row = {"update": iteration + 1, "warmup": iteration < warmup_updates,
                   "wall_seconds": seconds, "loss": loss, "grad_norm_before_clip": norm}
            print(json.dumps(row), flush=True)
            if iteration >= warmup_updates:
                rows.append(row)
            completed = iteration + 1
            receipt("RUNNING")
        phase = "result_finalization"
        seconds = sum(r["wall_seconds"] for r in rows)
        sinks = [layer.attention.sink_logit for layer in model.layers]
        if any(p.grad is None for p in sinks):
            raise AssertionError("profile lost sink gradients")
        result = receipt("MEASURED",
                         tokens_per_second=len(rows) * plan["budget"]["tokens_per_update"] / seconds,
                         seconds_per_update=seconds / len(rows),
                         sink_grad_norm_after_clip=float(torch.cat([p.grad.flatten() for p in sinks]).norm()))
    except BaseException as error:
        chain = _exception_chain(error)
        status = _failure_status(chain)
        receipt(status, failed_phase=phase, error=f"{type(error).__name__}: {error}",
                exception_chain=[{"type": type(item).__name__, "message": str(item)} for item in chain])
        print(json.dumps({"summary": str(output / "summary.json"), "status": status}), flush=True)
        raise
    print(json.dumps({"summary": str(output / "summary.json"), "tokens_per_second": result["tokens_per_second"]}), flush=True)
    return result
