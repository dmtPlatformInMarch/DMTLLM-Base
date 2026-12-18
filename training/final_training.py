"""100B training with token-weighted accumulation and per-stage checkpointing.

The v1 trainer and order implementation are kept intact for old checkpoints.
"""

from __future__ import annotations

import fcntl
import gc
import hashlib
import json
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch

from hparam_search.mup_utils import build_muadamw
from hparam_search.optimizer_policy import decay_summary, set_embedding_weight_decay
from model.position import set_position_scale
from .checkpoint import latest_checkpoint, save_checkpoint, truncate_metrics
from .long_document_audit import PROJECT_ROOT, file_hash, write_json
from .final_config import RUNTIME_SOURCES, load_plan, stage_learning_rate, stage_position, microbatches, expected_cursors
from .final_data import load_data
from .main_export import export_stage
from .main_training import autocast, build_model, device_for, evaluate_unique, synchronize


def train_update(model, optimizer, data, cursors, plan, stage_index, reference, device, *, base_lr, lr_scales):
    stage = plan["stages"][stage_index]
    model.activation_checkpointing = stage["activation_checkpointing"]
    set_position_scale(model, stage["rope"]["position_scale"])
    for group, scale in zip(optimizer.param_groups, lr_scales):
        group["lr"] = base_lr * scale
    optimizer.zero_grad(set_to_none=True)
    pending, losses, targets = dict(cursors), [], 0
    unit = plan["budget"]["tokens_per_update"]
    for channel, count in microbatches(plan, stage_index):
        inputs, labels = data.batch(channel, pending[channel], count, device)
        with autocast(reference, device):
            loss = model(inputs, labels)["loss"]
        if not torch.isfinite(loss).item():
            raise FloatingPointError("non-finite final training loss; update was not committed")
        amount = labels.numel()
        weight = amount / unit
        (loss * weight).backward()
        losses.append(loss.detach() * weight)
        pending[channel] += count
        targets += amount
    if targets != unit:
        raise ValueError("final update did not contain the planned target count")
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), reference.max_grad_norm or float("inf"),
                                         error_if_nonfinite=True)
    optimizer.step()
    return pending, float(torch.stack(losses).sum().item()), float(norm.item())


def run_final(config, *, device="cuda", resume=False, max_steps=None):
    plan, reference, family = load_plan(config)
    if not plan["budget"]["planned_tokens"]:
        return {"status": "disabled", "step": 0, "tokens_seen": 0}
    if max_steps is not None and (type(max_steps) is not int or max_steps <= 0):
        raise ValueError("max_steps must be positive")
    device = device_for(device, reference)
    output = Path(config.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another main trainer owns this output") from error
        return _run_locked(config, plan, reference, family, device, output, resume, max_steps)


def _run_locked(config, plan, reference, family, device, output, resume, max_steps):
    metrics, checkpoints = output / "metrics.jsonl", output / "checkpoints"
    if not resume and any((output / name).exists() for name in ("state.json", "metrics.jsonl", "checkpoints", "exports")):
        raise FileExistsError("main output contains a run; use --resume or a new output directory")
    print("loading fixed data orders and checking their hashes ...", flush=True)
    data = load_data(config)
    options = config.to_dict()
    for name in ("output_dir", "prepared_root", "dataset_root", "design_plan", "reference_config"):
        options.pop(name)
    spec = {
        "config": options, "plan": plan, "orders_sha256": data.order_sha256,
        "model_config_sha256": file_hash(Path(reference.model_config)),
        "reference_config_sha256": file_hash(Path(config.reference_config)),
        "base_shapes_sha256": file_hash(Path(reference.base_shapes)),
        "device_type": device.type, "torch_version": str(torch.__version__),
        "source_sha256": {name: file_hash(PROJECT_ROOT / name) for name in RUNTIME_SOURCES},
    }
    run_identity = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    restored = None
    step, cursors = 0, data.cursors()
    if resume:
        print("loading committed main checkpoint ...", flush=True)
        restored = torch.load(latest_checkpoint(checkpoints), map_location="cpu", weights_only=False)
        if ((restored.get("format"), restored.get("version")) != ("dmt-final-checkpoint", 1)
                or restored["run_spec"] != spec):
            raise ValueError("main checkpoint plan/data/config/runtime does not match")
        step, cursors = restored["step"], restored["cursors"]
        if (restored["tokens_seen"] != step * plan["budget"]["tokens_per_update"]
                or cursors != expected_cursors(plan, step)
                or restored["scheduler"]["position"] != stage_position(plan, step)):
            raise ValueError("checkpoint stage/cursor/update counters do not match")
    stop_at = min(plan["budget"]["total_updates"], max_steps or plan["budget"]["total_updates"])
    if step > stop_at:
        raise ValueError("max_steps precedes the restored update")
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    print("building main model and μP optimizer ...", flush=True)
    model = build_model(plan, reference, family, device, restored=None if restored is None else restored["model"])
    optimizer = build_muadamw(model, learning_rate=reference.learning_rate, weight_decay=reference.weight_decay,
                             betas=(reference.beta1, reference.beta2), eps=reference.eps)
    set_embedding_weight_decay(optimizer, model, reference.embedding_weight_decay)
    lr_scales = [group["lr"] / reference.learning_rate for group in optimizer.param_groups]
    last_validation = None
    if restored is not None:
        optimizer.load_state_dict(restored["optimizer"])
        random.setstate(restored["python_rng"])
        np.random.set_state(restored["numpy_rng"])
        torch.set_rng_state(restored["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(restored["cuda_rng"])
        last_validation = restored["last_validation"]
        del restored
        gc.collect()
        truncate_metrics(metrics, step)
    unit = plan["budget"]["tokens_per_update"]
    last_saved = -1
    stopped = False
    started = time.perf_counter()
    losses, seconds = [], 0.0

    def state(status, error=None):
        stage_index, update = stage_position(plan, step)
        result = {"experiment_number": config.experiment_number, "status": status, "step": step,
                  "tokens_seen": step * unit, "total_steps": plan["budget"]["total_updates"],
                  "planned_train_tokens": plan["budget"]["planned_tokens"], "stage_index": stage_index,
                  "stage_update": update, "cursors": cursors, "run_identity": run_identity,
                  "run_spec": spec, "last_validation": last_validation, "last_error": error,
                  "optimizer_policy": decay_summary(optimizer, model)}
        write_json(output / "state.json", result)
        return result

    def record(event, **values):
        row = {"event": event, "step": step, "tokens_seen": step * unit, **values}
        with metrics.open("a") as destination:
            destination.write(json.dumps(row, allow_nan=False) + "\n")
            destination.flush()
        print(json.dumps(row, allow_nan=False), flush=True)

    def checkpoint_now():
        nonlocal last_saved
        synchronize(device)
        save_checkpoint(checkpoints, {
            "format": "dmt-final-checkpoint", "version": 1, "run_spec": spec,
            "step": step, "tokens_seen": step * unit, "cursors": dict(cursors),
            "scheduler": {"position": stage_position(plan, step), "last_lrs": [g["lr"] for g in optimizer.param_groups]},
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "last_validation": last_validation,
        }, keep=config.keep_checkpoints)
        last_saved = step
        print(f"main checkpoint committed at update {step:,}", flush=True)

    def export(index):
        stage = plan["stages"][index]
        return export_stage(model, stage, step, output / "exports" / stage["name"], family=family,
                            reference=reference, tokenizer=data.state["tokenizer"], run_identity=run_identity)

    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True
        print("stop requested; committing the current complete optimizer update", flush=True)

    handlers = {}
    for sig in (signal.SIGINT, signal.SIGTERM):
        handlers[sig] = signal.signal(sig, request_stop)
    try:
        # A crash between a boundary checkpoint and export can recover from it.
        boundary = 0
        for index, stage in enumerate(plan["stages"]):
            boundary += stage["updates"]
            if step == boundary and config.export_stages:
                set_position_scale(model, stage["rope"]["position_scale"])
                export(index)
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        state("running")
        record("optimizer_policy", **decay_summary(optimizer, model))
        while step < stop_at and not stopped:
            index, local = stage_position(plan, step)
            stage = plan["stages"][index]
            if local == 0:
                record("stage_start", stage=stage["name"], position_scale=stage["rope"]["position_scale"],
                       activation_checkpointing=stage["activation_checkpointing"],
                       gradient_accumulation_steps=stage["gradient_accumulation_steps"], tokens_per_update=unit)
            synchronize(device)
            began = time.perf_counter()
            base_lr = stage_learning_rate(stage, local)
            if step == 0 or local == 0:
                print(f"starting {stage['name']} update; the first shape may compile ...", flush=True)
            pending, loss, norm = train_update(model, optimizer, data, cursors, plan, index, reference, device,
                                              base_lr=base_lr, lr_scales=lr_scales)
            cursors = pending
            step += 1
            if cursors != expected_cursors(plan, step):
                raise AssertionError("committed data cursor differs from the completed updates")
            synchronize(device)
            seconds += time.perf_counter() - began
            losses.append(loss)
            end_stage = local + 1 == stage["updates"]
            at_stop = step == stop_at or stopped
            if step % config.log_interval == 0 or end_stage or at_stop:
                sink = [layer.attention.sink_logit for layer in model.layers]
                if any(p.grad is None for p in sink):
                    raise AssertionError("missing learned-sink gradient")
                record("train", stage=stage["name"], stage_update=local + 1,
                       loss=sum(losses) / len(losses), mean_updates=len(losses), base_lr=base_lr,
                       parameter_group_lrs=[g["lr"] for g in optimizer.param_groups],
                       parameter_group_weight_decays=[g["weight_decay"] for g in optimizer.param_groups],
                       activation_checkpointing=model.activation_checkpointing,
                       grad_norm_before_clip=norm, sink_grad_norm_after_clip=float(torch.cat([p.grad.flatten() for p in sink]).norm()),
                       sink_logit_min=float(min(p.detach().min() for p in sink)),
                       sink_logit_max=float(max(p.detach().max() for p in sink)),
                       train_tokens_per_second=len(losses) * unit / seconds,
                       elapsed_seconds=time.perf_counter() - started,
                       peak_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                       peak_reserved_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0)
                losses, seconds = [], 0.0
            if step % config.eval_interval == 0 or end_stage or at_stop:
                evaluation = data.state["evaluation"]["base4k"]
                last_validation = evaluate_unique(model, data, "eval4k", evaluation["overall"], reference, device,
                                                  batch_size=stage["short_micro_batch_size"])
                record("validation", stage=stage["name"], context=plan["stages"][0]["sequence_length"], **last_validation)
                if index:
                    name = f"validation{stage['sequence_length']}"
                    long_result = evaluate_unique(model, data, name, data.state["evaluation"][name]["overall"],
                                                   reference, device, batch_size=stage["long_micro_batch_size"])
                    record("validation_long", stage=stage["name"], context=stage["sequence_length"], **long_result)
            if config.group_eval_tokens and (step % config.group_eval_interval == 0 or end_stage):
                groups = {group: evaluate_unique(model, data, "eval4k", ids, reference, device,
                          batch_size=stage["short_micro_batch_size"])
                          for group, ids in data.state["evaluation"]["base4k"]["groups"].items()}
                record("validation_groups", stage=stage["name"], groups=groups)
                if index:
                    name = f"validation{stage['sequence_length']}"
                    groups = {group: evaluate_unique(model, data, name, ids, reference, device,
                              batch_size=stage["long_micro_batch_size"])
                              for group, ids in data.state["evaluation"][name]["groups"].items()}
                    record("validation_long_groups", stage=stage["name"], context=stage["sequence_length"], groups=groups)
            if step % config.checkpoint_interval == 0 or end_stage or at_stop:
                checkpoint_now()
            if end_stage:
                if config.export_stages:
                    export(index)
                record("stage_complete", stage=stage["name"], position_scale=stage["rope"]["position_scale"])
            if step % config.log_interval == 0 or end_stage or at_stop:
                state("running")
        if last_saved != step:
            checkpoint_now()
        return state("complete" if step == plan["budget"]["total_updates"] else "stopped")
    except BaseException as error:
        # Never serialize mutated weights or uncommitted cursors from a failed update.
        state("failed", f"{type(error).__name__}: {error}")
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
