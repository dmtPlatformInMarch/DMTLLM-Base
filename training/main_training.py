"""Single-GPU, stage-aware μP training with committed data cursors."""

from __future__ import annotations

import fcntl
import gc
import hashlib
import json
import math
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from mup import set_base_shapes

from hparam_search.mup_utils import build_muadamw
from model.decoder import TrainingDecoderLM
from model.position import set_position_scale
from .checkpoint import latest_checkpoint, save_checkpoint, truncate_metrics
from .long_document_audit import PROJECT_ROOT, file_hash, write_json
from .main_config import load_plan, stage_learning_rate, stage_position
from .main_export import export_stage
from .ordered_data import OrderedData, expected_cursors


RUNTIME_SOURCES = (
    "training/main_training.py", "training/main_config.py", "training/main_export.py",
    "training/ordered_data.py", "training/data_budget.py", "training/data.py", "training/checkpoint.py",
    "training/long_document_audit.py", "model/decoder.py", "model/attention.py", "model/sink_lse.py",
    "model/position.py", "hparam_search/model.py", "hparam_search/mup_utils.py", "hparam_search/config.py",
)


def device_for(requested, reference):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("main training supports one process/GPU")
    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable")
        index = device.index if device.index is not None else torch.cuda.current_device()
        torch.cuda.set_device(index)
        device = torch.device("cuda", index)
        if reference.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 is unavailable")
    elif device.type != "cpu" or reference.precision != "fp32" or reference.attention_backend != "reference":
        raise ValueError("CPU smoke tests require fp32/reference")
    return device


def autocast(reference, device):
    return torch.autocast(device.type, dtype=torch.bfloat16,
                          enabled=reference.precision == "bf16" and device.type == "cuda")


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def build_model(plan, reference, family, device, *, restored=None):
    shape = family.shape(reference.width, max_seq_len=family.max_seq_len, init_mult=reference.init_mult,
                         input_mult=reference.input_mult, attn_mult=reference.attn_mult, output_mult=reference.output_mult)
    model = TrainingDecoderLM(shape, attention_backend=reference.attention_backend,
                              activation_checkpointing=reference.activation_checkpointing,
                              loss_chunk_tokens=reference.loss_chunk_tokens)
    model = set_base_shapes(model, reference.base_shapes, rescale_params=restored is None)
    if restored is not None:
        model.load_state_dict(restored, strict=True)
    elif reference.init_mult != 1:
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.ndim >= 2:
                    parameter.mul_(reference.init_mult)
    set_position_scale(model, 1)
    return model.to(device)


def microbatches(plan, stage_index):
    stage = plan["stages"][stage_index]
    if stage_index == 0:
        return [("base4k", stage["long_micro_batch_size"])] * 4
    return [(f"long{stage['sequence_length']}", stage["long_micro_batch_size"])] * 3 + [
        ("short4k", stage["short_micro_batch_size"])]


def train_update(model, optimizer, data, cursors, plan, stage_index, reference, device, *, base_lr, lr_scales):
    stage = plan["stages"][stage_index]
    set_position_scale(model, stage["rope"]["position_scale"])
    for group, scale in zip(optimizer.param_groups, lr_scales):
        group["lr"] = base_lr * scale
    optimizer.zero_grad(set_to_none=True)
    pending = dict(cursors)
    losses = []
    for name, count in microbatches(plan, stage_index):
        inputs, labels = data.batch(name, pending[name], count, device)
        with autocast(reference, device):
            loss = model(inputs, labels)["loss"]
        if not torch.isfinite(loss).item():
            raise FloatingPointError("non-finite training loss; this update was not committed")
        (loss / 4).backward()
        pending[name] += count
        losses.append(loss.detach())
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), reference.max_grad_norm or float("inf"),
                                         error_if_nonfinite=True)
    optimizer.step()
    # The caller commits these cursors only after the full optimizer step succeeds.
    return pending, float(torch.stack(losses).mean().item()), float(norm.item())


@torch.no_grad()
def evaluate_unique(model, data, name, indices, reference, device, *, batch_size):
    if not indices:
        return {"loss": None, "tokens": 0, "unique_windows": 0}
    was_training = model.training
    model.eval()
    loss_sum, tokens = 0.0, 0
    try:
        for start in range(0, len(indices), batch_size):
            inputs, labels = data.examples(name, indices[start:start + batch_size], device)
            with autocast(reference, device):
                number = float(model(inputs, labels)["loss"].item())
            if not math.isfinite(number):
                raise FloatingPointError("non-finite fixed validation loss")
            count = labels.numel()
            loss_sum += number * count
            tokens += count
    finally:
        model.train(was_training)
    return {"loss": loss_sum / tokens, "tokens": tokens, "unique_windows": len(indices)}


def run_main(config, *, device="cuda", resume=False, max_steps=None):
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
    data = OrderedData(config)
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
        if ((restored.get("format"), restored.get("version")) != ("dmt-main-checkpoint", 1)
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
                  "run_spec": spec, "last_validation": last_validation, "last_error": error}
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
            "format": "dmt-main-checkpoint", "version": 1, "run_spec": spec,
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
        while step < stop_at and not stopped:
            index, local = stage_position(plan, step)
            stage = plan["stages"][index]
            if local == 0:
                record("stage_start", stage=stage["name"], position_scale=stage["rope"]["position_scale"])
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
