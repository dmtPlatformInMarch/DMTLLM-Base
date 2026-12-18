"""Resumable equal-token batch trials, forked from a verified main checkpoint."""

from __future__ import annotations

import fcntl
import gc
import json
import os
import random
import signal
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from hparam_search.mup_utils import build_muadamw
from .batch_search_config import describe_search, request_identity as make_request_identity
from .checkpoint import latest_checkpoint, save_checkpoint, truncate_metrics
from .long_document_audit import PROJECT_ROOT, file_hash, write_json
from .main_config import MainConfig, load_plan, stage_position
from .main_profile import _exception_chain, _failure_status, _profile_memory, _profile_schedule, _profile_update
from .main_training import RUNTIME_SOURCES, build_model, device_for, evaluate_unique, synchronize
from .ordered_data import OrderedData, expected_cursors


def _parent_spec(main, plan, reference, data, device):
    options = main.to_dict()
    for name in ("output_dir", "prepared_root", "dataset_root", "design_plan", "reference_config"):
        options.pop(name)
    return {"config": options, "plan": plan, "orders_sha256": data.order_sha256,
            "model_config_sha256": file_hash(Path(reference.model_config)),
            "reference_config_sha256": file_hash(Path(main.reference_config)),
            "base_shapes_sha256": file_hash(Path(reference.base_shapes)), "device_type": device.type,
            "torch_version": str(torch.__version__),
            "source_sha256": {name: file_hash(PROJECT_ROOT / name) for name in RUNTIME_SOURCES}}


def run_batch_trial(config, batch_tokens, *, device="cuda", resume=False, max_updates=None):
    describe_search(config)
    if batch_tokens not in config.batch_tokens:
        raise ValueError("batch_tokens is not a configured candidate")
    total = config.additional_tokens // batch_tokens
    if max_updates is not None and (type(max_updates) is not int or not 0 < max_updates <= total):
        raise ValueError("max_updates must be a positive absolute trial update within its budget")
    root = Path(config.output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / "search.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another batch trial owns this search output") from error
        return _run_locked(config, batch_tokens, device, resume, max_updates)


def _run_locked(config, batch, requested_device, resume, max_updates):
    main = MainConfig.from_json(config.main_config)
    plan, reference, family = load_plan(main)
    directory = Path(config.output_dir).resolve() / f"batch_{batch}"
    directory.mkdir(parents=True, exist_ok=True)
    state_path, metrics, checkpoints = directory / "state.json", directory / "metrics.jsonl", directory / "checkpoints"
    if not resume and any((directory / name).exists() for name in ("state.json", "summary.json", "metrics.jsonl", "checkpoints")):
        raise FileExistsError("batch trial exists; use --resume or a new search output")
    previous = json.loads(state_path.read_text()) if state_path.exists() else None
    request_identity = make_request_identity(config, batch, torch.device(requested_device).type)
    if previous and previous.get("request_identity") != request_identity:
        raise ValueError("batch trial settings/code changed; use a new search output")
    source_step = config.expected_source_step
    source_unit = plan["budget"]["tokens_per_update"]
    source_tokens = source_step * source_unit
    total_updates = config.additional_tokens // batch
    stop_at = total_updates if max_updates is None else max_updates
    trial_plan = {**plan, "budget": {**plan["budget"], "tokens_per_update": batch}}
    schedule = _profile_schedule(trial_plan, 0, config.micro_batch_size, None)
    updates, cursors, initial_validation, last_validation, group_validation = 0, None, None, None, None
    total_train_seconds, timed_seconds, timed_tokens = 0.0, 0.0, 0
    selected, run_spec, source_lock = None, None, None
    phase, attempted_update = "device_setup", None
    historical_memory = {key: previous.get(key) if previous else None
                         for key in ("peak_allocated_bytes", "peak_reserved_bytes")}

    def state(status, **values):
        memory = _profile_memory(selected)
        for key in historical_memory:
            candidates = [v for v in (historical_memory[key], memory[key]) if v is not None]
            memory[key] = historical_memory[key] = max(candidates) if candidates else None
        result = {"format": "dmt-batch-trial", "version": 1, "experiment_number": config.experiment_number,
                  "status": status, "phase": phase, "pid": os.getpid(), "updated_unix_seconds": time.time(),
                  "device_type": torch.device(requested_device).type,
                  "request_identity": request_identity, "run_spec": run_spec, "batch_tokens": batch,
                  "micro_batch_size": config.micro_batch_size, "gradient_accumulation_steps": len(schedule),
                  "activation_checkpointing": config.activation_checkpointing, "loss_chunk_tokens": reference.loss_chunk_tokens,
                  "learning_rate": config.learning_rate, "output_mult": reference.output_mult,
                  "source_checkpoint": config.source_checkpoint, "source_step": source_step,
                  "source_tokens_seen": source_tokens, "trial_updates": updates,
                  "attempted_update": attempted_update, "total_trial_updates": total_updates,
                  "trial_tokens": updates * batch, "additional_tokens": config.additional_tokens,
                  "step": source_step + updates, "tokens_seen": source_tokens + updates * batch,
                  "cursors": cursors, "initial_validation": initial_validation,
                  "last_validation": last_validation, "group_validation": group_validation,
                  "total_train_seconds": total_train_seconds, "timed_train_tokens": timed_tokens,
                  "timed_train_seconds": timed_seconds,
                  "train_tokens_per_second": timed_tokens / timed_seconds if timed_seconds else None,
                  "last_error": None, **memory, **values}
        write_json(state_path, result)
        write_json(directory / "summary.json", result)
        return result

    def record(event, **values):
        row = {"event": event, "step": source_step + updates, "trial_updates": updates,
               "trial_tokens": updates * batch, "tokens_seen": source_tokens + updates * batch, **values}
        with metrics.open("a") as destination:
            destination.write(json.dumps(row, allow_nan=False) + "\n")
            destination.flush()
        print(json.dumps(row, allow_nan=False), flush=True)

    state("RUNNING")
    handlers, stopped = {}, False
    try:
        selected = device_for(requested_device, reference)
        phase = "data_loading"
        state("RUNNING")
        data = OrderedData(main)
        expected_parent_spec = _parent_spec(main, plan, reference, data, selected)
        phase = "source_checkpoint_verification"
        state("RUNNING")
        source = Path(config.source_checkpoint).resolve()
        if not source.is_file():
            raise FileNotFoundError(f"source checkpoint is missing: {source}")
        source_lock = (Path(main.output_dir) / "run.lock").open("a")
        try:
            fcntl.flock(source_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("stop the main trainer before forking its checkpoint") from error
        print("checking the source checkpoint hash; this reads the full checkpoint ...", flush=True)
        source_sha = file_hash(source)
        run_spec = {"request_identity": request_identity, "parent_run_spec": expected_parent_spec,
                    "source_checkpoint_sha256": source_sha, "source_step": source_step,
                    "source_tokens_seen": source_tokens, "batch_tokens": batch,
                    "additional_tokens": config.additional_tokens,
                    "schedule": "constant LR, restored Adam/RNG, no new warmup"}
        if previous and previous.get("run_spec") is not None and previous["run_spec"] != run_spec:
            raise ValueError("parent checkpoint/data/runtime differs from this trial")
        child_exists = (checkpoints / "latest.json").exists()
        phase = "checkpoint_loading"
        state("RUNNING")
        path = latest_checkpoint(checkpoints) if child_exists else source
        print(f"loading committed checkpoint on CPU: {path}", flush=True)
        restored = torch.load(path, map_location="cpu", weights_only=False)
        if child_exists:
            if ((restored.get("format"), restored.get("version")) != ("dmt-batch-search-checkpoint", 1)
                    or restored["run_spec"] != run_spec):
                raise ValueError("batch checkpoint identity differs from this trial")
            updates, cursors = restored["trial_updates"], restored["cursors"]
            if (not 0 <= updates <= total_updates or restored["step"] != source_step + updates
                    or restored["tokens_seen"] != source_tokens + updates * batch
                    or cursors != expected_cursors(plan, source_step + updates * batch // source_unit)):
                raise ValueError("batch checkpoint token/update/cursor counters do not match")
            initial_validation, last_validation = restored["initial_validation"], restored["last_validation"]
            group_validation = restored["group_validation"]
            total_train_seconds = restored["total_train_seconds"]
            timed_seconds, timed_tokens = restored["timed_train_seconds"], restored["timed_train_tokens"]
        else:
            if ((restored.get("format"), restored.get("version")) != ("dmt-main-checkpoint", 1)
                    or restored["run_spec"] != expected_parent_spec or restored["step"] != source_step
                    or restored["tokens_seen"] != source_tokens
                    or restored["cursors"] != expected_cursors(plan, source_step)
                    or tuple(restored["scheduler"]["position"]) != stage_position(plan, source_step)):
                raise ValueError("source main checkpoint config/data/runtime/stage does not match")
            cursors = dict(restored["cursors"])
        if updates > stop_at:
            raise ValueError("max_updates precedes the restored trial update")
        if previous and previous["status"] == "COMPLETE" and updates == total_updates:
            del restored
            phase = "complete"
            return state("COMPLETE")
        if metrics.exists():
            truncate_metrics(metrics, source_step + updates if child_exists else source_step - 1)
        phase = "model_restore"
        state("RUNNING")
        effective_reference = replace(reference, activation_checkpointing=config.activation_checkpointing)
        model = build_model(plan, effective_reference, family, selected, restored=restored["model"]).train()
        optimizer = build_muadamw(model, learning_rate=reference.learning_rate, weight_decay=reference.weight_decay,
                                 betas=(reference.beta1, reference.beta2), eps=reference.eps)
        lr_scales = [g["lr"] / reference.learning_rate for g in optimizer.param_groups]
        optimizer.load_state_dict(restored["optimizer"])
        random.setstate(restored["python_rng"])
        np.random.set_state(restored["numpy_rng"])
        torch.set_rng_state(restored["torch_rng"])
        if selected.type == "cuda":
            torch.cuda.set_rng_state_all(restored["cuda_rng"])
        del restored
        gc.collect()

        def evaluate():
            return evaluate_unique(model, data, "eval4k", data.state["evaluation"]["base4k"]["overall"],
                                   effective_reference, selected, batch_size=config.micro_batch_size)

        last_saved = updates if child_exists else -1

        def checkpoint_now():
            nonlocal last_saved
            synchronize(selected)
            saved = save_checkpoint(checkpoints, {
                "format": "dmt-batch-search-checkpoint", "version": 1, "run_spec": run_spec,
                "step": source_step + updates, "trial_updates": updates,
                "tokens_seen": source_tokens + updates * batch, "cursors": dict(cursors),
                "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all() if selected.type == "cuda" else [],
                "initial_validation": initial_validation, "last_validation": last_validation,
                "group_validation": group_validation, "total_train_seconds": total_train_seconds,
                "timed_train_seconds": timed_seconds, "timed_train_tokens": timed_tokens,
            }, keep=config.keep_checkpoints)
            last_saved = updates
            print(f"batch checkpoint committed: {saved}", flush=True)

        def request_stop(signum, frame):
            nonlocal stopped
            stopped = True
            print("stop requested; finishing the current complete optimizer update", flush=True)

        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, request_stop)
        if initial_validation is None:
            phase = "initial_validation"
            state("RUNNING")
            initial_validation = last_validation = evaluate()
            record("initial_validation", **initial_validation)
        session_updates = 0
        while updates < stop_at and not stopped:
            phase, attempted_update = "train_update", updates + 1
            state("RUNNING")
            print(f"batch {batch:,}: update {updates + 1}/{total_updates}, {len(schedule)} microbatches; first shape may compile ...",
                  flush=True)
            synchronize(selected)
            began = time.perf_counter()
            pending, loss, norm = _profile_update(model, optimizer, data, cursors, trial_plan, 0, effective_reference,
                                                 selected, base_lr=config.learning_rate, lr_scales=lr_scales,
                                                 schedule=schedule)
            synchronize(selected)
            seconds = time.perf_counter() - began
            cursors, updates = pending, updates + 1
            session_updates += 1
            if cursors != expected_cursors(plan, source_step + updates * batch // source_unit):
                raise AssertionError("batch trial consumed a different ordered token range")
            total_train_seconds += seconds
            counted = session_updates > config.timing_excluded_updates
            if counted:
                timed_tokens += batch
                timed_seconds += seconds
            record("train", loss=loss, grad_norm_before_clip=norm, wall_seconds=seconds,
                   base_lr=config.learning_rate, parameter_group_lrs=[g["lr"] for g in optimizer.param_groups],
                   counted_for_throughput=counted, train_tokens_per_second=batch / seconds)
            at_stop = updates == stop_at or stopped
            if updates * batch % config.eval_interval_tokens == 0 or at_stop:
                phase = "validation"
                state("RUNNING")
                last_validation = evaluate()
                record("validation", **last_validation)
            if updates == total_updates:
                phase = "group_validation"
                state("RUNNING")
                group_validation = {group: evaluate_unique(model, data, "eval4k", indices, effective_reference,
                                    selected, batch_size=config.micro_batch_size)
                                    for group, indices in data.state["evaluation"]["base4k"]["groups"].items()}
                record("validation_groups", groups=group_validation)
            if updates * batch % config.checkpoint_interval_tokens == 0 or at_stop:
                phase = "checkpoint_save"
                state("RUNNING")
                checkpoint_now()
            state("RUNNING")
        if last_saved != updates:
            phase = "validation"
            last_validation = evaluate()
            record("validation", **last_validation)
            phase = "checkpoint_save"
            checkpoint_now()
        phase = "complete" if updates == total_updates else "stopped"
        return state("COMPLETE" if updates == total_updates else "STOPPED")
    except BaseException as error:
        chain = _exception_chain(error)
        state(_failure_status(chain), last_error=f"{type(error).__name__}: {error}",
              exception_chain=[{"type": type(item).__name__, "message": str(item)} for item in chain])
        raise
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        if source_lock is not None:
            source_lock.close()
