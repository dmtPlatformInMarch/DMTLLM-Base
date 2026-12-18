"""Short proxy-model grid search whose μP hyperparameters transfer by width."""

from __future__ import annotations

import gc
import hashlib
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from .config import SearchConfig
from .data import PackedTokenStream, TokenStream
from .mup_utils import build_muadamw, build_mup_model
from .trials import iter_trials
from .search_state import (
    SEARCH_RESULT_FORMAT,
    SEARCH_RESULT_VERSION,
    EvaluationRecord,
    Trial,
    TrialResult,
    load_resume_state,
    timestamp_utc,
    trial_key,
    write_json_atomic,
)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return device


def _autocast(device: torch.device, precision: str):
    enabled = device.type == "cuda" and precision == "bf16"
    return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)


def _schedule_multiplier(step: int, *, warmup_steps: int, total_steps: int) -> float:
    if warmup_steps and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(max(progress, 0.0), 1.0)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate(
    model: torch.nn.Module,
    stream: TokenStream | PackedTokenStream,
    *,
    batches: int,
    batch_size: int,
    sequence_length: int,
    seed: int,
    device: torch.device,
    precision: str,
) -> float:
    model.eval()
    generator = np.random.default_rng(seed)
    losses = []
    for _ in range(batches):
        input_ids, labels = stream.sample_batch(
            split="validation",
            batch_size=batch_size,
            sequence_length=sequence_length,
            generator=generator,
            device=device,
        )
        with _autocast(device, precision):
            losses.append(float(model(input_ids, labels)["loss"].item()))
    model.train()
    return sum(losses) / len(losses)


def run_trial(
    trial: Trial,
    config: SearchConfig,
    *,
    stream: TokenStream | PackedTokenStream,
    base_shapes: Path,
    device: torch.device,
    precision: str,
    on_evaluation: Callable[[EvaluationRecord], None] | None = None,
) -> TrialResult:
    torch.manual_seed(trial.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(trial.seed)
    generator = np.random.default_rng(trial.seed)

    shape = config.family.shape(
        trial.width,
        max_seq_len=config.sequence_length,
        init_mult=trial.init_mult,
        input_mult=trial.input_mult,
        attn_mult=trial.attn_mult,
        output_mult=trial.output_mult,
    )
    model = build_mup_model(shape, base_shapes).to(device)
    optimizer = build_muadamw(
        model,
        learning_rate=trial.learning_rate,
        weight_decay=trial.weight_decay,
        betas=(config.beta1, config.beta2),
        eps=config.eps,
    )
    # LambdaLR multiplies each refined μP parameter group's own base LR. It
    # does not overwrite width-scaled group rates with an absolute value.
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: _schedule_multiplier(
            step,
            warmup_steps=config.warmup_steps,
            total_steps=config.steps,
        ),
    )

    started = time.perf_counter()
    best_validation_loss = float("inf")
    final_validation_loss = float("inf")
    final_training_loss = float("inf")
    history: list[EvaluationRecord] = []
    training_loss_sum = 0.0
    training_steps = 0
    for step in range(1, config.steps + 1):
        input_ids, labels = stream.sample_batch(
            split="train",
            batch_size=config.batch_size,
            sequence_length=config.sequence_length,
            generator=generator,
            device=device,
        )
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device, precision):
            loss = model(input_ids, labels)["loss"]
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}: {loss.item()}")
        loss.backward()
        should_evaluate = step % config.eval_interval == 0 or step == config.steps
        if should_evaluate:
            # Capture the rates used by this update, before scheduler.step()
            # advances them to the next training step.
            parameter_group_lrs = [float(group["lr"]) for group in optimizer.param_groups]
            lr_multiplier = parameter_group_lrs[0] / scheduler.base_lrs[0]
        optimizer.step()
        scheduler.step()
        final_training_loss = float(loss.item())
        training_loss_sum += final_training_loss
        training_steps += 1

        if should_evaluate:
            final_validation_loss = evaluate(
                model,
                stream,
                batches=config.eval_batches,
                batch_size=config.batch_size,
                sequence_length=config.sequence_length,
                seed=config.effective_validation_seed,
                device=device,
                precision=precision,
            )
            if not math.isfinite(final_validation_loss):
                raise FloatingPointError(
                    f"non-finite validation loss at step {step}: {final_validation_loss}"
                )
            best_validation_loss = min(best_validation_loss, final_validation_loss)
            record = EvaluationRecord(
                step=step,
                tokens_seen=step * config.batch_size * config.sequence_length,
                training_loss=final_training_loss,
                mean_training_loss=training_loss_sum / training_steps,
                mean_training_steps=training_steps,
                validation_loss=final_validation_loss,
                learning_rate=trial.learning_rate * lr_multiplier,
                lr_multiplier=lr_multiplier,
                parameter_group_lrs=parameter_group_lrs,
                elapsed_seconds=time.perf_counter() - started,
            )
            history.append(record)
            if on_evaluation is not None:
                on_evaluation(record)
            training_loss_sum = 0.0
            training_steps = 0

    return TrialResult(
        trial=trial,
        parameters=shape.estimated_parameters,
        best_validation_loss=best_validation_loss,
        final_validation_loss=final_validation_loss,
        final_training_loss=final_training_loss,
        elapsed_seconds=time.perf_counter() - started,
        tokens_seen=config.steps * config.batch_size * config.sequence_length,
        history=history,
    )


def _sha256(path: Path, *, chunk_bytes: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        while chunk := source.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def _search_input(
    stream: TokenStream | PackedTokenStream,
    *,
    dataset_root: Path | None,
    tokens: Path | None,
    groups: tuple[str, ...] | None,
    require_complete_dataset: bool,
) -> tuple[dict[str, object], dict[str, object]]:
    if dataset_root is not None:
        assert isinstance(stream, PackedTokenStream)
        summary = stream.summary()
        description: dict[str, object] = {
            "type": "packed-dataset",
            "root": str(Path(dataset_root).expanduser().resolve()),
            "groups": list(groups) if groups else None,
            "sampling": "uniform-with-replacement-over-aligned-windows",
            "summary": summary,
        }
        identity: dict[str, object] = {
            "type": "packed-dataset",
            "manifest_sha256": stream.manifest_sha256,
            "groups": list(stream.datasets["train"].groups),
            "require_complete": require_complete_dataset,
        }
        return description, identity

    assert tokens is not None and isinstance(stream, TokenStream)
    token_path = Path(tokens).expanduser().resolve()
    stat = token_path.stat()
    description = {
        "type": "raw-token-stream",
        "path": str(token_path),
    }
    identity = {
        "type": "raw-token-stream",
        "path": str(token_path),
        "bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }
    return description, identity


def _payload(
    *,
    config: SearchConfig,
    base_shapes: Path,
    input_description: dict[str, object],
    device: torch.device,
    precision: str,
    run_spec: dict[str, object],
    planned_trials: int,
    results: list[TrialResult],
    status: str,
    created_at: str,
    last_error: dict[str, object] | None = None,
    active_trial: dict[str, object] | None = None,
) -> dict[str, object]:
    return {
        "format": SEARCH_RESULT_FORMAT,
        "version": SEARCH_RESULT_VERSION,
        "experiment_number": config.experiment_number,
        "validation_seed": config.effective_validation_seed,
        "status": status,
        "completed": status == "complete",
        "created_at": created_at,
        "updated_at": timestamp_utc(),
        "planned_trials": planned_trials,
        "completed_trials": len(results),
        "config": config.to_dict(),
        "base_shapes": str(base_shapes),
        "input": input_description,
        "device": str(device),
        "precision": precision,
        "run_spec": run_spec,
        "last_error": last_error,
        "active_trial": active_trial,
        "results": [result.to_dict() for result in results],
    }


def run_search(
    config: SearchConfig,
    *,
    tokens: Path | None,
    dataset_root: Path | None,
    groups: tuple[str, ...] | None,
    require_complete_dataset: bool,
    base_shapes: Path,
    output_path: Path,
    device_name: str = "auto",
    precision: str = "bf16",
    resume: bool = False,
    overwrite: bool = False,
    progress: Callable[[str], None] | None = None,
) -> list[TrialResult]:
    if precision not in {"fp32", "bf16"}:
        raise ValueError("precision must be fp32 or bf16")
    device = resolve_device(device_name)
    if (tokens is None) == (dataset_root is None):
        raise ValueError("provide exactly one of tokens or dataset_root")
    stream: TokenStream | PackedTokenStream
    if dataset_root is not None:
        stream = PackedTokenStream(
            dataset_root,
            sequence_length=config.sequence_length,
            groups=groups,
            require_complete=require_complete_dataset,
        )
    else:
        assert tokens is not None
        stream = TokenStream(tokens)
    stream.validate_token_range(config.family.vocab_size)
    output_path = Path(output_path).expanduser().resolve()
    base_shapes = Path(base_shapes).expanduser().resolve()
    if not base_shapes.is_file():
        raise FileNotFoundError(f"base-shape file does not exist: {base_shapes}")
    if resume and overwrite:
        raise ValueError("resume and overwrite cannot be enabled together")
    planned = iter_trials(config)
    input_description, input_identity = _search_input(
        stream,
        dataset_root=dataset_root,
        tokens=tokens,
        groups=groups,
        require_complete_dataset=require_complete_dataset,
    )
    run_spec: dict[str, object] = {
        "config": config.to_dict(),
        "base_shapes_sha256": _sha256(base_shapes),
        "input": input_identity,
        "device_type": device.type,
        "precision": precision,
    }

    created_at = timestamp_utc()
    results: list[TrialResult] = []
    if output_path.exists():
        if resume:
            existing, results = load_resume_state(
                output_path,
                expected_run_spec=run_spec,
                planned_trials=planned,
            )
            created_at = str(existing.get("created_at", created_at))
        elif not overwrite:
            raise FileExistsError(
                f"search output already exists: {output_path}; use --resume to "
                "continue it or --overwrite to replace it"
            )
    elif resume and progress is not None:
        progress(f"no prior state at {output_path}; starting a new search")

    completed = {trial_key(result.trial) for result in results}
    active_trial: dict[str, object] | None = None

    def save_state(
        status: str, *, last_error: dict[str, object] | None = None
    ) -> None:
        write_json_atomic(
            output_path,
            _payload(
                config=config,
                base_shapes=base_shapes,
                input_description=input_description,
                device=device,
                precision=precision,
                run_spec=run_spec,
                planned_trials=len(planned),
                results=results,
                status=status,
                created_at=created_at,
                last_error=last_error,
                active_trial=active_trial,
            ),
        )

    save_state("running")
    if progress is not None:
        if config.experiment_number is not None:
            progress(f"experiment {config.experiment_number:02d}")
        progress(
            f"search state: {len(results)}/{len(planned)} trials complete; "
            f"saving to {output_path}"
        )

    for index, trial in enumerate(planned, start=1):
        if trial_key(trial) in completed:
            if progress is not None:
                progress(f"[{index}/{len(planned)}] already complete; skipping")
            continue
        if progress is not None:
            progress(
                f"[{index}/{len(planned)}] width={trial.width} "
                f"lr={trial.learning_rate:g} wd={trial.weight_decay:g} "
                f"output_mult={trial.output_mult:g} seed={trial.seed} starting"
            )
        active_history: list[dict[str, object]] = []
        active_trial = {"trial": asdict(trial), "history": active_history}
        save_state("running")

        def on_evaluation(record: EvaluationRecord) -> None:
            active_history.append(record.to_dict())
            save_state("running")
            if progress is not None:
                progress(
                    f"[{index}/{len(planned)}] step={record.step}/{config.steps} "
                    f"lr={record.learning_rate:.6g} "
                    f"train={record.training_loss:.6f} "
                    f"train-mean={record.mean_training_loss:.6f} "
                    f"validation={record.validation_loss:.6f}"
                )

        try:
            result = run_trial(
                trial,
                config,
                stream=stream,
                base_shapes=base_shapes,
                device=device,
                precision=precision,
                on_evaluation=on_evaluation,
            )
        except (Exception, KeyboardInterrupt) as error:
            save_state(
                "failed",
                last_error={
                    "trial": asdict(trial),
                    "type": type(error).__name__,
                    "message": str(error),
                    "at": timestamp_utc(),
                },
            )
            raise
        finally:
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        results.append(result)
        completed.add(trial_key(trial))
        active_trial = None
        save_state("running")
        if progress is not None:
            progress(
                f"[{index}/{len(planned)}] saved; "
                f"best validation loss={result.best_validation_loss:.6f}"
            )

    save_state("complete")
    return results
