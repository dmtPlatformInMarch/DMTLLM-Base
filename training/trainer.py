"""Single-GPU BF16 pilot: accumulation, evaluation and exact checkpoint resume."""

from __future__ import annotations

import bisect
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

from hparam_search.config import SearchConfig
from hparam_search.data import PackedTokenStream
from hparam_search.mup_utils import build_muadamw
from hparam_search.optimizer_policy import decay_summary, set_embedding_weight_decay
from hparam_search.search_state import write_json_atomic
from model.decoder import TrainingDecoderLM
from .checkpoint import latest_checkpoint, save_checkpoint, truncate_metrics
from .config import TrainingConfig, schedule_multiplier


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _autocast(config: TrainingConfig, device: torch.device):
    return torch.autocast(
        device_type=device.type, dtype=torch.bfloat16,
        enabled=config.precision == "bf16" and device.type == "cuda",
    )


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _group_batch(stream, group, generator, batch_size, device):
    dataset = stream.datasets["validation"]
    spans = []
    group_ends = []
    total = 0
    global_offset = 0
    for shard in dataset.shards:
        if shard.group == group:
            spans.append(global_offset)
            total += shard.windows
            group_ends.append(total)
        global_offset += shard.windows
    if total == 0:
        return None
    windows = []
    for index in generator.integers(0, total, size=batch_size):
        span = bisect.bisect_right(group_ends, int(index))
        before = group_ends[span - 1] if span else 0
        windows.append(dataset[spans[span] + int(index) - before])
    tokens = torch.stack(windows).to(device)
    return tokens[:, :-1], tokens[:, 1:]


@torch.no_grad()
def evaluate(model, stream, config, device, *, group: str | None = None) -> dict:
    seed = config.validation_seed
    if group is not None:
        seed += int.from_bytes(hashlib.sha256(group.encode()).digest()[:4], "little")
    generator = np.random.default_rng(seed)
    requested = config.eval_tokens if group is None else config.group_eval_tokens
    batch_tokens = config.micro_batch_size * config.sequence_length
    batches = (requested + batch_tokens - 1) // batch_tokens
    was_training = model.training
    model.eval()
    losses = []
    try:
        for _ in range(batches):
            if group is None:
                pair = stream.sample_batch(
                    split="validation", batch_size=config.micro_batch_size,
                    sequence_length=config.sequence_length, generator=generator, device=device,
                )
            else:
                pair = _group_batch(stream, group, generator, config.micro_batch_size, device)
                if pair is None:
                    return {"loss": None, "tokens": 0}
            with _autocast(config, device):
                loss = model(*pair)["loss"]
            number = float(loss.item())
            if not math.isfinite(number):
                raise FloatingPointError(f"non-finite validation loss for {group or 'overall'}")
            losses.append(number)
    finally:
        model.train(was_training)
    return {"loss": sum(losses) / len(losses), "tokens": batches * batch_tokens}


def run_training(
    config: TrainingConfig, *, device: str = "cuda", resume: bool = False,
    max_steps: int | None = None,
) -> dict:
    """max_steps stops at a completed update without changing the LR schedule."""
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("this trainer supports one process/GPU; do not launch with torchrun")
    if max_steps is not None and (type(max_steps) is not int or max_steps <= 0):
        raise ValueError("max_steps must be positive")
    selected_device = torch.device(device)
    if selected_device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        # set_device requires an explicit index; torch.device("cuda") has None.
        # Resolve through the visible current device (respecting CUDA_VISIBLE_DEVICES).
        device_index = selected_device.index
        if device_index is None:
            device_index = torch.cuda.current_device()
        torch.cuda.set_device(device_index)
        selected_device = torch.device("cuda", device_index)
        if config.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 is not supported on this GPU")
    elif selected_device.type != "cpu" or config.precision != "fp32":
        raise ValueError("CPU smoke tests require precision=fp32")
    if config.attention_backend in {"flex", "flex-lse"} and selected_device.type != "cuda":
        raise ValueError(f"attention_backend={config.attention_backend} requires CUDA")

    output = Path(config.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another trainer owns {output}") from error
        return _run_locked(config, selected_device, output, resume=resume, max_steps=max_steps)


def _run_locked(config, device, output, *, resume, max_steps):
    config_path = Path(config.model_config).expanduser().resolve()
    source = SearchConfig.from_json(config_path)
    if config.sequence_length > source.family.max_seq_len:
        raise ValueError("sequence_length exceeds the model family's max_seq_len")
    if config.attention_backend in {"flex", "flex-lse"} and source.family.dropout:
        raise ValueError("FlexAttention training requires dropout=0")
    shape = source.family.shape(
        config.width, max_seq_len=config.sequence_length, init_mult=config.init_mult,
        input_mult=config.input_mult, attn_mult=config.attn_mult, output_mult=config.output_mult,
    )
    base_shapes = Path(config.base_shapes).expanduser().resolve()
    if not base_shapes.is_file():
        raise FileNotFoundError(f"base shapes missing; run make-base-shapes first: {base_shapes}")
    state_path = output / "state.json"
    metrics_path = output / "metrics.jsonl"
    checkpoint_dir = output / "checkpoints"
    if not resume and (state_path.exists() or metrics_path.exists() or checkpoint_dir.exists()):
        raise FileExistsError("output already contains a run; use --resume or a new output directory")

    print("loading packed manifest and mmap readers ...", flush=True)
    stream = PackedTokenStream(
        Path(config.dataset_root), sequence_length=config.sequence_length, groups=config.groups,
    )
    stream.validate_token_range(shape.vocab_size)
    identity = config.to_dict()
    identity.pop("output_dir")
    # Paths are locators; content hashes determine whether training input matches.
    for key in ("dataset_root", "base_shapes", "model_config"):
        identity.pop(key)
    spec = {
        "config": identity, "family": source.family.to_dict(),
        "manifest_sha256": stream.manifest_sha256,
        "base_shapes_sha256": _sha256(base_shapes),
        "sampling": "uniform-with-replacement-over-aligned-windows",
        "device_type": device.type, "torch_version": str(torch.__version__),
        "implementation_sha256": hashlib.sha256(b"".join(
            (Path(__file__).resolve().parents[1] / name).read_bytes()
            for name in (
                "training/trainer.py", "training/config.py", "training/data.py", "training/checkpoint.py",
                "model/attention.py", "model/decoder.py", "model/sink_lse.py", "hparam_search/model.py",
                "hparam_search/mup_utils.py", "hparam_search/data.py", "hparam_search/config.py",
                "hparam_search/optimizer_policy.py",
            )
        )).hexdigest(),
    }
    restored = None
    if resume:
        # These checkpoints are locally produced trusted files, including RNG state.
        print("loading latest model/optimizer checkpoint ...", flush=True)
        restored = torch.load(latest_checkpoint(checkpoint_dir), map_location="cpu", weights_only=False)
        if restored.get("format") != "dmt-training-checkpoint" or restored.get("version") != 1:
            raise ValueError("unsupported training checkpoint")
        if restored["run_spec"] != spec:
            raise ValueError("checkpoint training configuration/data/runtime does not match")
        if restored["tokens_seen"] != restored["step"] * config.tokens_per_update:
            raise ValueError("checkpoint token/update counters do not match")

    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    generator = np.random.default_rng(config.seed)
    print(f"building width {config.width} model with {config.attention_backend} attention ...", flush=True)
    model = TrainingDecoderLM(
        shape, attention_backend=config.attention_backend,
        activation_checkpointing=config.activation_checkpointing,
        loss_chunk_tokens=config.loss_chunk_tokens,
    )
    # A resumed model gets infshape metadata without re-scaling loaded weights.
    model = set_base_shapes(model, str(base_shapes), rescale_params=restored is None)
    if restored is not None:
        model.load_state_dict(restored["model"], strict=True)
    elif config.init_mult != 1.0:
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.ndim >= 2:
                    parameter.mul_(config.init_mult)
    model.to(device)
    optimizer = build_muadamw(
        model, learning_rate=config.learning_rate, weight_decay=config.weight_decay,
        betas=(config.beta1, config.beta2), eps=config.eps,
    )
    if config.embedding_weight_decay is not None:
        set_embedding_weight_decay(optimizer, model, config.embedding_weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: schedule_multiplier(
            step, warmup_steps=config.warmup_steps, total_steps=config.total_steps,
            minimum=config.min_lr_ratio,
        ),
    )
    step = 0
    last_validation = None
    if restored is not None:
        optimizer.load_state_dict(restored["optimizer"])
        scheduler.load_state_dict(restored["scheduler"])
        step = int(restored["step"])
        last_validation = restored["last_validation"]
        generator.bit_generator.state = restored["sampler_rng"]
        random.setstate(restored["python_rng"])
        np.random.set_state(restored["numpy_rng"])
        torch.set_rng_state(restored["torch_rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(restored["cuda_rng"])
        del restored
        gc.collect()
        truncate_metrics(metrics_path, step)

    stop_at = min(config.total_steps, max_steps or config.total_steps)
    if step > stop_at:
        raise ValueError("max_steps is earlier than the restored checkpoint")
    stopped = False

    def request_stop(signum, frame):
        nonlocal stopped
        stopped = True
        print("stop requested; finishing this optimizer update before checkpointing", flush=True)

    old_handlers = {}
    started = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model.train()
    window_losses = []
    window_seconds = 0.0
    last_saved_step = -1

    def summary(status, error=None):
        data = {
            "experiment_number": config.experiment_number, "status": status,
            "step": step, "tokens_seen": step * config.tokens_per_update,
            "total_steps": config.total_steps, "requested_train_tokens": config.train_tokens,
            "planned_train_tokens": config.total_steps * config.tokens_per_update,
            "last_validation": last_validation, "last_error": error,
            "run_spec": spec, "dataset": stream.summary(),
            "parameters": sum(p.numel() for p in model.parameters()),
            "optimizer_policy": decay_summary(optimizer, model),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        }
        write_json_atomic(state_path, data)
        return data

    def checkpoint_now():
        nonlocal last_saved_step
        _synchronize(device)
        save_checkpoint(checkpoint_dir, {
            "format": "dmt-training-checkpoint", "version": 1,
            "run_spec": spec, "step": step, "tokens_seen": step * config.tokens_per_update,
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "sampler_rng": generator.bit_generator.state,
            "python_rng": random.getstate(), "numpy_rng": np.random.get_state(),
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else [],
            "last_validation": last_validation,
        }, keep=config.keep_checkpoints)
        last_saved_step = step
        print(f"checkpoint saved at update {step:,}", flush=True)

    def record(values):
        row = {"step": step, "tokens_seen": step * config.tokens_per_update, **values}
        with metrics_path.open("a") as output_file:
            output_file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)

    summary("running")
    print(json.dumps({"event": "optimizer_policy", **decay_summary(optimizer, model)}), flush=True)
    print(
        f"exp{config.experiment_number:02d}: {shape.estimated_parameters:,} parameters; "
        f"{config.tokens_per_update:,} tokens/update; {config.total_steps:,} planned updates; "
        f"stop at {stop_at:,}", flush=True,
    )
    first_update = True
    for signum in (signal.SIGTERM, signal.SIGINT):
        old_handlers[signum] = signal.signal(signum, request_stop)
    try:
        while step < stop_at and not stopped:
            _synchronize(device)
            update_started = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            losses = []
            used_lrs = [float(group["lr"]) for group in optimizer.param_groups]
            if first_update:
                print("starting first forward/backward; FlexAttention may compile kernels here ...", flush=True)
            for micro_step in range(config.gradient_accumulation_steps):
                inputs, labels = stream.sample_batch(
                    split="train", batch_size=config.micro_batch_size,
                    sequence_length=config.sequence_length, generator=generator, device=device,
                )
                with _autocast(config, device):
                    loss = model(inputs, labels)["loss"]
                if not torch.isfinite(loss).item():
                    raise FloatingPointError(f"non-finite train loss at update {step + 1}")
                if first_update and micro_step == 0:
                    print("first microbatch forward finished; starting backward ...", flush=True)
                (loss / config.gradient_accumulation_steps).backward()
                if first_update and micro_step == 0:
                    print("first microbatch backward finished", flush=True)
                losses.append(loss.detach())
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), config.max_grad_norm or float("inf"), error_if_nonfinite=True,
            )
            optimizer.step()
            scheduler.step()
            step += 1
            first_update = False
            _synchronize(device)
            window_seconds += time.perf_counter() - update_started
            window_losses.append(float(torch.stack(losses).mean().item()))

            at_stop = step == stop_at or stopped
            if step % config.log_interval == 0 or at_stop:
                sinks = [layer.attention.sink_logit for layer in model.layers]
                if any(parameter.grad is None for parameter in sinks):
                    raise AssertionError("missing sink gradient during training")
                sink_values = torch.cat([parameter.detach() for parameter in sinks])
                sink_gradients = torch.cat([parameter.grad.detach() for parameter in sinks])
                record({
                    "event": "train", "loss": sum(window_losses) / len(window_losses),
                    "mean_updates": len(window_losses), "grad_norm_before_clip": float(norm.item()),
                    "sink_grad_norm_after_clip": float(sink_gradients.norm().item()),
                    "sink_logit_min": float(sink_values.min().item()),
                    "sink_logit_max": float(sink_values.max().item()),
                    "parameter_group_lrs": used_lrs,
                    "parameter_group_weight_decays": [float(g["weight_decay"]) for g in optimizer.param_groups],
                    "train_tokens_per_second": len(window_losses) * config.tokens_per_update / window_seconds,
                    "elapsed_seconds": time.perf_counter() - started,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0,
                })
                window_losses.clear()
                window_seconds = 0.0
            if step % config.eval_interval == 0 or at_stop:
                last_validation = evaluate(model, stream, config, device)
                record({"event": "validation", **last_validation})
            if config.group_eval_tokens and (
                step % config.group_eval_interval == 0 or step == config.total_steps
            ):
                per_group = {
                    group: evaluate(model, stream, config, device, group=group)
                    for group in stream.datasets["validation"].groups
                }
                record({"event": "validation_groups", "groups": per_group})
            if step % config.checkpoint_interval == 0 or at_stop:
                checkpoint_now()
            if step % config.log_interval == 0 or at_stop:
                summary("running")
        # A stop request between updates also leaves a resumable checkpoint.
        if last_saved_step != step:
            checkpoint_now()
        return summary("complete" if step == config.total_steps else "stopped")
    except BaseException as error:
        # Do not serialize potentially partial optimizer updates after an error.
        summary("failed", f"{type(error).__name__}: {error}")
        raise
    finally:
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)
