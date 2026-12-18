"""Scratch-model timing and exclusive operator attribution, outside trainer identity."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import time
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
from mup import set_base_shapes
from torch.nn import functional as F

from hparam_search.config import SearchConfig
from hparam_search.data import PackedTokenStream
from hparam_search.mup_utils import build_muadamw
from .profile_sources import PROFILE_SOURCES
from hparam_search.optimizer_policy import decay_summary, set_embedding_weight_decay
from hparam_search.search_state import write_json_atomic
from model.decoder import TrainingDecoderLM
from .config import TrainingConfig


PREFIX = "DMT::"
OUTPUT_FILES = ("summary.json", "categories.csv", "operators.csv", "kernels.csv", "trace.json.gz")


class ComponentRanges:
    """Scope module forward, checkpoint recomputation and autograd separately.

    Hooks exist only on the scratch model. Backward scopes enclose a module's
    input-gradient computation; parameter AccumulateGrad can run outside them.
    """

    def __init__(self, model):
        self.model = model
        self.phase = "forward"
        self.handles = []
        self.restorers = []
        self.open_ranges = []

    def _instrument(self, module, name):
        original = module.forward
        had_forward = "forward" in module.__dict__

        def forward(*args, **kwargs):
            phase = "recompute_forward" if self.phase == "backward" else "forward"
            with torch.profiler.record_function(f"{PREFIX}{name}.{phase}"):
                return original(*args, **kwargs)

        module.forward = forward

        def restore():
            if had_forward:
                module.forward = original
            else:
                del module.forward

        self.restorers.append(restore)
        pending = []

        def before_backward(_module, _grad_output):
            scope = torch.profiler.record_function(f"{PREFIX}{name}.backward")
            scope.__enter__()
            pending.append(scope)
            self.open_ranges.append(scope)

        def after_backward(_module, _grad_input, _grad_output):
            if pending:
                scope = pending.pop()
                scope.__exit__(None, None, None)
                self.open_ranges.remove(scope)

        self.handles.append(module.register_full_backward_pre_hook(before_backward))
        self.handles.append(module.register_full_backward_hook(after_backward))

    def __enter__(self):
        for layer in self.model.layers:
            self._instrument(layer.attention, "attention")
            self._instrument(layer.feed_forward, "ffn")
        self._instrument(self.model.readout, "lm_head")
        original_ce = F.cross_entropy

        class CrossEntropy(torch.nn.Module):
            def forward(self, *args, **kwargs):
                return original_ce(*args, **kwargs)

        # A temporary module boundary also scopes CE backward without editing
        # the checkpointed loss implementation or detaching any tensors.
        proxy = CrossEntropy()
        self._instrument(proxy, "loss_ce")
        F.cross_entropy = proxy
        self.restorers.append(lambda: setattr(F, "cross_entropy", original_ce))
        return self

    def __exit__(self, *exception):
        for scope in reversed(self.open_ranges):
            scope.__exit__(*exception)
        for handle in self.handles:
            handle.remove()
        for restore in reversed(self.restorers):
            restore()


def _device_range(event):
    # NGC Kineto reports GPU user ranges as DeviceType.CUDA too. Their durations
    # enclose kernels, and must not be added to the physical device work again.
    return getattr(event, "is_user_annotation", False) or event.name.startswith(
        (PREFIX, "## Call CompiledFxGraph ", "Optimizer.")
    )


def _cuda_self_us(event, device_range_names):
    if event.name == "Command Buffer Full" or getattr(event, "is_async", False):
        return 0.0
    # Read only directly attached kernels, not inclusive parent totals. Kineto
    # can attach device time to the driver's Command Buffer Full wait as well;
    # that wait overlaps real work and is not another optimizer/kernel cost.
    return sum(kernel.duration for kernel in event.kernels if kernel.name not in device_range_names)


def _device_range_names(events):
    return {event.name for event in events
            if event.device_type == torch.autograd.DeviceType.CUDA and _device_range(event)}


def operator_table(events):
    """CPU operators with filtered direct CUDA work, excluding driver waits."""
    ranges = _device_range_names(events)
    rows = defaultdict(lambda: {"calls": 0, "cpu_self_ms": 0.0, "cuda_self_ms": 0.0})
    for event in events:
        if (event.device_type != torch.autograd.DeviceType.CPU or event.name.startswith(PREFIX)
                or event.name == "Command Buffer Full"):
            continue
        row = rows[event.name]
        row["calls"] += 1
        row["cpu_self_ms"] += event.self_cpu_time_total / 1000
        row["cuda_self_ms"] += _cuda_self_us(event, ranges) / 1000
    return sorted([{"operator": name, **row} for name, row in rows.items()],
                  key=lambda row: row["cuda_self_ms"] + row["cpu_self_ms"], reverse=True)


def event_tables(events):
    """Attribute direct kernel work once; separate GPU ranges and driver waits."""
    categories = defaultdict(lambda: {"cpu_self_ms": 0.0, "cuda_self_ms": 0.0, "events": 0})
    kernels = defaultdict(lambda: {"cuda_ms": 0.0, "calls": 0})
    ranges = _device_range_names(events)
    for event in events:
        if event.device_type == torch.autograd.DeviceType.CUDA:
            if _device_range(event):
                continue
            row = kernels[event.name]
            row["cuda_ms"] += event.device_time_total / 1000
            row["calls"] += 1
            continue
        if event.device_type != torch.autograd.DeviceType.CPU:
            continue
        parent = event
        while parent is not None and not parent.name.startswith(PREFIX):
            parent = parent.cpu_parent
        category = parent.name[len(PREFIX):] if parent is not None else "unattributed"
        if event.name == "Command Buffer Full":
            category = "driver_wait"
        row = categories[category]
        row["cpu_self_ms"] += event.self_cpu_time_total / 1000
        row["cuda_self_ms"] += _cuda_self_us(event, ranges) / 1000
        row["events"] += 1
    cuda_total = sum(row["cuda_self_ms"] for row in categories.values())
    category_rows = [{"category": name, **values,
                      "cuda_percent": 100 * values["cuda_self_ms"] / cuda_total if cuda_total else 0.0}
                     for name, values in categories.items()]
    return (
        sorted(category_rows, key=lambda r: r["cuda_self_ms"] + r["cpu_self_ms"], reverse=True),
        sorted([{"kernel": name, **row} for name, row in kernels.items()],
               key=lambda r: r["cuda_ms"], reverse=True),
    )


class StageTimer:
    def __init__(self, device, *, annotate=False):
        self.device = device
        self.annotate = annotate
        self.rows = {}

    @contextmanager
    def stage(self, name):
        start_event = end_event = None
        if self.device.type == "cuda":
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
        started = time.perf_counter()
        with torch.profiler.record_function(PREFIX + name) if self.annotate else nullcontext():
            yield
        if end_event is not None:
            end_event.record()
        self.rows[name] = (time.perf_counter() - started, start_event, end_event)

    def result(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return {name: {
            "cpu_wall_ms": seconds * 1000,
            "cuda_elapsed_ms": start.elapsed_time(end) if start is not None else None,
        } for name, (seconds, start, end) in self.rows.items()}


def _csv(path, rows, fields):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run_profile(
    config: TrainingConfig, *, output_dir: Path, device="cuda",
    warmup_microbatches=2, measure_microbatches=3, profile_microbatches=1,
    freeze_sink=False, record_shapes=False, trace=True, overwrite=False,
):
    """Measure a few microbatches, then estimate a full accumulated update.

    Fresh scratch weights, fixed base LR, no schedule/evaluation/checkpoints.
    Each diagnostic optimizer step uses fewer accumulated gradients than training.
    """
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("profiling supports one process/GPU; do not use torchrun")
    for count in (warmup_microbatches, measure_microbatches, profile_microbatches):
        if type(count) is not int or count <= 0:
            raise ValueError("all microbatch counts must be positive integers")
    output = Path(output_dir).expanduser().resolve()
    training_output = Path(config.output_dir).expanduser().resolve()
    if output == training_output or training_output in output.parents or output in training_output.parents:
        raise ValueError("profile output must be separate from the training output directory")
    present = [output / name for name in OUTPUT_FILES if (output / name).exists()]
    if present and not overwrite:
        raise FileExistsError("profile output exists; use a new --output-dir or --overwrite")
    selected = torch.device(device)
    if selected.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        index = selected.index if selected.index is not None else torch.cuda.current_device()
        torch.cuda.set_device(index)
        selected = torch.device("cuda", index)
        if config.precision == "bf16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 is not supported on this GPU")
    elif selected.type != "cpu" or config.precision != "fp32":
        raise ValueError("CPU profiling requires precision=fp32")
    if config.attention_backend in {"flex", "flex-lse"} and selected.type != "cuda":
        raise ValueError("FlexAttention requires CUDA")
    source = SearchConfig.from_json(Path(config.model_config))
    if config.sequence_length > source.family.max_seq_len:
        raise ValueError("sequence_length exceeds the model family maximum")
    if config.attention_backend in {"flex", "flex-lse"} and source.family.dropout:
        raise ValueError("FlexAttention requires dropout=0")
    base_shapes = Path(config.base_shapes).expanduser().resolve()
    if not base_shapes.is_file():
        raise FileNotFoundError(f"base shapes missing: {base_shapes}; run make-base-shapes first")
    output.mkdir(parents=True, exist_ok=True)
    # Remove only our known outputs on explicit overwrite, including stale trace.
    for path in present:
        path.unlink()
    print("profiling: loading packed manifest and building a fresh scratch model ...", flush=True)
    stream = PackedTokenStream(Path(config.dataset_root), sequence_length=config.sequence_length, groups=config.groups)
    shape = source.family.shape(
        config.width, max_seq_len=config.sequence_length, init_mult=config.init_mult,
        input_mult=config.input_mult, attn_mult=config.attn_mult, output_mult=config.output_mult,
    )
    stream.validate_token_range(shape.vocab_size)
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if selected.type == "cuda":
        torch.cuda.manual_seed_all(config.seed)
    generator = np.random.default_rng(config.seed)
    model = TrainingDecoderLM(
        shape, attention_backend=config.attention_backend,
        activation_checkpointing=config.activation_checkpointing, loss_chunk_tokens=config.loss_chunk_tokens,
    )
    set_base_shapes(model, str(base_shapes))
    if config.init_mult != 1.0:
        with torch.no_grad():
            for parameter in model.parameters():
                if parameter.ndim >= 2:
                    parameter.mul_(config.init_mult)
    frozen_sinks = 0
    if freeze_sink:
        for layer in model.layers:
            layer.attention.sink_logit.requires_grad_(False)
            frozen_sinks += layer.attention.sink_logit.numel()
    model.to(selected).train()
    optimizer = build_muadamw(
        model, learning_rate=config.learning_rate, weight_decay=config.weight_decay,
        betas=(config.beta1, config.beta2), eps=config.eps,
    )
    if config.embedding_weight_decay is not None:
        set_embedding_weight_decay(optimizer, model, config.embedding_weight_decay)

    def microbatch(*, ranges=None, verbose=False):
        timer = StageTimer(selected, annotate=ranges is not None)
        started = time.perf_counter()
        with timer.stage("data_and_transfer"):
            inputs, labels = stream.sample_batch(
                split="train", batch_size=config.micro_batch_size,
                sequence_length=config.sequence_length, generator=generator, device=selected,
            )
        if ranges is not None:
            ranges.phase = "forward"
        with timer.stage("forward_other"):
            with torch.autocast(selected.type, dtype=torch.bfloat16,
                                enabled=config.precision == "bf16" and selected.type == "cuda"):
                loss = model(inputs, labels)["loss"]
        with timer.stage("loss_check"):
            if not torch.isfinite(loss).item():
                raise FloatingPointError("non-finite profiling loss")
        if verbose:
            print("  forward finished; starting backward ...", flush=True)
        if ranges is not None:
            ranges.phase = "backward"
        with timer.stage("backward_other"):
            (loss / config.gradient_accumulation_steps).backward()
        stages = timer.result()
        elapsed = time.perf_counter() - started
        return {"wall_seconds": elapsed, "stages": stages, "loss": loss.item()}

    def update(*, annotate=False):
        timer = StageTimer(selected, annotate=annotate)
        started = time.perf_counter()
        with timer.stage("clip_grad"):
            if config.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm, error_if_nonfinite=True)
        with timer.stage("optimizer"):
            optimizer.step()
        # Keep gradient buffers: measure the accumulated microbatch path.
        with timer.stage("zero_grad"):
            optimizer.zero_grad(set_to_none=False)
        stages = timer.result()
        return {"wall_seconds": time.perf_counter() - started, "stages": stages}

    print(f"scratch model: {sum(p.numel() for p in model.parameters()):,} parameters; "
          f"microbatch={config.micro_batch_size}, accumulation={config.gradient_accumulation_steps}, "
          f"loss_chunk={config.loss_chunk_tokens}; sink_grad={not freeze_sink}", flush=True)
    for index in range(warmup_microbatches):
        print(f"warmup {index + 1}/{warmup_microbatches} (excluded; first call may compile) ...", flush=True)
        microbatch(verbose=True)
    update()  # Allocate Adam moments before measuring memory and optimizer time.
    if selected.type == "cuda":
        torch.cuda.reset_peak_memory_stats(selected)
    measurements = []
    for index in range(measure_microbatches):
        print(f"timing {index + 1}/{measure_microbatches} (profiler disabled) ...", flush=True)
        row = microbatch()
        row["update_tail"] = update()
        measurements.append(row)
        print(f"  microbatch={row['wall_seconds']:.3f}s; "
              f"clip/optimizer/zero={row['update_tail']['wall_seconds']:.3f}s", flush=True)
    memory = {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(selected) if selected.type == "cuda" else None,
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(selected) if selected.type == "cuda" else None,
    }
    activities = [torch.profiler.ProfilerActivity.CPU]
    if selected.type == "cuda":
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with ComponentRanges(model) as ranges:
        print("warming instrumented autograd path (excluded from trace) ...", flush=True)
        microbatch(ranges=ranges, verbose=True)
        update()
        print(f"recording {profile_microbatches} microbatch(es) with torch.profiler ...", flush=True)
        with torch.profiler.profile(
            activities=activities, record_shapes=record_shapes, profile_memory=False, with_stack=False,
        ) as profiler:
            for index in range(profile_microbatches):
                microbatch(ranges=ranges, verbose=True)
                update(annotate=True)
                print(f"  profiled {index + 1}/{profile_microbatches}", flush=True)
    print("aggregating profiler events and writing results ...", flush=True)
    events = profiler.events()
    categories, kernels = event_tables(events)
    operators = operator_table(events)
    _csv(output / "categories.csv", categories, ["category", "cpu_self_ms", "cuda_self_ms", "events", "cuda_percent"])
    _csv(output / "operators.csv", operators, ["operator", "calls", "cpu_self_ms", "cuda_self_ms"])
    _csv(output / "kernels.csv", kernels, ["kernel", "cuda_ms", "calls"])
    if trace:
        profiler.export_chrome_trace(str(output / "trace.json.gz"))
    mean_micro = sum(row["wall_seconds"] for row in measurements) / len(measurements)
    mean_tail = sum(row["update_tail"]["wall_seconds"] for row in measurements) / len(measurements)
    estimate = mean_micro * config.gradient_accumulation_steps + mean_tail
    summary = {
        "format": "dmt-training-profile", "version": 2, "config": config.to_dict(),
        "family": source.family.to_dict(),
        "optimizer_policy": decay_summary(optimizer, model),
        "implementation_sha256": {
            name: hashlib.sha256((Path(__file__).resolve().parents[1] / name).read_bytes()).hexdigest()
            for name in PROFILE_SOURCES
        },
        "input_hashes": {"base_shapes_sha256": hashlib.sha256(base_shapes.read_bytes()).hexdigest(),
                         "model_config_sha256": hashlib.sha256(Path(config.model_config).read_bytes()).hexdigest()},
        "runtime": {"torch_version": str(torch.__version__), "device": str(selected),
                    "gpu_name": torch.cuda.get_device_name(selected) if selected.type == "cuda" else None},
        "dataset": stream.summary(), "parameters": sum(p.numel() for p in model.parameters()),
        "profiling": {"warmup_microbatches": warmup_microbatches, "measure_microbatches": measure_microbatches,
                      "instrumented_warmup_microbatches": 1, "profile_microbatches": profile_microbatches,
                      "freeze_sink": freeze_sink, "frozen_sink_parameters": frozen_sinks,
                      "record_shapes": record_shapes, "trace": trace},
        "measurements": measurements, "memory_without_profiler": memory,
        "estimate": {"mean_microbatch_seconds": mean_micro, "mean_update_tail_seconds": mean_tail,
                     "seconds_per_update": estimate, "tokens_per_update": config.tokens_per_update,
                     "tokens_per_second": config.tokens_per_update / estimate},
        "categories": categories, "top_operators": operators[:30], "top_cuda_kernels": kernels[:30],
        "cuda_attribution": {
            "linked_cpu_event_self_ms": sum(row["cuda_self_ms"] for row in categories),
            "kernel_event_total_ms": sum(row["cuda_ms"] for row in kernels),
            "kernel_events_available": bool(kernels),
        },
        "notes": [
            "Fresh scratch weights at fixed base LR; not a continuation or convergence experiment.",
            "Timing and memory exclude initial compile/Adam allocation and run without the profiler/hooks.",
            "Update throughput is an estimate from short microbatches, not a complete accumulated update.",
            "Diagnostic Adam steps use fewer accumulated gradients; retained grad buffers model accumulation.",
            "CUDA elapsed times include launch/idle gaps; CPU wall stages can overlap queued CUDA work.",
            "CUDA work uses directly attached kernel records; GPU annotation ranges are excluded.",
            "Command Buffer Full is CPU driver wait, reported separately with zero CUDA work.",
            "Module backward excludes parameter accumulation outside the module input-gradient boundary.",
            "Trace includes hooks/profiler overhead; use unprofiled wall timing to compare configurations.",
            "Evaluation, checkpoint I/O and full-run throughput are not measured.",
            "freeze_sink is diagnostic only: it changes the gradient and must not become a training setting.",
        ],
    }
    if selected.type == "cuda" and not kernels:
        warning = "No CUDA kernel events captured; check CUPTI/profiler access. Category CUDA times are unavailable."
        summary["notes"].append(warning)
        print(f"warning: {warning}", flush=True)
    if selected.type == "cuda" and kernels:
        linked = summary["cuda_attribution"]["linked_cpu_event_self_ms"]
        physical = summary["cuda_attribution"]["kernel_event_total_ms"]
        relative_gap = abs(linked - physical) / max(physical, 1e-9)
        summary["cuda_attribution"]["relative_gap"] = relative_gap
        if relative_gap > 0.02:
            warning = "CUDA attribution differs from physical device work by over 2%; check the trace before using category percentages."
            summary["notes"].append(warning)
            print(f"warning: {warning}", flush=True)
    write_json_atomic(output / "summary.json", summary)
    if categories:
        print("largest exclusive categories (profiled totals; includes recomputation):", flush=True)
        key = "cuda_self_ms" if selected.type == "cuda" else "cpu_self_ms"
        for row in sorted(categories, key=lambda row: row[key], reverse=True)[:12]:
            print(f"  {row['category']:32s} {row[key]:12.3f} ms", flush=True)
    print(json.dumps({"summary": str(output / "summary.json"), "estimate": summary["estimate"],
                      "memory_without_profiler": memory}, indent=2), flush=True)
    return summary
