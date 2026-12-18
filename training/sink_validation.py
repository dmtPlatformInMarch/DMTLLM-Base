"""Standalone numerical and optimizer checks for the experimental sink gate."""

from __future__ import annotations

import copy
import gc
import hashlib
import math
import os
import statistics
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import torch
from mup import set_base_shapes

from hparam_search.config import WidthFamily
from hparam_search.mup_utils import build_muadamw, write_base_shapes
from hparam_search.search_state import write_json_atomic
from model.attention import sink_attention
from model.decoder import TrainingDecoderLM
from model.sink_lse import LSEValidationAttention, lse_api, lse_sink_attention


TOLERANCES = {
    "fp32": {"atol": 2e-5, "rtol": 2e-3, "relative_l2_limit": 2e-3,
             "sink_relative_limit": 3e-3, "update_relative_limit": 0.01},
    "bf16": {"atol": 5e-3, "rtol": 0.08, "relative_l2_limit": 0.05,
             "sink_relative_limit": 0.10, "update_relative_limit": 0.10},
}


def tensor_comparison(reference, candidate, *, relative_limit, atol, rtol, pointwise=False):
    """Relative error is required even when every gradient is below atol."""
    ref = reference.detach().to(device="cpu", dtype=torch.float64)
    actual = candidate.detach().to(device="cpu", dtype=torch.float64)
    if ref.shape != actual.shape:
        raise ValueError("comparison shapes differ")
    finite = bool(torch.isfinite(ref).all() and torch.isfinite(actual).all())
    if not finite:
        return {"passed": False, "finite": False, "elements": ref.numel()}
    difference = actual - ref
    ref_norm, err_norm = float(ref.norm()), float(difference.norm())
    relative = err_norm / ref_norm if ref_norm else (0.0 if not err_norm else None)
    close = torch.isclose(actual, ref, atol=atol, rtol=rtol)
    meaningful = ref.abs() >= 1e-7
    flips = actual * ref < 0
    return {
        "passed": relative is not None and relative <= relative_limit and (not pointwise or bool(close.all())),
        "finite": True, "elements": ref.numel(), "reference_l2": ref_norm, "error_l2": err_norm,
        "reference_rms": float(ref.square().mean().sqrt()), "reference_abs_max": float(ref.abs().max()),
        "max_abs_error": float(difference.abs().max()), "relative_l2_error": relative,
        "relative_l2_limit": relative_limit, "atol": atol, "rtol": rtol,
        "pointwise_close_fraction": float(close.double().mean()),
        "sign_mismatches": int(flips.sum()),
        "sign_mismatches_ref_ge_1e_7": int((flips & meaningful).sum()),
        "reference_below_1e_7": int((~meaningful).sum()),
        "small_reference_max_abs_error": float(difference[~meaningful].abs().max()) if (~meaningful).any() else 0.0,
    }


def _compare(reference, candidate, policy, *, limit=None, pointwise=False):
    return tensor_comparison(
        reference, candidate,
        relative_limit=policy["relative_l2_limit"] if limit is None else limit,
        atol=policy["atol"], rtol=policy["rtol"], pointwise=pointwise,
    )


def _aggregate(rows):
    finite = all(row["finite"] for row in rows)
    ref = math.sqrt(sum(row.get("reference_l2", 0.0) ** 2 for row in rows))
    error = math.sqrt(sum(row.get("error_l2", 0.0) ** 2 for row in rows))
    return {
        "passed": all(row["passed"] for row in rows), "finite": finite,
        "relative_l2_error": error / ref if ref else (0.0 if not error else None),
        "max_abs_error": max((row.get("max_abs_error", 0.0) for row in rows), default=0.0),
        "sign_mismatches": sum(row.get("sign_mismatches", 0) for row in rows),
    }


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _autocast(precision, device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bf16")


def _dense_oracle(q, k, v, sink, *, scale, window):
    # Independent FP32 normalization, retaining the supplied input dtype's
    # autograd casts. No production mask or candidate gate is reused.
    groups = q.shape[1] // k.shape[1]
    scores = (q.float() @ k.float().repeat_interleave(groups, 1).transpose(-2, -1)) * scale
    position = torch.arange(q.shape[-2], device=q.device)
    valid = position[None, :] <= position[:, None]
    if window is not None:
        valid &= position[None, :] > position[:, None] - window
    scores = scores.masked_fill(~valid, -float("inf"))
    column = sink.float().view(1, -1, 1, 1).expand(q.shape[0], -1, q.shape[-2], 1)
    weights = torch.cat((scores, column), -1).softmax(-1)[..., :-1]
    return (weights @ v.float().repeat_interleave(groups, 1)).to(q.dtype)


def _input_case(settings, device, precision, *, length, batch, window):
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    backend = "flex" if device.type == "cuda" else "flex-test"
    generator = torch.Generator().manual_seed(settings.seed + length + batch)
    bases = [torch.randn(batch, heads, length, settings.head_dim, generator=generator).to(device, dtype)
             for heads in (settings.query_heads, settings.kv_heads, settings.kv_heads)]
    pattern = torch.tensor([-20.0, -2.0, 0.0, 2.0, 12.0, 20.0])
    sink = pattern.repeat(math.ceil(settings.query_heads / len(pattern)))[:settings.query_heads].to(device)
    scale = 1 / math.sqrt(settings.head_dim)
    functions = {"dense_reference": _dense_oracle,
                 "production": lambda *args, **kwargs: sink_attention(*args, backend=backend, **kwargs),
                 "lse_gate": lambda *args, **kwargs: lse_sink_attention(*args, backend=backend, **kwargs)}
    values = {}
    upstream = None
    for name, function in functions.items():
        gradients = {}
        saved_output = None
        for index, factor in enumerate((1.0, 1e-4)):
            # Fresh graph per scale: some NGC/AOT builds donate backward
            # buffers and cannot safely support retain_graph=True.
            inputs = [base.detach().clone().requires_grad_() for base in (*bases, sink)]
            out = function(*inputs, scale=scale, window=window)
            if upstream is None:
                # Mostly quadratic-loss probe: the per-head sink reduction stays
                # well conditioned, including tiny gradients at sink=-20.
                noise = torch.randn(out.shape, generator=generator).to(device)
                upstream = (out.detach().float() + 0.1 * noise) / math.sqrt(out.numel())
            if index == 0:
                saved_output = out.detach().float().cpu()
            gradients[str(factor)] = [gradient.detach().float().cpu() for gradient in torch.autograd.grad(
                (out.float() * upstream * factor).sum(), inputs,
            )]
        values[name] = {"output": saved_output, "gradients": gradients}
    policy = TOLERANCES[precision]
    comparisons = {}
    for name in ("production", "lse_gate"):
        ref, actual = values["dense_reference"], values[name]
        row = {"output": _compare(ref["output"], actual["output"], policy, pointwise=True), "gradients": {}}
        passed = row["output"]["passed"]
        for factor in ref["gradients"]:
            pairs = list(zip(ref["gradients"][factor], actual["gradients"][factor]))
            gradients = {key: _compare(a, b, policy) for key, (a, b) in zip(("Q", "K", "V", "sink"), pairs)}
            # Separate per-head relative checks prevent a large head from hiding
            # missing gradients in small heads. Use a tiny numerical floor only.
            per_head = []
            for index, (a, b) in enumerate(zip(*pairs[-1])):
                difference = abs(float(a) - float(b))
                bound = policy["sink_relative_limit"] * abs(float(a)) + 1e-25
                per_head.append({"head": index, "sink": float(sink[index]),
                                 "reference": float(a), "candidate": float(b),
                                 "max_abs_error": difference,
                                 "relative_error": difference / abs(float(a)) if a else None,
                                 "passed": math.isfinite(difference) and difference <= bound})
            row["gradients"][factor] = {**gradients, "sink_per_head": per_head}
            passed &= all(metric["passed"] for metric in gradients.values()) and all(h["passed"] for h in per_head)
        row["passed"] = bool(passed)
        comparisons[name] = row
    return {"precision": precision, "length": length, "batch": batch, "window": window,
            "comparisons": comparisons, "passed": all(row["passed"] for row in comparisons.values())}


def _models(settings, device, backend, checkpointing, base):
    family = WidthFamily(
        vocab_size=settings.model_vocab_size, n_layers=4, head_dim=settings.head_dim,
        max_seq_len=settings.model_sequence_length, local_window=settings.model_local_window,
        base_width=3 * settings.head_dim, delta_width=6 * settings.head_dim,
        proxy_widths=(3 * settings.head_dim, 6 * settings.head_dim), target_width=settings.model_width,
    )
    write_base_shapes(family, base)
    shape = family.shape(settings.model_width, output_mult=0.05, zero_query=False)
    torch.manual_seed(settings.seed)
    reference = TrainingDecoderLM(shape, attention_backend=backend,
                                  activation_checkpointing=checkpointing, loss_chunk_tokens=32)
    set_base_shapes(reference, str(base))
    with torch.no_grad():
        for layer in reference.layers:
            layer.attention.sink_logit.uniform_(-2, 2)
    candidate = TrainingDecoderLM(shape, attention_backend=backend,
                                  activation_checkpointing=checkpointing, loss_chunk_tokens=32)
    for layer, attention_type in zip(candidate.layers, shape.attention_pattern):
        layer.attention = LSEValidationAttention(shape, attention_type=attention_type)
        layer.attention.backend = backend
    set_base_shapes(candidate, str(base), rescale_params=False)
    candidate.load_state_dict(reference.state_dict(), strict=True)
    if list(reference.state_dict()) != list(candidate.state_dict()):
        raise AssertionError("candidate parameter layout changed")
    for model in (reference, candidate):
        model.to(device).train()
        if model.readout.weight is not model.token_embedding.weight:
            raise AssertionError("tied weights were not preserved")
    return reference, candidate


def _optimizer_check(settings, device, precision, checkpointing, learning_rate, record):
    backend = "flex" if device.type == "cuda" else "flex-test"
    policy = TOLERANCES[precision]
    with tempfile.TemporaryDirectory() as directory:
        reference, candidate = _models(settings, device, backend, checkpointing, Path(directory) / "base.bsh")
    optimizers = [build_muadamw(model, learning_rate=learning_rate, weight_decay=0.1,
                              betas=(0.9, 0.95), eps=1e-8) for model in (reference, candidate)]
    generator = torch.Generator().manual_seed(settings.seed + 1000)
    names = dict(reference.named_parameters())
    actual_names = dict(candidate.named_parameters())
    for step in range(1, settings.optimizer_steps + 1):
        print(f"optimizer: {precision}, checkpointing={checkpointing}, LR={learning_rate:g}, "
              f"common-state step {step}/{settings.optimizer_steps} ...", flush=True)
        # Compare each update from identical weights AND Adam moments. Later
        # steps exercise non-zero moments without mixing in trajectory drift.
        candidate.load_state_dict(reference.state_dict(), strict=True)
        optimizers[1].load_state_dict(copy.deepcopy(optimizers[0].state_dict()))
        before = {name: parameter.detach().float().cpu().clone() for name, parameter in names.items()}
        batches = [torch.randint(0, settings.model_vocab_size, (1, settings.model_sequence_length + 1),
                                 generator=generator).to(device) for _ in range(settings.accumulation_steps)]
        losses = []
        for model, optimizer in zip((reference, candidate), optimizers):
            optimizer.zero_grad(set_to_none=True)
            numbers = []
            for tokens in batches:
                with _autocast(precision, device):
                    loss = model(tokens[:, :-1], tokens[:, 1:])["loss"]
                if not torch.isfinite(loss).item():
                    raise FloatingPointError("non-finite validation model loss")
                (loss / settings.accumulation_steps).backward()
                numbers.append(float(loss.detach()))
            losses.append(sum(numbers) / len(numbers))
        parameter_rows = {}
        for name, parameter in names.items():
            actual = actual_names[name]
            if parameter.grad is None or actual.grad is None:
                raise AssertionError(f"missing gradient: {name}")
            parameter_rows[name] = {"gradient": _compare(parameter.grad, actual.grad, policy)}
        norms = [float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True))
                 for model in (reference, candidate)]
        for optimizer in optimizers:
            optimizer.step()
        for name, parameter in names.items():
            actual = actual_names[name]
            parameter_rows[name]["update"] = _compare(
                parameter.detach().float().cpu() - before[name],
                actual.detach().float().cpu() - before[name], policy, limit=policy["update_relative_limit"],
            )
            for key in ("exp_avg", "exp_avg_sq"):
                parameter_rows[name][key] = _compare(
                    optimizers[0].state[parameter][key], optimizers[1].state[actual][key], policy,
                    limit=2 * policy["relative_l2_limit"],
                )
        aggregate = {key: _aggregate([row[key] for row in parameter_rows.values()])
                     for key in ("gradient", "update", "exp_avg", "exp_avg_sq")}
        loss_check = _compare(torch.tensor(losses[0]), torch.tensor(losses[1]), policy, pointwise=True)
        row = {"precision": precision, "checkpointing": checkpointing, "learning_rate": learning_rate,
               "step": step, "common_state_adam_steps": step - 1, "losses": losses,
               "grad_norms_before_clip": norms, "parameters": sum(p.numel() for p in names.values()),
               "parameter_group_lrs": [group["lr"] for group in optimizers[0].param_groups],
               "aggregate": aggregate, "per_parameter": parameter_rows, "loss": loss_check,
               "passed": loss_check["passed"] and all(metric["passed"] for metric in aggregate.values())}
        record(row)
    del reference, candidate, optimizers
    gc.collect()


def _benchmark(settings, device, precision, variant, window):
    dtype = torch.float32 if precision == "fp32" else torch.bfloat16
    backend = "flex" if device.type == "cuda" else "flex-test"
    heads = settings.benchmark_width // settings.head_dim
    generator = torch.Generator().manual_seed(settings.seed)
    values = [torch.randn(settings.benchmark_batch_size, h, settings.benchmark_sequence_length,
                          settings.head_dim, generator=generator).to(device, dtype).requires_grad_()
              for h in (heads, heads // 3, heads // 3)]
    sink = torch.linspace(-2, 2, heads, device=device).requires_grad_(variant != "frozen_sink")
    upstream = torch.randn(values[0].shape, generator=generator).to(device, dtype)
    function = lse_sink_attention if variant == "lse_gate" else sink_attention

    def microbatch():
        for value in (*values, sink):
            value.grad = None
        _sync(device)
        started = time.perf_counter()
        out = function(*values, sink, scale=1 / math.sqrt(settings.head_dim), window=window, backend=backend)
        _sync(device)
        forward_end = time.perf_counter()
        out.backward(upstream)
        _sync(device)
        ended = time.perf_counter()
        return {"forward_seconds": forward_end - started, "backward_seconds": ended - forward_end,
                "total_seconds": ended - started}

    print(f"benchmark: {precision}, {variant}, window={window}; warming kernels ...", flush=True)
    for _ in range(settings.warmup):
        microbatch()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    samples = []
    for index in range(settings.repeats):
        row = microbatch()
        if not all(torch.isfinite(value.grad).all().item() for value in values):
            raise FloatingPointError("non-finite benchmark Q/K/V gradient")
        if variant != "frozen_sink" and (sink.grad is None or not torch.isfinite(sink.grad).all().item()):
            raise FloatingPointError("missing/non-finite benchmark sink gradient")
        samples.append(row)
        print(f"  {index + 1}/{settings.repeats}: forward={row['forward_seconds']:.6f}s, "
              f"backward={row['backward_seconds']:.6f}s", flush=True)
    return {"precision": precision, "variant": variant, "window": window,
            "shape": {"batch": settings.benchmark_batch_size, "sequence": settings.benchmark_sequence_length,
                      "query_heads": heads, "kv_heads": heads // 3, "head_dim": settings.head_dim},
            "samples": samples, "mean": {key: statistics.mean(row[key] for row in samples) for key in samples[0]},
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None}


def run_sink_validation(settings, *, command="check", device="cuda", precisions=("fp32", "bf16"),
                        output=Path("training/profiles/sink_lse_check/summary.json"), overwrite=False):
    if command not in {"check", "benchmark"}:
        raise ValueError("command must be check or benchmark")
    if not precisions or any(p not in TOLERANCES for p in precisions):
        raise ValueError("precisions must contain fp32 and/or bf16")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise ValueError("single-process validation only; do not use torchrun")
    output = Path(output).expanduser().resolve()
    if output.suffix != ".json":
        raise ValueError("output must be a JSON file")
    if output.exists() and not overwrite:
        raise FileExistsError("output exists; use a new --output or --overwrite")
    selected = torch.device(device)
    if selected.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        index = selected.index if selected.index is not None else torch.cuda.current_device()
        torch.cuda.set_device(index)
        selected = torch.device("cuda", index)
        if "bf16" in precisions and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 is not supported")
    elif selected.type != "cpu" or "bf16" in precisions:
        raise ValueError("CPU validation requires fp32")
    root = Path(__file__).resolve().parents[1]
    summary = {
        "format": "dmt-sink-lse-validation", "version": 1, "command": command, "status": "RUNNING",
        "settings": asdict(settings), "precisions": list(precisions), "tolerances": TOLERANCES,
        "runtime": {"torch": str(torch.__version__), "python": sys.executable, "device": str(selected),
                    "gpu": torch.cuda.get_device_name(selected) if selected.type == "cuda" else None,
                    "lse_api": lse_api()},
        "implementation_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in (
            "model/attention.py", "model/decoder.py", "model/sink_lse.py", "training/sink_validation.py",
        )},
        "input_checks": [], "optimizer_checks": [], "benchmarks": [],
        "notes": [
            "Synthetic inputs and fresh scratch models; no packed data or training checkpoints are accessed.",
            "Input checks use an independent FP32 dense oracle; optimizer checks compare production Flex with the LSE candidate.",
            "Each optimizer comparison starts from identical reference weights and Adam state; this is not an independent trajectory or convergence test.",
            "BF16 tolerances are diagnostic bounds, not a guarantee of training quality; all bounds and per-parameter metrics are saved.",
            "Benchmark measures one attention operation only, excluding compile, FFN, LM head, optimizer and full training throughput.",
            "Stable gate is exp(-softplus(sink-LSE)), preserving tiny gradients; real-key LSE is never detached.",
        ],
    }
    started = time.perf_counter()

    def save(section, row):
        summary[section].append(row)
        summary["elapsed_seconds"] = time.perf_counter() - started
        write_json_atomic(output, summary)
        if "passed" in row:
            print(f"  {'PASS' if row['passed'] else 'FAIL'}; saved {output}", flush=True)
            if not row["passed"]:
                if "aggregate" in row:
                    print(f"  aggregate: {row['aggregate']}", flush=True)
                    failed = [name for name, metrics in row["per_parameter"].items()
                              if not all(value["passed"] for value in metrics.values())]
                    print(f"  failed parameters (first 8): {failed[:8]}", flush=True)
                else:
                    print(f"  failed paths: {[name for name, value in row['comparisons'].items() if not value['passed']]}", flush=True)

    previous_precision = torch.get_float32_matmul_precision()
    previous_threads = torch.get_num_threads()
    if selected.type == "cpu":
        torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    # The suite deliberately visits more shapes than a single training run.
    # Increase only this process's guard-cache budget, without changing kernels.
    cache_option = "recompile_limit" if hasattr(torch._dynamo.config, "recompile_limit") else "cache_size_limit"
    try:
        write_json_atomic(output, summary)
        with torch._dynamo.config.patch(**{cache_option: 128}):
            if command == "check":
                total = len(precisions) * len(settings.sequence_lengths) * len(settings.batch_sizes) * 2
                index = 0
                for precision in precisions:
                    for length in settings.sequence_lengths:
                        for batch in settings.batch_sizes:
                            for window in (None, settings.local_window):
                                index += 1
                                print(f"input check {index}/{total}: {precision}, B={batch}, T={length}, "
                                      f"window={window} (first call may compile) ...", flush=True)
                                save("input_checks", _input_case(settings, selected, precision,
                                                                length=length, batch=batch, window=window))
                if all(row["passed"] for row in summary["input_checks"]):
                    for precision in precisions:
                        for checkpointing in (True, False):
                            for lr in settings.learning_rates:
                                _optimizer_check(settings, selected, precision, checkpointing, lr,
                                                 lambda row: save("optimizer_checks", row))
                else:
                    summary["notes"].append("Optimizer checks skipped because input/oracle checks failed.")
                summary["status"] = "PASS" if (summary["optimizer_checks"] and all(
                    row["passed"] for section in ("input_checks", "optimizer_checks") for row in summary[section]
                )) else "FAIL"
            else:
                for precision in precisions:
                    for window in (None, settings.local_window):
                        for variant in ("production", "lse_gate", "frozen_sink"):
                            save("benchmarks", _benchmark(settings, selected, precision, variant, window))
                summary["status"] = "MEASURED"
                summary["speedups"] = []
                for precision in precisions:
                    for window in (None, settings.local_window):
                        group = {row["variant"]: row for row in summary["benchmarks"]
                                 if row["precision"] == precision and row["window"] == window}
                        summary["speedups"].append({
                            "precision": precision, "window": window,
                            "production_over_lse_gate": group["production"]["mean"]["total_seconds"] / group["lse_gate"]["mean"]["total_seconds"],
                            "lse_gate_over_frozen_sink": group["lse_gate"]["mean"]["total_seconds"] / group["frozen_sink"]["mean"]["total_seconds"],
                        })
        summary["counts"] = {section: len(summary[section]) for section in ("input_checks", "optimizer_checks", "benchmarks")}
        summary["elapsed_seconds"] = time.perf_counter() - started
        write_json_atomic(output, summary)
        print(f"{summary['status']}: {output}", flush=True)
        return summary
    except Exception as error:
        summary.update(status="ERROR", error=f"{type(error).__name__}: {error}",
                       elapsed_seconds=time.perf_counter() - started)
        write_json_atomic(output, summary)
        raise
    finally:
        torch.set_float32_matmul_precision(previous_precision)
        if selected.type == "cpu":
            torch.set_num_threads(previous_threads)
