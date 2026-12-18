"""Inference-only loading and decoding; keep frozen training sources unchanged."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch

from .main_export import last_token_logits


def load_generation_export(directory, *, device="cpu", precision="auto", attention_backend=None):
    from .yarn_export import load_export

    device = torch.device(device)
    metadata = json.loads((Path(directory) / "export.json").read_text())
    if precision == "auto":
        precision = metadata["precision"] if device.type == "cuda" else "fp32"
    if precision not in {"fp32", "bf16", "fp16"}:
        raise ValueError("precision must be auto, fp32, bf16 or fp16")
    if device.type == "cuda" and precision == "bf16":
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError("GPU lacks native BF16 support; select --precision fp16 or fp32")
    backend = attention_backend or (metadata["attention_backend"] if device.type == "cuda" else "reference")
    model, metadata = load_export(directory, device="cpu", attention_backend=backend)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
    # Cast parameters before GPU transfer. Casting the whole module would also
    # round RoPE inv_freq buffers, harming positions especially at long context.
    # Preserve Parameter identity, μP infshape attributes and tied embeddings.
    for parameter in model.parameters():
        parameter.data = parameter.data.to(dtype=dtype)
    return model.to(device).requires_grad_(False).eval(), metadata


def validate_sampling(*, temperature, top_p, top_k, repetition_penalty):
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if not math.isfinite(top_p) or not 0 < top_p <= 1:
        raise ValueError("top_p must be in (0, 1]")
    if type(top_k) is not int or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer")
    if not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
        raise ValueError("repetition_penalty must be finite and positive")


def select_token(logits, history, *, sample, temperature, top_p, top_k,
                 repetition_penalty, generator=None):
    scores = logits.float().clone()
    if repetition_penalty != 1:
        previous = scores.gather(1, history)
        scores.scatter_(1, history, torch.where(previous < 0, previous * repetition_penalty,
                                               previous / repetition_penalty))
    if not sample:
        return scores.argmax(-1)
    scores /= temperature
    if top_k:
        cutoff = scores.topk(min(top_k, scores.shape[-1]), dim=-1).values[:, -1:]
        scores.masked_fill_(scores < cutoff, -float("inf"))
    if top_p < 1:
        ordered, indices = scores.sort(descending=True, dim=-1)
        remove = ordered.softmax(-1).cumsum(-1) > top_p
        # Include the token which crosses the threshold, and always keep one.
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        scores.masked_fill_(torch.zeros_like(remove).scatter(1, indices, remove), -float("inf"))
    return torch.multinomial(scores.softmax(-1), 1, generator=generator).squeeze(-1)


@torch.no_grad()
def generate(model, token_ids, *, max_new_tokens, eot_id, sample=False,
             temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0, seed=None):
    validate_sampling(temperature=temperature, top_p=top_p, top_k=top_k,
                      repetition_penalty=repetition_penalty)
    if not token_ids or type(max_new_tokens) is not int or max_new_tokens <= 0:
        raise ValueError("generation requires nonempty input and positive max_new_tokens")
    device = next(model.parameters()).device
    values = torch.tensor([token_ids], dtype=torch.long, device=device)
    if (values.min() < 0 or values.max() >= model.config.vocab_size
            or values.shape[1] + max_new_tokens > model.config.max_seq_len):
        raise ValueError("token IDs or requested generation exceed the exported model limits")
    generator = torch.Generator(device=device).manual_seed(seed) if seed is not None and sample else None
    for _ in range(max_new_tokens):
        token = select_token(last_token_logits(model, values), values, sample=sample,
                             temperature=temperature, top_p=top_p, top_k=top_k,
                             repetition_penalty=repetition_penalty, generator=generator)
        values = torch.cat((values, token[:, None]), dim=1)
        if int(token.item()) == eot_id:
            break
    return values[0].tolist()
