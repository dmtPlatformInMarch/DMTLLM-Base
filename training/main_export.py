"""Portable stage exports and a memory-bounded greedy generation adapter."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import torch
from mup import set_base_shapes

from hparam_search.config import WidthFamily
from model.decoder import TrainingDecoderLM
from model.position import set_position_scale
from .long_document_audit import file_hash, write_json


def export_stage(model, stage, step, directory, *, family, reference, tokenizer, run_identity,
                 precision="bf16"):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    metadata_path = directory / "export.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        if (metadata["step"] != step or metadata["run_identity"] != run_identity
                or metadata["weights_sha256"] != file_hash(directory / "model.pt")):
            raise ValueError("existing stage export does not match the completed stage")
        return metadata
    dtype = torch.bfloat16 if precision == "bf16" else torch.float32
    converted, states = {}, {}
    for name, value in model.state_dict().items():
        key = (value.data_ptr(), tuple(value.shape), tuple(value.stride()))
        if key not in converted:
            converted[key] = value.detach().to(device="cpu", dtype=dtype).clone()
        states[name] = converted[key]
    destination = directory / "model.pt"
    temporary = destination.with_suffix(".pt.part")
    try:
        with temporary.open("wb") as output:
            torch.save(states, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    del states, converted
    shutil.copyfile(reference.base_shapes, directory / "base.bsh")
    tokenizer_path = Path(tokenizer["path"])
    if file_hash(tokenizer_path) != tokenizer["sha256"]:
        raise ValueError("tokenizer changed before export")
    shutil.copyfile(tokenizer_path, directory / "tokenizer.json")
    metadata = {
        "format": "dmt-stage-export", "version": 1, "step": step, "stage": stage["name"],
        "context_length": stage["sequence_length"], "position_scale": stage["rope"]["position_scale"],
        "original_context_length": stage["sequence_length"] / stage["rope"]["position_scale"],
        "rope_theta": family.rope_theta, "family": family.to_dict(), "width": reference.width,
        "init_mult": reference.init_mult, "input_mult": reference.input_mult, "attn_mult": reference.attn_mult,
        "output_mult": reference.output_mult, "output_scale": reference.output_mult / model.readout.width_mult(),
        "precision": precision, "attention_backend": reference.attention_backend,
        "loss_chunk_tokens": reference.loss_chunk_tokens, "tokenizer": tokenizer,
        "run_identity": run_identity, "weights_sha256": file_hash(destination),
        "base_shapes_sha256": file_hash(directory / "base.bsh"),
    }
    write_json(metadata_path, metadata)
    return metadata


def load_export(directory, *, device="cpu", attention_backend=None):
    directory = Path(directory)
    meta = json.loads((directory / "export.json").read_text())
    if (meta.get("format"), meta.get("version")) != ("dmt-stage-export", 1):
        raise ValueError("unsupported model export")
    for name, expected in (("model.pt", meta["weights_sha256"]), ("base.bsh", meta["base_shapes_sha256"]),
                           ("tokenizer.json", meta["tokenizer"]["sha256"])):
        if file_hash(directory / name) != expected:
            raise ValueError(f"export checksum mismatch: {name}")
    values = dict(meta["family"])
    for name in ("pattern", "proxy_widths"):
        values[name] = tuple(values[name])
    family = WidthFamily(**values)
    if (meta["position_scale"] != meta["context_length"] / meta["original_context_length"]
            or meta["rope_theta"] != family.rope_theta or meta["context_length"] > family.max_seq_len):
        raise ValueError("export positional metadata is inconsistent")
    shape = family.shape(meta["width"], max_seq_len=meta["context_length"], init_mult=meta["init_mult"],
                         input_mult=meta["input_mult"], attn_mult=meta["attn_mult"], output_mult=meta["output_mult"])
    backend = attention_backend or (meta["attention_backend"] if str(device).startswith("cuda") else "reference")
    # Loading an export must not consume a caller's training RNG.
    with torch.random.fork_rng(devices=[]):
        model = TrainingDecoderLM(shape, attention_backend=backend, activation_checkpointing=False,
                                  loss_chunk_tokens=meta["loss_chunk_tokens"])
    model = set_base_shapes(model, str(directory / "base.bsh"), rescale_params=False)
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True), strict=True)
    set_position_scale(model, meta["position_scale"])
    if model.readout.weight is not model.token_embedding.weight:
        raise AssertionError("export loader lost tied readout sharing")
    if model.readout.output_mult / model.readout.width_mult() != meta["output_scale"]:
        raise ValueError("export output scale does not match its μP metadata")
    return model.to(device).eval(), meta


def last_token_logits(model, tokens):
    if tokens.ndim != 2 or not 1 <= tokens.shape[1] <= model.config.max_seq_len:
        raise ValueError("generation prefix is outside the exported context length")
    hidden = model.token_embedding(tokens) * model.config.input_mult
    for layer in model.layers:
        hidden = layer(hidden)
    return model.readout(model.final_norm(hidden[:, -1]))


@torch.no_grad()
def greedy_generate(model, token_ids, *, max_new_tokens, eot_id, precision="bf16"):
    if not token_ids or max_new_tokens <= 0:
        raise ValueError("generation requires nonempty input and positive max_new_tokens")
    device = next(model.parameters()).device
    values = torch.tensor([token_ids], dtype=torch.long, device=device)
    if (values.min() < 0 or values.max() >= model.config.vocab_size
            or values.shape[1] + max_new_tokens > model.config.max_seq_len):
        raise ValueError("token IDs or requested generation exceed the exported model limits")
    for _ in range(max_new_tokens):
        with torch.autocast(device.type, dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and precision == "bf16"):
            token = last_token_logits(model, values).argmax(-1)
        values = torch.cat((values, token[:, None]), dim=1)
        if int(token.item()) == eot_id:
            break
    return values[0].tolist()
