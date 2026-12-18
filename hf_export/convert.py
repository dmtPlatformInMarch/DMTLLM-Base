"""Build an offline-loadable Transformers directory from a trusted stage export."""

import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import torch
from tokenizers import Tokenizer
from transformers import PreTrainedTokenizerFast

from .configuration_dmtllm import DMTLLMConfig
from .modeling_dmtllm import DMTLLMForCausalLM


def checked_metadata(source):
    meta = json.loads((source / "export.json").read_text())
    if (meta.get("format"), meta.get("version")) != ("dmt-yarn-stage-export", 1):
        raise ValueError("Expected a DMTLLM YaRN stage export v1")
    for name, expected in (("model.pt", meta["weights_sha256"]), ("base.bsh", meta["base_shapes_sha256"]),
                           ("tokenizer.json", meta["tokenizer"]["sha256"])):
        with (source / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Checksum mismatch for {name}")
    return meta


def build_config(meta, tokenizer, state):
    family, rope = meta["family"], meta["rope"]
    width, dim = meta["width"], family["head_dim"]
    factor = rope["position_scale"]
    if (factor != meta["position_scale"] or factor * rope["original_context_length"] != meta["context_length"]
            or rope["theta"] != family["rope_theta"] or family["readout_mode"] != "tied"):
        raise ValueError("Unsupported stage dimensions or weight sharing")
    if factor != 1 and (rope["type"] != "yarn" or rope["sink_temperature_policy"] != "scale-real-qk-only"
                        or rope["attention_factor"] != 1 + 0.1 * math.log(factor)):
        raise ValueError("Unsupported YaRN temperature")
    if tokenizer.get_vocab_size() != family["vocab_size"]:
        raise ValueError("Vocabulary size mismatch")
    config = DMTLLMConfig(
        vocab_size=family["vocab_size"], hidden_size=width,
        intermediate_size=state["layers.0.feed_forward.up_proj.weight"].shape[0],
        num_hidden_layers=family["n_layers"], num_attention_heads=width // dim,
        num_key_value_heads=width // dim // family["query_heads_per_kv_head"], head_dim=dim,
        max_position_embeddings=meta["context_length"], local_window=family["local_window"],
        attention_pattern=family["pattern"], rms_norm_eps=family["rms_norm_eps"],
        input_mult=meta["input_mult"], attn_mult=meta["attn_mult"], output_scale=meta["output_scale"],
        yarn_theta=rope["theta"], yarn_original_length=rope["original_context_length"],
        yarn_factor=factor, yarn_beta_fast=rope.get("beta_fast", 32), yarn_beta_slow=rope.get("beta_slow", 1),
        attention_dropout=family["dropout"], pad_token_id=tokenizer.token_to_id("<|pad|>"),
        bos_token_id=tokenizer.token_to_id("<|begin_of_text|>"), eos_token_id=meta["tokenizer"]["end_of_text_id"],
    )
    config.auto_map = {
        "AutoConfig": "configuration_dmtllm.DMTLLMConfig",
        "AutoModel": "modeling_dmtllm.DMTLLMModel",
        "AutoModelForCausalLM": "modeling_dmtllm.DMTLLMForCausalLM",
    }
    return config


def convert(source, output):
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    meta = checked_metadata(source)
    tokenizer = Tokenizer.from_file(str(source / "tokenizer.json"))
    state = torch.load(source / "model.pt", weights_only=True, mmap=True, map_location="cpu")
    config = build_config(meta, tokenizer, state)
    if not torch.equal(state["readout.weight"], state["token_embedding.weight"]):
        raise ValueError("Source embedding and readout differ")
    # Assign memory-mapped tensors without allocating a second full model.
    with torch.device("meta"):
        model = DMTLLMForCausalLM(config)
    mapped = {("lm_head.weight" if k == "readout.weight" else "model." + k): v for k, v in state.items()}
    model.load_state_dict(mapped, strict=True, assign=True)
    model.tie_weights()
    if model.lm_head.weight is not model.model.token_embedding.weight:
        raise RuntimeError("Tied embedding lost during conversion")
    special = {"eos_token": tokenizer.id_to_token(config.eos_token_id)}
    for field, token in (("pad_token", "<|pad|>"), ("bos_token", "<|begin_of_text|>"), ("unk_token", "<|unk|>")):
        if tokenizer.token_to_id(token) is not None:
            special[field] = token
    fast = PreTrainedTokenizerFast(tokenizer_object=tokenizer, model_max_length=config.max_position_embeddings,
                                  padding_side="left", model_input_names=["input_ids", "attention_mask"],
                                  clean_up_tokenization_spaces=False, **special)
    if len(fast) != config.vocab_size:
        raise ValueError("Unexpected change to tokenizer vocabulary")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        dest = Path(scratch)
        model.save_pretrained(dest, safe_serialization=True, max_shard_size="10GB")
        fast.save_pretrained(dest)
        # Retain the exact tokenizer artifact used by the original model.
        shutil.copyfile(source / "tokenizer.json", dest / "tokenizer.json")
        for module in ("configuration_dmtllm.py", "modeling_dmtllm.py"):
            shutil.copyfile(Path(__file__).with_name(module), dest / module)
        dest.rename(output)
    print(f"Saved {model.num_parameters():,} parameters ({model.dtype}) to {output}")
