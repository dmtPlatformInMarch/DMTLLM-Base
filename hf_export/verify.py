"""Compare a local Transformers export to the native reference, one GPU model at a time."""

import gc
import json

import torch
import transformers
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluation.kv_cache import KVCache
from training.generation import load_generation_export

PROMPTS = ("인공지능이란", "The capital of France is", "기계 학습 (machine learning) 은", "def fibonacci(n):\n    ")


def compare(a, b):
    x, y = a.double(), b.double()
    diff = (x - y).abs()
    return {"max_abs": diff.max().item(), "mean_abs": diff.mean().item(),
            "top1_equal": torch.equal(x.argmax(-1), y.argmax(-1)),
            "cosine_min": torch.nn.functional.cosine_similarity(x, y, dim=-1).min().item()}


@torch.inference_mode()
def reference(source, device, prompts, lengths):
    meta = json.loads((source / "export.json").read_text())
    model, _ = load_generation_export(source, device=device, precision=meta["precision"],
                                      attention_backend="reference")
    results = []
    for ids in prompts:
        tokens = torch.tensor([ids], device=device)
        logits = model(tokens)["logits"].cpu()
        cache = KVCache(model, len(ids) + 16)
        generated = []
        for _ in range(16):
            tokens = cache.logits(tokens).argmax(-1, keepdim=True)
            generated.append(tokens.item())
            if generated[-1] == meta["tokenizer"]["end_of_text_id"]:
                break
        results.append((logits, generated))
    long = {}
    for length in lengths:
        print(f"Native prefill {length}", flush=True)
        ids = repeat_tokens(prompts, length, device)
        long[length] = KVCache(model, length).logits(ids, chunk_size=128).cpu()
    return results, long


def repeat_tokens(prompts, length, device):
    block = torch.tensor([sum(prompts, [])], device=device)
    return block.repeat(1, length // block.shape[1] + 1)[:, :length]


@torch.inference_mode()
def verify(args):
    src, dest, device = args.source, args.output, args.device
    meta = json.loads((src / "export.json").read_text())
    lengths = args.length or []
    if any(n < 1 or n > meta["context_length"] for n in lengths):
        raise ValueError("Invalid prefill length")
    raw = Tokenizer.from_file(str(src / "tokenizer.json"))
    tokenizer = AutoTokenizer.from_pretrained(dest, local_files_only=True, trust_remote_code=True,
                                              fix_mistral_regex=False)
    prompts = [raw.encode(s, add_special_tokens=False).ids for s in PROMPTS]
    for text, ids in zip(PROMPTS, prompts, strict=True):
        if tokenizer.encode(text) != ids or tokenizer.decode(ids) != raw.decode(ids):
            raise ValueError(f"Tokenizer mismatch for {text!r}")
    print("Loading native reference", flush=True)
    expected, long = reference(src, device, prompts, lengths)
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    print("Reloading from standalone AutoModelForCausalLM", flush=True)
    model, info = AutoModelForCausalLM.from_pretrained(
        dest, trust_remote_code=True, local_files_only=True, dtype="auto", output_loading_info=True)
    if any(info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(info)
    if model.get_input_embeddings().weight is not model.get_output_embeddings().weight:
        raise ValueError("Missing embedding tie")
    state = torch.load(src / "model.pt", weights_only=True, mmap=True, map_location="cpu")
    converted = model.state_dict()
    for name, tensor in state.items():
        target = converted.pop("lm_head.weight" if name == "readout.weight" else "model." + name)
        if tensor.dtype != target.dtype or not torch.equal(tensor, target):
            raise ValueError(f"Weight mismatch: {name}")
    if converted:
        raise ValueError(f"Unexpected weights: {list(converted)}")
    report = dict(source_sha256=meta["weights_sha256"], transformers=transformers.__version__,
                  torch=str(torch.__version__), device=torch.cuda.get_device_name() if device == "cuda" else device,
                  dtype=str(model.dtype), parameters=model.num_parameters(), matching_state_keys=len(state),
                  tied=True, prompts=[], prefill={})
    del state, tensor, target
    model.to(device).eval()
    for text, (logits, tokens) in zip(PROMPTS, expected, strict=True):
        inputs = tokenizer(text, return_tensors="pt").to(device)
        actual = model(**inputs, use_cache=False).logits.cpu()
        generated = model.generate(**inputs, max_new_tokens=16, do_sample=False, use_cache=True)
        ids = generated[0, inputs.input_ids.size(1):].tolist()
        row = dict(prompt=text, **compare(logits, actual), native_ids=tokens, hf_ids=ids, greedy_equal=ids == tokens)
        print(row, flush=True)
        report["prompts"].append(row)
    for length in lengths:
        ids = repeat_tokens(prompts, length, device)
        actual = model(ids, logits_to_keep=1, use_cache=False).logits[:, -1].cpu()
        report["prefill"][str(length)] = compare(long[length], actual)
        print(length, report["prefill"][str(length)], flush=True)
        if args.matched_chunks:
            cache = None
            for part in ids.split(128, dim=1):
                result = model(part, past_key_values=cache, logits_to_keep=1, use_cache=True)
                cache = result.past_key_values
            matched = compare(long[length], result.logits[:, -1].cpu())
            report.setdefault("matched_chunks", {})[str(length)] = matched
            print("128-token cached prefill", length, matched, flush=True)
            del result, cache
    checks = report["prompts"] + list(report["prefill"].values()) + list(report.get("matched_chunks", {}).values())
    report["passed"] = all(c["top1_equal"] and c["cosine_min"] >= 0.9999 and c.get("greedy_equal", True)
                           for c in checks)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    if not report["passed"]:
        raise ValueError("Logit or greedy generation mismatch. Inspect the report.")
    print("Verification passed")
