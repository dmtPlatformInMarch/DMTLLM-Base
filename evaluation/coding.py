"""Produce raw EvalPlus solutions. This module never imports or runs candidate code."""

import gzip
import hashlib
import json
from types import SimpleNamespace
from urllib.request import urlopen

from tqdm import tqdm


# Release assets used by evalplus 0.3.1. Keep generation independent of the execution stack.
DATASETS = {
    "humaneval": ("HumanEvalPlus", "v0.1.10", "272720b90ac375502c8ed23cd791c2a93dfb22a911641a494da74a426c09f101"),
    "mbpp": ("MbppPlus", "v0.2.0", "af43697e8791c4c149bdfd6b489d8b5412507551ac20e28a439f650b8225db63"),
}


def prompts(task, cache):
    name, version, digest = DATASETS[task]
    path = cache / f"{name}.jsonl.gz"
    if path.exists():
        raw = path.read_bytes()
    else:
        url = f"https://github.com/evalplus/{name.lower()}_release/releases/download/{version}/{path.name}"
        with urlopen(url, timeout=120) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Unexpected EvalPlus release checksum for {path}")
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    rows = map(json.loads, gzip.decompress(raw).splitlines())
    return [(row["task_id"], row["prompt"].strip() + "\n") for row in rows]


def generate_code(model, task, args, metadata):
    problems = prompts(task, args.code_cache)
    directory = args.output_dir
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / f"{task}.jsonl"
    manifest = directory / f"{task}.meta.json"
    settings = {
        **metadata, "task": task, "release": DATASETS[task][1], "num_fewshot": 0,
        "max_new_tokens": args.code_max_tokens, "decoding": "greedy", "format_version": 1,
        "total": len(problems),
    }
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            raise ValueError(f"Different generation settings in {manifest}. Use a new --output-dir.")
    elif output.exists():
        raise ValueError(f"Cannot resume {output} without its generation metadata")
    else:
        manifest.write_text(json.dumps(settings, indent=2) + "\n")
    count = 0
    if output.exists():
        with output.open(encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                if (count >= len(problems) or row["task_id"] != problems[count][0]
                        or not isinstance(row["solution"], str) or not line.endswith("\n")):
                    raise ValueError(f"Invalid record {count + 1} in {output}")
                count += 1
    subset = problems[:args.limit]
    if count > len(subset):
        raise ValueError("Existing samples exceed --limit. Use a new --output-dir.")
    with output.open("a", encoding="utf-8") as stream:
        for task_id, prompt in tqdm(subset[count:], desc=task, initial=count, total=len(subset)):
            # Match EvalPlus 0.3.1 EOS and extra_eos_for_direct_completion.
            stops = ["<|endoftext|>", "<|endofmask|>", "</s>", "\nif __name__", "\ndef main(", "\nprint("]
            if task == "humaneval":
                stops.extend(["\ndef ", "\nclass ", "\nimport ", "\nfrom ", "\nassert "])
            else:
                stops.extend(['\n"""', "\nassert"])
            options = {"do_sample": False, "max_gen_toks": args.code_max_tokens, "until": stops}
            if len(model.tok_encode(prompt)) + args.code_max_tokens > model.max_length:
                raise ValueError(f"{task_id} exceeds model context. Reduce --code-max-tokens.")
            request = SimpleNamespace(args=(prompt, options))
            completion, = model.generate_until([request], disable_tqdm=True)
            row = {"task_id": task_id, "solution": prompt + completion}
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
    return {"samples": str(output), "generated": len(subset), "total": len(problems),
            "complete": len(subset) == len(problems), "num_fewshot": 0}
