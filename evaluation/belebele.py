"""Run base model benchmarks with a DMTLLM YaRN export or a Hugging Face causal LM."""

import argparse
import json
import math
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from string import ascii_uppercase
from tempfile import NamedTemporaryFile

import torch
from lm_eval import evaluator
from lm_eval.api.model import TemplateLM
from lm_eval.tasks import TaskManager
from tokenizers import Tokenizer
from tqdm import tqdm

from hf_export.loading import loading_options
from . import coding, ruler
from .kv_cache import KVCache


DEFAULT_EXPORT = Path("training/runs/exp21_100b_32k_yarn/exports/extend32k")
LANGUAGES = {
    "ko": "kor_Hang", "en": "eng_Latn", "zh": "zho_Hans", "ja": "jpn_Jpan",
    "ar": "arb_Arab", "hi": "hin_Deva", "th": "tha_Thai", "ru": "rus_Cyrl",
    "vi": "vie_Latn", "es": "spa_Latn", "fr": "fra_Latn", "de": "deu_Latn",
    "pt": "por_Latn", "id": "ind_Latn", "it": "ita_Latn",
}


DEFAULT_FEWSHOT = {
    "hellaswag": 0, "piqa": 0, "arc_easy": 0, "arc_challenge": 0, "winogrande": 0,
    "mmlu": 5, "kmmlu": 5, "haerae": 5, "belebele": 5, "global_mmlu": 5,
    "gsm8k": 8, "mgsm": 8,
    "humaneval": 0, "mbpp": 0, "ruler": 0,
}
TASKS = tuple(DEFAULT_FEWSHOT)
MULTILINGUAL = {
    "belebele": LANGUAGES,
    "global_mmlu": {lang: lang for lang in LANGUAGES if lang != "th"},
    "mgsm": {lang: lang for lang in ("en", "zh", "ja", "th", "ru", "es", "fr", "de")},
}
PREFIX = {"belebele": "belebele_", "global_mmlu": "global_mmlu_full_", "mgsm": "mgsm_native_cot_"}


class BelebeleLM(TemplateLM):
    """Score continuations and generate greedy completions with the exported decoder."""

    def __init__(self, directory, device, precision):
        from training.generation import load_generation_export

        super().__init__()
        # Variable passage lengths would repeatedly specialize the compiled training kernel.
        self.model, self.meta = load_generation_export(
            directory, device=device, precision=precision, attention_backend="reference"
        )
        self._device = next(self.model.parameters()).device
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))

    @property
    def tokenizer_name(self):
        return self.meta["tokenizer"]["sha256"]

    @property
    def eot_token_id(self):
        return self.meta["tokenizer"]["end_of_text_id"]

    def tok_encode(self, string, add_special_tokens=None, **kwargs):
        return self.tokenizer.encode(string, add_special_tokens=bool(add_special_tokens)).ids

    @torch.inference_mode()
    def _loglikelihood_tokens(self, requests, disable_tqdm=False, **kwargs):
        from training.main_export import last_token_logits

        previous = None
        scores = []
        for _, context, answer in tqdm(requests, desc="Scoring choices", disable=disable_tqdm):
            if not context or not answer:
                raise ValueError("Expected a nonempty prompt and continuation")
            if len(context) + len(answer) - 1 > self.model.config.max_seq_len:
                raise ValueError("Input exceeds model context length. Reduce --num-fewshot.")
            if len(answer) == 1:
                if context != previous:
                    tokens = torch.tensor([context], device=self.device)
                    if len(context) > 2048:
                        logits = KVCache(self.model, len(context)).logits(tokens)[0].float()
                    else:
                        logits = last_token_logits(self.model, tokens)[0].float()
                    log_probs = logits.log_softmax(dim=-1)
                    greedy = logits.argmax().item()
                    previous = context
                score = log_probs[answer[0]].item()
                is_greedy = greedy == answer[0]
            else:
                score, is_greedy = self._score_continuation(context, answer)
            if not math.isfinite(score):
                raise ValueError("Non-finite answer log probability")
            scores.append((score, is_greedy))
        return scores

    def _score_continuation(self, context, answer):
        # Teacher forcing: the last prompt token predicts the first answer token.
        tokens = torch.tensor([context + answer[:-1]], device=self.device)
        hidden = self.model.token_embedding(tokens) * self.model.config.input_mult
        for layer in self.model.layers:
            hidden = layer(hidden)
        hidden = self.model.final_norm(hidden[0, -len(answer):])
        targets = torch.tensor(answer, device=self.device)
        # Avoid materializing 128K vocabulary logits for the entire prompt.
        total = torch.zeros((), device=self.device)
        greedy = torch.ones((), dtype=torch.bool, device=self.device)
        for states, labels in zip(hidden.split(128), targets.split(128), strict=True):
            logits = self.model.readout(states).float()
            total -= torch.nn.functional.cross_entropy(logits, labels, reduction="sum")
            greedy &= (logits.argmax(-1) == labels).all()
        return total.item(), greedy.item()

    @property
    def max_length(self):
        return self.model.config.max_seq_len

    @torch.inference_mode()
    def generate_until(self, requests, disable_tqdm=False, **kwargs):
        outputs = []
        for request in tqdm(requests, desc="Generating", disable=disable_tqdm):
            prompt, options = request.args
            if options.get("do_sample"):
                raise ValueError("Evaluation supports greedy decoding only")
            stops = options.get("until") or []
            if isinstance(stops, str):
                stops = [stops]
            ids = self.tok_encode(prompt) or [self.eot_token_id]
            budget = min(options.get("max_gen_toks", 256), self.max_length - len(ids))
            if budget <= 0:
                raise ValueError("No room to generate within the model context")
            cache = KVCache(self.model, len(ids) + budget)
            tokens = torch.tensor([ids], device=self.device)
            generated = []
            text = ""
            for _ in range(budget):
                tokens = cache.logits(tokens).argmax(-1, keepdim=True)
                token = tokens.item()
                if token == self.eot_token_id:
                    break
                generated.append(token)
                text = self.tokenizer.decode(generated, skip_special_tokens=False)
                end = min((text.index(stop) for stop in stops if stop and stop in text), default=None)
                if end is not None:
                    text = text[:end]
                    break
            outputs.append(text)
            del cache
        return outputs

    def loglikelihood_rolling(self, requests, **kwargs):
        raise NotImplementedError("Rolling likelihood is not implemented")


def load_model(args):
    if args.hf_model is None:
        model = BelebeleLM(args.export_dir, args.device, args.precision)
        return model, {
            "step": model.meta["step"], "weights_sha256": model.meta["weights_sha256"],
            "tokenizer_sha256": model.tokenizer_name,
        }

    try:
        from lm_eval.models.huggingface import HFLM
    except ImportError as error:
        raise SystemExit(
            "Install the Hugging Face backend with uv pip install -r evaluation/requirements-hf.txt"
            f" ({error})"
        ) from error
    dtype = {"auto": "auto", "fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}
    options = loading_options(args.hf_model, args.revision, args.trust_remote_code)
    if args.trust_remote_code:
        from transformers import AutoTokenizer

        options["tokenizer"] = AutoTokenizer.from_pretrained(
            args.hf_model, fix_mistral_regex=False, **options)
    model = HFLM(pretrained=args.hf_model, backend="causal", device=args.device,
                 dtype=dtype[args.precision], batch_size=1, softmax_dtype="float32", **options)
    return model, {
        "hf_model": args.hf_model,
        "trust_remote_code": args.trust_remote_code,
        "hf_revision": args.revision or getattr(model.config, "_commit_hash", None),
        "transformers": version("transformers"),
    }


def summarize(task, run):
    metrics = run.get("groups", {}).get(task, run["results"].get(task))
    samples = run["samples"]
    if task == "gsm8k" or task.startswith("mgsm_native_cot_"):
        return {
            "task": task, "questions": len({row["doc_id"] for row in samples[task]}), "task_version": run["versions"][task],
            "exact_match": {key.split(",", 1)[1]: float(value) for key, value in metrics.items()
                            if key.startswith("exact_match,")},
        }
    size = max(len(row["filtered_resps"]) for rows in samples.values() for row in rows)
    matrix = [[0] * size for _ in range(size)]
    for rows in samples.values():
        for row in rows:
            scores = [response[0] for response in row["filtered_resps"]]
            if not all(math.isfinite(value) for value in scores):
                raise ValueError(f"Non-finite score in {task}")
            predicted = max(range(len(scores)), key=scores.__getitem__)
            # WinoGrande scores the same suffix against two different prefixes.
            target = str(row["target"]).strip("() ")
            if task == "winogrande":
                gold = int(row["doc"]["answer"]) - 1
            elif len(target) == 1 and target in ascii_uppercase:
                gold = ascii_uppercase.index(target)
            else:
                gold = int(target)
            if not 0 <= gold < len(scores) or (predicted == gold) != bool(row["acc"]):
                raise ValueError(f"Choice mapping disagrees with lm-eval for {task}")
            matrix[gold][predicted] += 1
    labels = ascii_uppercase[:size]
    result = {
        "task": task, "accuracy": float(metrics["acc,none"]),
        "questions": sum(map(sum, matrix)), "task_version": run["versions"].get(task),
        "prediction_counts": dict(zip(labels, map(sum, zip(*matrix)))),
        "confusion_matrix": matrix,
    }
    if "acc_norm,none" in metrics:
        result["accuracy_normalized"] = float(metrics["acc_norm,none"])
    return result


def evaluate_task(model, manager, task, args, shots):
    run = evaluator.simple_evaluate(
        model=model, tasks=[task], task_manager=manager, num_fewshot=shots,
        limit=args.limit, log_samples=True, bootstrap_iters=0,
    )
    result = summarize(task, run)
    result["num_fewshot"] = shots
    print(task, result, flush=True)
    return result


def resume_report(path, metadata, shots_by_task, limit):
    report = json.loads(path.read_text(encoding="utf-8"))
    if ("hf_model" in report) != ("hf_model" in metadata):
        raise ValueError("Cannot resume with a different model backend")
    for key, value in {**metadata, "limit_per_task": limit}.items():
        if key not in report or report[key] != value:
            raise ValueError(f"Cannot resume: {key} differs from {path}")
    for task, shots in shots_by_task.items():
        if report.get("num_fewshot_by_task", {}).get(task) != shots:
            raise ValueError(f"Cannot resume: task or shot count differs for {task}")
    return report


def save_report(path, report):
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False)
    temp = Path(stream.name)
    try:
        with stream:
            stream.write(payload)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--export-dir", type=Path, default=DEFAULT_EXPORT)
    source.add_argument("--hf-model", help="Hugging Face model ID or local Transformers directory")
    parser.add_argument("--revision", help="Reviewed Hub commit SHA")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--tasks", nargs="+", choices=[*TASKS, "all"], default=["belebele"],
                        help="Run selected tasks in order or use all for the full suite")
    parser.add_argument("--languages", nargs="+", choices=[*LANGUAGES, "all"], help="Belebele, Global-MMLU, MGSM")
    parser.add_argument("--limit", type=int, help="Maximum questions per task, language or subject")
    parser.add_argument("--num-fewshot", type=int, help="Override task defaults (5 for knowledge and reading, 8 for math, 0 otherwise)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    parser.add_argument("--output", type=Path, help="Optional JSON report path")
    parser.add_argument("--resume", action="store_true", help="Continue an existing --output report")
    parser.add_argument("--generate-only", action="store_true", help="Only produce EvalPlus samples")
    parser.add_argument("--output-dir", type=Path, default=Path("evaluation/results/coding"))
    parser.add_argument("--code-cache", type=Path, default=Path.home() / ".cache/dmtllm/evalplus")
    parser.add_argument("--code-max-tokens", type=int, default=1024)
    parser.add_argument("--lengths", type=int, nargs="+", choices=[4096, 8192, 16384, 32768], default=[4096])
    parser.add_argument("--ruler-tasks", choices=ruler.SUBTASKS, nargs="+", default=ruler.SUBTASKS)
    args = parser.parse_args()
    if (args.revision or args.trust_remote_code) and not args.hf_model:
        parser.error("--revision and --trust-remote-code require --hf-model")
    if args.resume and (not args.output or not args.output.is_file()):
        parser.error("--resume requires an existing --output report")
    if "all" in args.tasks and len(args.tasks) > 1:
        parser.error("Use --tasks all on its own")
    tasks = TASKS if args.tasks == ["all"] else tuple(dict.fromkeys(args.tasks))
    if args.num_fewshot is not None and (args.num_fewshot < 0 or ("belebele" in tasks and args.num_fewshot >= 900)):
        parser.error("--num-fewshot must be nonnegative and below 900 for Belebele")
    if args.limit is not None and (args.limit < 1 or ("belebele" in tasks and args.limit > 900)):
        parser.error("--limit must be positive and at most 900 for Belebele")
    if args.generate_only and not set(tasks) <= coding.DATASETS.keys():
        parser.error("--generate-only requires only humaneval and/or mbpp")
    if args.code_max_tokens < 1:
        parser.error("--code-max-tokens must be positive")
    if args.num_fewshot and (set(tasks) & (set(coding.DATASETS) | {"ruler"})):
        parser.error("EvalPlus and RULER use 0-shot. Run few-shot tasks separately.")
    if args.languages and not set(tasks).intersection(MULTILINGUAL):
        parser.error("--languages requires belebele, global_mmlu or mgsm")
    if args.languages and "all" in args.languages and len(args.languages) > 1:
        parser.error("Use --languages all on its own")
    selected = {}
    for task in tasks:
        if task in MULTILINGUAL:
            available = MULTILINGUAL[task]
            languages = args.languages or [next(iter(available))]
            selected[task] = list(available) if languages == ["all"] else list(dict.fromkeys(languages))
            if not set(selected[task]) <= available.keys():
                parser.error(f"{task} supports {', '.join(available)}")
    if args.output and any(args.output.resolve() == (args.output_dir / f"{task}.{suffix}").resolve()
                           for task in coding.DATASETS for suffix in ("jsonl", "meta.json")):
        parser.error("--output must be separate from EvalPlus files")
    shots_by_task = {
        task: DEFAULT_FEWSHOT[task] if args.num_fewshot is None else args.num_fewshot
        for task in tasks
    }
    print("Evaluation plan:", ", ".join(f"{task} ({n}-shot)" for task, n in shots_by_task.items()), flush=True)
    model, metadata = load_model(args)
    metadata.update(lm_eval=version("lm_eval"), device=str(model.device),
                    precision=str(next(model.model.parameters()).dtype))
    report = {**metadata, "limit_per_task": args.limit, "num_fewshot_by_task": shots_by_task}
    if len(set(shots_by_task.values())) == 1:
        report["num_fewshot"] = shots_by_task[tasks[0]]
    if args.resume:
        report = resume_report(args.output, metadata, shots_by_task, args.limit)
    manager = TaskManager() if set(tasks) - coding.DATASETS.keys() - {"ruler"} else None

    def save():
        if args.output:
            save_report(args.output, report)

    for task, shots in shots_by_task.items():
        if task in coding.DATASETS:
            report.setdefault("coding", {})[task] = coding.generate_code(model, task, args, metadata)
        elif task == "ruler":
            report.setdefault("ruler", {})
            ruler.evaluate_ruler(model, args, report["ruler"], save)
        elif task in MULTILINGUAL:
            if task == "belebele":
                group = report
                report["limit_per_language"] = args.limit
            else:
                group = report.setdefault("benchmarks", {}).setdefault(task, {})
            results = group.setdefault("languages", {})
            for lang in selected[task]:
                if lang in results:
                    print(f"Resume: skipping {task} {lang}", flush=True)
                    continue
                group.pop("macro_accuracy" if task != "mgsm" else "macro_exact_match", None)
                name = PREFIX[task] + MULTILINGUAL[task][lang]
                results[lang] = evaluate_task(model, manager, name, args, shots)
                save()
            if task == "mgsm":
                report["benchmarks"][task]["macro_exact_match"] = {
                    key: mean(row["exact_match"][key] for row in results.values())
                    for key in next(iter(results.values()))["exact_match"]
                }
            else:
                group["macro_accuracy"] = mean(row["accuracy"] for row in results.values())
        elif task in report.get("benchmarks", {}):
            print(f"Resume: skipping {task}", flush=True)
            continue
        else:
            report.setdefault("benchmarks", {})[task] = evaluate_task(model, manager, task, args, shots)
        save()
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
