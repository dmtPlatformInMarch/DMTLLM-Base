"""Run lm-eval RULER one length and one subtask at a time."""

from statistics import mean
from tempfile import TemporaryDirectory

from lm_eval import evaluator
from lm_eval.tasks import TaskManager


SUBTASKS = (
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multiquery", "niah_multivalue", "ruler_vt", "ruler_cwe",
    "ruler_fwe", "ruler_qa_squad", "ruler_qa_hotpot",
)


def evaluate_ruler(model, args, results, save):
    from transformers import PreTrainedTokenizerFast

    if max(args.lengths) > model.max_length:
        raise ValueError("RULER length exceeds model context. Select shorter --lengths.")
    with TemporaryDirectory() as directory:
        # Hand the synthetic data builder a local copy of the tokenizer used for inference.
        tokenizer = model.tokenizer if args.hf_model else PreTrainedTokenizerFast(
            tokenizer_object=model.tokenizer, model_max_length=model.max_length)
        tokenizer.save_pretrained(directory)
        for length in dict.fromkeys(args.lengths):
            manager = TaskManager(metadata={"tokenizer": directory, "max_seq_lengths": [length]})
            result = results.setdefault(str(length), {"subtasks": {}})
            scores = result["subtasks"]
            for task in dict.fromkeys(args.ruler_tasks):
                if task in scores:
                    print(f"Resume: skipping {length} {task}", flush=True)
                    continue
                spec = task
                if task == "ruler_qa_hotpot":
                    from .hotpot import task_config
                    spec = task_config()
                run = evaluator.simple_evaluate(
                    model=model, tasks=[spec], task_manager=manager, num_fewshot=0,
                    limit=args.limit, log_samples=True, bootstrap_iters=0,
                )
                rows = run["samples"][task]
                if not rows or any(row["doc"]["max_length"] != length for row in rows):
                    raise ValueError(f"Unexpected RULER length for {task}")
                score = float(run["results"][task][f"{length},none"])
                if not 0 <= score <= 1:
                    raise ValueError(f"Invalid RULER score for {task} at {length}")
                result.pop("macro_score", None)
                result.pop("full_suite", None)
                scores[task] = {"score": score, "questions": len(rows)}
                print(length, task, scores[task], flush=True)
                del run, rows
                save()
            result["macro_score"] = mean(item["score"] for item in scores.values())
            result["full_suite"] = len(scores) == len(SUBTASKS) and all(
                item["questions"] == 500 for item in scores.values())
            save()
