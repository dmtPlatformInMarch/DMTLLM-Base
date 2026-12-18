"""Standalone EvalPlus driver. Execute only inside a disposable isolated worker."""

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path


# Hash the sorted task IDs from the two pinned releases, independently of sample order.
EXPECTED = {
    "humaneval": (164, "77da7ef3747c414099876a7a633bba803d6349f5387bfdfedc8f42a6ffc2e6c3"),
    "mbpp": (378, "ab87c12073a8813261c6b93fc40269b6652dd607fcf7843ed963ad252db59818"),
}


def validate_samples(task, path):
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    total, expected = EXPECTED[task]
    if any(not isinstance(row.get("solution"), str) for row in rows):
        raise ValueError(f"{path}: expected a solution string in every row")
    ids = sorted(row["task_id"] for row in rows)
    if hashlib.sha256("\n".join(ids).encode()).hexdigest() != expected:
        raise ValueError(f"{path}: expected {total} unique official IDs, got {len(ids)} rows. Resume generation.")
    print(f"{task}: validated {total} samples", flush=True)


def score(task, path, directory, workers):
    from evalplus.eval import PASS
    from evalplus.evaluate import evaluate
    from evalplus.sanitize import script as sanitize

    raw = directory / f"{task}.jsonl"
    raw.write_bytes(path.read_bytes())
    sanitize(str(raw))
    samples = directory / f"{task}-sanitized.jsonl"
    validate_samples(task, samples)
    evaluate(dataset=task, samples=str(samples), parallel=workers)
    results = json.loads((directory / f"{task}-sanitized_eval_results.json").read_text())["eval"]
    total = EXPECTED[task][0]
    if len(results) != total or any(len(rows) != 1 for rows in results.values()):
        raise ValueError(f"Incomplete EvalPlus results for {task}")
    base = sum(rows[0]["base_status"] == PASS for rows in results.values())
    plus = sum(rows[0]["base_status"] == rows[0]["plus_status"] == PASS for rows in results.values())
    return {"questions": total, "pass@1": base / total, "plus_pass@1": plus / total}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", choices=EXPECTED, default=list(EXPECTED))
    parser.add_argument("--output-dir", type=Path, default=Path("evalplus-results"))
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--allow-code-execution", action="store_true",
                        help="Run untrusted code. Requires an externally isolated environment.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    files = {task: args.input_dir / f"{task}.jsonl" for task in args.tasks}
    for task, path in files.items():
        validate_samples(task, path)
    if not args.allow_code_execution:
        print("Validation only. No generated code executed.")
        return
    if version("evalplus") != "0.3.1":
        parser.error("Install evalplus==0.3.1 in the isolated scoring environment")
    # EvalPlus reuses existing results by filename. Always start with an empty directory.
    args.output_dir.mkdir(parents=True, exist_ok=False)
    report = {"evalplus": version("evalplus")}
    for task, path in files.items():
        report[task] = score(task, path, args.output_dir, args.workers)
        payload = json.dumps(report, indent=2)
        (args.output_dir / "scores.json").write_text(payload + "\n")
        print(payload)


if __name__ == "__main__":
    main()
