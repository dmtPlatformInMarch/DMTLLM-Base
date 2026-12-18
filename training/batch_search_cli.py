"""Run batch candidates in separate processes and compare at equal token counts."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import signal
import subprocess
import sys
from pathlib import Path

from .batch_search_config import BatchSearchConfig, describe_search, request_identity
from .long_document_audit import write_json
from .main_config import MainConfig


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/exp17_batch_512k_1m.json"


def summarize_search(config):
    describe_search(config)
    root = Path(config.output_dir)
    rows, signatures, problems = [], [], []
    for batch in config.batch_tokens:
        path = root / f"batch_{batch}" / "summary.json"
        if not path.exists():
            rows.append({"batch_tokens": batch, "status": "MISSING"})
            continue
        value = json.loads(path.read_text())
        spec = value.get("run_spec") or {}
        parent = spec.get("parent_run_spec", {})
        device_type = parent.get("device_type", value.get("device_type"))
        compatible = (value.get("format"), value.get("version")) == ("dmt-batch-trial", 1)
        compatible &= value.get("request_identity") == request_identity(config, batch, device_type)
        compatible &= value.get("batch_tokens") == batch
        compatible &= value.get("additional_tokens") == config.additional_tokens
        if not compatible:
            problems.append(f"settings/code differ for batch {batch}")
        if value.get("status") == "COMPLETE":
            valid = (value.get("trial_tokens") == config.additional_tokens
                     and value.get("tokens_seen") == value.get("source_tokens_seen", 0) + config.additional_tokens
                     and value.get("trial_updates") == config.additional_tokens // batch
                     and (value.get("last_validation") or {}).get("loss") is not None)
            if not valid:
                problems.append(f"incomplete token/validation counters for batch {batch}")
            signatures.append({key: spec.get(key) for key in ("parent_run_spec", "source_checkpoint_sha256",
                               "source_step", "source_tokens_seen", "additional_tokens")})
        rows.append({key: value.get(key) for key in ("batch_tokens", "status", "micro_batch_size",
                    "gradient_accumulation_steps", "trial_updates", "trial_tokens", "tokens_seen",
                    "source_tokens_seen", "learning_rate", "initial_validation", "last_validation",
                    "train_tokens_per_second", "peak_allocated_bytes", "peak_reserved_bytes", "last_error")})
    if signatures and any(item != signatures[0] for item in signatures[1:]):
        problems.append("candidates did not use the same parent checkpoint/data/runtime")
    complete = not problems and all(row["status"] == "COMPLETE" for row in rows)
    result = {"format": "dmt-batch-search-comparison", "version": 1,
              "experiment_number": config.experiment_number,
              "status": "COMPLETE" if complete else "INCOMPLETE", "problems": problems,
              "additional_tokens_per_candidate": config.additional_tokens, "candidates": rows,
              "selection": "No automatic promotion to the main run; compare validation at equal tokens.",
              "comparison": None}
    if complete and len(rows) == 2:
        small, large = sorted(rows, key=lambda row: row["batch_tokens"])
        rates = [small["train_tokens_per_second"], large["train_tokens_per_second"]]
        result["comparison"] = {
            "larger_batch": large["batch_tokens"], "smaller_batch": small["batch_tokens"],
            "validation_loss_delta_large_minus_small": large["last_validation"]["loss"] - small["last_validation"]["loss"],
            "throughput_ratio_large_over_small": rates[1] / rates[0] if all(rates) else None,
        }
    write_json(root / "comparison.json", result)
    lines = ["# Batch 비교", "", f"상태: {result['status']}", "",
             "| Batch tokens | 상태 | 추가 tokens | Validation loss | Train tokens/s |",
             "|---:|---|---:|---:|---:|"]
    for row in rows:
        validation = row.get("last_validation") or {}
        loss = validation.get("loss")
        rate = row.get("train_tokens_per_second")
        lines.append(f"| {row['batch_tokens']:,} | {row['status']} | {row.get('trial_tokens', 0):,} | "
                     f"{f'{loss:.6f}' if loss is not None else 'N/A'} | {f'{rate:,.2f}' if rate else 'N/A'} |")
    lines += ["", "두 후보의 상태가 COMPLETE이고 동일한 토큰 수를 소비한 경우에 최종 결과를 비교합니다.",
              "처리량은 프로세스마다 초기 update를 제외하며 평가·저장 시간을 포함하지 않습니다.",
              "", *[f"- {problem}" for problem in problems]]
    temporary = root / "comparison.md.part"
    temporary.write_text("\n".join(lines) + "\n")
    os.replace(temporary, root / "comparison.md")
    return result


def run_candidates(config, config_path, *, device, resume):
    child, stopped, handlers, source_guard = None, False, {}, None

    def stop(signum, frame):
        nonlocal stopped
        stopped = True
        if child is not None and child.poll() is None:
            try:
                child.send_signal(signum)
            except ProcessLookupError:
                pass

    try:
        if not Path(config.source_checkpoint).is_file():
            raise FileNotFoundError(f"source checkpoint is missing: {config.source_checkpoint}")
        main = MainConfig.from_json(config.main_config)
        source_guard = (Path(main.output_dir) / "run.lock").open("a")
        try:
            fcntl.flock(source_guard, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("stop the main trainer before starting the comparison") from error
        for sig in (signal.SIGINT, signal.SIGTERM):
            handlers[sig] = signal.signal(sig, stop)
        for batch in config.batch_tokens:
            if stopped:
                break
            command = [sys.executable, "-u", "-m", "training.batch_search_cli", "--config", str(config_path),
                       "train", "--batch-tokens", str(batch), "--device", device]
            if resume:
                command.append("--resume")
            print(f"starting isolated batch candidate {batch:,} ...", flush=True)
            child = subprocess.Popen(command)
            code = child.wait()
            child = None
            if code:
                print(f"batch candidate {batch:,} exited with code {code}; preserving its result", flush=True)
        result = summarize_search(config)
        print(json.dumps(result, indent=2), flush=True)
        return 130 if stopped else (0 if result["status"] == "COMPLETE" else 1)
    finally:
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        if source_guard is not None:
            source_guard.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("describe", "run", "train", "summarize"):
        command = commands.add_parser(name)
        if name in {"run", "train"}:
            command.add_argument("--device", default="cuda")
            command.add_argument("--resume", action="store_true")
        if name == "train":
            command.add_argument("--batch-tokens", type=int, required=True)
            command.add_argument("--max-updates", type=int)
    args = parser.parse_args(argv)
    config = BatchSearchConfig.from_json(args.config)
    if args.command == "describe":
        print(json.dumps(describe_search(config), indent=2))
        return 0
    if args.command == "summarize":
        print(json.dumps(summarize_search(config), indent=2))
        return 0
    if args.command == "run":
        describe_search(config)
        return run_candidates(config, args.config.resolve(), device=args.device, resume=args.resume)
    from .batch_search import run_batch_trial

    result = run_batch_trial(config, args.batch_tokens, device=args.device, resume=args.resume, max_updates=args.max_updates)
    print(json.dumps({"status": result["status"], "batch_tokens": args.batch_tokens,
                      "trial_tokens": result["trial_tokens"], "validation": result["last_validation"]}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
