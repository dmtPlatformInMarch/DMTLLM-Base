"""Tune a small μP proxy at the target token batch using the resumable trainer.

Configuration, descriptions and saved-result summaries require only the standard
library. GPU trials run in isolated subprocesses; the frozen main trainer and
the earlier reference search remain unchanged.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import signal
import statistics
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path

from .config import SearchConfig
from .search_state import timestamp_utc, write_json_atomic
from training.config import TrainingConfig


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs/exp18_proxy_1m_lr.json"
# Keep this order identical to the existing trainer's implementation digest.
TRAINER_SOURCES = (
    "training/trainer.py", "training/config.py", "training/data.py", "training/checkpoint.py",
    "model/attention.py", "model/decoder.py", "model/sink_lse.py", "hparam_search/model.py",
    "hparam_search/mup_utils.py", "hparam_search/data.py", "hparam_search/config.py",
    "hparam_search/optimizer_policy.py",
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class ProxyTuningConfig:
    experiment_number: int
    learning_rates: tuple[float, ...]
    seeds: tuple[int, ...]
    training: TrainingConfig

    def __post_init__(self):
        for name in ("learning_rates", "seeds"):
            value = getattr(self, name)
            if not isinstance(value, (list, tuple)) or not value:
                raise ValueError(f"{name} must be a non-empty array")
            object.__setattr__(self, name, tuple(value))
        if (type(self.experiment_number) is not int or self.experiment_number <= 0
                or self.training.experiment_number != self.experiment_number):
            raise ValueError("experiment_number must be positive and match training")
        if (any(type(lr) not in (int, float) or not math.isfinite(lr) or lr <= 0
                for lr in self.learning_rates) or len(set(self.learning_rates)) != len(self.learning_rates)):
            raise ValueError("learning_rates must be distinct finite positive values")
        if (any(type(seed) is not int or seed < 0 for seed in self.seeds)
                or len(set(self.seeds)) != len(self.seeds)):
            raise ValueError("seeds must be distinct non-negative integers")
        unit = self.training.tokens_per_update
        if self.training.train_tokens % unit or self.training.warmup_tokens % unit:
            raise ValueError("train/warmup tokens must contain complete optimizer updates")
        if self.training.log_interval != 1:
            raise ValueError("proxy tuning records every optimizer update; log_interval must be 1")
        family = SearchConfig.from_json(Path(self.training.model_config)).family
        family.shape(self.training.width)
        if self.training.width >= family.target_width:
            raise ValueError("proxy width must be smaller than the target width")
        if self.training.sequence_length > family.max_seq_len:
            raise ValueError("sequence_length exceeds the model family maximum")
        output, dataset = (Path(p).resolve() for p in (self.training.output_dir, self.training.dataset_root))
        protected = [dataset, Path(self.training.model_config).resolve(), Path(self.training.base_shapes).resolve(),
                     PROJECT_ROOT / "training/runs/exp16_64b_32k",
                     PROJECT_ROOT / "training/artifacts/exp16_64b_32k"]
        if any(output == p or output in p.parents or p in output.parents for p in protected):
            raise ValueError("proxy output must be separate from data, model settings and the main run")

    @classmethod
    def from_json(cls, path):
        value = json.loads(Path(path).read_text())
        if not isinstance(value, dict) or set(value) != {"experiment_number", "learning_rates", "seeds", "training"}:
            raise ValueError("invalid proxy-tuning configuration fields")
        training = dict(value["training"])
        if training.get("groups") is not None:
            training["groups"] = tuple(training["groups"])
        return cls(value["experiment_number"], value["learning_rates"], value["seeds"], TrainingConfig(**training))

    def to_dict(self):
        return {"experiment_number": self.experiment_number, "learning_rates": list(self.learning_rates),
                "seeds": list(self.seeds), "training": self.training.to_dict()}


def trials(config):
    root = Path(config.training.output_dir)
    for seed in config.seeds:
        for lr in config.learning_rates:
            name = f"lr_{float(lr)!r}_seed_{seed}"
            yield name, replace(config.training, learning_rate=lr, seed=seed, output_dir=str(root / name))


def describe(config):
    t = config.training
    family = SearchConfig.from_json(Path(t.model_config)).family
    return {
        "experiment_number": config.experiment_number, "phase": "proxy-parameter-tuning",
        "initialization": "fresh proxy per LR/seed; no target checkpoint",
        "config": config.to_dict(), "parameters": family.shape(t.width).estimated_parameters,
        "tokens_per_update": t.tokens_per_update, "updates_per_candidate": t.total_steps,
        "warmup_updates": t.warmup_steps, "tokens_per_candidate": t.train_tokens,
        "total_candidates": len(config.learning_rates) * len(config.seeds),
        "total_training_tokens": len(config.learning_rates) * len(config.seeds) * t.train_tokens,
        "weight_decay_policy": {
            "input_embedding": t.weight_decay if t.embedding_weight_decay is None else t.embedding_weight_decay,
            "output_weight": (t.weight_decay if family.readout_mode == "untied" or t.embedding_weight_decay is None
                              else t.embedding_weight_decay),
            "hidden_matrices": t.weight_decay, "norm_and_sink": 0.0,
        },
        "selection": "Final validation at equal tokens; review trajectory, clipping and repeatability.",
        "trials": [{"name": name, "learning_rate": trial.learning_rate, "seed": trial.seed,
                    "output_dir": trial.output_dir} for name, trial in trials(config)],
    }


def request_spec(config):
    settings = config.to_dict()
    settings["training"].pop("output_dir")
    sources = (*TRAINER_SOURCES, "hparam_search/search_state.py", "hparam_search/proxy_tuning.py")
    return {"config": settings, "model_config_sha256": sha256(config.training.model_config),
            "base_shapes_sha256": sha256(config.training.base_shapes),
            "source_sha256": {name: sha256(PROJECT_ROOT / name) for name in sources}}


def _read_header(config):
    path = Path(config.training.output_dir) / "search.json"
    value = json.loads(path.read_text())
    if ((value.get("format"), value.get("version")) != ("dmt-proxy-tuning", 1)
            or value.get("request_spec") != request_spec(config)):
        raise ValueError("proxy settings/code/base shapes changed; use a new output directory")
    return value


def _initialize(config, *, resume, runtime):
    root = Path(config.training.output_dir)
    manifest_path = Path(config.training.dataset_root) / "manifest.json"
    dataset = json.loads(manifest_path.read_text())
    if (dataset.get("format"), dataset.get("version"), dataset.get("completed")) != ("dmt-token-stream", 1, True):
        raise ValueError("proxy tuning requires a complete packed v1 manifest")
    if (root / "search.json").exists():
        if not resume:
            raise FileExistsError("proxy search exists; use --resume or a new output directory")
        header = _read_header(config)
        if header["manifest_sha256"] != sha256(manifest_path) or header["runtime"] != runtime:
            raise ValueError("proxy dataset or runtime changed; use a new output directory")
    else:
        if any(p.name != "search.lock" for p in root.iterdir()):
            raise FileExistsError("proxy output is not empty and has no search identity")
        header = {"format": "dmt-proxy-tuning", "version": 1, "phase": "proxy-parameter-tuning",
                  "created_at": timestamp_utc(), "request_spec": request_spec(config),
                  "manifest_sha256": sha256(manifest_path), "runtime": runtime,
                  "family": SearchConfig.from_json(Path(config.training.model_config)).family.to_dict(),
                  "trainer_implementation_sha256": hashlib.sha256(b"".join(
                      (PROJECT_ROOT / name).read_bytes() for name in TRAINER_SOURCES)).hexdigest()}
        write_json_atomic(root / "search.json", header)
    directory = root / "configs"
    directory.mkdir(exist_ok=True)
    for name, t in trials(config):
        path = directory / f"{name}.json"
        if path.exists() and json.loads(path.read_text()) != t.to_dict():
            raise ValueError(f"generated training settings changed: {path}")
        write_json_atomic(path, t.to_dict())
    return header


def _validate_state(state, t, header):
    expected = t.to_dict()
    for key in ("output_dir", "dataset_root", "base_shapes", "model_config"):
        expected.pop(key)
    spec = state["run_spec"]
    if (spec["config"] != expected or spec["family"] != header["family"]
            or spec["manifest_sha256"] != header["manifest_sha256"]
            or spec["base_shapes_sha256"] != header["request_spec"]["base_shapes_sha256"]
            or spec["implementation_sha256"] != header["trainer_implementation_sha256"]
            or {k: spec[k] for k in ("device_type", "torch_version")} != header["runtime"]
            or spec["sampling"] != "uniform-with-replacement-over-aligned-windows"):
        raise ValueError(f"trial identity differs: {t.output_dir}")
    if (type(state["step"]) is not int or not 0 <= state["step"] <= t.total_steps
            or state["tokens_seen"] != state["step"] * t.tokens_per_update
            or state["total_steps"] != t.total_steps
            or state["planned_train_tokens"] != t.train_tokens):
        raise ValueError(f"trial counters differ: {t.output_dir}")
    if t.embedding_weight_decay is not None:
        policy = state.get("optimizer_policy", {})
        expected_output = t.embedding_weight_decay if header["family"]["readout_mode"] == "tied" else t.weight_decay
        if (policy.get("input_embedding_weight_decay") != t.embedding_weight_decay
                or policy.get("output_weight_decay") != expected_output
                or policy.get("weights_tied") != (header["family"]["readout_mode"] == "tied")):
            raise ValueError(f"trial embedding decay policy differs: {t.output_dir}")


def summarize(config):
    root = Path(config.training.output_dir)
    header = _read_header(config)
    rows, problems = [], []
    for name, t in trials(config):
        row = {"name": name, "learning_rate": t.learning_rate, "seed": t.seed, "status": "missing"}
        state_path = Path(t.output_dir) / "state.json"
        if state_path.exists():
            s = json.loads(state_path.read_text())
            try:
                _validate_state(s, t, header)
                row.update({k: s[k] for k in ("status", "step", "tokens_seen", "last_error", "last_validation")})
                row["optimizer_policy"] = s.get("optimizer_policy")
                if s["status"] == "complete":
                    records = [json.loads(line) for line in (Path(t.output_dir) / "metrics.jsonl").read_text().splitlines()]
                    train = [r for r in records if r["event"] == "train"]
                    val = [r for r in records if r["event"] == "validation"]
                    if (s["step"] != t.total_steps or s["last_error"] is not None
                            or [r["step"] for r in train] != list(range(1, t.total_steps + 1))
                            or any(r["tokens_seen"] != r["step"] * t.tokens_per_update for r in records)
                            or not val or val[-1]["step"] != t.total_steps
                            or {k: val[-1][k] for k in ("loss", "tokens")} != s["last_validation"]
                            or val[-1]["tokens"] != ((t.eval_tokens + t.micro_batch_size * t.sequence_length - 1)
                                                      // (t.micro_batch_size * t.sequence_length)
                                                      * t.micro_batch_size * t.sequence_length)
                            or not all(math.isfinite(r["loss"]) for r in train + val)
                            or not all(math.isfinite(r[k]) and r[k] > 0 for r in train
                                       for k in ("train_tokens_per_second",))
                            or not all(math.isfinite(r["grad_norm_before_clip"]) for r in train)):
                        raise ValueError("incomplete or non-finite final evaluation/history")
                    rate_seconds = sum(t.tokens_per_update / r["train_tokens_per_second"] for r in train)
                    row.update({"final_validation_loss": s["last_validation"]["loss"],
                                "best_validation_loss": min(r["loss"] for r in val),
                                "validation_history": val,
                                "train_tokens_per_second_including_compile": t.train_tokens / rate_seconds,
                                "max_grad_norm_before_clip": max(r["grad_norm_before_clip"] for r in train),
                                "clipped_updates": sum(r["grad_norm_before_clip"] > t.max_grad_norm for r in train)
                                    if t.max_grad_norm is not None else 0,
                                "peak_allocated_bytes": max(r["peak_allocated_bytes"] for r in train),
                                "group_validation": next((r["groups"] for r in reversed(records)
                                                          if r["event"] == "validation_groups"), None)})
            except (KeyError, ValueError, OSError, ZeroDivisionError) as error:
                row["status"] = "invalid"
                problems.append(f"{name}: {error}")
        worker = Path(t.output_dir) / "worker.json"
        if worker.exists():
            row["worker"] = json.loads(worker.read_text())
            if row["worker"]["status"] == "failed" and row["status"] != "invalid":
                row["status"] = "failed"
        rows.append(row)
    complete = not problems and all(row["status"] == "complete" for row in rows)
    ranking = []
    if complete:
        for lr in config.learning_rates:
            members = [r for r in rows if r["learning_rate"] == lr]
            losses = [r["final_validation_loss"] for r in members]
            ranking.append({"learning_rate": lr, "seeds": [r["seed"] for r in members],
                            "mean_final_validation_loss": statistics.mean(losses),
                            "sample_standard_deviation": statistics.stdev(losses) if len(losses) > 1 else None})
        ranking.sort(key=lambda r: r["mean_final_validation_loss"])
    result = {"format": "dmt-proxy-tuning-comparison", "version": 1,
              "experiment_number": config.experiment_number, "phase": "proxy-parameter-tuning",
              "status": "complete" if complete else "incomplete", "problems": problems,
              "tokens_per_candidate": config.training.train_tokens,
              "tokens_per_update": config.training.tokens_per_update,
              "dataset_revalidated": False, "candidates": rows,
              "ranking_by_final_validation": ranking,
              "provisional_best": ranking[0] if ranking else None,
              "selection": "Proxy shortlist only; review horizon/seed stability before target transfer."}
    write_json_atomic(root / "comparison.json", result)
    lines = ["# Proxy tuning", "", f"Status: {result['status']}", "",
             "| LR | Seed | Status | Tokens | Final validation | Best validation |",
             "|---:|---:|---|---:|---:|---:|"]
    for r in rows:
        losses = [f"{r[k]:.6f}" if k in r else "N/A" for k in ("final_validation_loss", "best_validation_loss")]
        lines.append(f"| {r['learning_rate']:.6g} | {r['seed']} | {r['status']} | "
                     f"{r.get('tokens_seen', 0):,} | {losses[0]} | {losses[1]} |")
    lines += ["", "Rank only complete equal-budget searches by final validation; no automatic target promotion.",
              "Throughput includes compilation; evaluation/checkpoint I/O is outside the train timer.",
              "Summarization checks saved identities; it does not reopen the dataset or checkpoint tensors.",
              "", *problems]
    path = root / "comparison.md"
    temporary = path.with_suffix(".md.part")
    temporary.write_text("\n".join(lines) + "\n")
    os.replace(temporary, path)
    return result


def run(config, *, device="cuda", resume=False, learning_rates=None, max_steps=None):
    if learning_rates is not None and (not learning_rates or any(lr not in config.learning_rates for lr in learning_rates)):
        raise ValueError("requested LR is not in the configured grid")
    if max_steps is not None and (type(max_steps) is not int or not 0 < max_steps <= config.training.total_steps):
        raise ValueError("max_steps must be an absolute update within the configured horizon")
    import torch

    root = Path(config.training.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "search.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        header = _initialize(config, resume=resume,
                             runtime={"device_type": torch.device(device).type, "torch_version": str(torch.__version__)})
        child, stopping, handlers = None, False, {}

        def stop(signum, frame):
            nonlocal stopping
            stopping = True
            if child is not None and child.poll() is None:
                child.send_signal(signum)

        try:
            for sig in (signal.SIGINT, signal.SIGTERM):
                handlers[sig] = signal.signal(sig, stop)
            for name, t in trials(config):
                if stopping or learning_rates is not None and t.learning_rate not in learning_rates:
                    continue
                directory = Path(t.output_dir)
                state_path = directory / "state.json"
                if state_path.exists():
                    s = json.loads(state_path.read_text())
                    _validate_state(s, t, header)
                    if s["status"] == "complete":
                        pointer = directory / "checkpoints/latest.json"
                        latest_value = json.loads(pointer.read_text())
                        if (latest_value["step"] != t.total_steps or latest_value["tokens_seen"] != t.train_tokens
                                or not (pointer.parent / latest_value["path"]).is_file()):
                            raise ValueError(f"completed proxy checkpoint is missing or inconsistent: {name}")
                        print(f"completed proxy skipped: {name}", flush=True)
                        continue
                latest = directory / "checkpoints/latest.json"
                restore = latest.exists()
                if restore:
                    receipt = json.loads(latest.read_text())
                    if not (latest.parent / receipt["path"]).is_file():
                        raise FileNotFoundError(f"committed proxy checkpoint is missing: {latest}")
                elif directory.exists() and any(p.name != "run.lock" for p in directory.iterdir()):
                    # A failed update is never resumed. Preserve its records and
                    # restart the same seed from scratch if no checkpoint exists.
                    attempt = 1
                    while (root / f"{name}.uncommitted-{attempt:03d}").exists():
                        attempt += 1
                    backup = root / f"{name}.uncommitted-{attempt:03d}"
                    directory.rename(backup)
                    print(f"no committed checkpoint; preserved previous attempt: {backup}", flush=True)
                command = [sys.executable, "-u", "-m", "training", "--config",
                           str((root / "configs" / f"{name}.json").resolve()), "train", "--device", device]
                if restore:
                    command.append("--resume")
                if max_steps is not None:
                    command += ["--max-steps", str(max_steps)]
                directory.mkdir(exist_ok=True)
                worker = {"status": "running", "started_at": timestamp_utc(), "exit_code": None}
                write_json_atomic(directory / "worker.json", worker)
                print(f"starting proxy {name}: {t.tokens_per_update:,} targets/update", flush=True)
                child = subprocess.Popen(command)
                code = child.wait()
                child = None
                worker.update(status="failed" if code else "finished", exit_code=code, finished_at=timestamp_utc())
                write_json_atomic(directory / "worker.json", worker)
                if code or stopping:
                    return summarize(config), code or 130
                s = json.loads(state_path.read_text())
                if s["status"] == "stopped" and max_steps is None:
                    return summarize(config), 130
            result = summarize(config)
            return result, 1 if result["problems"] else 0
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("describe", "run", "summarize"):
        command = commands.add_parser(name)
        command.add_argument("--dataset-root")
        command.add_argument("--output-dir")
        if name == "run":
            command.add_argument("--device", default="cuda")
            command.add_argument("--resume", action="store_true")
            command.add_argument("--learning-rates", type=float, nargs="+")
            command.add_argument("--max-steps", type=int)
    args = parser.parse_args(argv)
    config = ProxyTuningConfig.from_json(args.config)
    changes = {k: getattr(args, k) for k in ("dataset_root", "output_dir") if getattr(args, k) is not None}
    if changes:
        config = replace(config, training=replace(config.training, **changes))
    if args.command == "describe":
        print(json.dumps(describe(config), ensure_ascii=False, indent=2))
        return 0
    if args.command == "summarize":
        result, code = summarize(config), 0
    else:
        result, code = run(config, device=args.device, resume=args.resume,
                           learning_rates=args.learning_rates, max_steps=args.max_steps)
    print(json.dumps({k: result[k] for k in ("status", "problems", "provisional_best")}, indent=2))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
