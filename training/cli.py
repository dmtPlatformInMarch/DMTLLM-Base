"""CLI for describing, checking and running the B200 pilot."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from hparam_search.config import SearchConfig
from .config import TrainingConfig
from .data_budget import data_percent, percentage_budget


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "exp12_b200_pilot.json"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    describe = commands.add_parser("describe", help="validate settings and show rounded token/update budgets")
    describe.add_argument("--dataset-root", type=str)
    describe.add_argument("--data-percent", type=data_percent,
                          help="0..100 percent of all manifest train tokens; overrides train_tokens")
    check = commands.add_parser("check-model", help="small reference/fused forward+backward comparison")
    check.add_argument("--device", default="cuda")
    check.add_argument("--sequence-length", type=int, default=2065)
    check.add_argument("--local-window", type=int, default=2048)
    check.add_argument("--precision", choices=("bf16", "fp32"), default="bf16")
    train = commands.add_parser("train", help="start a single-GPU packed-data pilot")
    train.add_argument("--device", default="cuda")
    train.add_argument("--resume", action="store_true", help="restore the latest complete checkpoint")
    train.add_argument("--max-steps", type=int, help="stop at this absolute update without changing the schedule")
    train.add_argument("--output-dir", type=str)
    train.add_argument("--dataset-root", type=str)
    train.add_argument("--data-percent", type=data_percent,
                       help="0..100 percent of all manifest train tokens; overrides train_tokens")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = TrainingConfig.from_json(args.config)
    if args.command == "check-model":
        from .check_model import check_model

        print(json.dumps(check_model(
            device=args.device, sequence_length=args.sequence_length,
            local_window=args.local_window, precision=args.precision,
            attention_backend=config.attention_backend,
        ), indent=2))
        return 0
    if args.dataset_root is not None:
        config = replace(config, dataset_root=args.dataset_root)
    budget = None
    if args.data_percent is not None:
        manifest = json.loads((Path(config.dataset_root) / "manifest.json").read_text())
        if (manifest.get("format"), manifest.get("version"), manifest.get("completed")) != (
            "dmt-token-stream", 1, True
        ):
            raise ValueError("data percentage requires a complete packed v1 manifest")
        train_split = manifest["splits"]["train"]
        source_tokens = train_split["tokens"]
        if source_tokens != sum(group["tokens"] for group in train_split["groups"].values()):
            raise ValueError("manifest train token total does not match its groups")
        budget = percentage_budget(source_tokens, args.data_percent, config.tokens_per_update)
        if not budget["total_updates"]:
            print(json.dumps({"status": "disabled", "data_budget": budget, "training_started": False}, indent=2))
            return 0
        if budget["total_updates"] <= config.warmup_steps:
            raise ValueError("percentage budget must exceed warmup; increase --data-percent or reduce warmup_tokens in config")
        config = replace(config, train_tokens=budget["planned_train_tokens"])
    if args.command == "describe":
        source = SearchConfig.from_json(Path(config.model_config))
        if config.sequence_length > source.family.max_seq_len:
            raise ValueError("sequence_length exceeds model maximum")
        shape = source.family.shape(config.width)
        print(json.dumps({
            "config": config.to_dict(), "parameters": shape.estimated_parameters,
            **({"data_budget": budget} if budget is not None else {}),
            "tokens_per_update": config.tokens_per_update,
            "total_steps": config.total_steps, "warmup_steps": config.warmup_steps,
            "planned_train_tokens": config.total_steps * config.tokens_per_update,
            "width_multiplier": config.width / source.family.base_width,
            "hidden_matrix_peak_lr": config.learning_rate / (config.width / source.family.base_width),
        }, ensure_ascii=False, indent=2))
        return 0
    changes = {
        key: getattr(args, key) for key in ("output_dir", "dataset_root")
        if getattr(args, key) is not None
    }
    config = replace(config, **changes)
    if budget is not None:
        print(json.dumps({"event": "data_budget", **budget}), flush=True)
    from .trainer import run_training

    run_training(config, device=args.device, resume=args.resume, max_steps=args.max_steps)
    return 0
