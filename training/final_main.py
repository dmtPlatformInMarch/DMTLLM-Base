"""Prepare, check, profile, review and train the 100B/32K final recipe."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

from .final_config import FinalConfig, describe, load_plan
from .data_budget import data_percent


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/exp20_pretraining_100b.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("describe", "prepare", "check-model", "profile-mixed", "review", "train"):
        command = commands.add_parser(name)
        for flag in ("dataset-root", "prepared-root", "output-dir"):
            command.add_argument(f"--{flag}")
        command.add_argument("--data-percent", type=data_percent)
        if name in {"prepare", "train"}:
            command.add_argument("--resume", action="store_true")
        if name in {"check-model", "profile-mixed", "train"}:
            command.add_argument("--device", default="cuda")
        if name == "train":
            command.add_argument("--max-steps", type=int)
            command.add_argument("--checkpoint-interval", type=int, help="save every N optimizer updates; training settings stay strict on resume")
            command.add_argument("--keep-checkpoints", type=int, help="retain the most recent N full checkpoints")
            tracking = command.add_mutually_exclusive_group()
            tracking.add_argument("--wandb", action="store_true", help="backfill and follow JSONL in W&B using .env and run name pretraining_v1")
            tracking.add_argument("--aim", action="store_true", help="legacy Aim observer")
            command.add_argument("--wandb-python", help="W&B Python executable; defaults to DMT_WANDB_PYTHON or .venv/bin/python")
            command.add_argument("--wandb-env-file", default=str(DEFAULT_CONFIG.parent.parent / ".env"))
            command.add_argument("--wandb-local-root", default="training/wandb")
            command.add_argument("--wandb-name", default="pretraining_v1")
            command.add_argument("--aim-repo", default="training/aim")
            command.add_argument("--aim-python", help="Aim Python executable; defaults to DMT_AIM_PYTHON or .venv/bin/python")
            command.add_argument("--aim-experiment")
        if name == "review":
            command.add_argument("--profile-root", default="training/profiles")
        if name == "profile-mixed":
            command.add_argument("--stage", default="base4k")
            command.add_argument("--warmup-updates", type=int, default=2)
            command.add_argument("--measure-updates", type=int, default=3)
            command.add_argument("--profile-output", type=Path)
            command.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=None)
    generate = commands.add_parser("generate")
    generate.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command == "generate":
        from .main import main as old_main
        return old_main(["generate", *args.args])
    config = FinalConfig.from_json(args.config)
    changes = {key: getattr(args, key) for key in ("dataset_root", "prepared_root", "output_dir") if getattr(args, key) is not None}
    if args.data_percent is not None:
        changes["data_percent"] = format(args.data_percent, "f")
    if args.command == "train":
        for key in ("checkpoint_interval", "keep_checkpoints"):
            if getattr(args, key) is not None:
                changes[key] = getattr(args, key)
    config = replace(config, **changes)
    if args.command == "describe":
        value = describe(config)
    elif args.command == "prepare":
        from .final_data import prepare
        value = prepare(config, resume=args.resume)
    elif args.command == "check-model":
        from .final_checks import check_final_model
        from .final_config import RUNTIME_SOURCES
        from .long_document_audit import PROJECT_ROOT, file_hash, write_json
        plan, _, _ = load_plan(config)
        path = Path(config.prepared_root) / "check-model.json"
        identity = {"config": config.to_dict(), "plan": plan,
                    "source_sha256": {name: file_hash(PROJECT_ROOT / name)
                                      for name in (*RUNTIME_SOURCES, "training/final_checks.py")}}
        write_json(path, {**identity, "result": "RUNNING"})
        try:
            value = {**identity, **check_final_model(config, device=args.device)}
        except BaseException as error:
            write_json(path, {**identity, "result": "FAIL", "error": f"{type(error).__name__}: {error}"})
            raise
        write_json(path, value)
    elif args.command == "profile-mixed":
        from .final_profile import profile
        value = profile(config, stage_name=args.stage, device=args.device, warmup_updates=args.warmup_updates,
                        measure_updates=args.measure_updates, output=args.profile_output,
                        activation_checkpointing=args.activation_checkpointing)
    elif args.command == "review":
        from .final_review import review
        value = review(config, profile_root=args.profile_root)
    else:
        from .final_io import run_final
        if args.wandb:
            from .wandb_monitor import monitor
            with monitor(config, python=args.wandb_python, local_root=args.wandb_local_root,
                         env_file=args.wandb_env_file, name=args.wandb_name):
                value = run_final(config, device=args.device, resume=args.resume, max_steps=args.max_steps)
        elif args.aim:
            from .aim_monitor import monitor
            with monitor(config, python=args.aim_python, repo=args.aim_repo, experiment=args.aim_experiment):
                value = run_final(config, device=args.device, resume=args.resume, max_steps=args.max_steps)
        else:
            value = run_final(config, device=args.device, resume=args.resume, max_steps=args.max_steps)
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0 if args.command != "review" or value["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
