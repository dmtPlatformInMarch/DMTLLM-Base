"""Prepare, validate, profile, and run the four-stage pretraining schedule."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .data_budget import data_percent
from .main_config import MainConfig, load_plan


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/exp16_pretraining.json"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("describe", "prepare", "train", "profile-mixed", "check-model"):
        command = commands.add_parser(name)
        command.add_argument("--data-percent", type=data_percent)
        command.add_argument("--dataset-root")
        command.add_argument("--prepared-root")
        command.add_argument("--output-dir")
        if name in {"prepare", "train"}:
            command.add_argument("--resume", action="store_true")
        if name in {"train", "profile-mixed", "check-model"}:
            command.add_argument("--device", default="cuda")
        if name == "train":
            command.add_argument("--max-steps", type=int)
        if name == "profile-mixed":
            command.add_argument("--stage", default="extend32k")
            command.add_argument("--warmup-updates", type=int, default=2)
            command.add_argument("--measure-updates", type=int, default=3)
            command.add_argument("--profile-output", type=Path)
            command.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction,
                                 default=None, help="profile-only block checkpointing override; loss recomputation stays enabled")
            command.add_argument("--micro-batch-size", type=int, help="profile-only long/base microbatch size")
            command.add_argument("--gradient-accumulation-steps", type=int,
                                 help="profile-only accumulation count; full-update targets stay fixed")
    generate = commands.add_parser("generate")
    generate.add_argument("export_dir", type=Path)
    source = generate.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--token-ids", type=int, nargs="+")
    generate.add_argument("--max-new-tokens", type=int, default=32)
    generate.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.command == "generate":
        from .main_export import greedy_generate, load_export
        model, meta = load_export(args.export_dir, device=args.device)
        tokenizer = None
        tokens = args.token_ids
        if args.prompt is not None:
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(args.export_dir / "tokenizer.json"))
            tokens = tokenizer.encode(args.prompt, add_special_tokens=False).ids
        result = greedy_generate(model, tokens, max_new_tokens=args.max_new_tokens,
                                 eot_id=meta["tokenizer"]["end_of_text_id"], precision=meta["precision"])
        print(json.dumps({"token_ids": result, "text": tokenizer.decode(result) if tokenizer else None}, ensure_ascii=False))
        return 0
    config = MainConfig.from_json(args.config)
    changes = {key: getattr(args, key) for key in ("dataset_root", "prepared_root", "output_dir")
               if getattr(args, key) is not None}
    if args.data_percent is not None:
        changes["data_percent"] = format(args.data_percent, "f")
    config = replace(config, **changes)
    plan, reference, family = load_plan(config)
    if args.command == "describe":
        print(json.dumps({"config": config.to_dict(), "budget": plan["budget"], "stages": plan["stages"],
                          "parameters": family.shape(reference.width).estimated_parameters,
                          "data_selection": plan.get("data_selection"),
                          "gpu_integration_check_required": True}, indent=2))
        return 0
    if args.command in {"prepare", "train", "profile-mixed"} and not plan["budget"]["planned_tokens"]:
        print(json.dumps({"status": "disabled", "step": 0, "tokens_seen": 0}))
        return 0
    if args.command == "prepare":
        from .ordered_data import prepare_main
        prepare_main(config, resume=args.resume)
    elif args.command == "check-model":
        from .main_checks import check_main_model
        print(json.dumps(check_main_model(config, device=args.device), indent=2))
    elif args.command == "profile-mixed":
        from .main_profile import profile_mixed
        profile_mixed(config, stage_name=args.stage, device=args.device,
                      warmup_updates=args.warmup_updates, measure_updates=args.measure_updates,
                      output=args.profile_output, activation_checkpointing=args.activation_checkpointing,
                      micro_batch_size=args.micro_batch_size,
                      gradient_accumulation_steps=args.gradient_accumulation_steps)
    else:
        from .main_training import run_main
        run_main(config, device=args.device, resume=args.resume, max_steps=args.max_steps)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
