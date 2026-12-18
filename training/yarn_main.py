"""Migrate a stopped 4K checkpoint and automatically continue with staged YaRN."""

from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
from dataclasses import replace
import json
from pathlib import Path

from .yarn_config import YarnConfig, RUNTIME_SOURCES, describe, load_plan


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def _checkpoint_activations_at(stage_name):
    from . import yarn_training

    train_update = yarn_training.train_update

    def update(model, optimizer, data, cursors, plan, stage_index, reference, device, **kwargs):
        stages = plan["stages"]
        stage = stages[stage_index]
        if stage["name"] == stage_name and not stage["activation_checkpointing"]:
            # Keep the persisted plan intact. Only this update uses recomputation.
            stages = list(stages)
            stages[stage_index] = {**stage, "activation_checkpointing": True}
            plan = {**plan, "stages": stages}
        return train_update(model, optimizer, data, cursors, plan, stage_index, reference, device, **kwargs)

    yarn_training.train_update = update
    try:
        print(f"runtime activation checkpointing enabled for {stage_name}", flush=True)
        yield
    finally:
        yarn_training.train_update = train_update


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/exp21_pretraining_100b_yarn.json")
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("describe", "migrate", "restore-stage", "check-model", "profile-mixed", "train"):
        command = commands.add_parser(name)
        for flag in ("dataset-root", "prepared-root", "output-dir"):
            command.add_argument(f"--{flag}")
        if name == "migrate":
            command.add_argument("--source-run", type=Path, required=True)
            command.add_argument("--dry-run", action="store_true")
        if name == "restore-stage":
            command.add_argument("--source-run", type=Path, required=True)
            command.add_argument("--stage", choices=("extend8k", "extend16k", "extend32k"), required=True)
        if name in {"check-model", "profile-mixed", "train"}:
            command.add_argument("--device", default="cuda")
        if name == "profile-mixed":
            command.add_argument("--stage", default="extend8k")
            command.add_argument("--warmup-updates", type=int, default=2)
            command.add_argument("--measure-updates", type=int, default=3)
            command.add_argument("--profile-output", type=Path)
            command.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=None)
        if name == "train":
            command.add_argument("--resume", action="store_true")
            command.add_argument("--activation-checkpoint-stage", choices=("extend16k",),
                                 help="Enable block activation checkpointing for the rest of 16K on this resume")
            command.add_argument("--max-steps", type=int)
            command.add_argument("--checkpoint-interval", type=int)
            command.add_argument("--keep-checkpoints", type=int)
            command.add_argument("--wandb", action="store_true")
            command.add_argument("--wandb-name", default="pretraining_v2_exp21_yarn")
            command.add_argument("--wandb-python")
            command.add_argument("--wandb-env-file", default=str(ROOT / ".env"))
            command.add_argument("--wandb-local-root", default="training/wandb")
    generate = commands.add_parser("generate")
    generate.add_argument("export_dir", type=Path)
    source = generate.add_mutually_exclusive_group(required=True)
    source.add_argument("--prompt")
    source.add_argument("--token-ids", type=int, nargs="+")
    generate.add_argument("--device", default="cuda")
    generate.add_argument("--max-new-tokens", type=int, default=32)
    generate.add_argument("--sample", action="store_true", help="Sample tokens instead of greedy decoding")
    generate.add_argument("--temperature", type=float, default=1.0)
    generate.add_argument("--top-p", type=float, default=1.0)
    generate.add_argument("--top-k", type=int, default=0, help="0 disables top-k filtering")
    generate.add_argument("--repetition-penalty", type=float, default=1.0,
                          help="1 disables the penalty; values >1 discourage previously seen tokens")
    generate.add_argument("--seed", type=int)
    generate.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto",
                          help="GPU defaults to export precision; CPU defaults to fp32")
    generate.add_argument("--attention-backend", choices=("reference", "flex", "flex-lse"))
    generate.add_argument("--memory-stats", action="store_true", help="Include CUDA memory counters in JSON output")
    args = parser.parse_args(argv)
    if args.command == "train" and args.activation_checkpoint_stage and not args.resume:
        parser.error("--activation-checkpoint-stage requires --resume")
    if args.command == "generate":
        from .generation import generate, load_generation_export, validate_sampling
        try:
            validate_sampling(temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                              repetition_penalty=args.repetition_penalty)
        except ValueError as error:
            parser.error(str(error))
        if not args.sample and (args.temperature != 1 or args.top_p != 1 or args.top_k != 0):
            parser.error("--temperature, --top-p and --top-k require --sample")
        model, meta = load_generation_export(args.export_dir, device=args.device,
                                             precision=args.precision, attention_backend=args.attention_backend)
        tokenizer, tokens = None, args.token_ids
        if args.prompt is not None:
            from tokenizers import Tokenizer
            tokenizer = Tokenizer.from_file(str(args.export_dir / "tokenizer.json"))
            tokens = tokenizer.encode(args.prompt, add_special_tokens=False).ids
        ids = generate(model, tokens, max_new_tokens=args.max_new_tokens,
                       eot_id=meta["tokenizer"]["end_of_text_id"], sample=args.sample,
                       temperature=args.temperature, top_p=args.top_p, top_k=args.top_k,
                       repetition_penalty=args.repetition_penalty, seed=args.seed)
        result = {"token_ids": ids, "text": tokenizer.decode(ids) if tokenizer else None}
        if args.memory_stats:
            import torch
            device = next(model.parameters()).device
            result["memory"] = {"parameter_dtype": str(next(model.parameters()).dtype),
                                "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters())}
            if device.type == "cuda":
                result["memory"].update(allocated_bytes=torch.cuda.memory_allocated(device),
                                        reserved_bytes=torch.cuda.memory_reserved(device),
                                        peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
        print(json.dumps(result, ensure_ascii=False))
        return 0
    config = YarnConfig.from_json(args.config)
    changes = {key: getattr(args, key) for key in ("dataset_root", "prepared_root", "output_dir")
               if getattr(args, key) is not None}
    if args.command == "train":
        changes.update({key: getattr(args, key) for key in ("checkpoint_interval", "keep_checkpoints")
                        if getattr(args, key) is not None})
    config = replace(config, **changes)
    if args.command == "describe":
        value = describe(config)
    elif args.command == "migrate":
        from .yarn_migration import migrate
        value = migrate(config, source_run=args.source_run, dry_run=args.dry_run)
    elif args.command == "restore-stage":
        from .yarn_checkpoint_io import restore_stage
        value = restore_stage(config, source_run=args.source_run, stage=args.stage)
    elif args.command == "check-model":
        from .long_document_audit import PROJECT_ROOT, file_hash, write_json
        from .yarn_checks import check_yarn_model
        plan, _, _ = load_plan(config)
        identity = {"config": config.to_dict(), "plan": plan,
                    "source_sha256": {name: file_hash(PROJECT_ROOT / name)
                                      for name in (*RUNTIME_SOURCES, "training/yarn_checks.py")}}
        path = Path(config.prepared_root) / "yarn" / "check-model.json"
        write_json(path, {**identity, "result": "RUNNING"})
        try:
            value = {**identity, **check_yarn_model(config, device=args.device)}
        except BaseException as error:
            write_json(path, {**identity, "result": "FAIL", "error": f"{type(error).__name__}: {error}"})
            raise
        write_json(path, value)
    elif args.command == "profile-mixed":
        from .yarn_profile import profile
        value = profile(config, stage_name=args.stage, device=args.device, warmup_updates=args.warmup_updates,
                        measure_updates=args.measure_updates, output=args.profile_output,
                        activation_checkpointing=args.activation_checkpointing)
    else:
        from .yarn_training import run_yarn
        if args.wandb:
            from .wandb_monitor import monitor
            context = monitor(config, python=args.wandb_python, local_root=args.wandb_local_root,
                              env_file=args.wandb_env_file, name=args.wandb_name)
        else:
            context = nullcontext()
        activation_context = (_checkpoint_activations_at(args.activation_checkpoint_stage)
                              if args.activation_checkpoint_stage else nullcontext())
        with context, activation_context:
            value = run_yarn(config, device=args.device, resume=args.resume, max_steps=args.max_steps)
    print(json.dumps(value, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
