"""Separate pilot profiler; never reads or writes training checkpoints."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .config import TrainingConfig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/exp12_b200_pilot.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("training/profiles/baseline"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dataset-root")
    parser.add_argument("--groups", nargs="+")
    for name in ("micro-batch-size", "gradient-accumulation-steps", "loss-chunk-tokens", "sequence-length"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--activation-checkpointing", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--warmup-microbatches", type=int, default=2)
    parser.add_argument("--measure-microbatches", type=int, default=3)
    parser.add_argument("--profile-microbatches", type=int, default=1)
    parser.add_argument("--freeze-sink", action="store_true", help="diagnostic only: disable sink gradients")
    parser.add_argument("--record-shapes", action="store_true", help="adds overhead and can retain tensors")
    parser.add_argument("--trace", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--describe", action="store_true", help="print settings without loading Torch/data")
    args = parser.parse_args(argv)
    for name in ("warmup_microbatches", "measure_microbatches", "profile_microbatches"):
        if getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    config = TrainingConfig.from_json(args.config)
    overrides = {
        name: getattr(args, name) for name in (
            "dataset_root", "groups", "micro_batch_size", "gradient_accumulation_steps",
            "loss_chunk_tokens", "sequence_length", "activation_checkpointing",
        ) if getattr(args, name) is not None
    }
    if "groups" in overrides:
        overrides["groups"] = tuple(overrides["groups"])
    config = replace(config, **overrides)
    options = {name: getattr(args, name) for name in (
        "device", "warmup_microbatches", "measure_microbatches", "profile_microbatches",
        "freeze_sink", "record_shapes", "trace", "overwrite",
    )}
    if args.describe:
        print(json.dumps({
            "config": config.to_dict(), "profiling": options,
            "output_dir": str(args.output_dir), "tokens_per_update": config.tokens_per_update,
        }, indent=2))
        return
    from .profiling import run_profile

    run_profile(config, output_dir=args.output_dir, **options)


if __name__ == "__main__":
    main()
