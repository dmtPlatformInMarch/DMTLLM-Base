"""Validate the experimental LSE sink without changing production/checkpoints."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class SinkCheckSettings:
    sequence_lengths: tuple[int, ...] = (17, 129, 2065)
    batch_sizes: tuple[int, ...] = (1, 2)
    head_dim: int = 128
    query_heads: int = 6
    kv_heads: int = 2
    local_window: int = 2048
    model_width: int = 768
    model_sequence_length: int = 129
    model_local_window: int = 64
    model_vocab_size: int = 512
    optimizer_steps: int = 3
    accumulation_steps: int = 2
    learning_rates: tuple[float, ...] = (6e-4, 1e-6)
    seed: int = 42
    benchmark_sequence_length: int = 4096
    benchmark_width: int = 3072
    benchmark_batch_size: int = 1
    warmup: int = 2
    repeats: int = 5

    def __post_init__(self):
        for name, value in asdict(self).items():
            values = value if isinstance(value, tuple) else (value,)
            if not values or any(not math.isfinite(v) or v <= 0 for v in values):
                if name == "seed" and value == 0:
                    continue
                raise ValueError(f"{name} must be positive")
        if self.query_heads % self.kv_heads:
            raise ValueError("query_heads must be divisible by kv_heads")
        for width in (self.model_width, self.benchmark_width):
            if width % (3 * self.head_dim) or (width * 8 // 3) % 256:
                raise ValueError("width must match 3:1 GQA and the 256-aligned FFN")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("check", "benchmark"), nargs="?", default="check")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--quick", action="store_true", help="small smoke suite, not the 2048-window gate")
    parser.add_argument("--precisions", nargs="+", choices=("fp32", "bf16"))
    parser.add_argument("--sequence-lengths", nargs="+", type=int)
    parser.add_argument("--batch-sizes", nargs="+", type=int)
    parser.add_argument("--learning-rates", nargs="+", type=float)
    for name in ("local-window", "model-width", "model-sequence-length", "optimizer-steps",
                 "benchmark-sequence-length", "benchmark-width", "benchmark-batch-size", "warmup", "repeats", "seed"):
        parser.add_argument(f"--{name}", type=int)
    parser.add_argument("--describe", action="store_true", help="show settings without importing Torch")
    args = parser.parse_args(argv)
    settings = SinkCheckSettings()
    if args.quick:
        settings = replace(
            settings, sequence_lengths=(17, 33), local_window=16, head_dim=32,
            query_heads=3, kv_heads=1, model_width=192, model_sequence_length=17,
            model_local_window=8, model_vocab_size=128, optimizer_steps=2,
            benchmark_sequence_length=33, benchmark_width=192,
        )
    overrides = {name: getattr(args, name) for name in asdict(settings)
                 if hasattr(args, name) and getattr(args, name) is not None}
    for name in ("sequence_lengths", "batch_sizes", "learning_rates"):
        if name in overrides:
            overrides[name] = tuple(overrides[name])
    try:
        settings = replace(settings, **overrides)
    except ValueError as error:
        parser.error(str(error))
    precisions = args.precisions or (["bf16"] if args.command == "benchmark" else ["fp32", "bf16"])
    if args.device == "cpu" and args.precisions is None:
        precisions = ["fp32"]
    output = args.output or Path(f"training/profiles/sink_lse_{args.command}/summary.json")
    if args.describe:
        print(json.dumps({"command": args.command, "settings": asdict(settings),
                          "precisions": precisions, "output": str(output)}, indent=2))
        return
    from .sink_validation import run_sink_validation

    summary = run_sink_validation(
        settings, command=args.command, device=args.device, precisions=precisions,
        output=output, overwrite=args.overwrite,
    )
    if summary["status"] not in {"PASS", "MEASURED"}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
