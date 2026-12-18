"""CLI smoke test for Packed Dataset Format v1 training input."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import PackedTokenDataset, build_packed_dataloader


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    parser.add_argument("--sequence-length", type=int, default=32_768)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--groups", nargs="+")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--allow-incomplete", action="store_true")
    parser.add_argument("--verify-checksums", action="store_true")
    parser.add_argument("--validate-all-token-ids", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    dataset = PackedTokenDataset(
        args.dataset_root,
        split=args.split,
        sequence_length=args.sequence_length,
        groups=args.groups,
        require_complete=not args.allow_incomplete,
    )
    print(json.dumps(dataset.summary(), ensure_ascii=False, indent=2))
    if args.verify_checksums:
        dataset.verify_checksums()
        print("checksums: OK")
    if args.validate_all_token_ids:
        dataset.validate_all_token_ids()
        print("token IDs: OK")

    loader = build_packed_dataloader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        drop_last=False,
        pin_memory=False,
    )
    batch = next(iter(loader))
    print(
        "batch: "
        f"input_ids={tuple(batch['input_ids'].shape)} {batch['input_ids'].dtype}, "
        f"labels={tuple(batch['labels'].shape)} {batch['labels'].dtype}, "
        f"token_range=[{int(batch['input_ids'].min())}, "
        f"{int(batch['input_ids'].max())}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
