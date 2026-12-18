"""Convert or verify a DMTLLM stage export locally."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    convert_cmd = commands.add_parser("convert")
    verify_cmd = commands.add_parser("verify")
    for cmd in (convert_cmd, verify_cmd):
        cmd.add_argument("--source", type=Path, default=Path("training/runs/exp21_100b_32k_yarn/exports/extend32k"))
        cmd.add_argument("--output", type=Path, default=Path("hf_export/outputs/DMTLLM"))
    verify_cmd.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    verify_cmd.add_argument("--report", type=Path)
    verify_cmd.add_argument("--matched-chunks", action="store_true", help="Also test 128-token cached HF prefill")
    verify_cmd.add_argument("--length", type=int, action="append", help="Extra prefill lengths (repeatable)")
    args = parser.parse_args()
    if args.command == "convert":
        from .convert import convert
        convert(args.source, args.output)
    else:
        from .verify import verify
        verify(args)


if __name__ == "__main__":
    main()
