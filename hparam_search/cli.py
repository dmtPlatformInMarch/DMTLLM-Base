"""Command-line interface for μP shape generation and proxy experiments."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .config import SearchConfig


PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = PACKAGE_DIR.parent / "configs" / "exp01_mup_width_search.json"
DEFAULT_BASE_SHAPES = PACKAGE_DIR / "artifacts" / "base_384_delta_768.bsh"
DEFAULT_COORD_DIR = PACKAGE_DIR / "artifacts" / "coord_check"
DEFAULT_RESULTS = PACKAGE_DIR / "artifacts" / "search_results.json"


def _config(path: Path) -> SearchConfig:
    return SearchConfig.from_json(path.expanduser().resolve())


def _config_with_readout_overrides(
    path: Path,
    args: argparse.Namespace,
) -> SearchConfig:
    config = _config(path)
    readout_mode = getattr(args, "readout_mode", None)
    readout_zero_init = getattr(args, "readout_zero_init", None)
    if readout_mode is None and readout_zero_init is None:
        return config
    effective_mode = config.family.readout_mode if readout_mode is None else readout_mode
    if effective_mode == "tied" and readout_zero_init is None:
        readout_zero_init = False
    family = replace(
        config.family,
        readout_mode=effective_mode,
        readout_zero_init=(
            config.family.readout_zero_init
            if readout_zero_init is None
            else readout_zero_init
        ),
    )
    return replace(config, family=family)


def _add_readout_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--readout-mode",
        choices=("tied", "untied"),
        default=None,
        help="override the config vocabulary readout mode",
    )
    parser.add_argument(
        "--readout-zero-init",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="zero-initialize an untied MuReadout (invalid for tied readout)",
    )


def describe(args: argparse.Namespace) -> int:
    config = _config_with_readout_overrides(args.config, args)
    family = config.family
    widths = dict.fromkeys(
        (family.base_width, family.delta_width, *family.proxy_widths, family.target_width)
    )
    payload = {
        "experiment_number": config.experiment_number,
        "width_rule": (
            "fixed depth/head_dim/GQA ratio; scale d_model, query heads, "
            "KV heads, and FFN width together"
        ),
        "family": family.to_dict(),
        "models": {str(width): family.shape(width).to_dict() for width in widths},
        "search": config.to_dict()["search"] if "search" in config.to_dict() else {
            key: value for key, value in config.to_dict().items() if key != "family"
        },
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def doctor_command(args: argparse.Namespace) -> int:
    from .runtime import print_runtime_report

    print_runtime_report(
        require_ngc_torch=args.require_ngc_torch,
        require_cuda=args.require_cuda,
    )
    return 0


def make_base_shapes_command(args: argparse.Namespace) -> int:
    from .mup_utils import write_base_shapes

    config = _config_with_readout_overrides(args.config, args)
    output = write_base_shapes(config.family, args.output)
    print(f"base shapes saved to: {output}")
    return 0


def coord_check_command(args: argparse.Namespace) -> int:
    from .coord_check import run_coord_check

    config = _config_with_readout_overrides(args.config, args)
    run_coord_check(
        config.family,
        base_shapes=args.base_shapes,
        output_dir=args.output_dir,
        widths=tuple(args.widths) if args.widths else None,
        sequence_length=args.sequence_length,
        batch_size=args.batch_size,
        steps=args.steps,
        seeds=args.seeds,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        betas=(args.beta1, args.beta2),
        eps=args.eps,
        output_mult=args.output_mult,
        device=args.device,
        include_standard_parameterization=not args.skip_sp,
    )
    print(f"coordinate-check artifacts saved to: {args.output_dir.resolve()}")
    return 0


def search_command(args: argparse.Namespace) -> int:
    from .search import run_search

    config = _config_with_readout_overrides(args.config, args)
    results = run_search(
        config,
        tokens=args.tokens,
        dataset_root=args.dataset_root,
        groups=tuple(args.groups) if args.groups else None,
        require_complete_dataset=not args.allow_incomplete_dataset,
        base_shapes=args.base_shapes,
        output_path=args.output,
        device_name=args.device,
        precision=args.precision,
        resume=args.resume,
        overwrite=args.overwrite,
        progress=print,
    )
    ranked = sorted(results, key=lambda result: result.best_validation_loss)
    print("rank  width seed       lr   wd  init input  attn output  best-val")
    for rank, result in enumerate(ranked, start=1):
        trial = result.trial
        print(
            f"{rank:>4} {trial.width:>6} {trial.seed:>4} {trial.learning_rate:>8.2g} "
            f"{trial.weight_decay:>4.2g} {trial.init_mult:>5.2g} "
            f"{trial.input_mult:>5.2g} {trial.attn_mult:>5.2g} "
            f"{trial.output_mult:>6.2g} {result.best_validation_loss:>9.5f}"
        )
    print(f"full results saved to: {args.output.resolve()}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="μP width scaling, coordinate checks, and proxy hyperparameter search"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help=f"search configuration (default: {DEFAULT_CONFIG})",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    describe_parser = subparsers.add_parser(
        "describe", help="print all base, delta, proxy, and target shapes"
    )
    _add_readout_arguments(describe_parser)
    describe_parser.set_defaults(handler=describe)

    doctor_parser = subparsers.add_parser(
        "doctor", help="validate Torch, CUDA, mup, and plotting dependencies"
    )
    doctor_parser.add_argument(
        "--require-ngc-torch",
        action="store_true",
        help="require an NVIDIA .nv Torch imported from outside the virtualenv",
    )
    doctor_parser.add_argument(
        "--require-cuda",
        action="store_true",
        help="fail unless CUDA is visible to PyTorch",
    )
    doctor_parser.set_defaults(handler=doctor_command)

    shape_parser = subparsers.add_parser(
        "make-base-shapes", help="create the μP .bsh file from base and delta widths"
    )
    shape_parser.add_argument("--output", type=Path, default=DEFAULT_BASE_SHAPES)
    _add_readout_arguments(shape_parser)
    shape_parser.set_defaults(handler=make_base_shapes_command)

    coord_parser = subparsers.add_parser(
        "coord-check", help="compare activation coordinates across widths"
    )
    coord_parser.add_argument("--base-shapes", type=Path, default=DEFAULT_BASE_SHAPES)
    coord_parser.add_argument("--output-dir", type=Path, default=DEFAULT_COORD_DIR)
    coord_parser.add_argument("--widths", type=int, nargs="+")
    coord_parser.add_argument("--sequence-length", type=int, default=128)
    coord_parser.add_argument("--batch-size", type=int, default=2)
    coord_parser.add_argument("--steps", type=int, default=3)
    coord_parser.add_argument("--seeds", type=int, default=3)
    coord_parser.add_argument("--learning-rate", type=float, default=1e-2)
    coord_parser.add_argument("--weight-decay", type=float, default=0.0)
    coord_parser.add_argument("--beta1", type=float, default=0.9)
    coord_parser.add_argument("--beta2", type=float, default=0.95)
    coord_parser.add_argument("--eps", type=float, default=1e-8)
    coord_parser.add_argument(
        "--output-mult",
        type=float,
        default=1.0,
        help="width-independent multiplier applied on the vocabulary output path",
    )
    coord_parser.add_argument("--device", default="cuda")
    coord_parser.add_argument("--skip-sp", action="store_true")
    _add_readout_arguments(coord_parser)
    coord_parser.set_defaults(handler=coord_check_command)

    search_parser = subparsers.add_parser(
        "search", help="run the configured μP grid on a uint32 token stream"
    )
    search_input = search_parser.add_mutually_exclusive_group(required=True)
    search_input.add_argument(
        "--dataset-root",
        type=Path,
        help="DMT Packed Dataset Format v1 root containing manifest.json",
    )
    search_input.add_argument(
        "--tokens",
        type=Path,
        help="legacy single little-endian uint32 token stream",
    )
    search_parser.add_argument(
        "--groups",
        nargs="+",
        help="packed groups to sample; defaults to every group in the manifest",
    )
    search_parser.add_argument("--allow-incomplete-dataset", action="store_true")
    search_parser.add_argument("--base-shapes", type=Path, default=DEFAULT_BASE_SHAPES)
    search_parser.add_argument("--output", type=Path, default=DEFAULT_RESULTS)
    search_parser.add_argument("--device", default="auto")
    search_parser.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    _add_readout_arguments(search_parser)
    search_state = search_parser.add_mutually_exclusive_group()
    search_state.add_argument(
        "--resume",
        action="store_true",
        help="resume completed trials from a compatible output JSON",
    )
    search_state.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing output JSON and start from the first trial",
    )
    search_parser.set_defaults(handler=search_command)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.handler(args)
