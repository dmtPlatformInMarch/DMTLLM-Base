"""Pack user documents and generate independent fixed-context or YaRN runs."""

import argparse
import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from hparam_search.config import SearchConfig, WidthFamily
from .config import TrainingConfig
from .data_budget import _allocate
from .final_config import FinalConfig
from .long_document_audit import audit_dataset, file_hash, write_json
from .pack_corpus import pack
from .yarn_config import YarnConfig, load_plan


def make_reference(output, dataset, vocab, tiny, updates, warmup, seed):
    ref = TrainingConfig.from_json(Path("configs/exp21_pretraining_100b_reference.json"))
    if tiny:
        family = WidthFamily(vocab_size=vocab, n_layers=4, head_dim=32, max_seq_len=32, local_window=4,
                             base_width=96, delta_width=192, proxy_widths=(96, 192), target_width=192)
        ref = replace(ref, sequence_length=4, gradient_accumulation_steps=16, precision="fp32",
                      attention_backend="reference", loss_chunk_tokens=64, eval_tokens=32, group_eval_tokens=16)
    else:
        family = replace(SearchConfig.from_json(Path(ref.model_config)).family, vocab_size=vocab)
    if tiny or vocab != 128128:
        from hparam_search.mup_utils import write_base_shapes
        write_json(output / "model.json", {"family": family.to_dict(), "search": {"train_widths": [family.target_width]}})
        write_base_shapes(family, output / "base.bsh")
        ref = replace(ref, model_config=str(output / "model.json"), base_shapes=str(output / "base.bsh"),
                      width=family.target_width)
    if warmup is None:
        warmup = min(1024, updates // 10)
    return replace(ref, experiment_number=1, dataset_root=str(dataset), output_dir=str(output / "run"),
                   train_tokens=updates * ref.tokens_per_update, warmup_tokens=warmup * ref.tokens_per_update,
                   seed=seed, validation_seed=seed + 10000), family


def design(ref, family, counts, train, manifest_hash, tokenizer_hash):
    template = json.loads(Path("training/pretraining_exp21_100b_32k_plan.json").read_text())
    length, unit = ref.sequence_length, ref.tokens_per_update
    stages = template["stages"]
    for i, (stage, count) in enumerate(zip(stages, counts, strict=True)):
        size = length * 2**i
        short = count * unit // 4 if i else 0
        stage.update(sequence_length=size, updates=count, requested_tokens=count * unit, planned_tokens=count * unit,
                     long_channel_tokens=count * unit - short, short_channel_tokens=short)
        stage["rope"]["original_context_length"] = length
        if not i:
            stage["lr"]["warmup_updates"] = ref.warmup_steps
        # The two presets share the EXP21 microbatch sizes, with fewer cycles for the tiny model.
        stage["microbatch_pattern"][0]["channel"] = f"long{size}" if i else "base4k"
        pattern = stage["microbatch_pattern"]
        cycle_tokens = sum(m["batch_size"] * m["repeat"] * (length if m["channel"] == "short4k" else size)
                           for m in pattern)
        cycles, remainder = divmod(unit, cycle_tokens)
        if remainder:
            raise ValueError("Batch pattern does not divide the update budget")
        stage.update(cycles_per_update=cycles, gradient_accumulation_steps=cycles * sum(m["repeat"] for m in pattern))

    weights = {g: row["contexts"][str(length)]["stream_windows"] for g, row in train["groups"].items()}
    base_count = stages[0]["planned_tokens"] // length
    short_count = sum(s["short_channel_tokens"] for s in stages) // length
    if base_count + short_count > sum(weights.values()):
        raise ValueError(f"Need {base_count + short_count} stream windows of {length} tokens, have {sum(weights.values())}")
    if sum(weights.values()) >= 2**32:
        raise ValueError("Too many stream windows for v1 orders")
    base = _allocate(base_count, weights)
    short = _allocate(short_count, {g: n - base[g] for g, n in weights.items()})
    groups = {g: dict(source_4k_windows=n, base4k_target_windows=base[g], base4k_target_tokens=base[g] * length,
                      extension_short_target_windows=short[g], extension_short_target_tokens=short[g] * length)
              for g, n in weights.items()}
    for stage in stages[1:]:
        size = stage["sequence_length"]
        needed = stage["long_channel_tokens"] // size
        available = train["contexts"][str(size)]["document_windows"]
        if available < needed:
            raise ValueError(f"Need {needed} within-document windows of {size} tokens, have {available}. "
                             "Reduce stage steps, supply longer documents or use fixed context.")
    optimizer = template["optimizer"]
    optimizer["width_multiplier"] = family.target_width // family.base_width
    return dict(format="dmt-final-pretraining-design", version=1, stages=stages, optimizer=optimizer,
                model=dict(family=family.to_dict(), seed=ref.seed, precision=ref.precision,
                           attention_backend=ref.attention_backend, activation_checkpointing=ref.activation_checkpointing,
                           loss_chunk_tokens=ref.loss_chunk_tokens),
                budget=dict(tokens_per_update=unit, requested_tokens=sum(counts) * unit, planned_tokens=sum(counts) * unit,
                            total_updates=sum(counts), planning_train_fraction_of_wall_time=1),
                planning={}, data=dict(manifest_sha256=manifest_hash, tokenizer_sha256=tokenizer_hash,
                                       source_train_tokens=train["source_tokens"], groups=groups))


def configure(dataset, output, *, steps=None, stage_steps=None, tiny=False, warmup=None, seed=42,
              verify_bins=False, micro_batch_size=None, accumulation=None):
    if (steps is None) == (stage_steps is None):
        raise ValueError("Specify either steps or four stage steps")
    if stage_steps is not None and (micro_batch_size is not None or accumulation is not None):
        raise ValueError("Batch overrides require fixed context (--steps)")
    counts = [steps] if steps is not None else stage_steps
    if any(n <= 0 for n in counts) or not 0 <= seed < 2**32 - 10000:
        raise ValueError("Expected positive step counts and a valid seed")
    if output.exists():
        raise FileExistsError(output)
    if output.resolve().is_relative_to(dataset.resolve()):
        raise ValueError("Keep the run outside the packed dataset")
    path = dataset / "manifest.json"
    digest = file_hash(path)
    manifest = json.loads(path.read_text())
    meta = manifest["tokenizer"]
    if file_hash(Path(meta["path"])) != meta["sha256"]:
        raise ValueError("Tokenizer hash mismatch")
    if steps is not None:
        from .data import DEFAULT_TOKENIZER_SHA256
        if meta["sha256"] != DEFAULT_TOKENIZER_SHA256:
            raise ValueError("Fixed context requires the original DMTLLM tokenizer. Use --stage-steps for custom tokenizers.")
    length = 4 if tiny else 4096
    lengths = [length * 2**i for i in range(len(counts))]
    with TemporaryDirectory() as tmp:
        report = audit_dataset(dataset, Path(tmp), lengths=lengths, expected_manifest_sha256=digest)
    if verify_bins:
        for split in ("train", "validation"):
            for group in manifest["splits"][split]["groups"].values():
                for shard in group["shards"]:
                    binary = dataset / shard["bin"]
                    if file_hash(binary) != shard.get("bin_sha256"):
                        raise ValueError(f"Missing or mismatched bin SHA-256: {binary}")
    splits = report["splits"]
    if splits["train"]["groups"].keys() != splits["validation"]["groups"].keys():
        raise ValueError("Train and validation groups differ")
    for split, stats in splits.items():
        if not stats["contexts"][str(length)]["stream_windows"]:
            raise ValueError(f"{split} needs a shard with at least {length+1} tokens")
    missing = [n for n in lengths[1:] if not splits["validation"]["contexts"][str(n)]["document_windows"]]
    if missing:
        raise ValueError(f"Validation needs within-document windows at lengths {missing}")
    output.mkdir(parents=True)
    try:
        ref, family = make_reference(output, dataset, meta["vocab_size"], tiny, counts[0], warmup, seed)
        if stage_steps is None:
            batch = ref.micro_batch_size if micro_batch_size is None else micro_batch_size
            accum = ref.gradient_accumulation_steps if accumulation is None else accumulation
            unit = batch * accum * ref.sequence_length
            ref = replace(ref, micro_batch_size=batch, gradient_accumulation_steps=accum,
                          train_tokens=steps * unit, warmup_tokens=ref.warmup_steps * unit)
            write_json(output / "train.json", ref.to_dict())
        else:
            plan = design(ref, family, counts, splits["train"], digest, meta["sha256"])
            write_json(output / "plan.json", plan)
            write_json(output / "reference.json", ref.to_dict())
            order_ref = replace(ref, micro_batch_size=8, gradient_accumulation_steps=4,
                                warmup_tokens=0, train_tokens=sum(counts) * ref.tokens_per_update)
            write_json(output / "order-reference.json", order_ref.to_dict())
            config = FinalConfig(experiment_number=1, design_plan=str(output / "plan.json"),
                                 reference_config=str(output / "reference.json"),
                                 data_reference_config=str(output / "order-reference.json"),
                                 prepared_root=str(output / "orders"), dataset_root=str(dataset),
                                 output_dir=ref.output_dir, seed=seed, validation_seed=ref.validation_seed,
                                 eval_tokens=ref.eval_tokens, group_eval_tokens=ref.group_eval_tokens,
                                 long_eval_tokens=64 if tiny else ref.eval_tokens, checkpoint_interval=ref.checkpoint_interval)
            yarn = YarnConfig(**config.to_dict())
            load_plan(yarn)
            write_json(output / "prepare.json", config.to_dict())
            write_json(output / "train.json", yarn.to_dict())
    except BaseException:
        # Only remove this invocation's generated configuration files.
        for name in ("model.json", "base.bsh", "plan.json", "reference.json", "order-reference.json", "prepare.json", "train.json"):
            (output / name).unlink(missing_ok=True)
        output.rmdir()
        raise
    return dict(config=str(output / "train.json"), steps=sum(counts), tokens_per_update=ref.tokens_per_update,
                planned_tokens=sum(counts) * ref.tokens_per_update, train_windows=splits["train"]["contexts"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inputs = commands.add_parser("pack", help="pack train and validation files or grouped directories")
    for key in ("train", "validation", "tokenizer"):
        inputs.add_argument("--" + key, type=Path, required=True)
    inputs.add_argument("--field", default="text")
    inputs.add_argument("--eot-token", default="<|end_of_text|>")
    inputs.add_argument("--shard-tokens", type=int, default=100_000_000)
    config = commands.add_parser("configure", help="audit packed data and generate training configs")
    config.add_argument("--dataset", type=Path, required=True)
    mode = config.add_mutually_exclusive_group(required=True)
    mode.add_argument("--steps", type=int, help="fixed-context pilot with replacement, DMTLLM tokenizer only")
    mode.add_argument("--stage-steps", type=int, nargs=4, help="updates for base and three YaRN stages")
    config.add_argument("--warmup", type=int, help="warmup updates, defaults to min(1024, base steps // 10)")
    config.add_argument("--micro-batch-size", type=int, help="fixed context only")
    config.add_argument("--accumulation", type=int, help="fixed context only")
    config.add_argument("--verify-bins", action="store_true", help="read every token shard and verify SHA-256")
    config.add_argument("--seed", type=int, default=42)
    config.add_argument("--tiny", action="store_true", help="tiny test model, 4/8/16/32-token contexts")
    for command in (inputs, config):
        command.add_argument("--output", type=Path, required=True, help="new destination directory")
    args = vars(parser.parse_args(argv))
    action = pack if args.pop("command") == "pack" else configure
    try:
        print(json.dumps(action(**args), indent=2))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
