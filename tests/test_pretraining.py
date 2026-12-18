"""Real multi-stage training, deterministic orders, PI, and exact recovery."""

import contextlib
import io
import json
import os
import struct
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import numpy as np
    import torch
    import mup
except ImportError as error:
    raise unittest.SkipTest(f"main pretraining tests require numpy, torch, mup: {error}")

from hparam_search.config import WidthFamily
from hparam_search.model import RotaryEmbedding
from hparam_search.mup_utils import build_muadamw, write_base_shapes
from model.position import InterpolatedRotaryEmbedding, set_position_scale
from training.checkpoint import latest_checkpoint
from training.config import TrainingConfig
from training.data_budget import _allocate
from training.long_document_audit import file_hash, write_json
from training.main_checks import check_main_model
from training.main import main as main_cli
from training.main_config import MainConfig, load_plan, stage_learning_rate
from training.main_export import export_stage, greedy_generate, last_token_logits, load_export
from training.main_profile import _profile_memory, _profile_schedule, _profile_update, profile_mixed
from training.main_training import build_model, microbatches, run_main, train_update
from training.ordered_data import OrderedData, capped_quota, expected_cursors, prepare_main


def fixture(root):
    dataset = root / "packed"
    tokenizer = root / "tokenizer.json"
    tokenizer.write_text('{"fixture_only":true}')
    splits = {}
    for split in ("train", "validation"):
        groups = {}
        for group in ("en", "ko"):
            lengths = ([9, 17, 33, 65, 129, 257] * 4 if split == "train" else [5, 9, 17, 33, 65])
            shards = []
            for number, values in enumerate(np.array_split(lengths, 2)):
                directory = dataset / split / group
                directory.mkdir(parents=True, exist_ok=True)
                token_file, index_file = directory / f"{number}.bin", directory / f"{number}.idx"
                tokens, records = [], bytearray()
                for size in values:
                    records.extend(struct.pack("<QII", len(tokens), int(size), 0))
                    tokens.extend([4 + i % 120 for i in range(int(size) - 1)] + [3])
                np.array(tokens, dtype="<u4").tofile(token_file)
                index_file.write_bytes(records)
                shards.append({"index": number, "tokens": len(tokens), "documents": len(values),
                               "bin": str(token_file.relative_to(dataset)), "idx": str(index_file.relative_to(dataset)),
                               "bin_bytes": len(tokens) * 4, "idx_bytes": len(records),
                               "idx_sha256": file_hash(index_file)})
            groups[group] = {"tokens": sum(s["tokens"] for s in shards),
                             "documents": sum(s["documents"] for s in shards), "shards": shards}
        splits[split] = {"tokens": sum(g["tokens"] for g in groups.values()),
                         "documents": sum(g["documents"] for g in groups.values()), "groups": groups}
    manifest = {"format": "dmt-token-stream", "version": 1, "completed": True, "dtype": "uint32", "byte_order": "little",
                "tokenizer": {"vocab_size": 128, "end_of_text_id": 3, "path": str(tokenizer), "sha256": file_hash(tokenizer)},
                "splits": splits}
    write_json(dataset / "manifest.json", manifest)
    family = WidthFamily(vocab_size=128, n_layers=4, head_dim=32, max_seq_len=32, local_window=4,
                         base_width=96, delta_width=192, proxy_widths=(96, 192), target_width=192, dropout=0.1)
    model_path = root / "model.json"
    write_json(model_path, {"family": family.to_dict(), "search": {"train_widths": [192]}})
    base_path = write_base_shapes(family, root / "base.bsh")
    reference = TrainingConfig(model_config=str(model_path), base_shapes=str(base_path), width=192,
        sequence_length=4, micro_batch_size=8, gradient_accumulation_steps=4,
        attention_backend="reference", precision="fp32", learning_rate=1e-3, loss_chunk_tokens=17)
    reference_path = root / "reference.json"
    write_json(reference_path, reference.to_dict())
    stages = []
    for index, (length, updates) in enumerate(zip((4, 8, 16, 32), (3, 2, 2, 2))):
        stages.append({"name": ("base4k", "extend8k", "extend16k", "extend32k")[index],
                       "sequence_length": length, "updates": updates, "requested_tokens": updates * 128,
                       "planned_tokens": updates * 128, "long_micro_batch_size": 32 // length,
                       "short_micro_batch_size": 8, "gradient_accumulation_steps": 4,
                       "microbatch_contexts_per_update": [length] * (4 if index == 0 else 3) + ([] if index == 0 else [4]),
                       "long_channel_tokens": updates * (128 if index == 0 else 96),
                       "short_channel_tokens": 0 if index == 0 else updates * 32,
                       "rope": {"position_scale": length / 4},
                       "lr": {"type": "linear-warmup-cosine" if index == 0 else ("cosine" if index == 3 else "constant"),
                              "peak_base_lr": 1e-3 if index == 0 else 1e-4, "minimum_ratio": 0.1,
                              "warmup_updates": 1 if index == 0 else 0}})
    weights = {g: sum((s["tokens"] - 1) // 4 for s in meta["shards"]) for g, meta in splits["train"]["groups"].items()}
    base, short = _allocate(96, weights), _allocate(48, weights)
    plan = {"format": "dmt-pretraining-design", "version": 1, "execution_ready": False,
            "budget": {"tokens_per_update": 128, "requested_tokens": 1152, "planned_tokens": 1152, "total_updates": 9},
            "stages": stages, "model": {"family": family.to_dict(), "precision": "fp32", "attention_backend": "reference",
            "activation_checkpointing": True, "loss_chunk_tokens": 17},
            "optimizer": {"base_phase_peak_lr": 1e-3, "output_mult": reference.output_mult, "weight_decay_matrices": 0.1,
                          "beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "max_grad_norm": 1.0},
            "data": {"manifest_sha256": file_hash(dataset / "manifest.json"), "tokenizer_sha256": file_hash(tokenizer),
                     "source_train_tokens": splits["train"]["tokens"], "groups": {g: {
                     "source_4k_windows": weight, "base4k_target_windows": base[g], "base4k_target_tokens": base[g] * 4,
                     "extension_short_target_windows": short[g], "extension_short_target_tokens": short[g] * 4} for g, weight in weights.items()}},
            "planning": {}}
    plan_file = root / "plan.json"
    write_json(plan_file, plan)
    return MainConfig(design_plan=str(plan_file), reference_config=str(reference_path), dataset_root=str(dataset),
                      prepared_root=str(root / "orders"), output_dir=str(root / "run"), log_interval=1,
                      eval_interval=3, group_eval_interval=3, eval_tokens=32, group_eval_tokens=16,
                      long_eval_tokens=64, checkpoint_interval=1, keep_checkpoints=2)


def snapshot(config):
    return torch.load(latest_checkpoint(Path(config.output_dir) / "checkpoints"), map_location="cpu", weights_only=False)


def assert_nested(case, expected, actual):
    if torch.is_tensor(expected):
        case.assertTrue(torch.equal(expected, actual))
    elif isinstance(expected, dict):
        case.assertEqual(set(expected), set(actual))
        for name in expected:
            assert_nested(case, expected[name], actual[name])
    elif isinstance(expected, (tuple, list)):
        case.assertEqual(len(expected), len(actual))
        for a, b in zip(expected, actual):
            assert_nested(case, a, b)
    else:
        case.assertEqual(expected, actual)


class PretrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()

    def tearDown(self):
        self.output.__exit__(None, None, None)

    def test_capped_source_mix_redistributes_only_actual_deficits(self):
        self.assertEqual(capped_quota(10, {"a": 8, "b": 1, "c": 1}, {"a": 1, "b": 20, "c": 20}),
                         {"a": 1, "b": 5, "c": 4})
        with self.assertRaises(ValueError):
            capped_quota(4, {"a": 1}, {"a": 3})

    def test_orders_are_unique_disjoint_quota_balanced_and_document_contained(self):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            prepared = prepare_main(config)
            data = OrderedData(config)
            base, short = data.orders["base4k"], data.orders["short4k"]
            self.assertEqual(len(set(map(int, base))), len(base))
            self.assertEqual(len(set(map(int, short))), len(short))
            self.assertFalse(set(map(int, base)) & set(map(int, short)))
            dataset = data.datasets["train"]
            for name, key in (("base4k", "base4k_target_windows"), ("short4k", "extension_short_target_windows")):
                counts = {group: 0 for group in data.plan["data"]["groups"]}
                for window in data.orders[name]:
                    shard = dataset.shards[np.searchsorted(dataset._window_ends, window, side="right")]
                    counts[shard.group] += 1
                self.assertEqual(counts, {g: values[key] for g, values in data.plan["data"]["groups"].items()})
            self.assertEqual(prepared, prepare_main(config, resume=True))
            for name, order in data.orders.items():
                if name.startswith(("long", "validation")):
                    size = prepared["orders"][name]["sequence_length"]
                    split = "validation" if name.startswith("validation") else "train"
                    self.assertEqual(len(set((int(r["shard"]), int(r["offset"])) for r in order)), len(order))
                    for row in order:
                        shard = prepared["catalog"][split][int(row["shard"])]
                        raw = (Path(config.dataset_root) / shard["idx"]).read_bytes()
                        docs = [struct.unpack_from("<QII", raw, offset) for offset in range(0, len(raw), 16)]
                        offset = int(row["offset"])
                        self.assertTrue(any(start <= offset and offset + size < start + length for start, length, _ in docs))
                        inputs, labels = data.examples(name, [list(order).index(row)], "cpu")
                        self.assertTrue(torch.equal(inputs[:, 1:], labels[:, :-1]))
            self.assertEqual(expected_cursors(data.plan, 9), {k: len(data.orders[k]) for k in data.cursors()})

    def test_preparation_is_deterministic_after_an_interrupted_build(self):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            with patch("training.ordered_data._map_long_windows", side_effect=RuntimeError("interrupted preparation")):
                with self.assertRaises(RuntimeError):
                    prepare_main(config)
            resumed = prepare_main(config, resume=True)
            other = prepare_main(replace(config, prepared_root=str(Path(temporary) / "other-orders")))
            self.assertEqual(resumed["orders"], other["orders"])
            self.assertEqual(resumed["evaluation"], other["evaluation"])

    def test_pi_factor_one_and_independent_full_position_and_gradient_checks(self):
        rope = RotaryEmbedding(32, 10000)
        interpolated = InterpolatedRotaryEmbedding(rope.inv_freq, 1)
        x = torch.randn(2, 3, 37, 32)
        self.assertTrue(torch.equal(rope(x), interpolated(x)))
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            result = check_main_model(config, device="cpu")
            self.assertEqual(result["result"], "PASS")
            self.assertEqual(result["position_range_checked"], 32)
            self.assertGreater(result["compared_gradients"], 0)

    def test_exact_resume_across_and_inside_all_stages_preserves_adam(self):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            prepare_main(config)
            self.assertEqual(run_main(config, device="cpu")["status"], "complete")
            expected = snapshot(config)
            for stop in (1, 3, 4, 5, 7):
                current = replace(config, output_dir=str(Path(temporary) / f"run-{stop}"))
                self.assertEqual(run_main(current, device="cpu", max_steps=stop)["step"], stop)
                self.assertEqual(run_main(current, device="cpu", resume=True)["status"], "complete")
                actual = snapshot(current)
                for key in ("model", "optimizer", "scheduler", "cursors", "torch_rng"):
                    assert_nested(self, expected[key], actual[key])
            self.assertEqual({int(v["step"]) for v in expected["optimizer"]["state"].values()}, {9})
            self.assertEqual(len(list((Path(config.output_dir) / "checkpoints").glob("*.pt"))), 2)
            logs = [json.loads(x) for x in (Path(config.output_dir) / "metrics.jsonl").read_text().splitlines()]
            train = [x for x in logs if x["event"] == "train"]
            self.assertEqual([x["stage"] for x in train], ["base4k"] * 3 + ["extend8k"] * 2 + ["extend16k"] * 2 + ["extend32k"] * 2)
            self.assertAlmostEqual(train[2]["base_lr"], 1e-4)
            self.assertAlmostEqual(train[-1]["base_lr"], 1e-5)

    def test_failed_partial_update_does_not_advance_checkpoint_cursors(self):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            prepare_main(config)
            run_main(config, device="cpu")
            expected = snapshot(config)
            current = replace(config, output_dir=str(Path(temporary) / "fault"))
            original, counter = OrderedData.batch, [0]
            def fail(data, *args, **kwargs):
                counter[0] += 1
                if counter[0] == 6:
                    raise RuntimeError("injected partial microbatch failure")
                return original(data, *args, **kwargs)
            with patch.object(OrderedData, "batch", fail), self.assertRaisesRegex(RuntimeError, "injected"):
                run_main(current, device="cpu")
            partial = snapshot(current)
            self.assertEqual(partial["step"], 1)
            self.assertEqual(partial["cursors"], expected_cursors(load_plan(config)[0], 1))
            run_main(current, device="cpu", resume=True)
            actual = snapshot(current)
            assert_nested(self, expected["model"], actual["model"])
            assert_nested(self, expected["optimizer"], actual["optimizer"])

    def test_fixed_validation_is_unique_capped_and_reports_empty_groups(self):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            state = prepare_main(config)
            for name, eval_ids in state["evaluation"].items():
                size = 4 if name == "base4k" else state["orders"][name]["sequence_length"]
                for group, ids in eval_ids["groups"].items():
                    self.assertEqual(len(ids), len(set(ids)))
                    self.assertLessEqual(len(ids) * size, config.group_eval_tokens)
            self.assertTrue(all(not x for x in state["evaluation"]["validation32"]["groups"].values()))

    def test_corrupt_order_changed_source_or_budget_cannot_resume(self):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            prepare_main(config)
            run_main(config, device="cpu", max_steps=1)
            with self.assertRaises(ValueError):
                run_main(replace(config, data_percent="50"), device="cpu", resume=True)
            file = Path(config.prepared_root) / "base4k.order"
            original = file.read_bytes()
            file.write_bytes(b"\0" * len(original))
            with self.assertRaisesRegex(ValueError, "corrupt"):
                OrderedData(config)
            file.write_bytes(original)
            shard = Path(config.dataset_root) / "train/en/0.bin"
            stat = shard.stat()
            os.utime(shard, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1000000))
            with self.assertRaisesRegex(ValueError, "changed"):
                OrderedData(config)

    def test_export_retains_pi_tied_scale_sink_and_supports_generation(self):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            prepared = prepare_main(config)
            plan, reference, family = load_plan(config)
            torch.manual_seed(42)
            model = build_model(plan, reference, family, torch.device("cpu")).eval()
            stage = plan["stages"][-1]
            set_position_scale(model, 8)
            with torch.no_grad():
                for layer in model.layers:
                    layer.attention.q_proj.weight.normal_(std=.02)
                    layer.attention.sink_logit.uniform_(-1, 1)
            directory = Path(temporary) / "export"
            export_stage(model, stage, 9, directory, family=family, reference=reference,
                         tokenizer=prepared["tokenizer"], run_identity="fixture", precision="fp32")
            restored, meta = load_export(directory)
            tokens = torch.randint(4, 128, (1, 24))
            with torch.no_grad():
                expected = model(tokens)["logits"]
                actual = restored(tokens)["logits"]
            torch.testing.assert_close(expected, actual, rtol=0, atol=0)
            self.assertIs(restored.readout.weight, restored.token_embedding.weight)
            self.assertEqual(meta["position_scale"], 8)
            self.assertEqual(meta["output_scale"], reference.output_mult / 2)
            torch.testing.assert_close(last_token_logits(restored, tokens), actual[:, -1], atol=1e-6, rtol=1e-6)
            generated = greedy_generate(restored, tokens[0].tolist(), max_new_tokens=2, eot_id=3)
            self.assertGreater(len(generated), 24)
            bf16_dir = Path(temporary) / "bf16-export"
            export_stage(model, stage, 9, bf16_dir, family=family, reference=reference,
                         tokenizer=prepared["tokenizer"], run_identity="fixture")
            quantized, _ = load_export(bf16_dir)
            model.load_state_dict({k: value.bfloat16().float() for k, value in model.state_dict().items()})
            with torch.no_grad():
                torch.testing.assert_close(model(tokens)["logits"], quantized(tokens)["logits"], atol=0, rtol=0)

    def test_boundary_checkpoint_recovers_an_export_failure_before_transition(self):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            prepare_main(config)
            run_main(config, device="cpu")
            expected = snapshot(config)
            current = replace(config, output_dir=str(Path(temporary) / "export-fault"))
            with patch("training.main_training.export_stage", side_effect=RuntimeError("export failed")):
                with self.assertRaisesRegex(RuntimeError, "export failed"):
                    run_main(current, device="cpu")
            self.assertEqual(snapshot(current)["step"], 3)
            run_main(current, device="cpu", resume=True)
            self.assertTrue((Path(current.output_dir) / "exports/base4k/export.json").exists())
            assert_nested(self, expected["model"], snapshot(current)["model"])

    def test_actual_mixed_profile_executes_four_microbatches_without_checkpoints(self):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            prepare_main(config)
            result = profile_mixed(config, stage_name="extend32k", device="cpu", warmup_updates=0,
                                   measure_updates=1, output=Path(temporary) / "profile")
            self.assertEqual(result["microbatch_schedule"], [("long32", 1)] * 3 + [("short4k", 8)])
            self.assertEqual(result["position_scale"], 8)
            self.assertEqual(result["status"], "MEASURED")
            self.assertFalse(Path(config.output_dir).exists())

    def test_profile_checkpoint_override_compares_same_orders_without_mutating_plan(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = fixture(root)
            prepare_main(config)
            protected = [Path(config.design_plan), Path(config.reference_config),
                         Path(config.prepared_root) / "orders.json"]
            hashes = [file_hash(path) for path in protected]
            results = []
            for enabled in (True, False):
                with patch("training.main_profile.build_model", wraps=build_model) as build:
                    result = profile_mixed(config, stage_name="base4k", device="cpu", warmup_updates=1,
                                           measure_updates=1, output=root / f"profile-{enabled}",
                                           activation_checkpointing=enabled)
                    self.assertIs(build.call_args.args[1].activation_checkpointing, enabled)
                self.assertIs(result["effective_model_settings"]["activation_checkpointing"], enabled)
                self.assertTrue(result["effective_model_settings"]["loss_checkpointing"])
                self.assertEqual(result["effective_model_settings"]["loss_chunk_tokens"], 17)
                self.assertIs(result["profile_overrides"]["activation_checkpointing"], enabled)
                results.append(result)
            self.assertEqual(results[0]["orders_sha256"], results[1]["orders_sha256"])
            self.assertEqual(results[0]["microbatch_schedule"], [("base4k", 8)] * 4)
            self.assertEqual(results[0]["microbatch_schedule"], results[1]["microbatch_schedule"])
            self.assertAlmostEqual(results[0]["measurements"][0]["loss"],
                                   results[1]["measurements"][0]["loss"], places=6)
            self.assertEqual([file_hash(path) for path in protected], hashes)
            self.assertFalse(Path(config.output_dir).exists())

    def test_profile_oom_writes_failure_receipt_and_still_raises(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = fixture(root)
            prepare_main(config)
            output = root / "oom-profile"
            with patch("training.main_profile.train_update", side_effect=torch.OutOfMemoryError("injected OOM")):
                with self.assertRaisesRegex(torch.OutOfMemoryError, "injected OOM"):
                    profile_mixed(config, stage_name="base4k", device="cpu", warmup_updates=1,
                                  measure_updates=1, output=output, activation_checkpointing=False)
            result = json.loads((output / "summary.json").read_text())
            self.assertEqual(result["status"], "OOM")
            self.assertEqual(result["failed_phase"], "warmup_update")
            self.assertEqual(result["attempted_update"], 1)
            self.assertEqual(result["measurements"], [])
            self.assertIsNone(result["tokens_per_second"])
            self.assertFalse(result["effective_model_settings"]["activation_checkpointing"])
            self.assertFalse(Path(config.output_dir).exists())

    def test_profile_cli_forwards_checkpointing_override(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = fixture(root)
            path = root / "main.json"
            write_json(path, config.to_dict())
            for flag, expected in (([], None), (["--activation-checkpointing"], True),
                                   (["--no-activation-checkpointing"], False)):
                with self.subTest(flag=flag), patch("training.main_profile.profile_mixed") as profile:
                    self.assertEqual(main_cli(["--config", str(path), "profile-mixed", "--stage", "base4k",
                                               "--device", "cpu", "--micro-batch-size", "4",
                                               "--gradient-accumulation-steps", "8", *flag]), 0)
                    self.assertIs(profile.call_args.kwargs["activation_checkpointing"], expected)
                    self.assertEqual(profile.call_args.kwargs["stage_name"], "base4k")
                    self.assertEqual(profile.call_args.kwargs["micro_batch_size"], 4)
                    self.assertEqual(profile.call_args.kwargs["gradient_accumulation_steps"], 8)

    def test_profile_batch_override_keeps_budget_and_order_identity(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = fixture(root)
            prepare_main(config)
            original = (Path(config.prepared_root) / "orders.json").read_bytes()
            result = profile_mixed(config, stage_name="base4k", device="cpu", warmup_updates=1,
                                   measure_updates=1, output=root / "mb4-profile", activation_checkpointing=False,
                                   micro_batch_size=4, gradient_accumulation_steps=8)
            self.assertEqual(result["microbatch_schedule"], [("base4k", 4)] * 8)
            self.assertEqual(result["effective_batch_settings"], {
                "micro_batch_size": 4, "gradient_accumulation_steps": 8,
                "tokens_per_microbatch": 16, "tokens_per_update": 128})
            self.assertEqual(result["completed_updates"], 2)
            self.assertEqual(result["cursors"]["base4k"], 64)
            self.assertEqual(result["status"], "MEASURED")
            self.assertEqual((Path(config.prepared_root) / "orders.json").read_bytes(), original)
            self.assertFalse(Path(config.output_dir).exists())
            plan, _, _ = load_plan(config)
            self.assertEqual(_profile_schedule(plan, 0, 4, None), [("base4k", 4)] * 8)
            self.assertEqual(_profile_schedule(plan, 0, None, 8), [("base4k", 4)] * 8)
            for mb, acc in ((4, 4), (0, 8), (True, 8), (64, None)):
                with self.subTest(mb=mb, acc=acc), self.assertRaises(ValueError):
                    _profile_schedule(plan, 0, mb, acc)
            with self.assertRaisesRegex(ValueError, "multiple of four"):
                _profile_schedule(plan, 1, 8, 2)

    def test_profile_rebatch_preserves_base_and_mixed_gradients_and_optimizer_state(self):
        with TemporaryDirectory() as temporary:
            config = fixture(Path(temporary))
            prepare_main(config)
            plan, reference, family = load_plan(config)
            # Remove dropout randomness when comparing different tensor batch shapes.
            family = replace(family, dropout=0)
            reference = replace(reference, activation_checkpointing=False)
            data = OrderedData(config)
            for index, batch in ((0, 4), (1, 2)):
                with self.subTest(index=index):
                    first = build_model(plan, reference, family, torch.device("cpu")).train()
                    second = build_model(plan, reference, family, torch.device("cpu"), restored=first.state_dict()).train()
                    optimizers = [build_muadamw(model, learning_rate=reference.learning_rate,
                                  weight_decay=reference.weight_decay, betas=(reference.beta1, reference.beta2),
                                  eps=reference.eps) for model in (first, second)]
                    scales = [g["lr"] / reference.learning_rate for g in optimizers[0].param_groups]
                    options = {"base_lr": plan["stages"][index]["lr"]["peak_base_lr"], "lr_scales": scales}
                    expected = train_update(first, optimizers[0], data, data.cursors(), plan, index, reference,
                                            torch.device("cpu"), **options)
                    actual = _profile_update(second, optimizers[1], data, data.cursors(), plan, index, reference,
                                              torch.device("cpu"), schedule=_profile_schedule(plan, index, batch, 8),
                                              **options)
                    self.assertEqual(actual[0], expected[0])
                    # Different batch partitions change FP32 reduction order.
                    self.assertAlmostEqual(actual[1], expected[1], delta=2e-6)
                    self.assertAlmostEqual(actual[2], expected[2], delta=2e-6)
                    for (name, left), (_, right) in zip(first.named_parameters(), second.named_parameters()):
                        torch.testing.assert_close(left.grad, right.grad, atol=2e-7, rtol=1e-4, msg=name)
                        torch.testing.assert_close(left, right, atol=2e-6, rtol=1e-4, msg=name)
                        for key in ("step", "exp_avg", "exp_avg_sq"):
                            torch.testing.assert_close(optimizers[0].state[left][key], optimizers[1].state[right][key],
                                                       atol=2e-7, rtol=1e-4, msg=f"{name}:{key}")

    def test_profile_records_wrapped_oom_generic_cuda_failure_and_model_failure(self):
        from torch._dynamo.exc import BackendCompilerFailed

        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = fixture(root)
            prepare_main(config)
            wrapped = BackendCompilerFailed(None, torch.OutOfMemoryError("wrapped allocation failure"), None)
            cases = [(RuntimeError("CUDA error: out of memory"), "OOM", "training.main_profile.train_update"),
                     (wrapped, "OOM", "training.main_profile.train_update"),
                     (RuntimeError("CUDA error: invalid configuration argument"), "ERROR", "training.main_profile.train_update"),
                     (RuntimeError("model construction failed"), "ERROR", "training.main_profile.build_model")]
            for number, (error, status, target) in enumerate(cases):
                output = root / f"failure-{number}"
                with self.subTest(number=number), patch(target, side_effect=error):
                    with self.assertRaises(type(error)):
                        profile_mixed(config, stage_name="base4k", device="cpu", warmup_updates=1,
                                      measure_updates=1, output=output, activation_checkpointing=False)
                result = json.loads((output / "summary.json").read_text())
                self.assertEqual(result["status"], status)
                self.assertIsNone(result["tokens_per_second"])
                self.assertTrue(result["exception_chain"])
                self.assertEqual(result["completed_updates"], 0)
                self.assertEqual(result["failed_phase"], "model_initialization" if number == 3 else "warmup_update")

    def test_profile_memory_stats_failure_is_reported_without_raising(self):
        with patch("torch.cuda.max_memory_allocated", side_effect=RuntimeError("CUDA unavailable")), \
             patch("torch.cuda.max_memory_reserved", side_effect=RuntimeError("CUDA unavailable")):
            result = _profile_memory(torch.device("cuda:0"))
        self.assertIsNone(result["peak_allocated_bytes"])
        self.assertIsNone(result["peak_reserved_bytes"])
        self.assertEqual(len(result["memory_stats_errors"]), 2)

    def test_profile_forced_process_exit_keeps_running_receipt(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = fixture(root)
            prepare_main(config)
            path = root / "main.json"
            output = root / "killed-profile"
            write_json(path, config.to_dict())
            code = """
import os, sys
from unittest.mock import patch
from training.main import main
with patch('training.main_profile.train_update', side_effect=lambda *args, **kwargs: os._exit(137)):
    main(['--config', sys.argv[1], 'profile-mixed', '--stage', 'base4k', '--device', 'cpu',
          '--warmup-updates', '1', '--measure-updates', '1', '--profile-output', sys.argv[2]])
"""
            process = subprocess.run([sys.executable, "-c", code, str(path), str(output)],
                                     cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=60)
            self.assertEqual(process.returncode, 137, process.stderr)
            result = json.loads((output / "summary.json").read_text())
            self.assertEqual(result["status"], "RUNNING")
            self.assertEqual(result["phase"], "warmup_update")
            self.assertEqual(result["attempted_update"], 1)
            self.assertEqual(result["completed_updates"], 0)
            self.assertIsNone(result["tokens_per_second"])

    def test_percentage_cli_prepares_and_consumes_the_same_frozen_budget(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = fixture(root)
            path = root / "main.json"
            write_json(path, config.to_dict())
            original = Path(config.design_plan).read_bytes()
            self.assertEqual(main_cli(["--config", str(path), "train", "--data-percent", "0", "--device", "cpu"]), 0)
            self.assertFalse(Path(config.output_dir).exists())
            self.assertEqual(main_cli(["--config", str(path), "prepare", "--data-percent", "50"]), 0)
            self.assertEqual(main_cli(["--config", str(path), "train", "--data-percent", "50", "--device", "cpu"]), 0)
            actual = snapshot(config)
            plan = actual["run_spec"]["plan"]
            requested = plan["data"]["source_train_tokens"] // 2
            self.assertEqual(actual["tokens_seen"], requested // 128 * 128)
            self.assertEqual(actual["cursors"], expected_cursors(plan, plan["budget"]["total_updates"]))
            self.assertEqual(Path(config.design_plan).read_bytes(), original)


if __name__ == "__main__":
    unittest.main()
