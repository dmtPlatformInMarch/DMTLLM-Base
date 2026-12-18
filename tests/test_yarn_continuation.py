"""Checkpoint migration preserves 4K math and resumes through automatic YaRN stages."""

import contextlib
from dataclasses import replace
import fcntl
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import numpy as np
    import torch
    import mup
except ImportError as error:
    raise unittest.SkipTest(f"YaRN tests require Torch, NumPy and mup: {error}")

from hparam_search.model import RotaryEmbedding
from model.position import InterpolatedRotaryEmbedding
from model.sink_lse import lse_sink_attention
from model.yarn import YarnRotaryEmbedding, set_stage_rope, yarn_parameters
from training.checkpoint import latest_checkpoint
from training.final_data import prepare
from training.final_training import run_final as run_legacy
from training.long_document_audit import file_hash, write_json
from training.main_training import build_model
from training.yarn_checks import check_yarn_model, oracle_frequencies, YarnOracle
from training.yarn_config import YarnConfig, describe, load_plan
from training.yarn_export import load_export, last_token_logits, export_stage
from training.yarn_migration import migrate
from training.yarn_training import run_yarn
from test_final_pretraining import fixture
from test_pretraining import snapshot, assert_nested


ROOT = Path(__file__).resolve().parents[1]


def yarn_config(original, root):
    return YarnConfig(**{**original.to_dict(), "output_dir": str(root / "yarn-run")})


def run(config, **kwargs):
    return run_yarn(config, device="cpu", **kwargs)


class YarnTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()

    def tearDown(self):
        self.output.__exit__(None, None, None)

    def compare_payloads(self, a, b):
        for key in ("step", "tokens_seen", "model", "optimizer", "scheduler", "cursors", "python_rng", "torch_rng", "cuda_rng", "last_validation"):
            with self.subTest(key=key):
                assert_nested(self, a[key], b[key])
        self.assertEqual(a["numpy_rng"][0], b["numpy_rng"][0])
        np.testing.assert_array_equal(a["numpy_rng"][1], b["numpy_rng"][1])
        self.assertEqual(a["numpy_rng"][2:], b["numpy_rng"][2:])

    def test_real_plan_frequency_bands_and_4k_identity(self):
        c = YarnConfig.from_json(ROOT / "configs/exp21_pretraining_100b_yarn.json")
        d = describe(c)
        self.assertEqual(d["budget"]["total_updates"], 95367)
        self.assertEqual([s["rope"]["position_scale"] for s in d["stages"]], [1, 2, 4, 8])
        self.assertEqual([s["rope"]["type"] for s in d["stages"]], ["standard", "yarn", "yarn", "yarn"])
        for factor in (2, 4, 8):
            frequencies, magnitude = yarn_parameters(dim=128, theta=10000, original_context_length=4096, factor=factor)
            gold = oracle_frequencies(128, 10000, 4096, factor, 32, 1)
            torch.testing.assert_close(frequencies, gold, atol=2e-7, rtol=2e-6)
            original = RotaryEmbedding(128, 10000).inv_freq
            self.assertEqual(frequencies[0], original[0])
            torch.testing.assert_close(frequencies[-1], original[-1] / factor)
            self.assertGreater(magnitude, 1)
        with TemporaryDirectory() as directory:
            c = yarn_config(fixture(Path(directory)), Path(directory))
            plan, reference, family = load_plan(c)
            model = build_model(plan, reference, family, torch.device("cpu"))
            values = torch.randn(1, 1, 9, family.head_dim, requires_grad=True)
            old = model.layers[0].attention.rope(values)
            set_stage_rope(model, plan["stages"][0])
            new = model.layers[0].attention.rope(values)
            self.assertTrue(torch.equal(old, new))
            torch.testing.assert_close(torch.autograd.grad(old.sum(), values)[0],
                                       torch.autograd.grad(new.sum(), values)[0], atol=0, rtol=0)
            keys = set(model.state_dict())
            set_stage_rope(model, plan["stages"][1])
            self.assertIsInstance(model.layers[0].attention.rope, YarnRotaryEmbedding)
            set_stage_rope(model, plan["stages"][0])
            self.assertIsInstance(model.layers[0].attention.rope, InterpolatedRotaryEmbedding)
            self.assertTrue(torch.equal(model.layers[0].attention.rope(values), old))
            self.assertEqual(keys, set(model.state_dict()))

    def test_migration_4k_bitwise_and_full_resumable_auto_stages(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old = fixture(root)
            prepare(old)
            run_legacy(old, device="cpu", max_steps=1)
            before = snapshot(old)
            paths = [latest_checkpoint(Path(old.output_dir) / "checkpoints"),
                     Path(old.output_dir) / "metrics.jsonl", Path(old.output_dir) / "state.json"]
            hashes = {p: file_hash(p) for p in paths}
            c = yarn_config(old, root)
            self.assertEqual(migrate(c, source_run=old.output_dir, dry_run=True)["status"], "VALIDATED_ONLY")
            self.assertFalse(Path(c.output_dir).exists())
            receipt = migrate(c, source_run=old.output_dir)
            self.assertEqual(receipt["first_yarn_step"], 3)
            self.compare_payloads(before, snapshot(c))
            self.assertEqual(hashes, {p: file_hash(p) for p in paths})
            run(c, resume=True, max_steps=2)
            run_legacy(old, device="cpu", resume=True, max_steps=2)
            self.compare_payloads(snapshot(old), snapshot(c))
            # From the base boundary onwards both uninterrupted and repeatedly
            # resumed YaRN runs must agree, including dropout RNG and Adam.
            split = replace(c, output_dir=str(root / "split-yarn"))
            migrate(split, source_run=old.output_dir)
            run(c, resume=True)
            for stop in (3, 4, 5, 6, 7, 8):
                run(split, resume=True, max_steps=stop)
            self.compare_payloads(snapshot(c), snapshot(split))
            self.assertEqual(snapshot(c)["format"], "dmt-yarn-checkpoint")
            rows = [json.loads(line) for line in (Path(c.output_dir) / "metrics.jsonl").read_text().splitlines()]
            starts = [r for r in rows if r["event"] == "stage_start" and r["stage"] != "base4k"]
            self.assertEqual([r["rope"]["position_scale"] for r in starts], [2, 4, 8])
            for stage in ("base4k", "extend8k", "extend16k", "extend32k"):
                model, meta = load_export(Path(c.output_dir) / "exports" / stage)
                self.assertEqual(meta["format"], "dmt-yarn-stage-export")
                self.assertTrue(torch.isfinite(last_token_logits(model, torch.tensor([[4, 5, 6]]))).all())
            with self.assertRaises(ValueError):
                run(replace(split, seed=43), resume=True)

    def test_reject_live_late_mismatched_and_existing_runs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old = fixture(root)
            prepare(old)
            run_legacy(old, device="cpu", max_steps=1)
            c = yarn_config(old, root)
            with (Path(old.output_dir) / "run.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaisesRegex(RuntimeError, "still running"):
                    migrate(c, source_run=old.output_dir)
            with self.assertRaisesRegex(ValueError, "differs"):
                migrate(replace(c, seed=43), source_run=old.output_dir)
            with self.assertRaisesRegex(ValueError, "separate"):
                migrate(replace(c, output_dir=old.output_dir), source_run=old.output_dir)
            with patch("training.yarn_migration.save_checkpoint", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    migrate(c, source_run=old.output_dir)
            self.assertFalse(Path(c.output_dir).exists())
            self.assertFalse(list(root.glob(".yarn-run-migration-*")))
            run_legacy(old, device="cpu", resume=True, max_steps=3)
            with self.assertRaisesRegex(ValueError, "before any Linear PI"):
                migrate(c, source_run=old.output_dir)
            Path(c.output_dir).mkdir()
            with self.assertRaises(FileExistsError):
                migrate(c, source_run=old.output_dir)

    def test_copied_metrics_exclude_uncommitted_rows(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old = fixture(root)
            prepare(old)
            run_legacy(old, device="cpu", max_steps=1)
            source = Path(old.output_dir) / "metrics.jsonl"
            with source.open("a") as stream:
                stream.write('{"event":"train","step":99,"loss":99}\n{"torn":')
            before = source.read_bytes()
            c = yarn_config(old, root)
            migrate(c, source_run=old.output_dir)
            rows = [json.loads(line) for line in (Path(c.output_dir) / "metrics.jsonl").read_text().splitlines()]
            self.assertTrue(all(row["step"] <= 1 for row in rows))
            self.assertEqual(before, source.read_bytes())

    def test_numerical_oracle_and_export_logits(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old = fixture(root)
            c = yarn_config(old, root)
            checked = check_yarn_model(c, device="cpu")
            self.assertEqual(checked["result"], "PASS")
            self.assertEqual(len(checked["stages"]), 3)
            plan, reference, family = load_plan(c)
            model = build_model(plan, reference, family, torch.device("cpu")).eval()
            stage = plan["stages"][-1]
            set_stage_rope(model, stage)
            export = root / "float32-export"
            tokenizer = json.loads((Path(c.dataset_root) / "manifest.json").read_text())["tokenizer"]
            export_stage(model, stage, 8, export, family=family, reference=reference, tokenizer=tokenizer,
                         run_identity="fixture", precision="fp32")
            loaded, _ = load_export(export)
            values = torch.tensor([[4, 7, 9, 11]])
            torch.testing.assert_close(last_token_logits(model, values), last_token_logits(loaded, values), atol=0, rtol=0)
            meta = json.loads((export / "export.json").read_text())
            meta["rope"]["position_scale"] = 2
            write_json(export / "export.json", meta)
            with self.assertRaisesRegex(ValueError, "metadata"):
                load_export(export)

    def test_yarn_temperature_and_sink_lse_backward_against_dense_softmax(self):
        self.addCleanup(torch._dynamo.reset)
        torch.manual_seed(7)
        rope = YarnRotaryEmbedding(dim=32, theta=10000, original_context_length=4096, factor=8)
        oracle = YarnOracle(oracle_frequencies(32, 10000, 4096, 8, 32, 1), rope.attention_factor)
        values = [torch.randn(1, heads, 17, 32) for heads in (3, 1, 1)] + [torch.tensor([-.5, .2, 1.0])]
        for window in (None, 8):
            q, k, v, sink = [value.clone().requires_grad_() for value in values]
            gq, gk, gv, gs = [value.clone().requires_grad_() for value in values]
            actual = lse_sink_attention(rope(q), rope(k), v, sink, scale=32 ** -.5,
                                       window=window, backend="flex-test")
            scores = oracle(gq) @ oracle(gk).repeat_interleave(3, dim=1).transpose(-1, -2) * 32 ** -.5
            query = torch.arange(17)[:, None]
            key = torch.arange(17)[None, :]
            allowed = key <= query
            if window:
                allowed &= key > query - window
            scores = scores.masked_fill(~allowed, -torch.inf)
            # Sink logits stay outside the YaRN QK temperature multiplication.
            scores = torch.cat([scores, gs[None, :, None, None].expand(1, 3, 17, 1)], dim=-1)
            gold = scores.softmax(-1)[..., :-1] @ gv.repeat_interleave(3, dim=1)
            torch.testing.assert_close(actual, gold, atol=3e-6, rtol=3e-5)
            weight = torch.randn_like(actual)
            a = torch.autograd.grad((actual * weight).sum(), (q, k, v, sink))
            b = torch.autograd.grad((gold * weight).sum(), (gq, gk, gv, gs))
            for observed, expected in zip(a, b):
                torch.testing.assert_close(observed, expected, atol=3e-6, rtol=3e-5)
            self.assertGreater(float(a[-1].abs().sum()), 0)

    def test_cli_migration_check_receipt_profile_and_resume(self):
        from training.yarn_main import main
        with TemporaryDirectory() as directory:
            root = Path(directory)
            old = fixture(root)
            prepare(old)
            run_legacy(old, device="cpu", max_steps=1)
            c = yarn_config(old, root)
            path = root / "yarn-config.json"
            write_json(path, c.to_dict())
            prefix = ["--config", str(path)]
            legacy_receipt = Path(c.prepared_root) / "check-model.json"
            write_json(legacy_receipt, {"baseline": True})
            before = legacy_receipt.read_bytes()
            self.assertEqual(main([*prefix, "migrate", "--source-run", old.output_dir]), 0)
            self.assertEqual(main([*prefix, "check-model", "--device", "cpu"]), 0)
            self.assertEqual(legacy_receipt.read_bytes(), before)
            checked = json.loads((Path(c.prepared_root) / "yarn" / "check-model.json").read_text())
            self.assertEqual(checked["result"], "PASS")
            self.assertIn("model/yarn.py", checked["source_sha256"])
            profile = root / "yarn-profile"
            self.assertEqual(main([*prefix, "profile-mixed", "--stage", "extend8k", "--device", "cpu",
                                   "--warmup-updates", "0", "--measure-updates", "1", "--profile-output", str(profile)]), 0)
            measured = json.loads((profile / "summary.json").read_text())
            self.assertEqual((measured["format"], measured["status"]), ("dmt-yarn-profile", "MEASURED"))
            self.assertEqual(main([*prefix, "train", "--device", "cpu", "--resume", "--max-steps", "2"]), 0)
            self.assertEqual(snapshot(c)["step"], 2)
            run(c, resume=True, max_steps=5)
            before = snapshot(c)
            self.assertEqual(main([*prefix, "train", "--device", "cpu", "--resume", "--max-steps", "7",
                                   "--activation-checkpoint-stage", "extend16k"]), 0)
            after = snapshot(c)
            self.assertEqual(after["step"], 7)
            self.assertEqual(after["run_spec"], before["run_spec"])
            rows = [json.loads(line) for line in (Path(c.output_dir) / "metrics.jsonl").read_text().splitlines()]
            train = {row["step"]: row for row in rows if row["event"] == "train"}
            self.assertFalse(train[5]["activation_checkpointing"])
            self.assertEqual(train[6]["stage"], "extend16k")
            self.assertTrue(train[6]["activation_checkpointing"])
            self.assertEqual(train[7]["stage"], "extend32k")
            self.assertTrue(train[7]["activation_checkpointing"])


if __name__ == "__main__":
    unittest.main()
