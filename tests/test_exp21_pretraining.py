"""EXP21 allocation, independent launch paths and fresh/resumed CPU training."""

import contextlib
from copy import deepcopy
from dataclasses import replace
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from training.final_config import FinalConfig, describe, load_plan, microbatches, stage_learning_rate
from training.final_review import review

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/exp21_pretraining_100b.json"


class Exp21ConfigTests(unittest.TestCase):
    def test_real_budget_channels_lr_and_isolation(self):
        config = FinalConfig.from_json(CONFIG)
        old = FinalConfig.from_json(ROOT / "configs/exp20_pretraining_100b.json")
        value = describe(config)
        self.assertEqual(config.experiment_number, 21)
        for key in ("output_dir", "prepared_root", "reference_config", "design_plan"):
            self.assertNotEqual(getattr(config, key), getattr(old, key))
        self.assertEqual(value["budget"]["total_updates"], 95367)
        self.assertEqual(value["budget"]["planned_tokens"], 99999547392)
        self.assertEqual([s["updates"] for s in value["stages"]], [73432, 3815, 5722, 12398])
        self.assertEqual([s["requested_tokens"] for s in value["stages"]], [77e9, 4e9, 6e9, 13e9])
        self.assertEqual(sum(s["planned_tokens"] for s in value["stages"]), 99999547392)
        self.assertEqual(sum(s["long_channel_tokens"] for s in value["stages"][1:]), 17250385920)
        self.assertEqual(sum(s["short_channel_tokens"] for s in value["stages"][1:]), 5750128640)
        self.assertEqual([s["activation_checkpointing"] for s in value["stages"]], [False, False, False, True])
        plan, reference, _ = load_plan(config)
        self.assertEqual(reference.train_tokens, plan["stages"][0]["planned_tokens"])
        self.assertEqual(reference.warmup_steps, 1024)
        for index, s in enumerate(plan["stages"]):
            amount = sum((4096 if channel in {"base4k", "short4k"} else int(channel[4:])) * count
                         for channel, count in microbatches(plan, index))
            self.assertEqual(amount, 1048576)
            self.assertTrue(math.isclose(stage_learning_rate(s, s["updates"] - 1), 1e-4 if index < 3 else 1e-5))
        self.assertEqual((config.checkpoint_interval, config.keep_checkpoints), (256, 5))
        self.assertEqual((config.eval_interval, config.group_eval_interval), (256, 1024))

    def test_quotas_and_capacity(self):
        plan, _, _ = load_plan(FinalConfig.from_json(CONFIG))
        groups = plan["data"]["groups"]
        self.assertEqual(len(groups), 46)
        self.assertEqual(sum(g["base4k_target_tokens"] for g in groups.values()), 76999032832)
        self.assertEqual(sum(g["extension_short_target_tokens"] for g in groups.values()), 5750128640)
        for g in groups.values():
            self.assertLessEqual(g["base4k_target_windows"] + g["extension_short_target_windows"], g["source_4k_windows"])
        from training.ordered_data import capped_quota
        for s in plan["stages"][1:]:
            length = s["sequence_length"]
            required = s["long_channel_tokens"] // length
            capacity = dict.fromkeys(groups, required)
            capacity[next(iter(groups))] = 1
            quotas = capped_quota(required, {g: v["source_4k_windows"] for g, v in groups.items()}, capacity)
            self.assertEqual(sum(quotas.values()) * length, s["long_channel_tokens"])
            self.assertTrue(all(count <= capacity[g] for g, count in quotas.items()))
        self.assertFalse(plan["execution_ready"])
        self.assertNotIn("rates_tokens_per_second", plan["planning"])

    def test_wrapper_describes_without_torch_and_ignores_old_config_export(self):
        with TemporaryDirectory() as d:
            root = Path(d); (root / "bin").mkdir()
            (root / "bin/python").symlink_to(sys.executable)
            env = {**os.environ, "DMT_VENV_PATH": str(root), "DMT_FINAL_CONFIG": str(ROOT / "configs/exp20_pretraining_100b.json")}
            env.pop("DMT_EXP21_CONFIG", None)
            result = subprocess.run(["bash", "scripts/run_pretraining_exp21_ngc.sh", "describe"], cwd=ROOT,
                                    env=env, capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads(result.stdout)["experiment_number"], 21)

    def test_review_without_profiles_or_deadline(self):
        with TemporaryDirectory() as d:
            c = replace(FinalConfig.from_json(CONFIG), prepared_root=str(Path(d) / "orders"))
            result = review(c)
            self.assertEqual(result["status"], "INCOMPLETE")
            self.assertNotIn("target_status", result)
            self.assertNotIn("hard_limit_days", result)
            self.assertTrue(all("exp21_" in r["profile"] for r in result["stages"]))

    def test_review_distinguishes_optional_target_and_deadline(self):
        # Controlled receipt fixtures test policy; they are not EXP21 GPU results.
        from training.long_document_audit import file_hash
        with TemporaryDirectory() as d:
            root = Path(d)
            c = replace(FinalConfig.from_json(CONFIG), prepared_root=str(root / "orders"))
            design = json.loads(Path(c.design_plan).read_text())
            design["budget"].update(target_planning_days=2, deadline_planning_days=4)
            (root / "plan.json").write_text(json.dumps(design))
            c = replace(c, design_plan=str(root / "plan.json"))
            Path(c.prepared_root).mkdir()
            from training.final_config import RUNTIME_SOURCES
            plan, ref, _ = load_plan(c)

            def sources(extra):
                return {name: file_hash(ROOT / name) for name in (*RUNTIME_SOURCES, extra)}

            check = dict(result="PASS", device="cuda", config=c.to_dict(), plan=plan,
                         source_sha256=sources("training/final_checks.py"))
            inputs = {key: file_hash(Path(path)) for key, path in {
                "reference_config": c.reference_config, "model_config": ref.model_config,
                "base_shapes": ref.base_shapes, "data_reference_config": c.data_reference_config,
            }.items()}
            (Path(c.prepared_root) / "check-model.json").write_text(json.dumps(check))
            for wall_days, expected, target in [(1, "PASS", "WITHIN_TARGET"),
                                               (3, "PASS", "ABOVE_TARGET"),
                                               (5, "OVER_BUDGET", "ABOVE_TARGET")]:
                rate = plan["budget"]["planned_tokens"] / (wall_days * .8 * 86400)
                for index, s in enumerate(plan["stages"]):
                    v = dict(format="dmt-final-profile", version=1, status="MEASURED",
                             config=c.to_dict(), plan=plan, tokens_per_second=rate,
                             source_sha256=sources("training/final_profile.py"), input_hashes=inputs,
                             activation_checkpointing=s["activation_checkpointing"], stage=s["name"],
                             tokens_per_update=1048576, microbatch_schedule=microbatches(plan, index),
                             runtime=dict(device="cuda", gpu_name="B200", torch_version=plan["hardware"]["torch_version"]),
                             peak_allocated_bytes=1, peak_reserved_bytes=2, orders_sha256="0" * 64,
                             measurements=[dict(wall_seconds=1048576 / rate, loss=1, grad_norm_before_clip=1)],
                             measure_updates=1, completed_updates=1, warmup_updates=0,
                             optimizer_policy=dict(input_embedding_weight_decay=ref.embedding_weight_decay,
                                                   output_weight_decay=ref.embedding_weight_decay, weights_tied=True))
                    out = root / f"profiles/exp21_{s['name']}/summary.json"
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_text(json.dumps(v))
                result = review(c, profile_root=root / "profiles")
                self.assertEqual(result["status"], expected, result["problems"])
                self.assertEqual(result["target_status"], target)
            invalid = deepcopy(plan)
            invalid["budget"]["target_planning_days"] = 80
            with patch("training.final_review.load_plan", return_value=(invalid, None, None)):
                with self.assertRaisesRegex(ValueError, "hard deadline"):
                    review(c)


class Exp21RuntimeTests(unittest.TestCase):
    def setUp(self):
        try:
            import torch
            import mup
            import numpy
        except ImportError:
            self.skipTest("Torch, NumPy and mup required for CPU integration")
        torch.set_num_threads(1)

    def test_real_orders_fresh_initialization_and_exact_resume(self):
        from test_final_pretraining import fixture
        from test_pretraining import snapshot, assert_nested
        from training.data_budget import _allocate
        from training.final_data import prepare
        from training.final_io import run_final
        from training.long_document_audit import file_hash, write_json
        import numpy as np
        with TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()):
            root = Path(d); old = fixture(root)
            prepare(old); run_final(old, device="cpu", max_steps=1)
            old_hash = file_hash(Path(old.output_dir) / "state.json")
            plan, reference, _ = load_plan(old)
            plan = deepcopy(plan)
            plan["budget"].update(requested_tokens=3072, planned_tokens=3072, total_updates=12,
                                  target_planning_days=2, deadline_planning_days=4)
            for s, count in zip(plan["stages"], [7, 1, 1, 3]):
                s.update(updates=count, requested_tokens=count * 256, planned_tokens=count * 256,
                         long_channel_tokens=count * (256 if s["name"] == "base4k" else 192),
                         short_channel_tokens=0 if s["name"] == "base4k" else count * 64)
            groups = plan["data"]["groups"]
            weights = {g: v["source_4k_windows"] for g, v in groups.items()}
            base = _allocate(7 * 256 // 4, weights)
            short = _allocate(5 * 64 // 4, {g: w - base[g] for g, w in weights.items()})
            for g, v in groups.items():
                v.update(base4k_target_windows=base[g], base4k_target_tokens=base[g] * 4,
                         extension_short_target_windows=short[g], extension_short_target_tokens=short[g] * 4)
            reference = replace(reference, experiment_number=21, train_tokens=7 * 256)
            write_json(root / "exp21-plan.json", plan)
            write_json(root / "exp21-reference.json", reference.to_dict())
            c = replace(old, experiment_number=21, design_plan=str(root / "exp21-plan.json"),
                        reference_config=str(root / "exp21-reference.json"), prepared_root=str(root / "exp21-orders"),
                        output_dir=str(root / "exp21-run"))
            prepared = prepare(c)
            old_state = json.loads((Path(old.prepared_root) / "orders.json").read_text())
            self.assertEqual(prepared["evaluation"], old_state["evaluation"])
            run_final(c, device="cpu", max_steps=1)
            first = snapshot(c)
            self.assertEqual(first["step"], 1)
            self.assertTrue(all(int(v["step"]) == 1 for v in first["optimizer"]["state"].values()))
            with self.assertRaises(FileExistsError):
                run_final(c, device="cpu")
            with self.assertRaisesRegex(ValueError, "does not match"):
                run_final(replace(c, output_dir=old.output_dir), device="cpu", resume=True)
            run_final(c, device="cpu", resume=True)
            expected = snapshot(c)
            split = replace(c, output_dir=str(root / "exp21-split"))
            run_final(split, device="cpu", max_steps=8)
            run_final(split, device="cpu", resume=True)
            actual = snapshot(split)
            for key in ("model", "optimizer", "scheduler", "cursors", "torch_rng", "python_rng", "last_validation"):
                assert_nested(self, expected[key], actual[key])
            np.testing.assert_array_equal(expected["numpy_rng"][1], actual["numpy_rng"][1])
            self.assertEqual(actual["step"], 12)
            self.assertEqual(file_hash(Path(old.output_dir) / "state.json"), old_hash)


if __name__ == "__main__":
    unittest.main()
