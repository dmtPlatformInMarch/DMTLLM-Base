"""Exact final-recipe accumulation, data reuse, stage transitions and resume."""

import contextlib
from copy import deepcopy
from dataclasses import fields, replace
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import torch
    import numpy as np
    import mup
except ImportError as error:
    raise unittest.SkipTest(f"final training tests require Torch and mup: {error}")

from hparam_search.mup_utils import build_muadamw
from hparam_search.optimizer_policy import set_embedding_weight_decay
from model.position import set_position_scale
from training.config import TrainingConfig
from training.data_budget import _allocate
from training.final_config import FinalConfig, describe, expected_cursors, load_plan, microbatches
from training.final_data import data_config, load_data, prepare
from training.final_profile import profile
from training.final_training import run_final, train_update
from training.long_document_audit import write_json
from training.main_config import MainConfig
from training.main_training import build_model
from test_pretraining import fixture as old_fixture, snapshot, assert_nested


ROOT = Path(__file__).resolve().parents[1]


def fixture(root):
    old = old_fixture(root)
    source = json.loads(Path(old.design_plan).read_text())
    old_reference = TrainingConfig.from_json(Path(old.reference_config))
    reference = replace(old_reference, experiment_number=20, micro_batch_size=4, gradient_accumulation_steps=16,
                        train_tokens=512, warmup_tokens=256, embedding_weight_decay=0.0,
                        activation_checkpointing=False)
    reference_path = root / "final-reference.json"
    write_json(reference_path, reference.to_dict())
    plan = deepcopy(source)
    plan.update(format="dmt-final-pretraining-design")
    plan["model"]["activation_checkpointing"] = False
    plan["optimizer"].update(embedding_weight_decay=0.0, weight_decay_vectors=0.0)
    plan["budget"].update(tokens_per_update=256, requested_tokens=2048, planned_tokens=2048, total_updates=8,
                          planning_train_fraction_of_wall_time=0.8, deadline_planning_days=60)
    for index, stage in enumerate(plan["stages"]):
        stage.update(updates=2, requested_tokens=512, planned_tokens=512, activation_checkpointing=index == 3,
                     long_micro_batch_size=(4, 2, 1, 1)[index], short_micro_batch_size=4,
                     long_channel_tokens=512 if index == 0 else 384, short_channel_tokens=0 if index == 0 else 128,
                     cycles_per_update=(16, 4, 4, 2)[index], gradient_accumulation_steps=(16, 16, 16, 10)[index])
        stage["microbatch_pattern"] = [{"channel": "base4k" if index == 0 else f"long{stage['sequence_length']}",
                                        "batch_size": stage["long_micro_batch_size"], "repeat": 1 if index == 0 else 3}]
        if index:
            stage["microbatch_pattern"].append({"channel": "short4k", "batch_size": 4, "repeat": 2 if index == 3 else 1})
        stage.pop("microbatch_contexts_per_update")
    weights = {g: v["source_4k_windows"] for g, v in plan["data"]["groups"].items()}
    base = _allocate(128, weights)
    short = _allocate(96, {g: w - base[g] for g, w in weights.items()})
    for g, row in plan["data"]["groups"].items():
        row.update(base4k_target_windows=base[g], base4k_target_tokens=base[g] * 4,
                   extension_short_target_windows=short[g], extension_short_target_tokens=short[g] * 4)
    path = root / "final-plan.json"
    write_json(path, plan)
    values = {field.name: getattr(old, field.name) for field in fields(MainConfig)}
    values.update(experiment_number=20, design_plan=str(path), reference_config=str(reference_path),
                  data_reference_config=old.reference_config, prepared_root=str(root / "final-orders"),
                  output_dir=str(root / "final-run"))
    return FinalConfig(**values)


class FinalPretrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()

    def tearDown(self):
        self.output.__exit__(None, None, None)

    def test_real_recipe_and_invalid_token_mixture(self):
        config = FinalConfig.from_json(ROOT / "configs/exp20_pretraining_100b.json")
        d = describe(config)
        self.assertEqual(d["budget"]["planned_tokens"], 99999547392)
        self.assertEqual(d["budget"]["tokens_per_update"], 1048576)
        self.assertEqual(d["budget"]["total_updates"], 95367)
        self.assertEqual([s["activation_checkpointing"] for s in d["stages"]], [False, False, False, True])
        self.assertEqual(d["optimizer"]["embedding_weight_decay"], 0)
        self.assertEqual(d["config"]["checkpoint_interval"], 256)
        self.assertEqual(d["config"]["keep_checkpoints"], 5)
        self.assertEqual(d["config"]["eval_interval"], 256)
        self.assertEqual(d["config"]["group_eval_interval"], 1024)
        reduced = describe(replace(config, data_percent="20"))
        self.assertLess(reduced["budget"]["planned_tokens"], d["budget"]["planned_tokens"])
        self.assertLess(reduced["budget"]["planned_tokens"], d["budget"]["planned_tokens"])
        with TemporaryDirectory() as directory:
            c = fixture(Path(directory))
            plan = json.loads(Path(c.design_plan).read_text())
            plan["stages"][-1]["microbatch_pattern"][-1]["repeat"] = 1
            write_json(Path(c.design_plan), plan)
            with self.assertRaisesRegex(ValueError, "target count"):
                load_plan(c)

    def test_real_orders_stage_boundaries_export_and_exact_resume(self):
        with TemporaryDirectory() as directory:
            c = fixture(Path(directory))
            prepared = prepare(c)
            self.assertEqual(prepare(c, resume=True), prepared)
            plan, _, _ = load_plan(c)
            data = load_data(c)
            self.assertEqual({k: len(data.orders[k]) for k in data.cursors()}, expected_cursors(plan, 8))
            run_final(c, device="cpu")
            expected = snapshot(c)
            policy = json.loads((Path(c.output_dir) / "state.json").read_text())["optimizer_policy"]
            self.assertEqual(policy["input_embedding_weight_decay"], 0)
            self.assertEqual(policy["output_weight_decay"], 0)
            for stage in plan["stages"]:
                self.assertTrue((Path(c.output_dir) / "exports" / stage["name"] / "export.json").exists())
            split = replace(c, output_dir=str(Path(directory) / "resumed"))
            run_final(split, device="cpu", max_steps=3)
            run_final(split, device="cpu", resume=True, max_steps=6)
            run_final(split, device="cpu", resume=True)
            actual = snapshot(split)
            for key in ("model", "optimizer", "scheduler", "cursors", "torch_rng", "python_rng", "last_validation"):
                assert_nested(self, expected[key], actual[key])
            self.assertEqual(expected["numpy_rng"][0], actual["numpy_rng"][0])
            np.testing.assert_array_equal(expected["numpy_rng"][1], actual["numpy_rng"][1])
            self.assertEqual(expected["numpy_rng"][2:], actual["numpy_rng"][2:])
            self.assertEqual(actual["tokens_seen"], 2048)
            self.assertEqual(actual["cursors"], expected_cursors(plan, 8))
            self.assertEqual(actual["format"], "dmt-final-checkpoint")
            with self.assertRaises(ValueError):
                run_final(replace(split, seed=44), device="cpu", resume=True)

    def test_checkpoint_cadence_change_preserves_exact_legacy_resume(self):
        from training.final_io import run_final as run_with_policy
        from training.checkpoint import save_checkpoint
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original = replace(fixture(root), checkpoint_interval=1)
            prepare(original)
            run_final(original, device="cpu")
            expected = snapshot(original)
            split = replace(original, output_dir=str(root / "cadence-change"))
            run_final(split, device="cpu", max_steps=1)
            changed = replace(split, checkpoint_interval=3, keep_checkpoints=5)
            with patch("training.final_training.save_checkpoint", wraps=save_checkpoint) as save:
                run_with_policy(changed, device="cpu", resume=True)
            self.assertEqual([call.args[1]["step"] for call in save.call_args_list], [2, 3, 4, 6, 8])
            actual = snapshot(changed)
            for key in ("model", "optimizer", "scheduler", "cursors", "python_rng", "torch_rng", "last_validation"):
                assert_nested(self, expected[key], actual[key])
            np.testing.assert_array_equal(expected["numpy_rng"][1], actual["numpy_rng"][1])
            self.assertEqual(actual["run_spec"]["config"]["checkpoint_interval"], 1)
            policy = json.loads((Path(changed.output_dir) / "checkpoint-policy.json").read_text())
            self.assertEqual(policy["checkpoint_interval"], 3)
            self.assertEqual(policy["identity_checkpoint_interval"], 1)
            self.assertEqual(policy["keep_checkpoints"], 5)
            self.assertEqual(policy["identity_keep_checkpoints"], original.keep_checkpoints)
            self.assertEqual(actual["run_spec"]["config"]["keep_checkpoints"], original.keep_checkpoints)
            self.assertEqual(sorted(p.name for p in (Path(changed.output_dir) / "checkpoints").glob("*.pt")),
                             ["step-000000002.pt", "step-000000003.pt", "step-000000004.pt",
                              "step-000000006.pt", "step-000000008.pt"])
            # Only save cadence and retention can change. Validation and seeds
            # remain subject to the frozen trainer's exact identity checks.
            for key, value in (("eval_interval", changed.eval_interval + 1),
                               ("seed", changed.seed + 1)):
                with self.subTest(setting=key), self.assertRaises(ValueError):
                    run_with_policy(replace(changed, **{key: value}), device="cpu", resume=True)

    def test_checkpoint_policy_cli_interval_and_review_config_match(self):
        from training.final_io import same_training_config
        from training.final_main import main
        with TemporaryDirectory() as directory:
            config = fixture(Path(directory))
            path = Path(directory) / "config.json"
            write_json(path, config.to_dict())
            with patch("training.final_io.run_final", return_value={"status": "stopped"}) as run:
                main(["--config", str(path), "train", "--device", "cpu", "--checkpoint-interval", "7",
                      "--keep-checkpoints", "5"])
            selected = run.call_args.args[0]
            self.assertEqual(selected.checkpoint_interval, 7)
            self.assertEqual(selected.keep_checkpoints, 5)
            self.assertEqual(selected.eval_interval, config.eval_interval)
            self.assertTrue(same_training_config(config.to_dict(), replace(config, checkpoint_interval=7).to_dict()))
            self.assertTrue(same_training_config(config.to_dict(), replace(config, keep_checkpoints=5).to_dict()))
            for key, value in (("eval_interval", config.eval_interval + 1), ("checkpoint_interval", 0),
                               ("keep_checkpoints", 0)):
                other = {**config.to_dict(), key: value}
                self.assertFalse(same_training_config(config.to_dict(), other))
            with self.assertRaisesRegex(ValueError, "checkpoint_interval"):
                main(["--config", str(path), "train", "--checkpoint-interval", "0"])
            with self.assertRaisesRegex(ValueError, "keep_checkpoints"):
                main(["--config", str(path), "train", "--keep-checkpoints", "0"])

    def test_unequal_microbatches_match_independent_long_short_token_average(self):
        with TemporaryDirectory() as directory:
            c = fixture(Path(directory))
            model_path = Path(TrainingConfig.from_json(Path(c.reference_config)).model_config)
            value = json.loads(model_path.read_text())
            value["family"]["dropout"] = 0
            write_json(model_path, value)
            plan = json.loads(Path(c.design_plan).read_text())
            plan["model"]["family"]["dropout"] = 0
            write_json(Path(c.design_plan), plan)
            prepare(c)
            plan, reference, family = load_plan(c)
            device = torch.device("cpu")
            actual = build_model(plan, reference, family, device)
            expected = build_model(plan, reference, family, device, restored=actual.state_dict())
            def optimizer(model):
                opt = build_muadamw(model, learning_rate=reference.learning_rate, weight_decay=reference.weight_decay,
                                    betas=(reference.beta1, reference.beta2), eps=reference.eps)
                set_embedding_weight_decay(opt, model, 0.0)
                return opt
            actual_opt = optimizer(actual)
            data = load_data(c)
            cursors = data.cursors()
            stage = plan["stages"][-1]
            set_position_scale(expected, stage["rope"]["position_scale"])
            # Six long windows and sixteen short windows: 192 + 64 targets.
            long_x, long_y = data.batch("long32", 0, 6, device)
            short_x, short_y = data.batch("short4k", 0, 16, device)
            gold = 0.75 * expected(long_x, long_y)["loss"] + 0.25 * expected(short_x, short_y)["loss"]
            gold.backward()
            gold_norm = torch.nn.utils.clip_grad_norm_(expected.parameters(), 1.0)
            scales = [g["lr"] / reference.learning_rate for g in actual_opt.param_groups]
            pending, loss, norm = train_update(actual, actual_opt, data, cursors, plan, 3, reference, device,
                                              base_lr=reference.learning_rate, lr_scales=scales)
            self.assertAlmostEqual(loss, float(gold.detach()), places=5)
            self.assertAlmostEqual(norm, float(gold_norm), places=5)
            for (name, p), (_, q) in zip(actual.named_parameters(), expected.named_parameters()):
                torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-4, msg=name)
            self.assertEqual(pending["long32"], 6)
            self.assertEqual(pending["short4k"], 16)
            self.assertEqual(cursors, data.cursors())

    def test_cpu_profile_oom_receipt_and_disabled_budget(self):
        with TemporaryDirectory() as directory:
            c = fixture(Path(directory))
            prepare(c)
            result = profile(c, stage_name="extend32k", device="cpu", warmup_updates=1, measure_updates=1,
                             output=Path(directory) / "profile")
            self.assertEqual(result["status"], "MEASURED")
            self.assertEqual(result["completed_updates"], 2)
            self.assertTrue(result["activation_checkpointing"])
            self.assertEqual(result["optimizer_policy"]["input_embedding_weight_decay"], 0)
            failed = Path(directory) / "failed"
            with patch("training.final_profile.build_model", side_effect=torch.OutOfMemoryError("fixture OOM")):
                with self.assertRaises(torch.OutOfMemoryError):
                    profile(c, stage_name="base4k", device="cpu", output=failed,
                            warmup_updates=1, measure_updates=1)
            receipt = json.loads((failed / "summary.json").read_text())
            self.assertEqual(receipt["status"], "OOM")
            self.assertEqual(receipt["phase"], "model_initialization")
            disabled = replace(c, data_percent="0")
            self.assertEqual(run_final(disabled)["status"], "disabled")

    def test_model_check_receipt_and_review_reject_changed_profile(self):
        from training.final_main import main
        from training.final_review import review
        with TemporaryDirectory() as directory:
            root = Path(directory)
            c = fixture(root)
            prepare(c)
            master = root / "master.json"
            write_json(master, c.to_dict())
            self.assertEqual(main(["--config", str(master), "check-model", "--device", "cpu"]), 0)
            check_path = Path(c.prepared_root) / "check-model.json"
            check = json.loads(check_path.read_text())
            self.assertEqual(check["result"], "PASS")
            plan, _, _ = load_plan(c)
            profile_root = root / "profiles"
            for stage in plan["stages"]:
                profile(c, stage_name=stage["name"], device="cpu", warmup_updates=1, measure_updates=1,
                        output=profile_root / f"exp20_{stage['name']}")
            self.assertEqual(review(c, profile_root=profile_root)["status"], "INCOMPLETE")
            # Controlled receipts exercise the B200 identity/timeline review;
            # these are fixtures, never claimed as GPU measurements.
            check["device"] = "cuda:0"
            write_json(check_path, check)
            for path in profile_root.glob("*/summary.json"):
                value = json.loads(path.read_text())
                value["runtime"].update(device="cuda:0", gpu_name="NVIDIA B200", total_memory_bytes=180000000000)
                value.update(peak_allocated_bytes=1000000, peak_reserved_bytes=2000000)
                write_json(path, value)
            self.assertEqual(review(c, profile_root=profile_root)["status"], "PASS")
            self.assertEqual(review(replace(c, checkpoint_interval=c.checkpoint_interval + 1, keep_checkpoints=5),
                                    profile_root=profile_root)["status"], "PASS")
            path = profile_root / "exp20_extend32k" / "summary.json"
            value = json.loads(path.read_text())
            value["microbatch_schedule"][0][1] += 1
            write_json(path, value)
            result = review(c, profile_root=profile_root)
            self.assertEqual(result["status"], "INCOMPLETE")
            self.assertTrue(any("identity" in p for p in result["problems"]))


if __name__ == "__main__":
    unittest.main()
