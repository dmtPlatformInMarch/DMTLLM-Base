"""The new proxy stage uses real accumulation, equal budgets and exact resume."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from hparam_search.proxy_tuning import ProxyTuningConfig, describe, run, summarize, trials


ROOT = Path(__file__).resolve().parents[1]


class ProxyTuningConfigTests(unittest.TestCase):
    def test_real_configuration_and_torch_free_description(self):
        config = ProxyTuningConfig.from_json(ROOT / "configs/exp18_proxy_1m_lr.json")
        d = describe(config)
        self.assertEqual(d["tokens_per_update"], 1048576)
        self.assertEqual(d["tokens_per_candidate"], 1073741824)
        self.assertEqual(d["updates_per_candidate"], 1024)
        self.assertEqual(d["warmup_updates"], 16)
        self.assertEqual(d["total_training_tokens"], 5368709120)
        self.assertEqual(d["total_candidates"], 5)
        self.assertEqual(config.training.width, 384)
        self.assertEqual(config.training.embedding_weight_decay, 0.0)
        self.assertEqual(d["weight_decay_policy"], {
            "input_embedding": 0.0, "output_weight": 0.0, "hidden_matrices": 0.1, "norm_and_sink": 0.0,
        })
        self.assertEqual(config.training.micro_batch_size * config.training.gradient_accumulation_steps, 256)
        self.assertEqual({t.validation_seed for _, t in trials(config)}, {10042})
        child = subprocess.run([sys.executable, "-S", "-m", "hparam_search.proxy_tuning", "describe"],
                               cwd=ROOT, text=True, capture_output=True, check=True)
        self.assertEqual(json.loads(child.stdout)["tokens_per_update"], 1048576)

    def test_invalid_grids_budgets_widths_and_output_are_rejected(self):
        config = ProxyTuningConfig.from_json(ROOT / "configs/exp18_proxy_1m_lr.json")
        for values in ((0.0,), (float("nan"),), (True,), (6e-4, 6e-4), ()):
            with self.subTest(rates=values), self.assertRaises(ValueError):
                replace(config, learning_rates=values)
        for values in ((True,), (42, 42), ()):
            with self.subTest(seeds=values), self.assertRaises(ValueError):
                replace(config, seeds=values)
        for changes in ({"train_tokens": 1073741825}, {"width": 3072},
                        {"output_dir": config.training.dataset_root}, {"log_interval": 2}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(config, training=replace(config.training, **changes))


try:
    import torch
    from test_training_resume import fixture, load_final
    RUNTIME = True
except ImportError:
    RUNTIME = False


@unittest.skipUnless(RUNTIME, "real proxy trials require Torch, NumPy and mup")
class ProxyTuningRuntimeTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.environment = patch.dict(os.environ, {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"})
        self.environment.start()
        self.addCleanup(self.environment.stop)

    def config(self, root):
        t = replace(fixture(root), experiment_number=18, output_dir=str(root / "proxy"), width=96,
                    train_tokens=64, warmup_tokens=16, log_interval=1, keep_checkpoints=1,
                    embedding_weight_decay=0.0)
        return ProxyTuningConfig(18, (6e-4, 1e-3), (42,), t)

    def test_isolated_trials_equal_budget_fixed_validation_and_completion_reuse(self):
        with TemporaryDirectory() as directory:
            c = self.config(Path(directory))
            result, code = run(c, device="cpu", resume=True)
            self.assertEqual(code, 0)
            self.assertEqual(result["status"], "complete")
            self.assertEqual({r["tokens_seen"] for r in result["candidates"]}, {64})
            self.assertEqual(len(result["ranking_by_final_validation"]), 2)
            expected = sorted(result["candidates"], key=lambda r: r["final_validation_loss"])[0]["learning_rate"]
            self.assertEqual(result["provisional_best"]["learning_rate"], expected)
            self.assertIsNone(result["provisional_best"]["sample_standard_deviation"])
            for row in result["candidates"]:
                self.assertEqual(row["optimizer_policy"]["input_embedding_weight_decay"], 0.0)
                self.assertEqual(row["optimizer_policy"]["output_weight_decay"], 0.0)
                self.assertTrue(row["optimizer_policy"]["weights_tied"])
                self.assertEqual(row["step"], 4)
                self.assertEqual([r["step"] for r in row["validation_history"]], [2, 4])
                self.assertEqual({r["tokens"] for r in row["validation_history"]}, {16})
                self.assertEqual(set(row["group_validation"]), {"en", "ko"})
            with patch("hparam_search.proxy_tuning.subprocess.Popen") as launch:
                again, code = run(c, device="cpu", resume=True)
                launch.assert_not_called()
                self.assertEqual(again, result)
            # Saved-result analysis must work without Torch or the corpus.
            master = Path(directory) / "proxy.json"
            master.write_text(json.dumps(c.to_dict()))
            Path(c.training.dataset_root).rename(Path(directory) / "packed-away")
            child = subprocess.run([sys.executable, "-S", "-m", "hparam_search.proxy_tuning", "--config",
                                    str(master), "summarize"], cwd=ROOT, capture_output=True, text=True, check=True)
            self.assertEqual(json.loads(child.stdout)["status"], "complete")

    def test_stopped_trial_has_no_winner_and_resume_preserves_weights_and_adam(self):
        with TemporaryDirectory() as directory:
            c = self.config(Path(directory))
            result, _ = run(c, device="cpu", resume=True, learning_rates=[6e-4], max_steps=2)
            self.assertEqual(result["status"], "incomplete")
            self.assertIsNone(result["provisional_best"])
            self.assertEqual(result["ranking_by_final_validation"], [])
            result, _ = run(c, device="cpu", resume=True)
            split = load_final(next(t for _, t in trials(c)))
            continuous = replace(c, training=replace(c.training, output_dir=str(Path(directory) / "continuous")))
            run(continuous, device="cpu", resume=True, learning_rates=[6e-4])
            full = load_final(next(t for _, t in trials(continuous)))
            for name, value in full["model"].items():
                torch.testing.assert_close(split["model"][name], value, rtol=0, atol=0)
            for key, state in full["optimizer"]["state"].items():
                for name, value in state.items():
                    torch.testing.assert_close(split["optimizer"]["state"][key][name], value, rtol=0, atol=0)
            self.assertEqual(split["sampler_rng"], full["sampler_rng"])
            self.assertEqual(split["scheduler"], full["scheduler"])
            self.assertTrue(torch.equal(split["torch_rng"], full["torch_rng"]))
            self.assertEqual(result["status"], "complete")
            with self.assertRaisesRegex(ValueError, "changed"):
                run(replace(c, learning_rates=(6e-4, 8e-4)), device="cpu", resume=True)
            with self.assertRaisesRegex(ValueError, "changed"):
                run(replace(c, training=replace(c.training, embedding_weight_decay=0.1)), device="cpu", resume=True)

    def test_partial_attempt_without_checkpoint_is_preserved_and_restarted(self):
        with TemporaryDirectory() as directory:
            c = self.config(Path(directory))
            def fail_before_training(command):
                class Failed:
                    def wait(self): return 1
                    def poll(self): return 1
                return Failed()
            with patch("hparam_search.proxy_tuning.subprocess.Popen", side_effect=fail_before_training):
                result, code = run(c, device="cpu", resume=True)
            self.assertEqual(code, 1)
            self.assertEqual(result["candidates"][0]["status"], "failed")
            self.assertIsNone(result["provisional_best"])
            result, code = run(c, device="cpu", resume=True)
            self.assertEqual(code, 0)
            self.assertEqual(result["status"], "complete")
            name = next(trials(c))[0]
            self.assertTrue((Path(c.training.output_dir) / f"{name}.uncommitted-001/worker.json").is_file())

    def test_incompatible_or_missing_result_history_cannot_produce_a_winner(self):
        with TemporaryDirectory() as directory:
            c = self.config(Path(directory))
            run(c, device="cpu", resume=True)
            t = next(trials(c))[1]
            metric = Path(t.output_dir) / "metrics.jsonl"
            lines = metric.read_text().splitlines()
            metric.write_text("\n".join(line for line in lines if '"step": 4,' not in line) + "\n")
            result = summarize(c)
            self.assertEqual(result["status"], "incomplete")
            self.assertTrue(result["problems"])
            self.assertIsNone(result["provisional_best"])

    def test_multiple_seeds_are_ranked_by_mean_not_the_luckiest_trial(self):
        with TemporaryDirectory() as directory:
            c = replace(self.config(Path(directory)), seeds=(42, 43))
            run(c, device="cpu", resume=True)
            for _, t in trials(c):
                # Controlled observations distinguish a lucky seed (1, 9)
                # from a consistently better LR (4, 4).
                loss = (1.0 if t.seed == 42 else 9.0) if t.learning_rate == 6e-4 else 4.0
                state_path = Path(t.output_dir) / "state.json"
                state = json.loads(state_path.read_text())
                state["last_validation"]["loss"] = loss
                state_path.write_text(json.dumps(state))
                metric = Path(t.output_dir) / "metrics.jsonl"
                rows = [json.loads(line) for line in metric.read_text().splitlines()]
                for r in rows:
                    if r["event"] == "validation" and r["step"] == t.total_steps:
                        r["loss"] = loss
                metric.write_text("".join(json.dumps(r) + "\n" for r in rows))
            result = summarize(c)
            self.assertEqual(result["provisional_best"]["learning_rate"], 1e-3)
            self.assertEqual(result["provisional_best"]["mean_final_validation_loss"], 4.0)
            self.assertEqual(result["provisional_best"]["sample_standard_deviation"], 0.0)
            self.assertEqual(result["ranking_by_final_validation"][1]["mean_final_validation_loss"], 5.0)


if __name__ == "__main__":
    unittest.main()
