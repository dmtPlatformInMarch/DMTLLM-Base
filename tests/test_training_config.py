"""Pilot token budgets, schedule units and invalid options."""

import unittest
from dataclasses import replace
from pathlib import Path

from training.config import TrainingConfig, schedule_multiplier


class TrainingConfigTests(unittest.TestCase):
    def test_b200_pilot_budget_and_rounding(self):
        config = TrainingConfig.from_json(Path("configs/exp12_b200_pilot.json"))
        self.assertEqual(config.tokens_per_update, 131072)
        self.assertEqual(config.total_steps, 7630)
        self.assertEqual(config.total_steps * config.tokens_per_update, 1000079360)
        self.assertEqual(config.warmup_steps, 128)
        self.assertEqual(config.sequence_length, 4096)
        self.assertEqual(config.attention_backend, "flex")

    def test_microbatch_tuning_preserves_effective_batch(self):
        config = TrainingConfig()
        alternate = replace(config, micro_batch_size=2, gradient_accumulation_steps=16)
        self.assertEqual(alternate.tokens_per_update, config.tokens_per_update)
        self.assertEqual(alternate.total_steps, config.total_steps)

    def test_lse_pilot_preserves_baseline_training_schedule(self):
        baseline = TrainingConfig.from_json(Path("configs/exp12_b200_pilot.json"))
        config = TrainingConfig.from_json(Path("configs/exp13_b200_lse_pilot.json"))
        self.assertEqual(config.experiment_number, 13)
        self.assertEqual(config.attention_backend, "flex-lse")
        self.assertNotEqual(config.output_dir, baseline.output_dir)
        differences = {key for key, value in baseline.to_dict().items() if value != config.to_dict()[key]}
        self.assertEqual(differences, {
            "experiment_number", "attention_backend", "output_dir", "log_interval", "checkpoint_interval",
        })
        self.assertEqual(config.warmup_steps, 128)
        self.assertEqual(config.total_steps, 7630)
        self.assertEqual(200 * config.tokens_per_update, 26_214_400)

    def test_invalid_config_rejected(self):
        for values in (
            {"micro_batch_size": 0}, {"gradient_accumulation_steps": 0},
            {"warmup_tokens": 1000000000}, {"learning_rate": float("nan")},
            {"max_grad_norm": 0}, {"attention_backend": "sdpa"},
            {"precision": "fp16"}, {"groups": ("en", "en")},
            {"embedding_weight_decay": -0.1}, {"embedding_weight_decay": float("nan")},
            {"embedding_weight_decay": float("inf")}, {"embedding_weight_decay": True},
        ):
            with self.subTest(values=values), self.assertRaises(ValueError):
                replace(TrainingConfig(), **values)

    def test_embedding_decay_is_explicit_and_legacy_serialization_is_preserved(self):
        legacy = TrainingConfig()
        self.assertIsNone(legacy.embedding_weight_decay)
        self.assertNotIn("embedding_weight_decay", legacy.to_dict())
        self.assertEqual(replace(legacy, embedding_weight_decay=0.0).to_dict()["embedding_weight_decay"], 0.0)
        self.assertEqual(replace(legacy, embedding_weight_decay=0.03).embedding_weight_decay, 0.03)

    def test_warmup_and_decay_are_in_optimizer_updates(self):
        function = lambda step: schedule_multiplier(step, warmup_steps=128, total_steps=7630, minimum=0.1)
        self.assertEqual(function(0), 1 / 128)
        self.assertEqual(function(127), 1)
        self.assertEqual(function(128), 1)
        self.assertAlmostEqual(function(7630), 0.1)
        self.assertGreater(function(1000), function(6000))


if __name__ == "__main__":
    unittest.main()
