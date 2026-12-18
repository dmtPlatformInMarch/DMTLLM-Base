"""Decoding distributions and inference precision without changing training."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

try:
    import torch
    import mup
except ImportError as error:
    raise unittest.SkipTest(f"generation tests require Torch and mup: {error}")

from training.generation import generate, load_generation_export, select_token, validate_sampling


class GenerationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.options = dict(sample=True, temperature=1.0, top_p=1.0, top_k=0,
                            repetition_penalty=1.0)

    def test_top_p_keeps_threshold_crossing_token_and_top_k_limits_support(self):
        scores = torch.tensor([[.6, .25, .15]]).log().repeat(1000, 1)
        history = torch.zeros((1000, 1), dtype=torch.long)
        for changes, expected in [({"top_p": .7}, {0, 1}), ({"top_p": .1}, {0}),
                                  ({"top_k": 1}, {0}), ({"top_k": 2}, {0, 1})]:
            with self.subTest(changes=changes):
                tokens = select_token(scores, history, **{**self.options, **changes},
                                      generator=torch.Generator().manual_seed(42))
                self.assertEqual(set(tokens.tolist()), expected)

    def test_repetition_penalty_handles_negative_logits_and_duplicate_history(self):
        logits = torch.tensor([[-2., 4., 3.]])
        history = torch.tensor([[0, 1, 1]])
        actual = select_token(logits, history, **{**self.options, "sample": False,
                                                "repetition_penalty": 2.0})
        self.assertEqual(actual.item(), 2)
        torch.testing.assert_close(logits, torch.tensor([[-2., 4., 3.]]))

    def test_seeded_generation_preserves_global_rng_and_honors_eos(self):
        model = torch.nn.Linear(1, 1)
        model.config = SimpleNamespace(vocab_size=3, max_seq_len=30)
        logits = torch.tensor([[.1, .2, .3]])
        with patch("training.generation.last_token_logits", return_value=logits):
            state = torch.get_rng_state().clone()
            a = generate(model, [0], max_new_tokens=15, eot_id=-1, sample=True, seed=42)
            b = generate(model, [0], max_new_tokens=15, eot_id=-1, sample=True, seed=42)
            self.assertEqual(a, b)
            torch.testing.assert_close(torch.get_rng_state(), state, atol=0, rtol=0)
            self.assertEqual(generate(model, [0], max_new_tokens=10, eot_id=2), [0, 2])
            with self.assertRaises(ValueError):
                generate(model, [3], max_new_tokens=1, eot_id=2)

    def test_invalid_sampling_settings(self):
        for change in [{"temperature": 0}, {"temperature": float("nan")}, {"top_p": 0},
                       {"top_p": 1.1}, {"top_k": -1}, {"repetition_penalty": float("inf")}]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                validate_sampling(**{k: v for k, v in {**self.options, **change}.items() if k != "sample"})

    def test_bf16_loader_halves_parameter_storage_and_preserves_rope_tying_and_mup(self):
        from test_final_pretraining import fixture
        from training.yarn_config import YarnConfig, load_plan
        from training.main_training import build_model
        from training.yarn_export import export_stage
        from model.yarn import set_stage_rope

        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = YarnConfig(**fixture(root).to_dict())
            plan, reference, family = load_plan(config)
            model = build_model(plan, reference, family, torch.device("cpu")).eval()
            stage = plan["stages"][-1]
            set_stage_rope(model, stage)
            tokenizer = json.loads((Path(config.dataset_root) / "manifest.json").read_text())["tokenizer"]
            destination = root / "export"
            export_stage(model, stage, 8, destination, family=family, reference=reference,
                         tokenizer=tokenizer, run_identity="fixture", precision="bf16")
            fp32, _ = load_generation_export(destination)
            bf16, _ = load_generation_export(destination, precision="bf16")
            self.assertTrue(all(p.dtype == torch.bfloat16 for p in bf16.parameters()))
            self.assertTrue(all(not p.requires_grad for p in bf16.parameters()))
            self.assertIs(bf16.token_embedding.weight, bf16.readout.weight)
            self.assertEqual(bf16.readout.width_mult(), fp32.readout.width_mult())
            self.assertEqual(sum(p.numel() * p.element_size() for p in fp32.parameters()),
                             2 * sum(p.numel() * p.element_size() for p in bf16.parameters()))
            for a, b in zip(fp32.layers, bf16.layers):
                self.assertEqual(b.attention.rope.inv_freq.dtype, torch.float32)
                torch.testing.assert_close(a.attention.rope.inv_freq, b.attention.rope.inv_freq, atol=0, rtol=0)
            from training.main_export import last_token_logits
            with torch.no_grad():
                tokens = torch.tensor([[4, 7]])
                self.assertTrue(torch.isfinite(last_token_logits(bf16, tokens)).all())


if __name__ == "__main__":
    unittest.main()
