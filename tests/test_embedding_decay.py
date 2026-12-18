"""Embedding overrides must preserve μP scaling and decay a shared weight once."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    import torch
    from hparam_search.mup_utils import build_mup_model, build_muadamw, write_base_shapes
except ImportError as error:
    raise unittest.SkipTest(f"embedding decay tests require Torch and mup: {error}")

from hparam_search.config import WidthFamily
from hparam_search.optimizer_policy import decay_summary, set_embedding_weight_decay


class EmbeddingDecayTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def family(self):
        return WidthFamily(vocab_size=128, n_layers=4, head_dim=32, max_seq_len=16,
                           local_window=4, base_width=96, delta_width=192,
                           proxy_widths=(96, 192), target_width=192)

    def optimizer(self, model):
        return build_muadamw(model, learning_rate=1e-3, weight_decay=0.1, betas=(0.9, 0.95), eps=1e-8)

    def group(self, optimizer, parameter):
        return next(g for g in optimizer.param_groups if any(p is parameter for p in g["params"]))

    def test_tied_override_preserves_lrs_and_every_parameter_exactly_once(self):
        with TemporaryDirectory() as directory:
            family = self.family()
            base = write_base_shapes(family, Path(directory) / "base.bsh")
            for width in (96, 192):
                model = build_mup_model(family.shape(width), base)
                optimizer = self.optimizer(model)
                original_lrs = {id(p): g["lr"] for g in optimizer.param_groups for p in g["params"]}
                set_embedding_weight_decay(optimizer, model, 0.0)
                all_parameters = [p for g in optimizer.param_groups for p in g["params"]]
                self.assertEqual(len(all_parameters), len({id(p) for p in all_parameters}))
                self.assertEqual({id(p) for p in all_parameters}, {id(p) for p in model.parameters()})
                for p in all_parameters:
                    group = self.group(optimizer, p)
                    self.assertEqual(group["lr"], original_lrs[id(p)])
                    expected = 0.0 if p is model.token_embedding.weight or p.ndim < 2 else 0.1
                    self.assertEqual(group["weight_decay"], expected)
                summary = decay_summary(optimizer, model)
                self.assertTrue(summary["weights_tied"])
                self.assertEqual(summary["input_embedding_weight_decay"], 0.0)
                self.assertEqual(summary["output_weight_decay"], 0.0)

    def test_zero_gradient_step_decays_hidden_weights_but_not_shared_embedding(self):
        with TemporaryDirectory() as directory:
            family = self.family()
            base = write_base_shapes(family, Path(directory) / "base.bsh")
            model = build_mup_model(family.shape(192), base)
            optimizer = self.optimizer(model)
            set_embedding_weight_decay(optimizer, model, 0.0)
            before = {id(p): p.detach().clone() for p in model.parameters()}
            for p in model.parameters():
                p.grad = torch.zeros_like(p)
            optimizer.step()
            for p in model.parameters():
                group = self.group(optimizer, p)
                expected = before[id(p)] * (1 - group["lr"] * group["weight_decay"])
                torch.testing.assert_close(p, expected, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, "before optimizer updates"):
                set_embedding_weight_decay(optimizer, model, 0.1)

    def test_untied_output_keeps_its_existing_decay(self):
        with TemporaryDirectory() as directory:
            family = replace(self.family(), readout_mode="untied")
            base = write_base_shapes(family, Path(directory) / "base.bsh")
            model = build_mup_model(family.shape(192), base)
            optimizer = self.optimizer(model)
            set_embedding_weight_decay(optimizer, model, 0.0)
            summary = decay_summary(optimizer, model)
            self.assertFalse(summary["weights_tied"])
            self.assertEqual(summary["input_embedding_weight_decay"], 0.0)
            self.assertEqual(summary["output_weight_decay"], 0.1)

    def test_invalid_decay_rejected_and_same_decay_keeps_group_order(self):
        with TemporaryDirectory() as directory:
            family = self.family()
            base = write_base_shapes(family, Path(directory) / "base.bsh")
            model = build_mup_model(family.shape(192), base)
            optimizer = self.optimizer(model)
            before = [(g["lr"], g["weight_decay"], [id(p) for p in g["params"]]) for g in optimizer.param_groups]
            for value in (-1, float("nan"), float("inf"), True, None):
                with self.subTest(value=value), self.assertRaises(ValueError):
                    set_embedding_weight_decay(optimizer, model, value)
            set_embedding_weight_decay(optimizer, model, 0.1)
            after = [(g["lr"], g["weight_decay"], [id(p) for p in g["params"]]) for g in optimizer.param_groups]
            self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
