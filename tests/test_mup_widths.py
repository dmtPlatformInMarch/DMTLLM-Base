from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from hparam_search.config import (
    TIED_READOUT_IMPLEMENTATION,
    ModelShape,
    WidthFamily,
)


class WidthFamilyTest(unittest.TestCase):
    def test_target_matches_training_plan(self) -> None:
        target = WidthFamily().shape(3_072)
        self.assertEqual(target.n_layers, 28)
        self.assertEqual(target.n_heads, 24)
        self.assertEqual(target.n_kv_heads, 8)
        self.assertEqual(target.head_dim, 128)
        self.assertEqual(target.d_ff, 8_192)
        self.assertEqual(target.vocab_size, 128_128)
        self.assertEqual(target.local_window, 2_048)
        self.assertEqual(target.estimated_parameters, 3_212_357_280)

    def test_width_axes_scale_together(self) -> None:
        family = WidthFamily()
        base = family.shape(family.base_width)
        delta = family.shape(family.delta_width)
        self.assertEqual(delta.d_model, base.d_model * 2)
        self.assertEqual(delta.n_heads, base.n_heads * 2)
        self.assertEqual(delta.n_kv_heads, base.n_kv_heads * 2)
        self.assertEqual(delta.d_ff, base.d_ff * 2)
        self.assertEqual(delta.n_layers, base.n_layers)
        self.assertEqual(delta.head_dim, base.head_dim)

    def test_invalid_gqa_width_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            WidthFamily().shape(512)

    def test_readout_configuration_is_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "readout_mode"):
            WidthFamily(readout_mode="invalid")
        with self.assertRaisesRegex(ValueError, "requires untied"):
            WidthFamily(readout_mode="tied", readout_zero_init=True)
        with self.assertRaisesRegex(ValueError, "tied_readout_implementation"):
            WidthFamily(tied_readout_implementation="legacy-mushared")

    def test_tied_readout_implementation_is_serialized(self) -> None:
        family = WidthFamily()
        self.assertEqual(
            family.to_dict()["tied_readout_implementation"],
            TIED_READOUT_IMPLEMENTATION,
        )
        self.assertEqual(
            family.shape(family.base_width).to_dict()[
                "tied_readout_implementation"
            ],
            TIED_READOUT_IMPLEMENTATION,
        )

    def test_untied_readout_is_included_in_parameter_estimate(self) -> None:
        tied = WidthFamily().shape(3_072)
        untied = WidthFamily(readout_mode="untied").shape(3_072)
        self.assertEqual(
            untied.estimated_parameters - tied.estimated_parameters,
            tied.vocab_size * tied.d_model,
        )

    def test_cli_readout_overrides_config(self) -> None:
        from hparam_search.cli import _config_with_readout_overrides, build_parser

        config_path = Path(__file__).parents[1] / "configs" / "exp01_mup_width_search.json"
        args = build_parser().parse_args(
            [
                "--config",
                str(config_path),
                "describe",
                "--readout-mode",
                "untied",
                "--readout-zero-init",
            ]
        )
        config = _config_with_readout_overrides(args.config, args)
        self.assertEqual(config.family.readout_mode, "untied")
        self.assertTrue(config.family.readout_zero_init)

    def test_cli_rejects_zero_initialized_tied_readout(self) -> None:
        from hparam_search.cli import _config_with_readout_overrides, build_parser

        config_path = Path(__file__).parents[1] / "configs" / "exp01_mup_width_search.json"
        args = build_parser().parse_args(
            [
                "--config",
                str(config_path),
                "describe",
                "--readout-mode",
                "tied",
                "--readout-zero-init",
            ]
        )
        with self.assertRaisesRegex(ValueError, "requires untied"):
            _config_with_readout_overrides(args.config, args)

    def test_coord_cli_accepts_optimizer_and_output_scalars(self) -> None:
        from hparam_search.cli import build_parser

        args = build_parser().parse_args(
            [
                "coord-check",
                "--learning-rate",
                "0.003",
                "--weight-decay",
                "0.1",
                "--beta1",
                "0.9",
                "--beta2",
                "0.95",
                "--eps",
                "1e-8",
                "--output-mult",
                "0.1",
            ]
        )
        self.assertEqual(args.learning_rate, 0.003)
        self.assertEqual(args.weight_decay, 0.1)
        self.assertEqual((args.beta1, args.beta2), (0.9, 0.95))
        self.assertEqual(args.eps, 1e-8)
        self.assertEqual(args.output_mult, 0.1)


class ReferenceModelTest(unittest.TestCase):
    @staticmethod
    def _dependencies():
        try:
            import torch
            import mup  # noqa: F401
        except ImportError as error:
            raise unittest.SkipTest(
                "torch and mup are required for the reference-model test"
            ) from error
        return torch

    @staticmethod
    def _small_family() -> WidthFamily:
        return WidthFamily(
            vocab_size=128,
            n_layers=4,
            head_dim=32,
            query_heads_per_kv_head=3,
            ffn_numerator=8,
            ffn_denominator=3,
            max_seq_len=16,
            local_window=8,
            pattern=("local", "local", "local", "global"),
            base_width=96,
            delta_width=192,
            proxy_widths=(96, 192, 384),
            target_width=384,
        )

    def test_small_forward_and_tied_readout(self) -> None:
        torch = self._dependencies()

        from hparam_search.mup_utils import build_standard_model

        config = ModelShape(
            vocab_size=128,
            n_layers=4,
            d_model=96,
            head_dim=32,
            n_heads=3,
            n_kv_heads=1,
            d_ff=256,
            max_seq_len=16,
            local_window=8,
            rope_theta=10_000.0,
            rms_norm_eps=1e-5,
            dropout=0.0,
            attention_pattern=("local", "local", "local", "global"),
        )
        model = build_standard_model(config)
        input_ids = torch.randint(0, config.vocab_size, (2, 8))
        output = model(input_ids, input_ids)
        self.assertEqual(tuple(output["logits"].shape), (2, 8, config.vocab_size))
        self.assertEqual(output["loss"].ndim, 0)
        self.assertIs(model.readout.weight, model.token_embedding.weight)

    def test_tied_readout_scales_only_the_output_path(self) -> None:
        torch = self._dependencies()
        from mup import set_base_shapes

        from hparam_search.model import MuPDecoderLM
        from hparam_search.mup_utils import write_base_shapes

        family = self._small_family()
        with TemporaryDirectory() as directory:
            base_shapes = write_base_shapes(family, Path(directory) / "base.bsh")
            torch.manual_seed(1234)
            model = MuPDecoderLM(family.shape(384, output_mult=2.0))
            embedding_before_shapes = model.token_embedding.weight.detach().clone()
            set_base_shapes(model, str(base_shapes))

        self.assertTrue(
            torch.equal(model.token_embedding.weight, embedding_before_shapes),
            "set_base_shapes must not rescale the shared input embedding",
        )
        self.assertEqual(model.readout.width_mult(), 4.0)
        self.assertIs(model.readout.weight, model.token_embedding.weight)

        captured: dict[str, object] = {}

        def save_final_norm(_module, _inputs, output):
            captured["hidden"] = output.detach()

        handle = model.final_norm.register_forward_hook(save_final_norm)
        inputs = torch.randint(0, family.vocab_size, (2, 8))
        logits = model(inputs)["logits"]
        handle.remove()

        expected = torch.nn.functional.linear(
            captured["hidden"] * (2.0 / 4.0),
            model.token_embedding.weight,
        )
        torch.testing.assert_close(logits, expected)

    def test_untied_readout_can_be_zero_initialized(self) -> None:
        torch = self._dependencies()

        from hparam_search.mup_utils import build_standard_model

        config = self._small_family().shape(96)
        config = replace(
            config,
            readout_mode="untied",
            readout_zero_init=True,
        )
        model = build_standard_model(config)
        self.assertIsNot(model.readout.weight, model.token_embedding.weight)
        self.assertEqual(torch.count_nonzero(model.readout.weight).item(), 0)

        input_ids = torch.randint(0, config.vocab_size, (2, 8))
        logits = model(input_ids)["logits"]
        self.assertEqual(torch.count_nonzero(logits).item(), 0)

    def test_untied_base_shapes_include_a_separate_readout(self) -> None:
        self._dependencies()

        from hparam_search.mup_utils import write_base_shapes

        family = replace(
            self._small_family(),
            readout_mode="untied",
            readout_zero_init=True,
        )
        with TemporaryDirectory() as directory:
            path = write_base_shapes(family, Path(directory) / "untied.bsh")
            contents = path.read_text(encoding="utf-8")
        self.assertIn("token_embedding.weight:", contents)
        self.assertIn("readout.weight:", contents)

    def test_mup_shapes_and_adamw_groups(self) -> None:
        torch = self._dependencies()

        from hparam_search.mup_utils import (
            build_muadamw,
            build_mup_model,
            write_base_shapes,
        )

        family = self._small_family()
        with TemporaryDirectory() as directory:
            base_shapes = write_base_shapes(family, Path(directory) / "base.bsh")
            model = build_mup_model(family.shape(384), base_shapes)
            self.assertTrue(
                all(hasattr(parameter, "infshape") for parameter in model.parameters())
            )
            optimizer = build_muadamw(
                model,
                learning_rate=1e-3,
                weight_decay=0.1,
                betas=(0.9, 0.95),
                eps=1e-8,
            )

            def hyperparameters(parameter):
                return next(
                    (group["lr"], group["weight_decay"])
                    for group in optimizer.param_groups
                    if any(candidate is parameter for candidate in group["params"])
                )

            hidden_weight = model.layers[0].attention.q_proj.weight
            embedding_weight = model.token_embedding.weight
            norm_weight = model.layers[0].attention_norm.weight
            self.assertEqual(hidden_weight.infshape.width_mult(), 4.0)
            self.assertEqual(hyperparameters(hidden_weight), (2.5e-4, 0.1))
            self.assertEqual(hyperparameters(embedding_weight), (1e-3, 0.1))
            self.assertEqual(hyperparameters(norm_weight), (1e-3, 0.0))

            inputs = torch.randint(0, family.vocab_size, (2, 8))
            loss = model(inputs, inputs)["loss"]
            loss.backward()
            optimizer.step()

    def test_coordinate_check_records_embeddings_and_residual_stream(self) -> None:
        self._dependencies()
        from hparam_search.coord_check import _record_module, _record_module_and_root

        self.assertTrue(_record_module("token_embedding"))
        self.assertTrue(_record_module("layers.0"))
        self.assertTrue(_record_module("layers.0.attention"))
        self.assertTrue(_record_module("layers.0.feed_forward"))
        self.assertTrue(_record_module("final_norm"))
        self.assertTrue(_record_module("readout"))
        self.assertFalse(_record_module(""))
        self.assertTrue(_record_module_and_root(""))

    def test_coordinate_check_uses_next_token_labels(self) -> None:
        torch = self._dependencies()
        from hparam_search.coord_check import _make_causal_batch

        generator = torch.Generator().manual_seed(42)
        batch = _make_causal_batch(
            vocab_size=128,
            batch_size=2,
            sequence_length=8,
            generator=generator,
        )

        self.assertEqual(tuple(batch["input_ids"].shape), (2, 8))
        self.assertEqual(tuple(batch["labels"].shape), (2, 8))
        self.assertTrue(
            torch.equal(batch["input_ids"][:, 1:], batch["labels"][:, :-1])
        )
        self.assertTrue(batch["input_ids"].is_contiguous())
        self.assertTrue(batch["labels"].is_contiguous())


if __name__ == "__main__":
    unittest.main()
