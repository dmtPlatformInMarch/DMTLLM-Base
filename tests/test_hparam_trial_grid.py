"""Selected candidates, repeat seeds, and fixed validation must remain independent."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

from hparam_search.config import SearchConfig, WidthFamily
from hparam_search.search_state import Trial
from hparam_search.trials import iter_trials


def paired_config() -> SearchConfig:
    return SearchConfig(
        family=WidthFamily(),
        learning_rates=(6e-4, 3e-4),
        output_mults=(0.05, 0.075),
        lr_output_pairs=((6e-4, 0.05), (3e-4, 0.075)),
        weight_decays=(0.1,),
        seeds=(43, 44),
        validation_seed=10042,
    )


class HparamTrialGridTests(unittest.TestCase):
    def test_selected_pairs_generate_only_four_trials_in_seed_order(self) -> None:
        trials = iter_trials(paired_config())
        self.assertEqual(
            [(t.seed, t.learning_rate, t.output_mult) for t in trials],
            [(43, 6e-4, 0.05), (43, 3e-4, 0.075),
             (44, 6e-4, 0.05), (44, 3e-4, 0.075)],
        )
        self.assertEqual(len(set(trials)), 4)

    def test_legacy_cartesian_grid_keeps_order_and_trial_identity(self) -> None:
        config = SearchConfig(
            family=WidthFamily(), train_widths=(384, 768), output_mults=(0.03, 0.05)
        )
        expected = [
            Trial(*values, config.seed)
            for values in product(
                config.train_widths, config.learning_rates, config.weight_decays,
                config.init_mults, config.input_mults, config.attn_mults, config.output_mults,
            )
        ]
        self.assertEqual(iter_trials(config), expected)
        self.assertEqual(config.effective_validation_seed, 10042)
        self.assertNotIn("seeds", config.to_dict())
        self.assertNotIn("validation_seed", config.to_dict())
        self.assertNotIn("lr_output_pairs", config.to_dict())

    def test_json_roundtrip_preserves_pairs_seeds_and_fixed_validation(self) -> None:
        original = paired_config()
        serialized = original.to_dict()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps({
                "family": serialized["family"],
                "search": {key: value for key, value in serialized.items() if key != "family"},
            }))
            loaded = SearchConfig.from_json(path)
        self.assertEqual(loaded, original)
        self.assertEqual(iter_trials(loaded), iter_trials(original))
        self.assertEqual(replace(loaded, seed=99).effective_validation_seed, 10042)

    def test_invalid_repeats_validation_seed_and_pairs_are_rejected(self) -> None:
        config = paired_config()
        invalid = (
            {"seeds": ()}, {"seeds": (43, 43)}, {"seeds": (-1,)}, {"seeds": (True,)},
            {"validation_seed": -1}, {"validation_seed": True},
            {"lr_output_pairs": ()},
            {"lr_output_pairs": ((6e-4, 0.05), (6e-4, 0.05))},
            {"lr_output_pairs": ((1e-4, 0.05),)},
            {"lr_output_pairs": ((6e-4, 0.1),)},
            {"lr_output_pairs": ((6e-4,),)},
            {"lr_output_pairs": ((float("nan"), 0.05),)},
        )
        for override in invalid:
            with self.subTest(override=override), self.assertRaises(ValueError):
                replace(config, **override)


if __name__ == "__main__":
    unittest.main()
