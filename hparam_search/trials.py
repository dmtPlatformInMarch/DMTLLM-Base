"""Build deterministic trial grids without importing the training runtime."""

from __future__ import annotations

from itertools import product

from .config import SearchConfig
from .search_state import Trial


def iter_trials(config: SearchConfig) -> list[Trial]:
    if config.lr_output_pairs is None:
        candidates = list(product(
            config.learning_rates,
            config.weight_decays,
            config.init_mults,
            config.input_mults,
            config.attn_mults,
            config.output_mults,
        ))
    else:
        candidates = [
            (learning_rate, weight_decay, init_mult, input_mult, attn_mult, output_mult)
            for (learning_rate, output_mult), weight_decay, init_mult, input_mult, attn_mult
            in product(
                config.lr_output_pairs,
                config.weight_decays,
                config.init_mults,
                config.input_mults,
                config.attn_mults,
            )
        ]

    # Each seed's candidates run consecutively. With a single legacy seed this
    # retains the original width/grid ordering and trial identities.
    return [
        Trial(width, *candidate, seed)
        for seed, width, candidate in product(
            config.trial_seeds, config.train_widths, candidates
        )
    ]
