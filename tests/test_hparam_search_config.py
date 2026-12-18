"""Experiment labels and legacy config paths must preserve training identity."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from hparam_search.config import CONFIG_FILENAME_ALIASES, SearchConfig, WidthFamily
from hparam_search.search_state import (
    SEARCH_RESULT_FORMAT,
    SEARCH_RESULT_VERSION,
    load_resume_state,
    write_json_atomic,
)


def config_payload() -> dict:
    config = SearchConfig(family=WidthFamily())
    data = config.to_dict()
    return {
        "family": data["family"],
        "search": {key: value for key, value in data.items() if key != "family"},
    }


class HparamSearchConfigTests(unittest.TestCase):
    def test_experiment_label_does_not_change_resume_identity(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config_path = root / "config.json"
            payload = config_payload()
            config_path.write_text(json.dumps(payload))
            legacy = SearchConfig.from_json(config_path)
            self.assertIsNone(legacy.experiment_number)

            state_path = root / "state.json"
            write_json_atomic(state_path, {
                "format": SEARCH_RESULT_FORMAT,
                "version": SEARCH_RESULT_VERSION,
                "run_spec": {"config": legacy.to_dict()},
                "results": [],
            })

            payload["experiment_number"] = 5
            config_path.write_text(json.dumps(payload))
            labeled = SearchConfig.from_json(config_path)
            self.assertEqual(labeled.experiment_number, 5)
            self.assertEqual(labeled.to_dict(), legacy.to_dict())
            _, results = load_resume_state(
                state_path,
                expected_run_spec={"config": labeled.to_dict()},
                planned_trials=[],
            )
            self.assertEqual(results, [])

    def test_missing_legacy_path_resolves_numbered_file_in_same_directory(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            legacy_name, canonical_name = next(iter(CONFIG_FILENAME_ALIASES.items()))
            payload = config_payload()
            payload["experiment_number"] = 1
            (root / canonical_name).write_text(json.dumps(payload))
            config = SearchConfig.from_json(root / legacy_name)
            self.assertEqual(config.experiment_number, 1)

    def test_existing_legacy_file_takes_precedence_over_alias(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            legacy_name, canonical_name = next(iter(CONFIG_FILENAME_ALIASES.items()))
            payload = config_payload()
            (root / canonical_name).write_text(json.dumps(payload))
            payload["search"]["seed"] = 123
            (root / legacy_name).write_text(json.dumps(payload))
            self.assertEqual(SearchConfig.from_json(root / legacy_name).seed, 123)

    def test_experiment_number_requires_positive_integer(self) -> None:
        config = SearchConfig(family=WidthFamily())
        for value in (0, -1, 1.5, "1", True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "experiment_number"):
                replace(config, experiment_number=value)


if __name__ == "__main__":
    unittest.main()
