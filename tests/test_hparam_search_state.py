from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

from hparam_search.search_state import (
    SEARCH_RESULT_FORMAT,
    SEARCH_RESULT_VERSION,
    EvaluationRecord,
    Trial,
    TrialResult,
    load_resume_state,
    write_json_atomic,
)


def make_trial(*, learning_rate: float = 1e-3) -> Trial:
    return Trial(
        width=384,
        learning_rate=learning_rate,
        weight_decay=0.1,
        init_mult=1.0,
        input_mult=1.0,
        attn_mult=1.0,
        output_mult=1.0,
        seed=42,
    )


def make_result(trial: Trial) -> TrialResult:
    return TrialResult(
        trial=trial,
        parameters=93_000_000,
        best_validation_loss=4.5,
        final_validation_loss=4.6,
        final_training_loss=4.4,
        elapsed_seconds=12.5,
        tokens_seen=2_048_000,
    )


class HparamSearchStateTests(unittest.TestCase):
    def test_history_survives_save_and_resume(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "search.json"
            trial = make_trial()
            record = EvaluationRecord(
                step=100,
                tokens_seen=204_800,
                training_loss=5.0,
                mean_training_loss=5.5,
                mean_training_steps=100,
                validation_loss=5.1,
                learning_rate=5e-4,
                lr_multiplier=0.5,
                parameter_group_lrs=[5e-4, 2.5e-4],
                elapsed_seconds=1.25,
            )
            result = replace(make_result(trial), history=[record])
            write_json_atomic(
                path,
                {
                    "format": SEARCH_RESULT_FORMAT,
                    "version": SEARCH_RESULT_VERSION,
                    "run_spec": {},
                    "results": [result.to_dict()],
                },
            )
            _, results = load_resume_state(path, expected_run_spec={}, planned_trials=[trial])
            self.assertEqual(results, [result])

    def test_legacy_result_without_history_is_readable(self) -> None:
        result = make_result(make_trial())
        legacy = result.to_dict()
        legacy.pop("history")
        self.assertEqual(TrialResult.from_dict(legacy), result)
        self.assertEqual(TrialResult.from_dict(legacy).history, [])

    def test_atomic_write_replaces_state_without_leaving_partial_file(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "search.json"
            write_json_atomic(path, {"completed_trials": 0})
            write_json_atomic(path, {"completed_trials": 1})

            self.assertEqual(
                json.loads(path.read_text(encoding="utf-8")),
                {"completed_trials": 1},
            )
            self.assertFalse(path.with_suffix(".json.part").exists())

    def test_resume_loads_completed_trials(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "search.json"
            first = make_trial(learning_rate=1e-3)
            second = make_trial(learning_rate=3e-3)
            run_spec = {
                "config": {"steps": 10, "learning_rates": (1e-3, 3e-3)},
                "precision": "bf16",
            }
            write_json_atomic(
                path,
                {
                    "format": SEARCH_RESULT_FORMAT,
                    "version": SEARCH_RESULT_VERSION,
                    "run_spec": run_spec,
                    "results": [make_result(first).to_dict()],
                },
            )

            _, results = load_resume_state(
                path,
                expected_run_spec=run_spec,
                planned_trials=[first, second],
            )
            self.assertEqual(results, [make_result(first)])

    def test_resume_rejects_a_different_run_spec(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "search.json"
            trial = make_trial()
            write_json_atomic(
                path,
                {
                    "format": SEARCH_RESULT_FORMAT,
                    "version": SEARCH_RESULT_VERSION,
                    "run_spec": {"precision": "fp32"},
                    "results": [make_result(trial).to_dict()],
                },
            )

            with self.assertRaisesRegex(ValueError, "does not match"):
                load_resume_state(
                    path,
                    expected_run_spec={"precision": "bf16"},
                    planned_trials=[trial],
                )

    def test_resume_rejects_duplicate_results(self) -> None:
        with TemporaryDirectory() as directory:
            path = Path(directory) / "search.json"
            trial = make_trial()
            result = make_result(trial).to_dict()
            run_spec = {"precision": "bf16"}
            write_json_atomic(
                path,
                {
                    "format": SEARCH_RESULT_FORMAT,
                    "version": SEARCH_RESULT_VERSION,
                    "run_spec": run_spec,
                    "results": [result, result],
                },
            )

            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_resume_state(
                    path,
                    expected_run_spec=run_spec,
                    planned_trials=[trial],
                )


if __name__ == "__main__":
    unittest.main()
