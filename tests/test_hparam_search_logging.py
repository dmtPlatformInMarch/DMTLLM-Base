"""Exercise evaluation logging and interruption persistence with tiny CPU fixtures."""

from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
    from hparam_search import search
except ModuleNotFoundError as error:  # pragma: no cover - dependency gate
    raise unittest.SkipTest(f"search logging tests require Torch, NumPy and mup: {error}")

from hparam_search.config import SearchConfig, WidthFamily
from hparam_search.search_state import EvaluationRecord, Trial, TrialResult


def make_config() -> SearchConfig:
    return SearchConfig(
        family=WidthFamily(),
        learning_rates=(0.1,),
        weight_decays=(0.0,),
        steps=5,
        warmup_steps=2,
        eval_interval=2,
        eval_batches=1,
        batch_size=1,
        sequence_length=2,
        experiment_number=99,
    )


def make_record(step: int) -> EvaluationRecord:
    return EvaluationRecord(
        step=step,
        tokens_seen=step * 2,
        training_loss=3.0,
        mean_training_loss=3.5,
        mean_training_steps=2,
        validation_loss=4.0,
        learning_rate=0.1,
        lr_multiplier=1.0,
        parameter_group_lrs=[0.1],
        elapsed_seconds=0.01,
    )


class TinyModel(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.first = torch.nn.Parameter(torch.tensor(1.0))
        self.second = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, inputs, labels):
        # Known batch losses let the test distinguish interval means from the
        # last batch and from cumulative means without constructing a decoder.
        return {"loss": inputs.float().mean() + 0.0 * (self.first + self.second)}


class HparamSearchLoggingTests(unittest.TestCase):
    def test_multiple_train_seeds_use_the_same_validation_samples(self) -> None:
        config = replace(make_config(), seeds=(43, 44), validation_seed=10042)
        tokens = torch.ones((1, 2), dtype=torch.long)
        stream = SimpleNamespace(sample_batch=lambda **kwargs: (tokens, tokens))
        with (
            patch.object(search, "build_mup_model", side_effect=lambda *args: TinyModel()),
            patch.object(search, "build_muadamw", side_effect=lambda model, **kwargs:
                         torch.optim.SGD(model.parameters(), lr=0.1)),
            patch.object(search, "evaluate", return_value=4.0) as evaluate,
        ):
            for trial in search.iter_trials(config):
                search.run_trial(
                    trial, config, stream=stream, base_shapes=Path("unused.bsh"),
                    device=torch.device("cpu"), precision="fp32",
                )
        self.assertEqual(evaluate.call_count, 6)
        self.assertTrue(all(call.kwargs["seed"] == 10042 for call in evaluate.call_args_list))

    def test_trial_logs_interval_means_tail_and_rates_used_by_update(self) -> None:
        config = make_config()
        trial = search.iter_trials(config)[0]
        calls = 0

        def sample_batch(**kwargs):
            nonlocal calls
            calls += 1
            tokens = torch.full((1, 2), calls, dtype=torch.long)
            return tokens, tokens

        def build_optimizer(model, **kwargs):
            return torch.optim.SGD(
                [{"params": [model.first], "lr": 0.1},
                 {"params": [model.second], "lr": 0.05}],
            )

        records = []
        with (
            patch.object(search, "build_mup_model", return_value=TinyModel()),
            patch.object(search, "build_muadamw", side_effect=build_optimizer),
            patch.object(search, "evaluate", side_effect=[10.0, 9.0, 8.0]),
        ):
            result = search.run_trial(
                trial, config,
                stream=SimpleNamespace(sample_batch=sample_batch),
                base_shapes=Path("unused.bsh"),
                device=torch.device("cpu"), precision="fp32",
                on_evaluation=records.append,
            )

        self.assertEqual(result.history, records)
        self.assertEqual([r.step for r in records], [2, 4, 5])
        self.assertEqual([r.tokens_seen for r in records], [4, 8, 10])
        self.assertEqual([r.training_loss for r in records], [2.0, 4.0, 5.0])
        self.assertEqual([r.mean_training_loss for r in records], [1.5, 3.5, 5.0])
        self.assertEqual([r.mean_training_steps for r in records], [2, 2, 1])
        self.assertEqual([r.validation_loss for r in records], [10.0, 9.0, 8.0])
        for r in records:
            expected = search._schedule_multiplier(
                r.step - 1, warmup_steps=2, total_steps=5
            )
            self.assertAlmostEqual(r.lr_multiplier, expected)
            self.assertAlmostEqual(r.learning_rate, 0.1 * expected)
            self.assertAlmostEqual(r.parameter_group_lrs[0], 0.1 * expected)
            self.assertAlmostEqual(r.parameter_group_lrs[1], 0.05 * expected)
        self.assertEqual(result.final_training_loss, 5.0)
        self.assertEqual(result.best_validation_loss, 8.0)

    def test_active_history_is_saved_on_evaluation_and_interruption_then_restart(self) -> None:
        for error in (RuntimeError("failed fixture"), KeyboardInterrupt()):
            with self.subTest(error=type(error).__name__), TemporaryDirectory() as directory:
                root = Path(directory)
                output = root / "results.json"
                base_shapes = root / "base.bsh"
                base_shapes.write_text("fixture")
                config = make_config()
                record = make_record(2)
                messages = []

                def interrupted_trial(trial: Trial, config, **kwargs):
                    kwargs["on_evaluation"](record)
                    state = json.loads(output.read_text())
                    self.assertEqual(state["status"], "running")
                    self.assertEqual(state["completed_trials"], 0)
                    self.assertEqual(state["active_trial"]["history"], [record.to_dict()])
                    raise error

                def completed_trial(trial: Trial, config, **kwargs):
                    # The interrupted trial restarts, rather than appending to
                    # observations made by the discarded model.
                    state = json.loads(output.read_text())
                    self.assertEqual(state["active_trial"]["history"], [])
                    kwargs["on_evaluation"](record)
                    return TrialResult(trial, 1, 4.0, 4.0, 3.0, 0.01, 10, [record])

                args = dict(
                    config=config, tokens=root / "unused.bin", dataset_root=None,
                    groups=None, require_complete_dataset=True, base_shapes=base_shapes,
                    output_path=output, device_name="cpu", precision="fp32",
                    progress=messages.append,
                )
                with (
                    patch.object(search, "TokenStream"),
                    patch.object(search, "_search_input", return_value=({}, {})),
                    patch.object(search, "run_trial", side_effect=interrupted_trial),
                ):
                    with self.assertRaises(type(error)):
                        search.run_search(**args)

                state = json.loads(output.read_text())
                self.assertEqual(state["status"], "failed")
                self.assertEqual(state["last_error"]["type"], type(error).__name__)
                self.assertEqual(state["active_trial"]["history"], [record.to_dict()])
                self.assertTrue(any("train-mean=" in message for message in messages))

                with (
                    patch.object(search, "TokenStream"),
                    patch.object(search, "_search_input", return_value=({}, {})),
                    patch.object(search, "run_trial", side_effect=completed_trial) as run_trial,
                ):
                    results = search.run_search(**args, resume=True)
                    self.assertEqual(run_trial.call_count, 1)
                    run_trial.reset_mock()
                    self.assertEqual(search.run_search(**args, resume=True), results)
                    run_trial.assert_not_called()

                state = json.loads(output.read_text())
                self.assertEqual(state["status"], "complete")
                self.assertEqual(state["experiment_number"], 99)
                self.assertNotIn("experiment_number", state["run_spec"]["config"])
                self.assertIsNone(state["active_trial"])
                self.assertEqual(state["results"][0]["history"], [record.to_dict()])


if __name__ == "__main__":
    unittest.main()
