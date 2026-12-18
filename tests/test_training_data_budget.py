"""Pool-relative budgets, stage/group accounting, and the real pilot CLI."""

import contextlib
import importlib.util
import io
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

from training.cli import main
from training.data_budget import data_percent, percentage_budget, plan_with_data_percent
from training.long_document_audit import DEFAULT_PLAN


class DataBudgetTests(unittest.TestCase):
    def test_exact_percentage_boundaries_and_update_cap(self):
        source, unit = 264_232_902_843, 131_072
        for percent, requested in [(0, 0), (20, source // 5), ("25.5", source * 255 // 1000), (100, source)]:
            with self.subTest(percent=percent):
                budget = percentage_budget(source, percent, unit)
                self.assertEqual(budget["requested_train_tokens"], requested)
                self.assertEqual(budget["planned_train_tokens"], requested // unit * unit)
                self.assertLessEqual(budget["planned_train_tokens"], requested)
        self.assertEqual(percentage_budget(source, "0.00000001", unit)["total_updates"], 0)

    def test_invalid_percentages_and_counts(self):
        for value in ("nan", "inf", "-inf", -1, "100.001", "abc"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                data_percent(value)
        for source, unit in ((-1, 1), (True, 1), (10, 0)):
            with self.assertRaises(ValueError):
                percentage_budget(source, 20, unit)

    def test_rebudgeted_stages_and_group_quotas_sum_and_preserve_source(self):
        original = json.loads(DEFAULT_PLAN.read_text())
        before = json.dumps(original, sort_keys=True)
        for percent in (0, "0.00001", "0.1", 20, 25, 100):
            with self.subTest(percent=percent):
                plan = plan_with_data_percent(original, percent)
                stages, unit = plan["stages"], plan["budget"]["tokens_per_update"]
                budget = plan["data_selection"]
                self.assertEqual(sum(s["planned_tokens"] for s in stages), budget["planned_train_tokens"])
                self.assertEqual(sum(s["updates"] for s in stages), budget["total_updates"])
                for index, stage in enumerate(stages):
                    self.assertEqual(stage["planned_tokens"], stage["updates"] * unit)
                    self.assertEqual(stage["planned_tokens"], stage["long_channel_tokens"] + stage["short_channel_tokens"])
                    ideal = budget["total_updates"] * original["stages"][index]["requested_tokens"] / 64_000_000_000
                    self.assertLess(abs(stage["updates"] - ideal), 1)
                groups = plan["data"]["groups"]
                self.assertEqual(sum(g["base4k_target_tokens"] for g in groups.values()), stages[0]["planned_tokens"])
                self.assertEqual(sum(g["extension_short_target_tokens"] for g in groups.values()),
                                 sum(s["short_channel_tokens"] for s in stages[1:]))
                for name, group in groups.items():
                    self.assertLessEqual(group["base4k_target_windows"] + group["extension_short_target_windows"],
                                         group["source_4k_windows"])
                    self.assertEqual(group["source_tokens"], original["data"]["groups"][name]["source_tokens"])
                self.assertFalse(plan["execution_ready"])
        self.assertEqual(json.dumps(original, sort_keys=True), before)

    def _manifest(self, root):
        (root / "manifest.json").write_text(json.dumps({
            "format": "dmt-token-stream", "version": 1, "completed": True,
            "splits": {"train": {"tokens": 2_000_000_000, "groups": {"en": {"tokens": 1_500_000_000},
                                                                         "ko": {"tokens": 500_000_000}}},
                       "validation": {"tokens": 99_000_000_000}}}))

    def test_cli_describe_uses_all_train_and_excludes_validation(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()) as output:
            root = Path(temporary)
            self._manifest(root)
            self.assertEqual(main(["describe", "--dataset-root", str(root), "--data-percent", "20"]), 0)
            result = json.loads(output.getvalue())
            expected = 400_000_000 // 131_072 * 131_072
            self.assertEqual(result["planned_train_tokens"], expected)
            self.assertEqual(result["config"]["train_tokens"], expected)
            self.assertEqual(result["data_budget"]["source_train_tokens"], 2_000_000_000)

    def test_zero_does_not_launch_or_create_training_output(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()) as output:
            root = Path(temporary)
            self._manifest(root)
            launch = Mock(side_effect=AssertionError("started training"))
            destination = root / "training"
            with patch.dict(sys.modules, {"training.trainer": SimpleNamespace(run_training=launch)}):
                main(["train", "--dataset-root", str(root), "--data-percent", "0", "--output-dir", str(destination)])
            self.assertFalse(destination.exists())
            launch.assert_not_called()
            self.assertEqual(json.loads(output.getvalue())["status"], "disabled")

    def test_cli_forwards_the_budget_for_training_and_resume(self):
        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            self._manifest(root)
            launch = Mock()
            with patch.dict(sys.modules, {"training.trainer": SimpleNamespace(run_training=launch)}):
                main(["train", "--dataset-root", str(root), "--data-percent", "25", "--resume", "--max-steps", "2"])
            config = launch.call_args.args[0]
            self.assertEqual(config.train_tokens, 500_000_000 // 131_072 * 131_072)
            self.assertTrue(launch.call_args.kwargs["resume"])
            self.assertEqual(launch.call_args.kwargs["max_steps"], 2)

    def test_positive_budget_cannot_silently_shorten_warmup(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._manifest(root)
            with self.assertRaisesRegex(ValueError, "exceed warmup"):
                main(["describe", "--dataset-root", str(root), "--data-percent", "0.1"])

    @unittest.skipUnless(all(importlib.util.find_spec(x) for x in ("numpy", "torch", "mup")),
                         "real CLI smoke requires numpy, torch and mup")
    def test_real_cpu_percentage_budget_resumes_and_rejects_changed_budget(self):
        from test_training_resume import fixture

        with TemporaryDirectory() as temporary, contextlib.redirect_stdout(io.StringIO()):
            root = Path(temporary)
            config = fixture(root)
            config_file = root / "train.json"
            config_file.write_text(json.dumps(config.to_dict()))
            args = ["--config", str(config_file), "train", "--device", "cpu", "--data-percent", "25"]
            self.assertEqual(main([*args, "--max-steps", "1"]), 0)
            self.assertEqual(main([*args, "--resume"]), 0)
            state = json.loads((Path(config.output_dir) / "state.json").read_text())
            self.assertEqual(state["tokens_seen"], 48)
            self.assertEqual(state["total_steps"], 3)
            self.assertEqual(state["status"], "complete")
            with self.assertRaisesRegex(ValueError, "does not match"):
                main([*args, "--data-percent", "50", "--resume"])


if __name__ == "__main__":
    unittest.main()
