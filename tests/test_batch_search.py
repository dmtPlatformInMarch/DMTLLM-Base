"""Checkpoint forks, equal-token comparison, and exact branch recovery."""

import contextlib
import io
import json
import os
import subprocess
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

try:
    import numpy as np
    import torch
except ImportError as error:
    raise unittest.SkipTest(f"batch search tests require numpy/torch/mup: {error}")

from test_pretraining import assert_nested, fixture
from training.batch_search import run_batch_trial
from training.batch_search_cli import summarize_search
from training.batch_search_config import BatchSearchConfig, describe_search
from training.checkpoint import latest_checkpoint
from training.long_document_audit import file_hash, write_json
from training.main_config import load_plan
from training.main_profile import _profile_update
from training.main_training import run_main
from training.ordered_data import expected_cursors, prepare_main


def setup_search(root):
    main = fixture(root)
    prepare_main(main)
    run_main(main, device="cpu", max_steps=1)
    path = root / "main.json"
    write_json(path, main.to_dict())
    search = BatchSearchConfig(main_config=str(path), source_checkpoint=str(latest_checkpoint(Path(main.output_dir) / "checkpoints")),
             expected_source_step=1, output_dir=str(root / "search"), batch_tokens=(128, 256), additional_tokens=256,
             micro_batch_size=4, learning_rate=1e-3, eval_interval_tokens=256, checkpoint_interval_tokens=256,
             timing_excluded_updates=0)
    return main, search


def payload(config, batch):
    return torch.load(latest_checkpoint(Path(config.output_dir) / f"batch_{batch}" / "checkpoints"),
                      map_location="cpu", weights_only=False)


class BatchSearchTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()

    def tearDown(self):
        self.output.__exit__(None, None, None)

    def test_candidates_restore_same_parent_and_consume_the_same_token_range(self):
        with TemporaryDirectory() as temporary:
            main, search = setup_search(Path(temporary))
            parent_hash = file_hash(Path(search.source_checkpoint))
            native_state = (Path(main.output_dir) / "state.json").read_bytes()
            small = run_batch_trial(search, 128, device="cpu")
            large = run_batch_trial(search, 256, device="cpu")
            self.assertEqual((small["status"], large["status"]), ("COMPLETE", "COMPLETE"))
            self.assertEqual(small["initial_validation"], large["initial_validation"])
            self.assertEqual(small["cursors"], large["cursors"])
            self.assertEqual((small["tokens_seen"], large["tokens_seen"]), (384, 384))
            self.assertEqual(small["trial_updates"], 2)
            self.assertEqual(large["trial_updates"], 1)
            self.assertEqual(small["gradient_accumulation_steps"], 8)
            self.assertEqual(large["gradient_accumulation_steps"], 16)
            plan, _, _ = load_plan(main)
            self.assertEqual(small["cursors"], expected_cursors(plan, 3))
            for batch in search.batch_tokens:
                checkpoint = payload(search, batch)
                self.assertEqual(checkpoint["format"], "dmt-batch-search-checkpoint")
                self.assertEqual(checkpoint["step"], 1 + 256 // batch)
                for state in checkpoint["optimizer"]["state"].values():
                    self.assertEqual(int(state["step"]), checkpoint["step"])
                self.assertTrue(checkpoint["group_validation"])
                self.assertEqual(len(list((Path(search.output_dir) / f"batch_{batch}/checkpoints").glob("*.pt"))), 1)
            self.assertEqual(file_hash(Path(search.source_checkpoint)), parent_hash)
            self.assertEqual((Path(main.output_dir) / "state.json").read_bytes(), native_state)
            result = summarize_search(search)
            self.assertEqual(result["status"], "COMPLETE")
            self.assertAlmostEqual(result["comparison"]["validation_loss_delta_large_minus_small"],
                                   large["last_validation"]["loss"] - small["last_validation"]["loss"])

    def test_branch_resume_restores_exact_model_adam_rng_and_cursors(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, full = setup_search(root)
            run_batch_trial(full, 128, device="cpu")
            expected = payload(full, 128)
            resumed = replace(full, output_dir=str(root / "resumed"))
            stopped = run_batch_trial(resumed, 128, device="cpu", max_updates=1)
            self.assertEqual(stopped["status"], "STOPPED")
            self.assertEqual(stopped["trial_tokens"], 128)
            run_batch_trial(resumed, 128, device="cpu", resume=True)
            actual = payload(resumed, 128)
            for key in ("model", "optimizer", "cursors", "python_rng", "torch_rng"):
                assert_nested(self, expected[key], actual[key])
            np.testing.assert_array_equal(expected["numpy_rng"][1], actual["numpy_rng"][1])
            self.assertEqual(expected["tokens_seen"], actual["tokens_seen"])
            with patch("training.batch_search.build_model", side_effect=AssertionError("should skip a completed trial")):
                self.assertEqual(run_batch_trial(resumed, 128, device="cpu", resume=True)["status"], "COMPLETE")

    def test_failed_microbatch_is_not_saved_and_restart_uses_original_parent(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, expected_config = setup_search(root)
            run_batch_trial(expected_config, 128, device="cpu")
            expected = payload(expected_config, 128)
            failed = replace(expected_config, output_dir=str(root / "failed"))

            def fail_mid_update(model, optimizer, data, *args, **kwargs):
                original = data.batch
                calls = 0

                def batch(*values, **named):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise RuntimeError("CUDA error: out of memory")
                    return original(*values, **named)

                with patch.object(data, "batch", side_effect=batch):
                    return _profile_update(model, optimizer, data, *args, **kwargs)

            with patch("training.batch_search._profile_update", side_effect=fail_mid_update):
                with self.assertRaisesRegex(RuntimeError, "out of memory"):
                    run_batch_trial(failed, 128, device="cpu")
            state = json.loads((Path(failed.output_dir) / "batch_128/summary.json").read_text())
            self.assertEqual(state["status"], "OOM")
            self.assertEqual(state["trial_updates"], 0)
            self.assertFalse((Path(failed.output_dir) / "batch_128/checkpoints/latest.json").exists())
            run_batch_trial(failed, 128, device="cpu", resume=True)
            actual = payload(failed, 128)
            assert_nested(self, expected["model"], actual["model"])
            assert_nested(self, expected["optimizer"], actual["optimizer"])

    def test_changed_settings_or_source_contract_cannot_resume(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            main, search = setup_search(root)
            run_batch_trial(search, 128, device="cpu", max_updates=1)
            with self.assertRaisesRegex(ValueError, "settings/code changed"):
                run_batch_trial(replace(search, learning_rate=2e-3), 128, device="cpu", resume=True)
            changed = replace(main, log_interval=2)
            write_json(Path(search.main_config), changed.to_dict())
            other = replace(search, output_dir=str(root / "wrong-parent"))
            with self.assertRaisesRegex(ValueError, "source main checkpoint"):
                run_batch_trial(other, 128, device="cpu")

    def test_describe_needs_no_torch_and_rejects_incompatible_budgets_and_paths(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            main, search = setup_search(root)
            path = root / "search.json"
            write_json(path, search.to_dict())
            command = [sys.executable, "-S", "-m", "training.batch_search_cli", "--config", str(path), "describe"]
            result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
            details = json.loads(result.stdout)
            self.assertEqual(details["final_tokens_seen"], 384)
            self.assertEqual([r["updates"] for r in details["candidates"]], [2, 1])
            with self.assertRaisesRegex(ValueError, "divisible"):
                replace(search, additional_tokens=128)
            with self.assertRaisesRegex(ValueError, "separate"):
                describe_search(replace(search, output_dir=main.output_dir))
            with self.assertRaisesRegex(ValueError, "microbatches"):
                describe_search(replace(search, micro_batch_size=3))
            run_batch_trial(search, 128, device="cpu", max_updates=1)
            result = summarize_search(search)
            self.assertEqual(result["status"], "INCOMPLETE")
            self.assertIsNone(result["comparison"])

    def test_cli_runs_candidates_in_separate_processes_and_can_resume_completed_search(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, search = setup_search(root)
            path = root / "search.json"
            write_json(path, search.to_dict())
            command = [sys.executable, "-m", "training.batch_search_cli", "--config", str(path), "run", "--device", "cpu", "--resume"]
            environment = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
            for _ in range(2):
                result = subprocess.run(command, cwd=Path(__file__).resolve().parents[1], env=environment,
                                        capture_output=True, text=True, timeout=60)
                self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            result = json.loads((Path(search.output_dir) / "comparison.json").read_text())
            self.assertEqual(result["status"], "COMPLETE")
            self.assertEqual(len(result["candidates"]), 2)


if __name__ == "__main__":
    unittest.main()
