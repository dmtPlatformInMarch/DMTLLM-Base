"""Stage-entry full checkpoints survive pruning and exactly resume in a new run."""

import contextlib
from copy import deepcopy
from dataclasses import replace
import errno
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

try:
    import torch
    import numpy as np
    import mup
except ImportError as error:
    raise unittest.SkipTest(f"stage checkpoint tests require Torch, NumPy and mup: {error}")

from training.checkpoint import latest_checkpoint, save_checkpoint
from training.final_data import prepare
from training.long_document_audit import file_hash, write_json
from training.yarn_checkpoint_io import (COMPAT_PATH, archive_path, compatible_run_spec,
                                         entry_points, pin_checkpoint, restore_stage)
from training.yarn_config import YarnConfig, load_plan
from training.yarn_main import main
from training.yarn_training import run_yarn
from test_final_pretraining import fixture
from test_pretraining import snapshot, assert_nested


ROOT = Path(__file__).resolve().parents[1]


def setup(root):
    old = fixture(root)
    config = YarnConfig(**{**old.to_dict(), "output_dir": str(root / "yarn"), "keep_checkpoints": 1})
    prepare(config)
    return config


def payload(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def compare_states(case, expected, actual):
    for key in ("step", "tokens_seen", "model", "optimizer", "scheduler", "cursors", "python_rng", "torch_rng",
                "cuda_rng", "last_validation"):
        with case.subTest(key=key):
            assert_nested(case, expected[key], actual[key])
    case.assertEqual(expected["numpy_rng"][0], actual["numpy_rng"][0])
    np.testing.assert_array_equal(expected["numpy_rng"][1], actual["numpy_rng"][1])
    case.assertEqual(expected["numpy_rng"][2:], actual["numpy_rng"][2:])


class StageCheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.capture = contextlib.redirect_stdout(io.StringIO())
        self.capture.__enter__()

    def tearDown(self):
        self.capture.__exit__(None, None, None)

    def test_entry_steps_and_retention_outside_the_rolling_pool(self):
        real = YarnConfig.from_json(ROOT / "configs/exp21_pretraining_100b_yarn.json")
        self.assertEqual([(r["stage"], r["step"]) for r in entry_points(load_plan(real)[0])],
                         [("extend8k", 73432), ("extend16k", 77247), ("extend32k", 82969)])
        with TemporaryDirectory() as directory:
            config = setup(Path(directory))
            run_yarn(config, device="cpu", max_steps=2)
            checkpoints = Path(config.output_dir) / "checkpoints"
            boundary = archive_path(checkpoints, "extend8k")
            self.assertEqual(boundary.stat().st_ino, latest_checkpoint(checkpoints).stat().st_ino)
            before = file_hash(boundary)
            compare_states(self, snapshot(config), payload(boundary))
            run_yarn(config, device="cpu", resume=True)
            self.assertEqual([p.name for p in checkpoints.glob("step-*.pt")], ["step-000000008.pt"])
            self.assertEqual(before, file_hash(boundary))
            plan, _, _ = load_plan(config)
            identity = json.loads((Path(config.output_dir) / "state.json").read_text())["run_identity"]
            for entry in entry_points(plan):
                protected = archive_path(checkpoints, entry["stage"])
                saved = payload(protected)
                receipt = json.loads(protected.with_name("checkpoint.json").read_text())
                self.assertEqual(receipt["run_identity"], identity)
                self.assertEqual(saved["step"], entry["step"])
                self.assertEqual(saved["scheduler"]["position"], (entry["stage_index"], 0))
                self.assertEqual(receipt["checkpoint_sha256"], file_hash(protected))
                self.assertTrue(all(t.dtype == torch.float32 for t in saved["model"].values()))
                self.assertTrue(saved["optimizer"]["state"])
            self.assertEqual(len(list((checkpoints / "stages").glob("*/checkpoint.pt"))), 3)
            self.assertEqual(len(list((Path(config.output_dir) / "exports").glob("*/export.json"))), 4)

    def test_each_entry_restores_exactly_to_a_new_run_after_originals_are_pruned(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = setup(root)
            run_yarn(config, device="cpu")
            expected = snapshot(config)
            original_files = {p: file_hash(p) for p in Path(config.output_dir).rglob("*") if p.is_file()}
            plan, _, _ = load_plan(config)
            for entry in entry_points(plan):
                target = replace(config, output_dir=str(root / f"restored-{entry['stage']}"))
                receipt = restore_stage(target, source_run=config.output_dir, stage=entry["stage"])
                self.assertEqual(receipt["step"], entry["step"])
                compare_states(self, payload(archive_path(Path(config.output_dir) / "checkpoints", entry["stage"])), snapshot(target))
                rows = [json.loads(line) for line in (Path(target.output_dir) / "metrics.jsonl").read_text().splitlines()]
                self.assertTrue(all(row["step"] <= entry["step"] for row in rows))
                run_yarn(target, device="cpu", resume=True)
                compare_states(self, expected, snapshot(target))
            self.assertEqual(original_files, {p: file_hash(p) for p in original_files})

    def test_archive_receipt_interruption_recovers_from_the_boundary_checkpoint(self):
        with TemporaryDirectory() as directory:
            config = setup(Path(directory))
            original_write = write_json
            failed = False
            def interrupt(path, value):
                nonlocal failed
                if Path(path).name == "checkpoint.json" and not failed:
                    failed = True
                    raise OSError("interrupted before archive receipt")
                return original_write(path, value)
            with patch("training.yarn_checkpoint_io.write_json", side_effect=interrupt):
                with self.assertRaisesRegex(OSError, "archive receipt"):
                    run_yarn(config, device="cpu", max_steps=2)
            protected = archive_path(Path(config.output_dir) / "checkpoints", "extend8k")
            self.assertTrue(protected.exists())
            self.assertFalse(protected.with_name("checkpoint.json").exists())
            before = payload(protected)
            self.assertEqual(snapshot(config)["step"], 2)
            run_yarn(config, device="cpu", resume=True, max_steps=3)
            self.assertTrue(protected.with_name("checkpoint.json").exists())
            compare_states(self, before, payload(protected))

    def test_copy_fallback_and_failing_copy_leave_a_resumable_regular_checkpoint(self):
        with TemporaryDirectory() as directory:
            config = setup(Path(directory))
            with patch("training.yarn_checkpoint_io.os.link", side_effect=OSError(errno.EOPNOTSUPP, "no hardlinks")):
                with patch("training.yarn_checkpoint_io.shutil.copyfile", side_effect=OSError("disk full")):
                    with self.assertRaisesRegex(OSError, "disk full"):
                        run_yarn(config, device="cpu", max_steps=2)
                self.assertEqual(snapshot(config)["step"], 2)
                run_yarn(config, device="cpu", resume=True, max_steps=3)
            checkpoints = Path(config.output_dir) / "checkpoints"
            protected = archive_path(checkpoints, "extend8k")
            receipt = json.loads(protected.with_name("checkpoint.json").read_text())
            self.assertEqual(receipt["storage"], "copy")
            self.assertFalse(list(checkpoints.rglob("*.part")))
            self.assertTrue(protected.exists())
            self.assertEqual(payload(protected)["step"], 2)

    def test_known_previous_yarn_runtime_resumes_without_changing_identity_or_training(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = setup(root)
            run_yarn(config, device="cpu", max_steps=1)
            saved = snapshot(config)
            expected_config = replace(config, output_dir=str(root / "expected"))
            # A separate uninterrupted baseline begins at exactly the same state.
            Path(expected_config.output_dir).mkdir()
            save_checkpoint(Path(expected_config.output_dir) / "checkpoints", saved, keep=1)
            write_json(Path(expected_config.output_dir) / "state.json", json.loads((Path(config.output_dir) / "state.json").read_text()))
            run_yarn(expected_config, device="cpu", resume=True)
            expected = snapshot(expected_config)
            transition = json.loads((ROOT / COMPAT_PATH).read_text())
            current_spec = deepcopy(saved["run_spec"])
            saved["run_spec"]["source_sha256"] = transition["previous_source_sha256"]
            identity = hashlib.sha256(json.dumps(saved["run_spec"], sort_keys=True).encode()).hexdigest()
            self.assertTrue(compatible_run_spec(saved["run_spec"], current_spec))
            bad = deepcopy(saved["run_spec"])
            bad["source_sha256"]["model/yarn.py"] = "unapproved source change"
            self.assertFalse(compatible_run_spec(bad, current_spec))
            bad = deepcopy(current_spec)
            bad["source_sha256"]["training/yarn_checkpoint_io.py"] = "unapproved current change"
            self.assertFalse(compatible_run_spec(saved["run_spec"], bad))
            bad = deepcopy(saved["run_spec"])
            bad["config"]["seed"] += 1
            self.assertFalse(compatible_run_spec(bad, current_spec))
            save_checkpoint(Path(config.output_dir) / "checkpoints", saved, keep=1)
            state_path = Path(config.output_dir) / "state.json"
            state = json.loads(state_path.read_text())
            write_json(state_path, {**state, "run_spec": saved["run_spec"], "run_identity": identity})
            run_yarn(config, device="cpu", resume=True)
            actual = snapshot(config)
            compare_states(self, expected, actual)
            self.assertEqual(actual["run_spec"], saved["run_spec"])
            self.assertEqual(json.loads(state_path.read_text())["run_identity"], identity)
            policy = json.loads((Path(config.output_dir) / "stage-checkpoint-policy.json").read_text())
            self.assertEqual(policy["identity_source_sha256"], transition["previous_source_sha256"])
            self.assertIn(COMPAT_PATH, policy["runtime_source_sha256"])

    def test_restore_cli_and_rejection_of_overwrite_mismatch_and_corruption(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = setup(root)
            run_yarn(config, device="cpu")
            path = root / "config.json"
            write_json(path, config.to_dict())
            output = root / "cli-restore"
            self.assertEqual(main(["--config", str(path), "restore-stage", "--source-run", config.output_dir,
                                   "--stage", "extend16k", "--output-dir", str(output)]), 0)
            restored = replace(config, output_dir=str(output))
            self.assertEqual(snapshot(restored)["step"], 4)
            self.assertEqual(main(["--config", str(path), "train", "--resume", "--device", "cpu",
                                   "--output-dir", str(output)]), 0)
            compare_states(self, snapshot(config), snapshot(restored))
            with self.assertRaisesRegex(FileExistsError, "never overwrites"):
                restore_stage(restored, source_run=config.output_dir, stage="extend16k")
            with self.assertRaisesRegex(ValueError, "separate"):
                restore_stage(config, source_run=config.output_dir, stage="extend8k")
            target = replace(config, output_dir=str(root / "bad-restore"))
            with self.assertRaisesRegex(ValueError, "plan differs|counters do not match"):
                restore_stage(replace(target, seed=43), source_run=config.output_dir, stage="extend8k")
            protected = archive_path(Path(config.output_dir) / "checkpoints", "extend8k")
            with protected.open("r+b") as stream:
                stream.write(b"corrupt!")
            with self.assertRaisesRegex(ValueError, "checksum"):
                restore_stage(target, source_run=config.output_dir, stage="extend8k")
            self.assertFalse(Path(target.output_dir).exists())


if __name__ == "__main__":
    unittest.main()
