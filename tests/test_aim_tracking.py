"""Aim metric mapping, crash/rollback recovery and optional trainer integration."""

import contextlib
from dataclasses import replace
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch

from training.aim_monitor import monitor
from training.aim_tracking import AimBridge, bridge_paths, metric_points


ROOT = Path(__file__).resolve().parents[1]

# A file-backed fake SDK exercises the actual separate Python process without
# requiring Aim, CUDA, or network access in the normal test environment.
FAKE_AIM = '''
import json
from pathlib import Path
class Run:
    def __init__(self, run_hash=None, *, repo, **kwargs):
        self.path = Path(repo) / "fake-aim.json"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.hash = run_hash or f"run-{len(self.db)}"
        self.db.setdefault(self.hash, {"params": {}, "points": []})
        self.save()
    def save(self):
        temporary = self.path.with_suffix(".part")
        temporary.write_text(json.dumps(self.db))
        temporary.replace(self.path)
    def __setitem__(self, key, value):
        self.db[self.hash]["params"][key] = value
        self.save()
    def track(self, **point):
        self.db[self.hash]["points"].append(point)
        self.save()
    def report_successful_finish(self):
        self["reported_success"] = True
    def close(self):
        self.save()
'''


def source(root, rows, *, identity="source-identity", status="running"):
    root.mkdir(parents=True, exist_ok=True)
    (root / "state.json").write_text(json.dumps({"run_identity": identity, "status": status,
                                               "step": rows[-1]["step"] if rows else 0}))
    (root / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def row(step, loss=2.0):
    return {"event": "train", "step": step, "stage": "base4k", "loss": loss, "tokens_seen": step * 1048576}


def fake_factory():
    namespace = {}
    exec(FAKE_AIM, namespace)
    return namespace["Run"]


class AimTrackingTests(unittest.TestCase):
    def test_metric_mapping_groups_lrs_memory_and_nonfinite(self):
        value = {**row(3), "base_lr": .001, "parameter_group_lrs": [.001, .000125],
                 "parameter_group_weight_decays": [0, .1], "peak_allocated_bytes": 144000000000,
                 "activation_checkpointing": False, "ignored": None, "nonfinite": float("nan")}
        points = list(metric_points(value))
        self.assertEqual(next(p["value"] for p in points if p["name"] == "peak_allocated_gb"), 144)
        rates = [p for p in points if p["name"] == "parameter_group_lr"]
        self.assertEqual([p["context"]["parameter_group"] for p in rates], [0, 1])
        self.assertTrue(all(p["step"] == 3 for p in points))
        self.assertNotIn("nonfinite", [p["name"] for p in points])
        groups = {"event": "validation_long_groups", "step": 8, "stage": "extend32k", "context": 32768,
                  "groups": {"ko": {"loss": 1.5, "tokens": 32768}, "missing": {"loss": None, "tokens": 0}}}
        losses = [p for p in metric_points(groups) if p["name"] == "loss"]
        self.assertEqual(len(losses), 1)
        self.assertEqual(losses[0]["context"], {"subset": "validation", "stage": "extend32k",
                                               "context_length": 32768, "group": "ko"})
        self.assertEqual(list(metric_points({"event": "stage_start", "step": 0})), [])

    def test_partial_line_restart_and_same_prefix_replacement(self):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root, repo = Path(directory) / "run", Path(directory) / "aim"
            source(root, [row(1)])
            factory = fake_factory()
            bridge = AimBridge(root, repo, factory)
            bridge.sync()
            first_hash = bridge.run.hash
            partial = json.dumps(row(2)).encode()
            with (root / "metrics.jsonl").open("ab") as output:
                output.write(partial[:10])
            bridge.sync()
            self.assertEqual(bridge.saved["last_step"], 1)
            with (root / "metrics.jsonl").open("ab") as output:
                output.write(partial[10:] + b"\n")
            bridge.sync()
            self.assertEqual(bridge.saved["last_step"], 2)
            bridge.close()
            bridge = AimBridge(root, repo, factory)
            bridge.sync()
            self.assertEqual(bridge.run.hash, first_hash)
            replacement = root / "replacement"
            replacement.write_bytes((root / "metrics.jsonl").read_bytes() + (json.dumps(row(3)) + "\n").encode())
            replacement.replace(root / "metrics.jsonl")
            bridge.sync()
            self.assertEqual(bridge.run.hash, first_hash)
            self.assertEqual(bridge.saved["rows"], 3)
            points = json.loads((repo / "fake-aim.json").read_text())[first_hash]["points"]
            self.assertEqual([p["step"] for p in points if p["name"] == "loss"], [1, 2, 3])
            bridge.close()

    def test_rollback_creates_current_view_without_abandoned_updates(self):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root, repo = Path(directory) / "run", Path(directory) / "aim"
            source(root, [row(1), row(2), row(3)])
            bridge = AimBridge(root, repo, fake_factory())
            bridge.sync()
            old_hash = bridge.run.hash
            replacement = root / "replacement"
            replacement.write_text(json.dumps(row(1)) + "\n")
            replacement.replace(root / "metrics.jsonl")
            bridge.sync()
            self.assertNotEqual(bridge.run.hash, old_hash)
            db = json.loads((repo / "fake-aim.json").read_text())
            self.assertFalse(db[old_hash]["params"]["bridge_current"])
            self.assertTrue(db[bridge.run.hash]["params"]["bridge_current"])
            self.assertEqual({p["step"] for p in db[bridge.run.hash]["points"]}, {1})
            with (root / "metrics.jsonl").open("a") as output:
                output.write(json.dumps(row(2, loss=1.0)) + "\n")
            bridge.sync()
            points = json.loads((repo / "fake-aim.json").read_text())[bridge.run.hash]["points"]
            self.assertEqual([p["value"] for p in points if p["name"] == "loss"], [2, 1])
            bridge.close()

    def test_crash_during_track_forces_replay_in_a_fresh_view(self):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root, repo = Path(directory) / "run", Path(directory) / "aim"
            source(root, [row(1), row(2)])
            factory = fake_factory()
            bridge = AimBridge(root, repo, factory)
            original = factory.track
            def broken(run, **point):
                original(run, **point)
                raise RuntimeError("simulated observer crash")
            with patch.object(factory, "track", broken):
                with self.assertRaisesRegex(RuntimeError, "observer crash"):
                    bridge.sync()
            old_hash = bridge.run.hash
            saved = json.loads(bridge.path.read_text())
            self.assertTrue(saved["dirty"])
            bridge.close()
            bridge = AimBridge(root, repo, factory)
            bridge.sync()
            self.assertNotEqual(bridge.run.hash, old_hash)
            points = json.loads((repo / "fake-aim.json").read_text())[bridge.run.hash]["points"]
            self.assertEqual([p["step"] for p in points if p["name"] == "loss"], [1, 2])
            bridge.close()

    def test_source_identity_change_starts_an_independent_view(self):
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root, repo = Path(directory) / "run", Path(directory) / "aim"
            source(root, [row(1)])
            bridge = AimBridge(root, repo, fake_factory())
            bridge.sync()
            old_hash = bridge.run.hash
            source(root, [row(1)], identity="different-model")
            bridge.sync()
            self.assertNotEqual(bridge.run.hash, old_hash)
            self.assertEqual(bridge.saved["source_run_identity"], "different-model")
            bridge.close()

    def test_monitor_failure_does_not_mask_training_result_or_exception(self):
        with TemporaryDirectory() as directory:
            from types import SimpleNamespace
            root = Path(directory)
            config = SimpleNamespace(output_dir=root / "run", prepared_root=root / "orders", dataset_root=root / "data")
            with contextlib.redirect_stderr(io.StringIO()), patch("training.aim_monitor.subprocess.Popen", side_effect=OSError("missing Aim")):
                with monitor(config, repo=root / "aim"):
                    result = 42
                self.assertEqual(result, 42)
                with self.assertRaisesRegex(RuntimeError, "training failed"):
                    with monitor(config, repo=root / "aim"):
                        raise RuntimeError("training failed")
            with contextlib.redirect_stderr(io.StringIO()), patch("training.aim_monitor.subprocess.Popen") as start:
                with monitor(config, repo=config.output_dir / "aim"):
                    pass
                start.assert_not_called()

    def test_monitor_preserves_the_venv_python_symlink(self):
        from types import SimpleNamespace
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            executable = root / "venv-python"
            executable.symlink_to(sys.executable)
            config = SimpleNamespace(output_dir=root / "run", prepared_root=root / "orders", dataset_root=root / "data")
            with patch("training.aim_monitor.subprocess.Popen") as start:
                start.return_value.poll.return_value = 0
                start.return_value.returncode = 0
                with monitor(config, python=executable, repo=root / "aim"):
                    pass
                self.assertEqual(start.call_args.args[0][0], str(executable.absolute()))

    def test_standalone_process_waits_for_logs_and_drains_on_stop(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            fake = root / "sdk"
            fake.mkdir()
            (fake / "aim.py").write_text(FAKE_AIM)
            run, repo, stop = root / "run", root / "aim", root / "stop"
            env = {**os.environ, "PYTHONPATH": str(fake) + os.pathsep + str(ROOT)}
            command = [sys.executable, "-m", "training.aim_tracking", "--run-dir", str(run),
                       "--repo", str(repo), "--follow", "--poll-seconds", ".02", "--stop-file", str(stop)]
            with (root / "observer.log").open("w") as output:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
                try:
                    source(run, [row(1)], status="complete")
                    stop.touch()
                    self.assertEqual(process.wait(timeout=10), 0)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
            saved = json.loads(bridge_paths(run, repo)["state"].read_text())
            self.assertEqual(saved["last_step"], 1)
            self.assertFalse(saved["dirty"])

    def test_live_observer_rolls_back_and_excludes_duplicate_writers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            sdk = root / "sdk"
            sdk.mkdir()
            (sdk / "aim.py").write_text(FAKE_AIM)
            run, repo, stop = root / "run", root / "aim", root / "stop"
            source(run, [row(1), row(2)])
            env = {**os.environ, "PYTHONPATH": str(sdk) + os.pathsep + str(ROOT)}
            command = [sys.executable, "-m", "training.aim_tracking", "--run-dir", str(run),
                       "--repo", str(repo), "--follow", "--poll-seconds", ".02", "--stop-file", str(stop)]
            def wait_for(predicate):
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    if predicate():
                        return
                    time.sleep(.02)
                self.fail("observer did not reach the expected state")
            state = bridge_paths(run, repo)["state"]
            with (root / "observer.log").open("w") as output:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
                try:
                    wait_for(lambda: state.exists() and json.loads(state.read_text())["last_step"] == 2)
                    duplicate = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=10)
                    self.assertNotEqual(duplicate.returncode, 0)
                    self.assertIn("already following", duplicate.stderr)
                    replacement = run / "replacement"
                    replacement.write_text(json.dumps(row(1)) + "\n")
                    replacement.replace(run / "metrics.jsonl")
                    wait_for(lambda: json.loads(state.read_text())["revision"] == 1)
                    stop.touch()
                    self.assertEqual(process.wait(timeout=10), 0)
                finally:
                    if process.poll() is None:
                        process.kill()
                        process.wait()
            db = json.loads((repo / "fake-aim.json").read_text())
            current = [value for value in db.values() if value["params"]["bridge_current"]]
            self.assertEqual(len(current), 1)
            self.assertEqual({p["step"] for p in current[0]["points"]}, {1})

    def test_final_cli_keeps_training_and_resume_bitwise_identical(self):
        try:
            import torch
            import mup
            import numpy as np
        except ImportError:
            self.skipTest("Torch and mup required only for the trainer integration test")
        from test_final_pretraining import fixture
        from test_pretraining import snapshot, assert_nested
        from training.final_data import prepare
        from training.final_main import main
        from training.final_training import run_final
        torch.set_num_threads(1)
        with TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            config = fixture(root)
            prepare(config)
            run_final(config, device="cpu")
            expected = snapshot(config)
            tracked = replace(config, output_dir=str(root / "tracked"))
            config_path = root / "config.json"
            config_path.write_text(json.dumps(tracked.to_dict()))
            sdk = root / "sdk"
            sdk.mkdir()
            (sdk / "aim.py").write_text(FAKE_AIM)
            repo = root / "aim"
            args = ["--config", str(config_path), "train", "--device", "cpu", "--aim",
                    "--aim-python", sys.executable, "--aim-repo", str(repo)]
            with patch.dict(os.environ, {"PYTHONPATH": str(sdk) + os.pathsep + str(ROOT)}):
                self.assertEqual(main([*args, "--max-steps", "3"]), 0)
                self.assertEqual(main([*args, "--resume"]), 0)
            actual = snapshot(tracked)
            for key in ("model", "optimizer", "scheduler", "cursors", "python_rng", "torch_rng", "last_validation"):
                assert_nested(self, expected[key], actual[key])
            self.assertEqual(expected["numpy_rng"][0], actual["numpy_rng"][0])
            np.testing.assert_array_equal(expected["numpy_rng"][1], actual["numpy_rng"][1])
            self.assertEqual(expected["numpy_rng"][2:], actual["numpy_rng"][2:])
            db = json.loads((repo / "fake-aim.json").read_text())
            current = [value for value in db.values() if value["params"]["bridge_current"]]
            self.assertEqual(len(current), 1)
            losses = [p for p in current[0]["points"] if p["name"] == "loss" and p["context"]["subset"] == "train"]
            self.assertEqual([p["step"] for p in losses], list(range(1, 9)))
            self.assertEqual(current[0]["params"]["training"]["status"], "complete")
            self.assertEqual(current[0]["params"]["checkpoint_policy"]["checkpoint_interval"], tracked.checkpoint_interval)

    @unittest.skipUnless(os.environ.get("DMT_TEST_AIM_PYTHON"), "optional real Aim SDK environment not selected")
    def test_real_aim_sdk_round_trip_restart_and_rollback(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            source(root / "run", [row(1), row(2)], status="complete")
            script = '''
import json, sys
from pathlib import Path
from aim import Run
from training.aim_tracking import AimBridge
root = Path(sys.argv[1])
b = AimBridge(root / "run", root / "aim", Run)
b.sync()
first = b.run.hash
def values(bridge):
    metric = next(m for m in bridge.run.metrics() if m.name == "loss")
    steps, columns = metric.data.numpy()
    return steps.tolist(), columns[0].tolist()
assert values(b) == ([1, 2], [2.0, 2.0])
b.close()
b = AimBridge(root / "run", root / "aim", Run)
b.sync()
assert b.run.hash == first
assert values(b) == ([1, 2], [2.0, 2.0])
p = root / "run" / "metrics.jsonl"
replacement = p.with_suffix(".replacement")
replacement.write_text(p.read_text().splitlines()[0] + "\\n")
replacement.replace(p)
b.sync()
assert b.run.hash != first
assert values(b) == ([1], [2.0])
b.close()
print("REAL_AIM_SDK_PASS")
'''
            result = subprocess.run([os.environ["DMT_TEST_AIM_PYTHON"], "-c", script, str(root)],
                                    cwd=ROOT, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("REAL_AIM_SDK_PASS", result.stdout)
            # Exercise the actual lifecycle launcher and the dedicated venv
            # executable, rather than importing Aim in this test's Python.
            from types import SimpleNamespace
            config = SimpleNamespace(output_dir=root / "run", prepared_root=root / "orders", dataset_root=root / "data")
            with contextlib.redirect_stdout(io.StringIO()):
                with monitor(config, python=os.environ["DMT_TEST_AIM_PYTHON"], repo=root / "aim"):
                    with (root / "run/metrics.jsonl").open("a") as output:
                        output.write(json.dumps(row(2)) + "\n")
            receipt = json.loads(bridge_paths(root / "run", root / "aim")["state"].read_text())
            self.assertEqual(receipt["last_step"], 2)
            self.assertFalse(receipt["dirty"])


if __name__ == "__main__":
    unittest.main()
