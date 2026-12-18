"""W&B history recovery, lifecycle isolation and optional real offline SDK."""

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
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from training.tracking_metrics import metric_points
from training.wandb_monitor import monitor
from training.wandb_tracking import WandbBridge, bridge_paths, load_environment, point_key, row_metrics, state_stamp, validate_environment

ROOT = Path(__file__).resolve().parents[1]
ENV = {"WANDB_PROJECT": "test-project", "WANDB_MODE": "online"}

FAKE_WANDB = '''
import json
from pathlib import Path
class Settings:
    def __init__(self, **kwargs):
        pass
class Run:
    def __init__(self, **kwargs):
        self.path = Path(kwargs["dir"]) / "fake-wandb.json"
        self.db = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.id = kwargs["id"]
        self.url = "https://example.invalid/" + self.id
        self.db.setdefault(self.id, {"points": [], "summary": {}, "name": kwargs["name"], "definitions": []})
        self.summary = self.db[self.id]["summary"]
        self.save()
    def save(self):
        p = self.path.with_suffix(".part")
        p.write_text(json.dumps(self.db))
        p.replace(self.path)
    def log(self, values):
        self.db[self.id]["points"].append(values)
        self.save()
    def define_metric(self, *args, **kwargs):
        self.db[self.id]["definitions"].append([args, kwargs])
    def finish(self, **kwargs):
        self.save()
def init(**kwargs):
    return Run(**kwargs)
'''


def fake_sdk():
    namespace = {}
    exec(FAKE_WANDB, namespace)
    return SimpleNamespace(**{k: namespace[k] for k in ("Settings", "init", "Run")})


def row(step, loss=2.):
    return {"event": "train", "step": step, "stage": "base4k", "loss": loss, "tokens_seen": step * 1048576}


def source(path, rows):
    path.mkdir(parents=True, exist_ok=True)
    (path / "state.json").write_text(json.dumps({"run_identity": "test-identity", "step": rows[-1]["step"] if rows else 0}))
    (path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def replace_rows(path, rows):
    p = path / "replacement"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    p.replace(path / "metrics.jsonl")


class WandbTrackingTests(unittest.TestCase):
    def setUp(self):
        self.environment = patch.dict(os.environ, ENV, clear=True)
        self.environment.start()
        self.output = contextlib.redirect_stdout(io.StringIO())
        self.output.__enter__()

    def tearDown(self):
        self.output.__exit__(None, None, None)
        self.environment.stop()

    def test_dotenv_priority_allowlist_and_no_shell_execution(self):
        try:
            import dotenv
        except ImportError:
            self.skipTest("python-dotenv is required only for dotenv parsing")
        with TemporaryDirectory() as d:
            p = Path(d) / ".env"
            p.write_text('WANDB_PROJECT="new-project"\nWANDB_API_KEY="private-test-key"\nWANDB_LOG_MODEL=false\nWANDB_WATCH=false\nOTHER_VARIABLE=ignored\nWANDB_NOT_SHELL="$(touch should-never-exist)"\n')
            load_environment(p)
            validate_environment()
            self.assertEqual(os.environ["WANDB_PROJECT"], "new-project")
            self.assertEqual(os.environ["WANDB_API_KEY"], "private-test-key")
            self.assertNotIn("OTHER_VARIABLE", os.environ)
            self.assertEqual(os.environ["WANDB_NOT_SHELL"], "$(touch should-never-exist)")
            os.environ["WANDB_WATCH"] = "all"
            with self.assertRaisesRegex(ValueError, "must be false"):
                validate_environment()

    def test_all_aim_scalars_and_contexts_are_preserved(self):
        rows = [{**row(4), "base_lr": .001, "parameter_group_lrs": [.001, .000125],
                 "parameter_group_weight_decays": [0., .1], "peak_reserved_bytes": 147e9,
                 "sink_logit_min": -.001, "grad_norm_before_clip": 1.5,
                 "activation_checkpointing": False, "nonfinite": float("nan")},
                {"event": "validation", "step": 4, "stage": "base4k", "context": 4096, "loss": 2., "tokens": 32},
                {"event": "validation_long_groups", "step": 4, "stage": "extend32k", "context": 32768,
                 "groups": {"ko": {"loss": 1.5, "tokens": 32768}, "missing": None}}]
        for value in rows:
            points = list(metric_points(value))
            payload = row_metrics(value)
            self.assertEqual(len(payload), len(points) + 1)
            for p in points:
                self.assertEqual(payload[point_key(p)], p["value"])
        self.assertEqual(row_metrics({"event": "stage_start", "step": 0}), {})
        self.assertIn("validation/extend32k/context_32768/groups/ko/loss", row_metrics(rows[-1]))

    def test_backfill_partial_lines_clean_resume_and_same_step_validation(self):
        with TemporaryDirectory() as d:
            run, local = Path(d) / "run", Path(d) / "tracking"
            validation = {"event": "validation", "step": 1, "stage": "base4k", "loss": 3.}
            source(run, [row(1), validation])
            sdk = fake_sdk()
            b = WandbBridge(run, local, sdk); b.sync()
            first = b.run.id
            raw = json.dumps(row(2))
            with (run / "metrics.jsonl").open("a") as f:
                f.write(raw[:10])
            b.sync()
            self.assertEqual(b.saved["rows"], 2)
            with (run / "metrics.jsonl").open("a") as f:
                f.write(raw[10:] + "\n")
            b.sync(); b.close()
            b = WandbBridge(run, local, sdk); b.sync()
            self.assertEqual(b.run.id, first)
            replace_rows(run, [row(1), validation, row(2), row(3)])
            b.sync(); b.close()
            db = json.loads((local / "fake-wandb.json").read_text())[first]
            self.assertEqual([p["train/global_step"] for p in db["points"]], [1, 1, 2, 3])
            self.assertEqual(db["name"], "pretraining_v1")
            self.assertEqual(db["definitions"][1][1]["step_metric"], "train/global_step")
            self.assertTrue(b.saved["clean_shutdown"])

    def test_rollback_replays_only_valid_history(self):
        with TemporaryDirectory() as d:
            run, local = Path(d) / "run", Path(d) / "tracking"
            source(run, [row(1), row(2), row(3)])
            b = WandbBridge(run, local, fake_sdk()); b.sync()
            first = b.run.id
            replace_rows(run, [row(1)])
            b.sync()
            current = b.run.id
            self.assertNotEqual(first, current)
            b.close()
            db = json.loads((local / "fake-wandb.json").read_text())
            self.assertFalse(db[first]["summary"]["bridge_current"])
            self.assertEqual([p["train/global_step"] for p in db[current]["points"]], [1])

    def test_uncertain_delivery_forces_full_replay(self):
        with TemporaryDirectory() as d:
            run, local = Path(d) / "run", Path(d) / "tracking"
            source(run, [row(1), row(2)])
            sdk = fake_sdk(); b = WandbBridge(run, local, sdk)
            original = sdk.Run.log
            def broken(instance, values):
                original(instance, values)
                raise RuntimeError("simulated delivery failure")
            with patch.object(sdk.Run, "log", broken), self.assertRaises(RuntimeError):
                b.sync()
            first = b.run.id
            b.close()
            self.assertFalse(b.saved["clean_shutdown"])
            b = WandbBridge(run, local, sdk); b.sync()
            self.assertNotEqual(first, b.run.id)
            self.assertEqual(b.saved["rows"], 2)
            b.close()

    def test_project_change_creates_new_run_without_publishing_env(self):
        with TemporaryDirectory() as d:
            run, local = Path(d) / "run", Path(d) / "tracking"
            source(run, [row(1)])
            sdk = fake_sdk(); b = WandbBridge(run, local, sdk); b.sync()
            first = b.run.id; b.close()
            os.environ.update(WANDB_PROJECT="other-project", WANDB_API_KEY="test-private-key")
            b = WandbBridge(run, local, sdk); b.sync(); b.close()
            self.assertNotEqual(first, b.saved["wandb_run_id"])
            self.assertNotIn("test-private-key", b.path.read_text())

    def test_live_process_waits_for_restore_and_rejects_duplicate_writer(self):
        with TemporaryDirectory() as d:
            root = Path(d); sdk = root / "sdk"; sdk.mkdir()
            (sdk / "wandb.py").write_text(FAKE_WANDB)
            run, local, stop = root / "run", root / "tracking", root / "stop"
            source(run, [row(1), row(2), row(3)])
            env = {**os.environ, "PYTHONPATH": str(sdk) + os.pathsep + str(ROOT)}
            command = [sys.executable, "-u", "-m", "training.wandb_tracking", "--run-dir", str(run),
                       "--local-root", str(local), "--env-file", str(root / "absent.env"),
                       "--follow", "--poll-seconds", ".02", "--stop-file", str(stop),
                       "--wait-state", json.dumps(state_stamp(run / "state.json"))]
            def wait_for(predicate):
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    if predicate():
                        return
                    time.sleep(.02)
                self.fail("observer did not reach expected state")
            log = root / "observer.log"
            with log.open("w") as output:
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=output, stderr=subprocess.STDOUT)
                try:
                    wait_for(lambda: "waiting for checkpoint restore" in log.read_text())
                    self.assertFalse((local / "fake-wandb.json").exists())
                    duplicate = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True, timeout=10)
                    self.assertNotEqual(duplicate.returncode, 0)
                    self.assertIn("already following", duplicate.stderr)
                    replace_rows(run, [row(1)])
                    p = run / "state.part"; p.write_text(json.dumps({"run_identity": "test-identity", "step": 1})); p.replace(run / "state.json")
                    receipt = bridge_paths(run, local)["state"]
                    wait_for(lambda: receipt.exists() and json.loads(receipt.read_text())["last_step"] == 1)
                    with (run / "metrics.jsonl").open("a") as f:
                        f.write(json.dumps(row(2, loss=1.)) + "\n")
                    stop.touch()
                    self.assertEqual(process.wait(timeout=10), 0, log.read_text())
                finally:
                    if process.poll() is None:
                        process.kill(); process.wait()
            db = json.loads((local / "fake-wandb.json").read_text())
            self.assertEqual(len(db), 1)
            self.assertEqual([p["train/base4k/loss"] for p in next(iter(db.values()))["points"]], [2., 1.])

    def test_monitor_failures_do_not_interrupt_training(self):
        with TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            p = Path(d)
            config = SimpleNamespace(output_dir=p / "run", prepared_root=p / "orders", dataset_root=p / "data")
            with patch("training.wandb_monitor.subprocess.Popen", side_effect=OSError("missing SDK")):
                with monitor(config, local_root=p / "tracking"):
                    value = 42
                self.assertEqual(value, 42)
                with self.assertRaisesRegex(RuntimeError, "training failed"):
                    with monitor(config, local_root=p / "tracking"):
                        raise RuntimeError("training failed")
            with patch("training.wandb_monitor.subprocess.Popen") as start:
                with monitor(config, local_root=p / "data/wandb"):
                    pass
                start.assert_not_called()

    def test_monitor_keeps_venv_executable_and_passes_restore_gate(self):
        with TemporaryDirectory() as d, contextlib.redirect_stderr(io.StringIO()):
            root = Path(d)
            source(root / "run", [row(1)])
            selected = root / "venv-python"
            selected.symlink_to(sys.executable)
            config = SimpleNamespace(output_dir=root / "run", prepared_root=root / "orders", dataset_root=root / "data")
            with patch("training.wandb_monitor.subprocess.Popen", side_effect=OSError("not launched")) as start:
                with monitor(config, python=selected, local_root=root / "tracking", env_file=root / ".env"):
                    pass
            command = start.call_args.args[0]
            self.assertEqual(command[0], str(selected))
            self.assertEqual(json.loads(command[command.index("--wait-state") + 1]), state_stamp(root / "run/state.json"))
            self.assertEqual(command[command.index("--name") + 1], "pretraining_v1")

    def test_final_trainer_resume_backfills_without_changing_training(self):
        try:
            import torch
            import mup
            import numpy as np
        except ImportError:
            self.skipTest("Torch and mup needed for CPU trainer integration")
        from test_final_pretraining import fixture
        from test_pretraining import snapshot, assert_nested
        from training.final_data import prepare
        from training.final_main import main
        from training.final_training import run_final
        torch.set_num_threads(1)
        with TemporaryDirectory() as d:
            p = Path(d); config = fixture(p); prepare(config)
            run_final(config, device="cpu"); expected = snapshot(config)
            tracked = replace(config, output_dir=str(p / "tracked"))
            run_final(tracked, device="cpu", max_steps=3)
            path = p / "config.json"; path.write_text(json.dumps(tracked.to_dict()))
            sdk = p / "sdk"; sdk.mkdir(); (sdk / "wandb.py").write_text(FAKE_WANDB)
            local = p / "tracking"
            with patch.dict(os.environ, {"PYTHONPATH": str(sdk) + os.pathsep + str(ROOT)}):
                self.assertEqual(main(["--config", str(path), "train", "--device", "cpu", "--resume", "--wandb",
                    "--wandb-python", sys.executable, "--wandb-local-root", str(local),
                    "--wandb-env-file", str(p / "absent.env")]), 0)
            actual = snapshot(tracked)
            for key in ("model", "optimizer", "scheduler", "cursors", "python_rng", "torch_rng", "last_validation"):
                assert_nested(self, expected[key], actual[key])
            self.assertEqual(expected["numpy_rng"][0], actual["numpy_rng"][0])
            np.testing.assert_array_equal(expected["numpy_rng"][1], actual["numpy_rng"][1])
            self.assertEqual(expected["numpy_rng"][2:], actual["numpy_rng"][2:])
            db = json.loads((local / "fake-wandb.json").read_text())
            self.assertEqual(len(db), 1)
            record = next(iter(db.values()))
            points = [r for r in record["points"] if any(k.startswith("train/") and k.endswith("/loss") for k in r)]
            self.assertEqual([r["train/global_step"] for r in points], list(range(1, 9)))
            self.assertEqual(record["summary"]["training"]["status"], "complete")


class RealWandbTests(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("DMT_TEST_WANDB_PYTHON"), "optional real offline W&B environment not selected")
    def test_real_sdk_offline_history_contains_train_and_validation_at_same_step(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            source(root / "run", [row(1), {"event": "validation", "step": 1, "stage": "base4k", "loss": 3.}, row(2)])
            script = '''
import json, os, sys
from pathlib import Path
import wandb
from training.wandb_tracking import WandbBridge
root = Path(sys.argv[1])
b = WandbBridge(root / "run", root / "tracking", wandb)
b.sync(); first = b.run.id
summary = dict(b.run.summary)
assert summary["train/base4k/loss"] == 2., summary
assert summary["validation/base4k/context_4096/loss"] == 3., summary
assert summary["train/global_step"] == 2, summary
b.close()
files = list((root / "tracking").rglob("*.wandb"))
assert len(files) == 1, files
payload = files[0].read_bytes()
assert b"train/base4k/loss" in payload
assert b"validation/base4k/context_4096/loss" in payload
assert b.saved["rows"] == 3 and b.saved["clean_shutdown"]
b = WandbBridge(root / "run", root / "tracking", wandb); b.sync()
assert b.run.id != first  # offline SDK cannot resume an earlier offline session
b.close()
print("REAL_WANDB_OFFLINE_PASS")
'''
            env = {k: v for k, v in os.environ.items() if not k.startswith("WANDB_")}
            env.update(WANDB_MODE="offline", WANDB_PROJECT="dmt-offline-test", WANDB_CONFIG_DIR=str(root / "sdk-config"))
            result = subprocess.run([os.environ["DMT_TEST_WANDB_PYTHON"], "-c", script, str(root)], cwd=ROOT,
                                    env=env, capture_output=True, text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn("REAL_WANDB_OFFLINE_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
