"""Log integrity, metric separation, bounded payloads and HTTP read-only contract."""

import hashlib
import fcntl
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from monitoring.demo import create_demo
from monitoring.logs import RunLog, RunStore, TailReader, exclusive_run_locks, reduce_points, training_process
from monitoring.server import create_app


def row(step, **values):
    return {"event": "train", "step": step, "tokens_seen": step * 100,
            "stage": "base4k", "loss": 5. - step / 10, **values}


def write_rows(path, rows):
    path.write_text("".join(json.dumps(value) + "\n" for value in rows))


class LogTests(unittest.TestCase):
    def test_partial_line_appends_and_unchanged_poll_does_not_reopen(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            write_rows(path, [row(1)])
            reader = TailReader(path); reader.refresh()
            second = json.dumps(row(2, stage="한국어")) .encode()
            with path.open("ab") as stream:
                stream.write(second[:30])
            reader.refresh()
            self.assertEqual([r["step"] for r in reader.rows], [1])
            with path.open("ab") as stream:
                stream.write(second[30:] + b"\n")
            reader.refresh()
            self.assertEqual([r["step"] for r in reader.rows], [1, 2])
            with patch.object(Path, "open", side_effect=AssertionError("unchanged log was reread")):
                reader.refresh()

    def test_truncate_replace_and_same_size_rewrite_drop_rolled_back_points(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            write_rows(path, [row(1), row(2), row(3)])
            reader = TailReader(path); reader.refresh()
            write_rows(path, [row(1)])
            reader.refresh(); self.assertEqual(len(reader.rows), 1)
            replacement = path.with_suffix(".part")
            write_rows(replacement, [row(1), row(4)])
            replacement.replace(path)
            reader.refresh(); self.assertEqual([r["step"] for r in reader.rows], [1, 4])
            write_rows(path, [row(1), row(5)])
            reader.refresh(); self.assertEqual([r["step"] for r in reader.rows], [1, 5])

    def test_bad_lines_nonfinite_values_and_append_rollback(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.jsonl"
            write_rows(path, [row(1), row(3, loss=float("nan"))])
            with path.open("a") as stream:
                stream.write('invalid json\n{"event":"train","step":null}\n')
            reader = TailReader(path); reader.refresh()
            self.assertEqual(reader.invalid_lines, 1)
            self.assertIsNone(reader.rows[-1]["loss"])
            with path.open("a") as stream:
                stream.write(json.dumps(row(2)) + "\n")
            reader.refresh()
            self.assertEqual([r["step"] for r in reader.rows], [1, 2])

    def test_event_stage_context_and_group_separation_and_duplicate_steps(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            write_rows(root / "metrics.jsonl", [row(1), row(1, loss=4.8), row(2),
                row(3, stage="extend8k", loss=10.),
                {**row(2, loss=4.), "event": "validation", "context": 4096},
                {**row(3, stage="extend8k", loss=3.8), "event": "validation", "context": 4096},
                {**row(3, stage="extend8k", loss=3.2), "event": "validation_long", "context": 8192},
                {**row(2), "event": "validation_groups", "groups": {"ko": {"loss": 4., "tokens": 100}, "none": None}},
                {**row(4), "event": "validation_groups", "groups": {"ko": {"loss": 3.5, "tokens": 100}}}])
            run = RunLog(root, "test")
            train = run.series(smooth=2)
            self.assertEqual(train["curves"][0]["points"], [[1, 4.8], [2, 4.8]])
            self.assertEqual(train["curves"][1]["smoothed"], [[3, 10.]])
            self.assertEqual(run.series(subset="validation", context=8192)["curves"][0]["points"], [[3, 3.2]])
            self.assertEqual(len(run.series(subset="validation", context=4096)["curves"]), 2)
            self.assertEqual(run.series(subset="validation", group="ko", axis="tokens")["curves"][0]["points"], [[200, 4.], [400, 3.5]])
            table = run.group_table()
            self.assertEqual(len(table), 1); self.assertEqual(table[0]["delta"], -.5)
            self.assertEqual(run.series(start=1.5, end=2.5)["curves"][0]["points"], [[2, 4.8]])

    def test_payload_limit_preserves_spikes_and_endpoints(self):
        points = [[i, float(i % 5)] for i in range(10000)]
        points[5821][1] = 999.; points[7202][1] = -999.
        reduced = reduce_points(points, 1200)
        self.assertLessEqual(len(reduced), 1200)
        self.assertEqual(reduced[0], points[0]); self.assertEqual(reduced[-1], points[-1])
        self.assertIn(points[5821], reduced); self.assertIn(points[7202], reduced)

    def test_summary_uses_saved_plan_and_never_extrapolates_future_phase_speed(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "state.json").write_text(json.dumps({"status": "running", "step": 2,
                "total_steps": 20, "planned_train_tokens": 2000,
                "run_spec": {"plan": {"budget": {"tokens_per_update": 100},
                "stages": [{"name": "base4k", "updates": 2, "sequence_length": 4096},
                           {"name": "extend8k", "updates": 18, "sequence_length": 8192}]}}}))
            write_rows(root / "metrics.jsonl", [row(2, train_tokens_per_second=100.)])
            snapshot = RunLog(root, "test").snapshot()
            self.assertEqual(snapshot["stage"], "extend8k")
            self.assertTrue(snapshot["stages"][1]["current"])
            self.assertIsNone(snapshot["stage_eta_train_seconds"])
            self.assertEqual(snapshot["total_steps"], 20)


class ActiveRunHelper:
    def activate(self, run):
        stream = (run / "run.lock").open("a")
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        self.addCleanup(stream.close)
        process = patch("monitoring.logs.training_process", return_value=1)
        process.start(); self.addCleanup(process.stop)
        return stream


class ActiveRunTests(ActiveRunHelper, unittest.TestCase):
    def test_native_and_nfs_whole_file_write_locks_are_recognized(self):
        content = ("1: FLOCK ADVISORY WRITE 101 00:2f:11 0 EOF\n"
                   "2: POSIX ADVISORY WRITE 202 00:2f:12 0 EOF\n"
                   "3: POSIX ADVISORY WRITE 303 00:2f:13 10 20\n"
                   "4: FLOCK ADVISORY READ 404 00:2f:14 0 EOF\n"
                   "5: -> FLOCK ADVISORY WRITE 505 00:2f:15 0 EOF\n")
        with patch.object(Path, "read_text", return_value=content):
            locks = exclusive_run_locks()
        self.assertEqual(sorted(locks.values()), [101, 202])

    def test_stale_running_and_stopped_runs_never_become_current(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name, status in (("old", "running"), ("stopped", "stopped"), ("finished", "complete")):
                run = root / name; run.mkdir()
                write_rows(run / "metrics.jsonl", [row(100)])
                (run / "state.json").write_text(json.dumps({"status": status}))
            store = RunStore(root)
            self.assertEqual(store.listing()["runs"], [])
            active = root / "live"; active.mkdir()
            write_rows(active / "metrics.jsonl", [row(1)])
            stream = self.activate(active)
            store.discovered = -float("inf")
            catalog = store.listing()
            self.assertEqual([r["name"] for r in catalog["runs"]], ["live"])
            key = catalog["runs"][0]["id"]
            # Observing must not acquire even a transient shared trainer lock.
            with patch("fcntl.flock", side_effect=AssertionError("observer acquired a trainer lock")):
                self.assertEqual(store.get(key).snapshot()["step"], 1)
            stream.close()
            self.assertEqual(store.listing()["runs"], [])
            with self.assertRaises(KeyError):
                store.get(key)

    def test_newest_active_process_wins_and_old_endpoint_is_blocked(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            entries, starts = {}, {101: 100, 202: 200}
            for name, pid, step in (("old", 101, 50), ("new", 202, 1)):
                run = root / name; run.mkdir()
                write_rows(run / "metrics.jsonl", [row(step)])
                (run / "run.lock").touch()
                stat = (run / "run.lock").stat()
                entries[(stat.st_dev, stat.st_ino)] = pid
            store = RunStore(root)
            with patch("monitoring.logs.exclusive_run_locks", return_value=entries), patch("monitoring.logs.training_process", side_effect=starts.get):
                catalog = store.listing()
                self.assertEqual(catalog["active_count"], 2)
                self.assertEqual([r["name"] for r in catalog["runs"]], ["new"])
                old_key = next(k for k, r in store.runs.items() if r.label == "old")
                with self.assertRaises(KeyError): store.get(old_key)
                # On exit, follow the remaining live trainer rather than history.
                starts[202] = None
                self.assertEqual(store.listing()["runs"][0]["name"], "old")

    def test_current_trainer_can_be_detected_before_first_state_or_log(self):
        with TemporaryDirectory() as directory:
            root = Path(directory); run = root / "starting"; run.mkdir()
            self.activate(run)
            store = RunStore(root)
            key = store.listing()["runs"][0]["id"]
            self.assertEqual(store.get(key).snapshot()["records"], 0)

    def test_process_filter_excludes_migration_and_profile_even_with_train_argument(self):
        cases = [(["python", "-u", "-m", "training.yarn_main", "--config", "c.json", "train", "--resume"], True),
                 (["python", "-m", "training.final_main", "--config=c.json", "train"], True),
                 (["python", "-m", "training.main", "train"], True),
                 (["python", "-m", "training.yarn_main", "migrate", "--source-run", "train"], False),
                 (["python", "-m", "training.yarn_main", "profile-mixed", "--stage", "train"], False),
                 (["python", "-m", "training.wandb_tracking", "--follow", "train"], False)]
        stat = "1 (test process) " + " ".join(["0"] * 19 + ["12345"])
        for args, expected in cases:
            with self.subTest(args=args), patch.object(Path, "read_bytes", return_value="\0".join(args).encode()), patch.object(Path, "read_text", return_value=stat):
                self.assertEqual(training_process(1), 12345 if expected else None)

    def test_recompile_limit_launcher_is_detected_without_executing_its_code(self):
        launcher = (Path(__file__).resolve().parents[2] / "scripts/run_pretraining_yarn_ngc.sh").read_text()
        code = launcher.split("-u -c '\n", 1)[1].split("\n' --config", 1)[0]
        cases = [(["--config", "c.json", "train", "--resume"], True),
                 (["--config=c.json", "train"], True),
                 (["--config", "c.json", "profile-mixed", "--stage", "train"], False),
                 (["migrate", "--source-run", "train"], False)]
        stat = "1 (test process) " + " ".join(["0"] * 19 + ["12345"])
        for tail, expected in cases:
            args = ["python", "-u", "-c", code, *tail]
            with self.subTest(tail=tail), patch.object(Path, "read_bytes", return_value="\0".join(args).encode()), patch.object(Path, "read_text", return_value=stat):
                self.assertEqual(training_process(1), 12345 if expected else None)
        for source in ("print('training.yarn_main')", "from training.yarn_main import main", "invalid python!", "from training.yarn_main import main\nraise SystemExit(main())\nprint('observer')"):
            args = ["python", "-c", source, "train"]
            with self.subTest(source=source), patch.object(Path, "read_bytes", return_value="\0".join(args).encode()):
                self.assertIsNone(training_process(1))

    def test_unavailable_process_inspection_never_falls_back_to_history(self):
        with TemporaryDirectory() as directory:
            root = Path(directory); write_rows(root / "metrics.jsonl", [row(100)])
            with patch("monitoring.logs.exclusive_run_locks", side_effect=PermissionError):
                result = RunStore(run_dirs=[root]).listing()
                self.assertEqual(result["detection"], "unavailable")
                self.assertEqual(result["runs"], [])


class HTTPTests(ActiveRunHelper, unittest.TestCase):
    def test_readonly_routes_do_not_expose_files_or_mutate_source(self):
        with TemporaryDirectory() as directory:
            root = Path(directory); run = root / "run"; run.mkdir()
            write_rows(run / "metrics.jsonl", [row(1, parameter_group_lrs=[.001, .000125])])
            (run / "state.json").write_text(json.dumps({"status": "stopped", "run_spec": {
                "config": {}, "private": "DO_NOT_EXPOSE", "source_sha256": {"secret": "PRIVATE_HASH"}}}))
            (root / ".env").write_text("SECRET_VALUE_DO_NOT_EXPOSE")
            (run / "checkpoint.pt").write_bytes(b"NEVER_OPEN_TENSORS")
            self.activate(run)
            before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
            client = TestClient(create_app(RunStore(root), allowed_hosts=["testserver"]))
            catalog = client.get("/api/runs").json(); key = catalog["runs"][0]["id"]
            for url in ("/", "/docs", "/docs.css", "/model-architecture.svg", "/sink-attention.svg",
                        "/app.js", "/style.css", f"/api/runs/{key}", f"/api/runs/{key}/groups",
                        f"/api/runs/{key}/series", f"/api/runs/{key}/series?metric=parameter_group_lr_1"):
                response = client.get(url); self.assertEqual(response.status_code, 200, url)
                self.assertNotIn("DO_NOT_EXPOSE", response.text)
                self.assertNotIn("PRIVATE_HASH", response.text)
                self.assertNotIn("NEVER_OPEN_TENSORS", response.text)
            for url in ("/.env", "/checkpoint.pt", "/api/runs/unknown", "/api/runs/../../.env", "/redoc", "/openapi.json", "/docs/.env"):
                self.assertEqual(client.get(url).status_code, 404, url)
            for method in (client.post, client.put, client.delete, client.patch):
                self.assertEqual(method(f"/api/runs/{key}").status_code, 405)
            self.assertEqual(client.get(f"/api/runs/{key}/series?axis=bad").status_code, 422)
            self.assertEqual(client.get(f"/api/runs/{key}/series?start=10&end=1").status_code, 422)
            self.assertEqual(client.get(f"/api/runs/{key}/series?start=nan").status_code, 422)
            self.assertEqual(client.get("/", headers={"host": "evil.example"}).status_code, 400)
            after = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
            self.assertEqual(before, after)

    def test_symlink_escape_is_rejected_and_empty_root_is_valid(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "root"; root.mkdir()
            outside = Path(directory) / "outside"; outside.mkdir()
            write_rows(outside / "metrics.jsonl", [row(99)])
            (root / "escape").symlink_to(outside, target_is_directory=True)
            store = RunStore(root)
            self.assertEqual(store.listing()["runs"], [])
            run = root / "legit"; run.mkdir(); (run / "metrics.jsonl").symlink_to(outside / "metrics.jsonl")
            store.discovered = -float("inf")
            self.activate(run)
            key = store.listing()["runs"][0]["id"]
            client = TestClient(create_app(store, allowed_hosts=["testserver"]))
            self.assertEqual(client.get(f"/api/runs/{key}").status_code, 503)

    def test_demo_is_labeled_and_all_main_views_have_real_response_data(self):
        with create_demo() as directory:
            store = RunStore(run_dirs=[Path(directory) / "exp21_demo"], demo=True)
            client = TestClient(create_app(store, allowed_hosts=["testserver"]))
            catalog = client.get("/api/runs").json(); self.assertTrue(catalog["demo"])
            key = catalog["runs"][0]["id"]
            snapshot = client.get(f"/api/runs/{key}").json()
            self.assertTrue(snapshot["demo"]); self.assertEqual(len(snapshot["stages"]), 4)
            self.assertTrue(snapshot["stage_checkpoints"])
            for query in ("metric=loss", "metric=base_lr", "metric=peak_reserved_bytes", "subset=validation&context=32768",
                          "subset=validation&group=ko&context=4096", "metric=parameter_group_lr_2"):
                response = client.get(f"/api/runs/{key}/series?{query}")
                self.assertEqual(response.status_code, 200); self.assertTrue(response.json()["curves"])


if __name__ == "__main__":
    unittest.main()
