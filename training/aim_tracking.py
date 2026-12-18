"""Mirror final-trainer JSONL metrics into Aim without importing Torch.

The source log remains authoritative. A rewritten prefix or an interrupted import
creates a new Aim view, so rolled-back updates never survive in the current view.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time


from .tracking_metrics import metric_points

DEFAULT_REPO = "training/aim"
DEFAULT_RUN = "training/runs/exp20_100b_32k"
MAPPING_VERSION = 1


def bridge_paths(run_dir, repo):
    key = hashlib.sha256(str(Path(run_dir).resolve()).encode()).hexdigest()[:24]
    root = Path(repo).resolve() / "bridges"
    return {name: root / f"{key}.{suffix}" for name, suffix in
            (("state", "json"), ("lock", "lock"), ("log", "log"))}


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w") as destination:
        json.dump(value, destination, ensure_ascii=False, allow_nan=False, indent=2)
        destination.write("\n")
        destination.flush()
        os.fsync(destination.fileno())
    os.replace(temporary, path)


class AimBridge:
    def __init__(self, run_dir, repo, run_factory, *, experiment=None):
        self.run_dir, self.repo = Path(run_dir).resolve(), Path(repo).resolve()
        self.experiment = experiment or self.run_dir.name
        self.path = bridge_paths(self.run_dir, self.repo)["state"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.saved = json.loads(self.path.read_text()) if self.path.exists() else None
        if self.saved is not None and (self.saved.get("format"), self.saved.get("version")) != ("dmt-aim-bridge", 1):
            raise ValueError("unsupported Aim bridge state")
        self.run_factory, self.run, self.file_id, self.digest = run_factory, None, None, None
        self.source, self.last_training, self.last_policy = None, None, None

    def _open_run(self, run_hash=None):
        return self.run_factory(run_hash=run_hash, repo=str(self.repo), experiment=self.experiment,
                                force_resume=False, system_tracking_interval=None,
                                log_system_params=False, capture_terminal_logs=False)

    def _new_view(self, source, reason):
        previous = self.saved["aim_run_hash"] if self.saved else None
        revision = self.saved["revision"] + 1 if self.saved else 0
        if previous:
            if self.run is None:
                self.run = self._open_run(previous)
            self.run["bridge_current"] = False
            self.run["superseded_reason"] = reason
            self.run["observer_status"] = "superseded"
            self.run.close()
        self.run = self._open_run()
        self.run.name = f"{self.experiment} / view {revision}"
        self.run["bridge_current"] = True
        self.run["observer_status"] = "following"
        self.run["source_run_dir"] = str(self.run_dir)
        self.run["source_run_identity"] = source["run_identity"]
        self.run["bridge_revision"] = revision
        self.run["previous_aim_run"] = previous
        self.run["view_reason"] = reason
        self.run["run_spec"] = source.get("run_spec", {})
        self.digest = hashlib.sha256()
        self.file_id, self.last_training, self.last_policy = None, None, None
        self.saved = {"format": "dmt-aim-bridge", "version": 1, "mapping_version": MAPPING_VERSION,
                      "source_run_dir": str(self.run_dir), "source_run_identity": source["run_identity"],
                      "aim_run_hash": self.run.hash, "revision": revision, "offset": 0,
                      "prefix_sha256": self.digest.hexdigest(), "rows": 0, "dirty": False,
                      "last_step": 0}
        write_json(self.path, self.saved)
        print(f"Aim view {self.run.hash} ({reason}); source {self.run_dir}", flush=True)

    def _prefix_matches(self, stream):
        remaining, digest = self.saved["offset"], hashlib.sha256()
        stream.seek(0)
        while remaining:
            chunk = stream.read(min(remaining, 1024 * 1024))
            if not chunk:
                return False
            digest.update(chunk)
            remaining -= len(chunk)
        if digest.hexdigest() != self.saved["prefix_sha256"]:
            return False
        self.digest = digest
        return True

    def sync(self, *, limit=1000):
        """Import complete lines only. Return True when there may be more rows."""
        source_path, metrics_path = self.run_dir / "state.json", self.run_dir / "metrics.jsonl"
        if not source_path.exists() or not metrics_path.exists():
            return False
        source = json.loads(source_path.read_text())
        if not isinstance(source.get("run_identity"), str):
            raise ValueError("source is missing the final trainer run identity")
        self.source = source
        with metrics_path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            file_id = (info.st_dev, info.st_ino)
            reason = None
            if self.saved is None:
                reason = "first-import"
            elif (self.saved["source_run_identity"] != source["run_identity"]
                  or self.saved["source_run_dir"] != str(self.run_dir)
                  or self.saved["mapping_version"] != MAPPING_VERSION):
                reason = "source-identity-changed"
            elif self.saved["dirty"]:
                reason = "interrupted-import"
            elif (file_id != self.file_id or info.st_size < self.saved["offset"]) and not self._prefix_matches(stream):
                reason = "source-log-rewritten"
            if reason:
                self._new_view(source, reason)
            elif self.run is None:
                self.run = self._open_run(self.saved["aim_run_hash"])
                self.run["bridge_current"] = True
                self.run["observer_status"] = "following"
            self.file_id = file_id
            stream.seek(self.saved["offset"])
            count = 0
            while count < limit:
                start = stream.tell()
                raw = stream.readline()
                if not raw.endswith(b"\n"):
                    stream.seek(start)
                    break
                row = json.loads(raw)
                # The receipt precedes all writes: a crash cannot hide a partial
                # row or leave future metrics in a view reused after rollback.
                if not self.saved["dirty"]:
                    self.saved["dirty"] = True
                    write_json(self.path, self.saved)
                for point in metric_points(row):
                    self.run.track(**point)
                if row.get("event") == "optimizer_policy":
                    self.run["optimizer_policy"] = {k: v for k, v in row.items()
                                                     if k not in {"event", "step", "tokens_seen"}}
                self.digest.update(raw)
                self.saved.update(offset=stream.tell(), rows=self.saved["rows"] + 1,
                                  last_step=row["step"], prefix_sha256=self.digest.hexdigest())
                count += 1
            current = metrics_path.stat()
            if (current.st_dev, current.st_ino) != file_id or current.st_size < stream.tell():
                # Retain dirty=True; discard the old view on the next poll.
                return True
            self.saved["dirty"] = False
            if count or not self.path.exists():
                write_json(self.path, self.saved)
        training = {key: source.get(key) for key in
                    ("status", "step", "tokens_seen", "total_steps", "planned_train_tokens", "last_error")}
        if training != self.last_training:
            self.run["training"] = training
            self.last_training = training
        policy_path = self.run_dir / "checkpoint-policy.json"
        if policy_path.exists():
            policy = json.loads(policy_path.read_text())
            if policy != self.last_policy:
                self.run["checkpoint_policy"] = policy
                self.last_policy = policy
        if count:
            print(f"Aim synced {self.saved['rows']:,} records through step {self.saved['last_step']:,}", flush=True)
        return count == limit

    def close(self):
        if self.run is not None:
            self.run["observer_status"] = "detached"
            if self.source and self.source.get("status") in {"complete", "stopped"}:
                self.run.report_successful_finish()
            self.run.close()
            self.run = None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    parser.add_argument("--experiment")
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=2)
    parser.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--stop-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
        parser.error("--poll-seconds must be positive and finite")
    source, repo = args.run_dir.resolve(), args.repo.resolve()
    if source == repo or source in repo.parents or repo in source.parents:
        parser.error("Aim repository must be separate from the training run")
    if not args.follow and not (source / "metrics.jsonl").exists():
        parser.error("metrics.jsonl does not exist; use --follow to wait for training")
    # Keep tracking synchronous so the bridge receipt follows completed SDK calls.
    os.environ.pop("__AIM_ENABLE_TRACKING_THREAD__", None)
    try:
        from aim import Run
    except ImportError as error:
        parser.exit(2, f"Aim is unavailable in this Python; check aim==3.29.1 in .venv or set DMT_AIM_PYTHON: {error}\n")
    paths = bridge_paths(source, repo)
    paths["lock"].parent.mkdir(parents=True, exist_ok=True)
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    bridge, lock = None, None
    try:
        lock = paths["lock"].open("a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(2, "another Aim bridge is already following this run and repository\n")
        bridge = AimBridge(source, repo, Run, experiment=args.experiment)
        print(f"Aim bridge ready; following {source / 'metrics.jsonl'}", flush=True)
        while True:
            more = bridge.sync()
            if args.parent_pid is not None and os.getppid() != args.parent_pid:
                stopped = True
            if args.stop_file is not None and args.stop_file.exists():
                stopped = True
            if stopped or not args.follow:
                if more:
                    continue
                break
            if not more:
                time.sleep(args.poll_seconds)
    finally:
        try:
            if bridge is not None:
                bridge.close()
        finally:
            if lock is not None:
                lock.close()
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
