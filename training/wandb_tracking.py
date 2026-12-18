"""Replay and follow final-trainer JSONL in W&B without importing Torch.

History uses the optimizer update as a custom axis. Receipts are local; a clean
online restart resumes its W&B ID, while rewinds or uncertain delivery replay the
valid source into a new ID with the same display name.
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
from urllib.parse import quote
import uuid

from .aim_tracking import write_json
from .tracking_metrics import metric_points

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ROOT = "training/wandb"
DEFAULT_RUN = "training/runs/exp20_100b_32k"
DEFAULT_NAME = "pretraining_v1"
STEP_METRIC = "train/global_step"


def bridge_paths(run_dir, local_root):
    key = hashlib.sha256(str(Path(run_dir).resolve()).encode()).hexdigest()[:24]
    root = Path(local_root).resolve() / "bridges"
    return {name: root / f"{key}.{suffix}" for name, suffix in
            (("state", "json"), ("lock", "lock"), ("log", "log"))}


def state_stamp(path):
    try:
        value = Path(path).stat()
        return [value.st_dev, value.st_ino, value.st_mtime_ns, value.st_size]
    except FileNotFoundError:
        return None


def load_environment(path):
    """Load only WANDB_* from a trusted dotenv file; never execute shell text."""
    path = Path(path)
    if not path.is_file():
        return
    from dotenv import dotenv_values
    for key, value in dotenv_values(path).items():
        if key.startswith("WANDB_") and value is not None:
            os.environ[key] = value


def validate_environment():
    if not os.environ.get("WANDB_PROJECT", "").strip():
        raise ValueError("WANDB_PROJECT is required in .env or the process environment")
    for key in ("WANDB_LOG_MODEL", "WANDB_WATCH"):
        if os.environ.get(key, "false").strip().lower() not in {"", "false", "0", "none", "disabled"}:
            raise ValueError(f"{key} must be false: the JSONL observer records scalars, not model artifacts or histograms")
    if os.environ.get("WANDB_RESUME_FROM") or os.environ.get("WANDB_FORK_FROM"):
        raise ValueError("W&B history recovery is managed by the bridge; unset WANDB_RESUME_FROM/WANDB_FORK_FROM")


def point_key(point):
    context = point["context"]
    parts = [context["subset"], context["stage"]]
    if "context_length" in context:
        parts.append(f"context_{context['context_length']}")
    if "group" in context:
        parts.extend(["groups", context["group"]])
    if "parameter_group" in context:
        parts.append(f"parameter_group_{context['parameter_group']}")
    return "/".join(quote(str(part), safe="-_") for part in (*parts, point["name"]))


def row_metrics(row):
    values = {point_key(point): point["value"] for point in metric_points(row)}
    return {STEP_METRIC: row["step"], **values} if values else {}


def public_config(source):
    """Whitelist training fields; never publish dotenv values or arbitrary state."""
    spec = source.get("run_spec", {})
    plan = spec.get("plan", {})
    config = spec.get("config", {})
    keys = ("experiment_number", "seed", "validation_seed", "data_percent", "log_interval",
            "eval_interval", "group_eval_interval", "eval_tokens", "group_eval_tokens",
            "long_eval_tokens", "checkpoint_interval", "keep_checkpoints", "export_stages")
    return {"training": {key: config[key] for key in keys if key in config},
            "source_run_identity": source["run_identity"],
            "planned_train_tokens": source.get("planned_train_tokens"),
            "total_updates": source.get("total_steps"),
            "model_parameters": plan.get("model", {}).get("parameters"),
            "tokens_per_update": plan.get("budget", {}).get("tokens_per_update")}


class WandbBridge:
    def __init__(self, run_dir, local_root, sdk, *, name=DEFAULT_NAME):
        self.run_dir, self.root = Path(run_dir).resolve(), Path(local_root).resolve()
        self.sdk, self.name = sdk, name
        self.path = bridge_paths(self.run_dir, self.root)["state"]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.saved = json.loads(self.path.read_text()) if self.path.exists() else None
        if self.saved is not None and (self.saved.get("format"), self.saved.get("version")) != ("dmt-wandb-bridge", 1):
            raise ValueError("unsupported W&B bridge state")
        self.target = {"project": os.environ["WANDB_PROJECT"], "entity": os.environ.get("WANDB_ENTITY"),
                       "base_url": os.environ.get("WANDB_BASE_URL", "https://api.wandb.ai"),
                       "mode": os.environ.get("WANDB_MODE", "online"), "name": name}
        self.run, self.source, self.digest, self.file_id = None, None, None, None
        self.failed = False

    def _save(self):
        write_json(self.path, self.saved)

    def _open(self, source, *, reason=None):
        previous = self.saved["wandb_run_id"] if self.saved else None
        revision = self.saved["revision"] + 1 if self.saved and reason else (self.saved["revision"] if self.saved else 0)
        if self.run is not None:
            self.run.summary["bridge_current"] = False
            self.run.summary["superseded_reason"] = reason
            self.run.finish()
            self.run = None
        fresh = reason is not None or self.saved is None
        run_id = previous
        if fresh:
            run_id = (os.environ.get("WANDB_RUN_ID") if previous is None else None) or uuid.uuid4().hex[:12]
        # A crash during init or log submission must not be mistaken for a clean
        # SDK finish. Replaying on uncertainty avoids silently losing queued rows.
        if fresh:
            self.digest = hashlib.sha256()
            self.saved = {"format": "dmt-wandb-bridge", "version": 1, "mapping_version": 1,
                          "source_run_dir": str(self.run_dir), "source_run_identity": source["run_identity"],
                          "target": self.target, "wandb_run_id": run_id, "previous_run_id": previous,
                          "revision": revision, "offset": 0, "rows": 0, "last_step": 0,
                          "prefix_sha256": self.digest.hexdigest(), "clean_shutdown": False,
                          "view_reason": reason or "first-import"}
        self.saved["clean_shutdown"] = False
        self._save()
        sdk_dir = Path(os.environ.get("WANDB_DIR", str(self.root))).resolve()
        sdk_dir.mkdir(parents=True, exist_ok=True)
        self.run = self.sdk.init(
            project=self.target["project"], entity=self.target["entity"], name=self.name,
            id=run_id, resume="allow" if not fresh else "never", mode=self.target["mode"],
            dir=str(sdk_dir), save_code=False, config={**public_config(source),
                "bridge_revision": revision, "previous_run_id": self.saved["previous_run_id"]},
            settings=self.sdk.Settings(x_disable_stats=True, x_disable_meta=True,
                                       disable_git=True, disable_code=True, console="off"),
        )
        if self.run is None or self.run.id != run_id:
            raise RuntimeError("W&B did not create the requested run ID")
        self.run.define_metric(STEP_METRIC)
        self.run.define_metric("*", step_metric=STEP_METRIC, step_sync=True)
        self.run.summary["bridge_current"] = True
        self.run.summary["observer_status"] = "following"
        self.saved["url"] = getattr(self.run, "url", None)
        self._save()
        print(f"W&B run {run_id}: {self.saved['url'] or self.target['mode']}; {self.saved['view_reason']}", flush=True)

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
        try:
            return self._sync(limit=limit)
        except BaseException:
            self.failed = True
            raise

    def _sync(self, *, limit):
        source_path, metrics_path = self.run_dir / "state.json", self.run_dir / "metrics.jsonl"
        if not source_path.exists() or not metrics_path.exists():
            return False
        source = json.loads(source_path.read_text())
        if not isinstance(source.get("run_identity"), str):
            raise ValueError("source lacks a final-trainer run identity")
        self.source = source
        with metrics_path.open("rb") as stream:
            info = os.fstat(stream.fileno())
            file_id = (info.st_dev, info.st_ino)
            reason = None
            if self.saved is None:
                reason = "first-import"
            elif (self.saved["source_run_identity"] != source["run_identity"]
                  or self.saved["source_run_dir"] != str(self.run_dir)
                  or self.saved["target"] != self.target or self.saved["mapping_version"] != 1):
                reason = "source-or-target-changed"
            elif self.run is None and not self.saved["clean_shutdown"]:
                reason = "uncertain-sdk-delivery"
            elif self.run is None and self.target["mode"] == "offline":
                reason = "offline-session-replay"
            elif (file_id != self.file_id or info.st_size < self.saved["offset"]) and not self._prefix_matches(stream):
                reason = "source-log-rewritten"
            if reason or self.run is None:
                self._open(source, reason=reason)
            self.file_id = file_id
            stream.seek(self.saved["offset"])
            count = 0
            while count < limit:
                raw = stream.readline()
                if not raw.endswith(b"\n"):
                    break
                row = json.loads(raw)
                if type(row.get("step")) is not int or row["step"] < 0:
                    raise ValueError("metric record needs a nonnegative integer step")
                values = row_metrics(row)
                if values:
                    # W&B's internal step is append-only. All events (including
                    # validation at the same update) use this explicit axis.
                    self.run.log(values)
                if row.get("event") == "optimizer_policy":
                    self.run.summary["optimizer_policy"] = {k: v for k, v in row.items()
                                                             if k not in {"event", "step", "tokens_seen"}}
                self.digest.update(raw)
                self.saved.update(offset=stream.tell(), rows=self.saved["rows"] + 1,
                                  last_step=row["step"], prefix_sha256=self.digest.hexdigest())
                count += 1
            current = metrics_path.stat()
            if (current.st_dev, current.st_ino) != file_id or current.st_size < self.saved["offset"]:
                self._save()
                return True
            self._save()
        self.run.summary["training"] = {k: source.get(k) for k in
            ("status", "step", "tokens_seen", "total_steps", "planned_train_tokens", "last_error")}
        policy = self.run_dir / "checkpoint-policy.json"
        if policy.exists():
            self.run.summary["checkpoint_policy"] = json.loads(policy.read_text())
        if count:
            print(f"W&B synced {self.saved['rows']:,} source records through update {self.saved['last_step']:,}", flush=True)
        return count == limit

    def close(self):
        if self.run is not None:
            self.run.summary["observer_status"] = "detached"
            self.run.finish(exit_code=1 if self.failed else 0)
            self.run = None
            if not self.failed:
                self.saved["clean_shutdown"] = True
                self._save()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--local-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--name", default=DEFAULT_NAME)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=2)
    parser.add_argument("--parent-pid", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--stop-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--wait-state", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if not math.isfinite(args.poll_seconds) or args.poll_seconds <= 0:
        parser.error("poll interval must be positive and finite")
    source, local_root = args.run_dir.resolve(), args.local_root.resolve()
    if source == local_root or source in local_root.parents or local_root in source.parents:
        parser.error("W&B local state must be separate from the training run")
    print(f"W&B observer starting; source: {source}; name: {args.name}", flush=True)
    try:
        load_environment(args.env_file)
        if os.environ.get("WANDB_DISABLED", "").upper() in {"1", "TRUE", "YES", "ON"} or os.environ.get("WANDB_MODE") == "disabled":
            print("W&B disabled by environment", flush=True)
            return 0
        validate_environment()
        import wandb
    except ImportError:
        parser.exit(2, "W&B needs wandb and python-dotenv in .venv (or DMT_WANDB_PYTHON)\n")
    paths = bridge_paths(source, local_root)
    paths["lock"].parent.mkdir(parents=True, exist_ok=True)
    stopped = False
    def stop(signum, frame):
        nonlocal stopped
        if args.parent_pid is not None and signum == signal.SIGINT:
            # The trainer commits its in-flight update/checkpoint on Ctrl+C.
            # Its lifecycle stop file then drains those final records as well.
            return
        stopped = True
    handlers = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    bridge = None
    initial_stamp = json.loads(args.wait_state) if args.wait_state is not None else None
    gated = args.wait_state is not None
    try:
        with paths["lock"].open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                parser.exit(2, "another W&B observer is already following this run\n")
            bridge = WandbBridge(source, local_root, wandb, name=args.name)
            print(f"W&B observer ready{' (waiting for checkpoint restore)' if gated else ''}", flush=True)
            while True:
                if gated and state_stamp(source / "state.json") != initial_stamp:
                    gated = False
                more = False if gated else bridge.sync()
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
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
