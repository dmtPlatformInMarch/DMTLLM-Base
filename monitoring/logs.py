"""Incremental log reader. Never imports the trainer or opens tensor files."""

from __future__ import annotations

import ast
from collections import defaultdict, deque
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import time


EVENTS = {"train", "validation", "validation_long", "validation_groups",
          "validation_long_groups", "stage_start", "stage_complete"}
TRAIN_FIELDS = ("loss", "mean_updates", "base_lr", "grad_norm_before_clip",
                "sink_grad_norm_after_clip", "sink_logit_min", "sink_logit_max",
                "train_tokens_per_second", "elapsed_seconds", "peak_allocated_bytes",
                "peak_reserved_bytes", "activation_checkpointing", "stage_update")
MAX_LINE = 4 * 1024 * 1024


def exclusive_run_locks():
    """Inspect existing kernel locks without acquiring a trainer's run.lock."""
    locks = {}
    for line in Path("/proc/locks").read_text().splitlines():
        fields = line.split()
        # NFS clients can emulate flock with a whole-file POSIX write lock.
        if (len(fields) < 8 or fields[1] not in {"FLOCK", "POSIX"}
                or fields[3] != "WRITE" or fields[6:8] != ["0", "EOF"]):
            continue
        try:
            major, minor, inode = fields[5].split(":")
            device = os.makedev(int(major, 16), int(minor, 16))
            pid = int(fields[4])
            if pid > 0:
                locks[(device, int(inode))] = pid
        except ValueError:
            continue
    return locks


def _yarn_launcher_code(source):
    """Recognize the limit-setting launcher's entry point without executing it."""
    try:
        body = ast.parse(source).body
    except (SyntaxError, ValueError, RecursionError):
        return False
    entry = ast.parse("from training.yarn_main import main\nraise SystemExit(main())").body
    return (len(body) >= 2
            and all(ast.dump(actual) == ast.dump(expected)
                    for actual, expected in zip(body[-2:], entry)))


def training_process(pid):
    """Return a known training CLI's start ticks; ignore migration and observers."""
    try:
        args = (Path("/proc") / str(pid) / "cmdline").read_bytes().split(b"\0")
        # Stop at Python's execution option: later arguments belong to the CLI.
        index = next(i for i, value in enumerate(args) if value in {b"-m", b"-c"})
        if args[index] == b"-m":
            if args[index + 1] not in {b"training", b"training.main", b"training.final_main", b"training.yarn_main"}:
                return None
        elif not _yarn_launcher_code(args[index + 1]):
            return None
        tail = args[index + 2:]
        while tail and (tail[0] == b"--config" or tail[0].startswith(b"--config=")):
            tail = tail[2:] if tail[0] == b"--config" else tail[1:]
        if not tail or tail[0] != b"train":
            return None
    except (OSError, ValueError, IndexError, StopIteration):
        return None
    try:
        # The command name can contain spaces and parentheses; field 22 follows it.
        return int((Path("/proc") / str(pid) / "stat").read_text().rpartition(")")[2].split()[19])
    except (OSError, ValueError, IndexError):
        return 0


def number(value):
    return type(value) in (int, float) and math.isfinite(value)


def scalar(value):
    return value if number(value) or type(value) is bool else None


def read_json(path, root):
    """Read only small JSON metadata inside the authorized run directory."""
    try:
        if not path.resolve().is_relative_to(root) or path.stat().st_size > 16 * 1024 * 1024:
            return {}
        value = json.loads(path.read_bytes())
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, RecursionError):
        return {}


def normalize(value):
    if not isinstance(value, dict) or value.get("event") not in EVENTS:
        return None
    if type(value.get("step")) is not int or value["step"] < 0:
        return None
    row = {"event": value["event"], "step": value["step"],
           "stage": str(value.get("stage", "base4k"))[:128],
           "tokens_seen": scalar(value.get("tokens_seen"))}
    context = value.get("context", 4096)
    row["context"] = context if type(context) is int and context > 0 else 4096
    if row["event"] == "train":
        row.update({key: scalar(value.get(key)) for key in TRAIN_FIELDS})
        for key in ("parameter_group_lrs", "parameter_group_weight_decays"):
            values = value.get(key, [])
            if isinstance(values, list):
                row[key] = [scalar(v) for v in values[:64]]
    elif row["event"].endswith("_groups"):
        row["groups"] = {}
        groups = value.get("groups", {})
        if isinstance(groups, dict):
            for group, result in groups.items():
                if isinstance(result, dict):
                    row["groups"][str(group)[:128]] = {
                        k: scalar(result.get(k)) for k in ("loss", "tokens", "unique_windows")}
    elif row["event"].startswith("validation"):
        row.update({k: scalar(value.get(k)) for k in ("loss", "tokens", "unique_windows")})
    return row


class TailReader:
    """Tail complete JSONL records; rebuild after replacement/truncation/rewrite."""

    def __init__(self, path):
        self.path = path
        self.reset()

    def reset(self):
        self.rows = []
        self.offset = 0
        self.identity = None
        self.stamp = None
        self.anchor = b""
        self.head = b""
        self.invalid_lines = 0
        self.discarding = False
        self.train_step = -1

    def refresh(self):
        try:
            stat = self.path.stat()
            identity = (stat.st_dev, stat.st_ino)
            stamp = (stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            if stamp == self.stamp and identity == self.identity:
                return
            with self.path.open("rb") as stream:
                head = stream.read(min(self.offset, 256))
                stream.seek(max(0, self.offset - len(self.anchor)))
                anchor = stream.read(len(self.anchor))
                rewritten = (self.identity is not None and (
                    identity != self.identity or stat.st_size < self.offset
                    or head != self.head or anchor != self.anchor
                    or (self.stamp is not None and stat.st_size == self.stamp[0])))
                if rewritten:
                    self.reset()
                self.identity = identity
                stream.seek(self.offset)
                while True:
                    start = stream.tell()
                    line = stream.readline(MAX_LINE + 1)
                    if not line:
                        break
                    if self.discarding or len(line) > MAX_LINE:
                        if not self.discarding:
                            self.invalid_lines += 1
                        self.discarding = not line.endswith(b"\n")
                        self.offset = stream.tell()
                        continue
                    if not line.endswith(b"\n"):
                        stream.seek(start)
                        break
                    self.offset = stream.tell()
                    try:
                        row = normalize(json.loads(line))
                    except (ValueError, UnicodeError, RecursionError):
                        self.invalid_lines += 1
                        continue
                    if row is None:
                        continue
                    if row["event"] == "train":
                        if row["step"] < self.train_step:
                            self.rows = [r for r in self.rows if r["step"] <= row["step"]]
                        self.train_step = row["step"]
                    self.rows.append(row)
                stream.seek(0)
                self.head = stream.read(min(self.offset, 256))
                stream.seek(max(0, self.offset - 256))
                self.anchor = stream.read(min(256, self.offset))
                self.stamp = stamp
        except FileNotFoundError:
            self.reset()


def reduce_points(points, limit):
    """Bound responses while retaining the first/last and each bucket's extrema."""
    if len(points) <= limit:
        return points
    buckets = max(1, (limit - 2) // 2)
    width = math.ceil((len(points) - 2) / buckets)
    result = [points[0]]
    for begin in range(1, len(points) - 1, width):
        bucket = points[begin:min(begin + width, len(points) - 1)]
        positions = sorted({min(range(len(bucket)), key=lambda i: bucket[i][1]),
                            max(range(len(bucket)), key=lambda i: bucket[i][1])})
        result.extend(bucket[i] for i in positions)
    result.append(points[-1])
    return result


def moving_average(points, window):
    queue, total, result = deque(), 0., []
    for x, y in points:
        queue.append(y)
        total += y
        if len(queue) > window:
            total -= queue.popleft()
        result.append([x, total / len(queue)])
    return result


class RunLog:
    def __init__(self, path, label):
        self.path, self.label = path, label
        self.reader = TailReader(path / "metrics.jsonl")
        self.state = {}
        self.last_refresh = -math.inf
        self.lock = threading.RLock()

    def refresh(self):
        if time.monotonic() - self.last_refresh < 1:
            return
        self.last_refresh = time.monotonic()
        # A symlink to a file outside the configured run must never be followed.
        if not self.reader.path.resolve().is_relative_to(self.path):
            raise ValueError("metrics path leaves the configured run")
        self.reader.refresh()
        self.state = read_json(self.path / "state.json", self.path)

    def plan(self):
        spec = self.state.get("run_spec", {})
        return spec.get("plan", {}) if isinstance(spec, dict) else {}

    def config(self):
        return self.state.get("run_spec", {}).get("config", {})

    def unit(self):
        config = self.config()
        return self.plan().get("budget", {}).get("tokens_per_update") or (
            (config.get("sequence_length", 0) or 0) * (config.get("micro_batch_size", 0) or 0)
            * (config.get("gradient_accumulation_steps", 0) or 0)) or None

    def tokens(self, row):
        return row.get("tokens_seen") if number(row.get("tokens_seen")) else (
            row["step"] * self.unit() if self.unit() else None)

    def snapshot(self):
        self.refresh()
        rows, state, plan, config = self.reader.rows, self.state, self.plan(), self.config()
        trains = [r for r in rows if r["event"] == "train"]
        latest = trains[-1] if trains else {}
        step = latest.get("step", state.get("step", 0))
        tokens = self.tokens(latest) if latest else state.get("tokens_seen", 0)
        validations = [r for r in rows if r["event"] in {"validation", "validation_long"}]
        rates = {}
        for name in {r["stage"] for r in trains}:
            recent = [r for r in trains if r["stage"] == name and number(r.get("train_tokens_per_second"))
                      and r["train_tokens_per_second"] > 0][-50:]
            weights = [r.get("mean_updates") or 1 for r in recent]
            if recent:
                rates[name] = sum(weights) / sum(w / r["train_tokens_per_second"] for r, w in zip(recent, weights))
        stages, before = [], 0
        for index, item in enumerate(plan.get("stages", [])):
            updates = item.get("updates", 0)
            done = min(max(0, step - before), updates)
            rope = item.get("rope", {})
            stages.append({"name": item["name"], "start_step": before, "end_step": before + updates,
                           "updates": updates, "completed_updates": done,
                           "sequence_length": item.get("sequence_length"),
                           "planned_tokens": item.get("planned_tokens"),
                           "activation_checkpointing": item.get("activation_checkpointing"),
                           "long_micro_batch_size": item.get("long_micro_batch_size"),
                           "short_micro_batch_size": item.get("short_micro_batch_size"),
                           "gradient_accumulation_steps": item.get("gradient_accumulation_steps"),
                           "rope_type": rope.get("type"), "position_scale": rope.get("position_scale"),
                           "measured_tokens_per_second": rates.get(item["name"]),
                           "current": before <= step < before + updates})
            before += updates
        current = next((s for s in stages if s["current"]), None)
        stage_name = current["name"] if current else latest.get("stage")
        stage_rate = rates.get(stage_name)
        remaining = (current["updates"] - current["completed_updates"]) if current else 0
        eta = remaining * self.unit() / stage_rate if stage_rate and self.unit() and current else None
        groups = sorted({g for r in rows for g in r.get("groups", {})})
        contexts = sorted({r["context"] for r in rows if r["event"].startswith("validation")})
        latest_path = self.path / "checkpoints" / "latest.json"
        checkpoint = read_json(latest_path, self.path)
        archives = []
        stage_root = self.path / "checkpoints" / "stages"
        if stage_root.resolve().is_relative_to(self.path) and stage_root.exists():
            for path in sorted(stage_root.glob("*/checkpoint.json")):
                info = read_json(path, self.path)
                if info:
                    archives.append({k: info.get(k) for k in ("stage", "step", "tokens_seen", "checkpoint_bytes")})
        try:
            modified = self.reader.path.stat().st_mtime
        except OSError:
            modified = None
        base_context = stages[0]["sequence_length"] if stages else config.get("sequence_length", 4096)
        base_validation = next((r for r in reversed(validations) if r["context"] == base_context), None)
        budget = plan.get("budget", {})
        return {"name": self.label, "status": str(state.get("status", "unknown")).lower(),
                "step": step, "saved_state_step": state.get("step"), "tokens_seen": tokens,
                "total_steps": state.get("total_steps", budget.get("total_updates")),
                "planned_train_tokens": state.get("planned_train_tokens", budget.get("planned_tokens")),
                "stage": stage_name, "latest_train": latest, "latest_validation": base_validation,
                "stage_eta_train_seconds": eta, "recent_tokens_per_second": stage_rate,
                "stages": stages, "groups": groups, "contexts": contexts or [base_context],
                "last_log_unix": modified, "invalid_lines": self.reader.invalid_lines,
                "records": len(rows), "last_error": str(state.get("last_error") or "")[:1200],
                "tokens_per_update": self.unit(),
                "max_grad_norm": plan.get("optimizer", {}).get("max_grad_norm", config.get("max_grad_norm")),
                "eval_interval": config.get("eval_interval"), "group_eval_interval": config.get("group_eval_interval"),
                "checkpoint_interval": config.get("checkpoint_interval"),
                "checkpoint": {k: scalar(checkpoint.get(k)) for k in ("step", "tokens_seen")},
                "stage_checkpoints": archives}

    def series(self, *, metric="loss", subset="train", group=None, stage=None,
               context=4096, axis="step", start=None, end=None, limit=1200, smooth=0):
        self.refresh()
        curves = defaultdict(dict)
        for row in self.reader.rows:
            if stage and row["stage"] != stage:
                continue
            event = row["event"]
            if subset == "train":
                if event != "train":
                    continue
                values = row
            else:
                expected = {"validation_groups", "validation_long_groups"} if group else {"validation", "validation_long"}
                if event not in expected or row["context"] != context:
                    continue
                values = row.get("groups", {}).get(group, {}) if group else row
            value = values.get(metric)
            if metric.startswith("parameter_group_lr_") or metric.startswith("parameter_group_decay_"):
                key = "parameter_group_lrs" if metric.startswith("parameter_group_lr_") else "parameter_group_weight_decays"
                try:
                    value = values.get(key, [])[int(metric.rsplit("_", 1)[1])]
                except (IndexError, ValueError):
                    value = None
            if not number(value):
                continue
            x = row["step"] if axis == "step" else self.tokens(row)
            if not number(x):
                continue
            # Same-step retries overwrite only this stage/context/group's metric.
            curves[row["stage"]][x] = value
        result = []
        for name, values in curves.items():
            all_points = sorted([x, y] for x, y in values.items())
            averaged = moving_average(all_points, smooth) if smooth else []
            def window(points):
                return [p for p in points if (start is None or p[0] >= start) and (end is None or p[0] <= end)]
            points = window(all_points)
            result.append({"stage": name, "count": len(points), "points": reduce_points(points, limit),
                           "smoothed": reduce_points(window(averaged), limit) if smooth else []})
        return {"curves": result, "axis": axis, "metric": metric, "subset": subset,
                "context": context if subset == "validation" else None,
                "smoothing_window_records": smooth, "point_limit_per_curve": limit}

    def group_table(self, *, context=4096, stage=None):
        self.refresh()
        values = defaultdict(dict)
        for row in self.reader.rows:
            if (not row["event"].endswith("_groups") or row["context"] != context
                    or (stage and row["stage"] != stage)):
                continue
            for name, group in row["groups"].items():
                values[(name, row["stage"])][row["step"]] = group
        result = []
        for (name, stage_name), points in values.items():
            history = sorted(points.items())
            step, latest = history[-1]
            previous = history[-2][1].get("loss") if len(history) > 1 else None
            loss = latest.get("loss")
            result.append({"group": name, "stage": stage_name, "step": step, **latest,
                           "delta": loss - previous if number(loss) and number(previous) else None})
        return sorted(result, key=lambda r: (r["group"], r["step"]))


class RunStore:
    """Expose only the currently active trainer within the configured scope."""

    def __init__(self, root=None, run_dirs=(), *, demo=False):
        self.root = Path(root).resolve() if root else None
        self.explicit = tuple(Path(p).resolve() for p in run_dirs)
        self.demo = demo
        self.runs = {}
        self.lock = threading.RLock()
        self.discovered = -math.inf

    def discover(self):
        if time.monotonic() - self.discovered < 5:
            return
        self.discovered = time.monotonic()
        paths = list(self.explicit)
        if not self.explicit and self.root and self.root.is_dir():
            if any((self.root / name).is_file() for name in ("metrics.jsonl", "state.json", "run.lock")):
                paths.append(self.root)
            for depth in ("*", "*/*"):
                for path in self.root.glob(depth):
                    if (path.is_dir() and path.resolve().is_relative_to(self.root)
                            and not any(p in {"checkpoints", "exports", "wandb", "aim"} for p in path.relative_to(self.root).parts)
                            and any((path / name).is_file() for name in ("metrics.jsonl", "state.json", "run.lock"))):
                        paths.append(path.resolve())
        current = {}
        for path in paths:
            key = hashlib.sha256(str(path).encode()).hexdigest()[:20]
            label = str(path.relative_to(self.root)) if self.root and path.is_relative_to(self.root) and path != self.root else path.name
            current[key] = self.runs.get(key) or RunLog(path, label)
        self.runs = current

    def listing(self):
        with self.lock:
            self.discover()
            result = []
            try:
                locks = {} if self.demo else exclusive_run_locks()
            except OSError:
                return {"runs": [], "demo": False, "detection": "unavailable", "active_count": 0}
            processes = {}
            for key, run in self.runs.items():
                started = 0
                if not self.demo:
                    lock_path = run.path / "run.lock"
                    try:
                        if not lock_path.resolve().is_relative_to(run.path):
                            continue
                        stat = lock_path.stat()
                        pid = locks.get((stat.st_dev, stat.st_ino))
                    except OSError:
                        continue
                    if pid is None:
                        continue
                    if pid not in processes:
                        processes[pid] = training_process(pid)
                    started = processes[pid]
                    if started is None:
                        continue
                state = read_json(run.path / "state.json", run.path)
                try:
                    modified = (run.path / "metrics.jsonl").stat().st_mtime
                except OSError:
                    modified = 0
                result.append({"id": key, "name": run.label, "status": str(state.get("status", "unknown")).lower(),
                               "last_log_unix": modified, "started": started})
            result.sort(key=lambda r: (r["started"], r["last_log_unix"], r["id"]), reverse=True)
            selected = [{k: v for k, v in row.items() if k != "started"} for row in result[:1]]
            return {"runs": selected, "demo": self.demo,
                    "detection": "demo" if self.demo else "active" if result else "none",
                    "active_count": len(result)}

    def get(self, key):
        with self.lock:
            active = self.listing()["runs"]
            if not active or key != active[0]["id"]:
                raise KeyError("not the current training run")
            return self.runs[key]
