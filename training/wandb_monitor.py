"""Optional W&B observer lifecycle; keep W&B out of the trainer process."""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

from .wandb_tracking import DEFAULT_ROOT, DEFAULT_NAME, ROOT, bridge_paths, state_stamp


@contextmanager
def monitor(config, *, python=None, local_root=DEFAULT_ROOT, env_file=ROOT / ".env", name=DEFAULT_NAME):
    """Keep tracking failures independent from optimizer/checkpoint execution."""
    selected = Path(python or os.environ.get("DMT_WANDB_PYTHON", ROOT / ".venv/bin/python"))
    process, output, watcher, temporary = None, None, None, None
    finished = threading.Event()
    warned = threading.Event()

    def warn(message):
        if not warned.is_set():
            warned.set()
            print(f"warning: W&B tracking unavailable; training continues. {message}", file=sys.stderr, flush=True)

    try:
        resolved_root = Path(local_root).resolve()
        for value in (config.output_dir, config.prepared_root, config.dataset_root):
            protected = Path(value).resolve()
            if resolved_root == protected or resolved_root in protected.parents or protected in resolved_root.parents:
                raise ValueError("W&B repository must be separate from corpus, prepared orders and the training run")
        paths = bridge_paths(config.output_dir, local_root)
        paths["log"].parent.mkdir(parents=True, exist_ok=True)
        output = paths["log"].open("a")
        temporary = tempfile.TemporaryDirectory(prefix="dmt-wandb-monitor-")
        stop_file = Path(temporary.name) / "stop"
        # Resolving a venv's Python symlink would run the base interpreter and
        # lose the W&B environment. Keep the executable path inside the venv.
        command = [os.path.abspath(selected), "-u", "-m", "training.wandb_tracking",
                   "--run-dir", str(Path(config.output_dir).resolve()), "--local-root", str(Path(local_root).resolve()),
                   "--env-file", str(Path(env_file).resolve()), "--name", name,
                   "--wait-state", json.dumps(state_stamp(Path(config.output_dir) / "state.json")),
                   "--follow", "--parent-pid", str(os.getpid()), "--stop-file", str(stop_file)]
        process = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        print(f"W&B observer started (PID {process.pid}); Python: {selected}; log: {paths['log']}", flush=True)

        def watch():
            while not finished.wait(2):
                code = process.poll()
                if code is not None:
                    if code == 0:
                        return
                    warn(f"Observer exited ({code}); see {paths['log']}")
                    return

        watcher = threading.Thread(target=watch, name="wandb-observer-watch", daemon=True)
        watcher.start()
    except (OSError, ValueError, RuntimeError) as error:
        warn(f"{error}; check W&B in .venv or set --wandb-python / DMT_WANDB_PYTHON")
    try:
        yield
    finally:
        finished.set()
        if watcher is not None:
            watcher.join(timeout=3)
        if process is not None:
            try:
                if process.poll() is None:
                    # The stop file also works while the worker imports W&B and
                    # has not installed signal handlers yet.
                    stop_file.touch()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
                        warn("Observer drain timed out; run the standalone importer to finish syncing")
                elif process.returncode:
                    warn(f"Observer exited ({process.returncode}); see {paths['log']}")
            except (OSError, subprocess.TimeoutExpired) as error:
                warn(str(error))
        if output is not None:
            output.close()
        if temporary is not None:
            temporary.cleanup()
