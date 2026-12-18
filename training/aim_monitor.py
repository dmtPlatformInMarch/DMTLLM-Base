"""Optional Aim observer lifecycle; keep Aim out of the trainer process."""

from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading

from .aim_tracking import DEFAULT_REPO, bridge_paths


ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def monitor(config, *, python=None, repo=DEFAULT_REPO, experiment=None):
    """Keep tracking failures independent from optimizer/checkpoint execution."""
    selected = Path(python or os.environ.get("DMT_AIM_PYTHON", ROOT / ".venv/bin/python"))
    process, output, watcher, temporary = None, None, None, None
    finished = threading.Event()
    warned = threading.Event()

    def warn(message):
        if not warned.is_set():
            warned.set()
            print(f"warning: Aim tracking unavailable; training continues. {message}", file=sys.stderr, flush=True)

    try:
        resolved_repo = Path(repo).resolve()
        for value in (config.output_dir, config.prepared_root, config.dataset_root):
            protected = Path(value).resolve()
            if resolved_repo == protected or resolved_repo in protected.parents or protected in resolved_repo.parents:
                raise ValueError("Aim repository must be separate from corpus, prepared orders and the training run")
        paths = bridge_paths(config.output_dir, repo)
        paths["log"].parent.mkdir(parents=True, exist_ok=True)
        output = paths["log"].open("a")
        temporary = tempfile.TemporaryDirectory(prefix="dmt-aim-monitor-")
        stop_file = Path(temporary.name) / "stop"
        # Resolving a venv's Python symlink would run the base interpreter and
        # lose the Aim environment. Keep the executable path inside the venv.
        command = [os.path.abspath(selected), "-u", "-m", "training.aim_tracking",
                   "--run-dir", str(Path(config.output_dir).resolve()), "--repo", str(Path(repo).resolve()),
                   "--follow", "--parent-pid", str(os.getpid()), "--stop-file", str(stop_file)]
        if experiment:
            command.extend(["--experiment", experiment])
        process = subprocess.Popen(command, cwd=ROOT, stdout=output, stderr=subprocess.STDOUT)
        print(f"Aim observer started; log: {paths['log']}", flush=True)

        def watch():
            while not finished.wait(2):
                code = process.poll()
                if code is not None:
                    warn(f"Observer exited ({code}); see {paths['log']}")
                    return

        watcher = threading.Thread(target=watch, name="aim-observer-watch", daemon=True)
        watcher.start()
    except (OSError, ValueError, RuntimeError) as error:
        warn(f"{error}; check Aim in .venv or set --aim-python / DMT_AIM_PYTHON")
    try:
        yield
    finally:
        finished.set()
        if watcher is not None:
            watcher.join(timeout=3)
        if process is not None:
            try:
                if process.poll() is None:
                    # The stop file also works while the worker imports Aim and
                    # has not installed signal handlers yet.
                    stop_file.touch()
                    try:
                        process.wait(timeout=15)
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
