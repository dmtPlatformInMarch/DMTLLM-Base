"""Atomic, bounded single-process training checkpoints."""

from __future__ import annotations

import os
from pathlib import Path

import torch

from hparam_search.search_state import write_json_atomic


def save_checkpoint(directory: Path, payload: dict, *, keep: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"step-{payload['step']:09d}.pt"
    temporary = destination.with_suffix(".pt.part")
    try:
        with temporary.open("wb") as output:
            torch.save(payload, output)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, destination)
        write_json_atomic(directory / "latest.json", {
            "path": destination.name, "step": payload["step"],
            "tokens_seen": payload["tokens_seen"],
        })
    finally:
        temporary.unlink(missing_ok=True)
    # The previous pointer remains valid if writing a new checkpoint fails.
    checkpoints = sorted(directory.glob("step-?????????.pt"))
    for old in checkpoints[:-keep]:
        old.unlink()
    return destination


def latest_checkpoint(directory: Path) -> Path:
    import json

    pointer = json.loads((directory / "latest.json").read_text())
    name = pointer["path"]
    if not isinstance(name, str) or Path(name).name != name or not name.startswith("step-"):
        raise ValueError("invalid latest checkpoint pointer")
    path = directory / name
    if not path.is_file():
        raise FileNotFoundError(f"checkpoint does not exist: {path}")
    return path


def truncate_metrics(path: Path, step: int) -> None:
    """Remove records beyond the restored update; tolerate a torn last line."""
    import json

    if not path.exists():
        return
    temporary = path.with_suffix(".jsonl.part")
    with path.open() as source, temporary.open("w") as output:
        for line in source:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("step", 0) <= step:
                output.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)
