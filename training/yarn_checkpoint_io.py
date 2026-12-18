"""Keep full extension-entry checkpoints outside the rolling retention pool.

This is an I/O-only upgrade. An exact, checked-in source transition allows the
previous YaRN runner's checkpoints to retain their training/W&B identity.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import uuid

from .long_document_audit import PROJECT_ROOT, file_hash, write_json


COMPAT_PATH = "training/yarn_checkpoint_compat.json"


def compatible_run_spec(saved, current):
    if saved == current:
        return True
    if (not isinstance(saved, dict) or not isinstance(current, dict)
            or {k: v for k, v in saved.items() if k != "source_sha256"}
            != {k: v for k, v in current.items() if k != "source_sha256"}):
        return False
    transition = json.loads((PROJECT_ROOT / COMPAT_PATH).read_text())
    sources = current.get("source_sha256", {})
    return ((transition.get("format"), transition.get("version")) == ("dmt-yarn-checkpoint-io-upgrade", 1)
            and saved.get("source_sha256") == transition["previous_source_sha256"]
            and {k: v for k, v in sources.items() if k != COMPAT_PATH} == transition["current_source_sha256"]
            and sources.get(COMPAT_PATH) == file_hash(PROJECT_ROOT / COMPAT_PATH))


def entry_points(plan):
    before = 0
    result = []
    for index, stage in enumerate(plan["stages"][:-1]):
        before += stage["updates"]
        next_stage = plan["stages"][index + 1]["name"]
        if Path(next_stage).name != next_stage or next_stage in {".", ".."}:
            raise ValueError("invalid stage name for checkpoint path")
        result.append({"stage": next_stage, "stage_index": index + 1, "completed_stage": stage["name"],
                       "step": before, "tokens_seen": before * plan["budget"]["tokens_per_update"]})
    return result


def archive_path(checkpoints, stage):
    if Path(stage).name != stage or stage in {".", ".."}:
        raise ValueError("invalid stage name for checkpoint path")
    return Path(checkpoints) / "stages" / stage / "checkpoint.pt"


def _link_or_copy(source, destination):
    """Install an immutable file atomically, sharing storage where supported."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}-{uuid.uuid4().hex}.part")
    try:
        try:
            os.link(source, temporary)
            storage = "hardlink"
        except OSError as error:
            if error.errno not in {errno.EXDEV, errno.EPERM, errno.EACCES, errno.ENOSYS, errno.EOPNOTSUPP}:
                raise
            shutil.copyfile(source, temporary)
            with temporary.open("rb") as stream:
                os.fsync(stream.fileno())
            storage = "copy"
        os.replace(temporary, destination)
        descriptor = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        return storage
    finally:
        temporary.unlink(missing_ok=True)


def pin_checkpoint(checkpoints, plan, step, run_identity):
    entry = next((row for row in entry_points(plan) if row["step"] == step), None)
    if entry is None:
        return None
    source = Path(checkpoints) / f"step-{step:09d}.pt"
    destination = archive_path(checkpoints, entry["stage"])
    meta_path = destination.with_name("checkpoint.json")
    expected = {"format": "dmt-stage-entry-checkpoint", "version": 1, **entry, "run_identity": run_identity}
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if (any(meta.get(k) != v for k, v in expected.items()) or not destination.is_file()
                or destination.stat().st_size != meta["checkpoint_bytes"]):
            raise ValueError("existing stage-entry checkpoint does not match this run")
        return destination
    if not source.is_file():
        raise FileNotFoundError("full checkpoint at the stage boundary is no longer available")
    if destination.exists():
        # Recover a crash after installing the immutable file but before its receipt.
        if file_hash(destination) != file_hash(source):
            raise ValueError("uncommitted stage-entry checkpoint differs from the committed source")
        storage = "recovered"
    else:
        storage = _link_or_copy(source, destination)
    write_json(meta_path, {**expected, "checkpoint_bytes": destination.stat().st_size,
                          "checkpoint_sha256": file_hash(destination), "storage": storage})
    print(f"stage-entry full checkpoint kept for {entry['stage']}: {destination}", flush=True)
    return destination


def recover_available_entries(checkpoints, plan, step, run_identity):
    """Protect a boundary on restart, including pre-upgrade files still retained."""
    for entry in entry_points(plan):
        if entry["step"] > step:
            break
        source = Path(checkpoints) / f"step-{entry['step']:09d}.pt"
        if source.is_file() or archive_path(checkpoints, entry["stage"]).exists():
            pin_checkpoint(checkpoints, plan, entry["step"], run_identity)


def record_policy(output, config, plan, identity_spec, current_spec):
    write_json(Path(output) / "stage-checkpoint-policy.json", {
        "format": "dmt-stage-checkpoint-policy", "version": 1,
        "regular_keep_checkpoints": config.keep_checkpoints, "stage_entries_keep": "all",
        "entries": [{**entry, "checkpoint": str(archive_path("checkpoints", entry["stage"]))}
                    for entry in entry_points(plan)],
        "identity_source_sha256": identity_spec["source_sha256"],
        "runtime_source_sha256": current_spec["source_sha256"],
        "scope": "Checkpoint I/O only; model, Adam, schedules, data and RNG are unchanged."})


def restore_stage(config, *, source_run, stage):
    """Create a separate resumable run from a preserved entry; never rewind a run."""
    import torch
    from .checkpoint import truncate_metrics
    from .final_data import load_data
    from .final_io import same_training_config
    from .yarn_config import load_plan, make_run_spec, expected_cursors, stage_position

    source, destination = Path(source_run).resolve(), Path(config.output_dir).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("stage restore requires a separate, non-nested output directory")
    if destination.exists():
        raise FileExistsError("stage restore never overwrites an existing run")
    plan, reference, _ = load_plan(config)
    entry = next((row for row in entry_points(plan) if row["stage"] == stage), None)
    if entry is None:
        raise ValueError("choose an extension entry stage from the current plan")
    path = archive_path(source / "checkpoints", stage)
    meta = json.loads(path.with_name("checkpoint.json").read_text())
    if (any(meta.get(k) != v for k, v in {"format": "dmt-stage-entry-checkpoint", "version": 1, **entry}.items())
            or path.stat().st_size != meta["checkpoint_bytes"] or file_hash(path) != meta["checkpoint_sha256"]):
        raise ValueError("stage-entry checkpoint receipt or checksum does not match")
    print(f"reading full {stage} entry checkpoint on CPU: {path} ...", flush=True)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if (saved.get("format"), saved.get("version")) != ("dmt-yarn-checkpoint", 1):
        raise ValueError("unsupported stage-entry full checkpoint")
    data = load_data(config)
    identity_spec = saved["run_spec"]
    current = make_run_spec(config, plan, reference, data.order_sha256,
                            device_type=identity_spec["device_type"], torch_version=str(torch.__version__))
    same_config = same_training_config(identity_spec["config"], current["config"])
    current["config"] = identity_spec["config"]
    identity = hashlib.sha256(json.dumps(identity_spec, sort_keys=True).encode()).hexdigest()
    if (not same_config or not compatible_run_spec(identity_spec, current) or identity != meta["run_identity"]
            or saved["step"] != entry["step"] or saved["tokens_seen"] != entry["tokens_seen"]
            or saved["cursors"] != expected_cursors(plan, entry["step"])
            or saved["scheduler"]["position"] != stage_position(plan, entry["step"])):
        raise ValueError("stage-entry checkpoint plan/data/config/runtime or counters do not match")
    for key in ("model", "optimizer", "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "last_validation"):
        if key not in saved:
            raise ValueError(f"stage-entry full checkpoint is missing {key}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-restore-", dir=destination.parent) as temporary:
        staging = Path(temporary) / "run"
        staging.mkdir()
        name = f"step-{entry['step']:09d}.pt"
        _link_or_copy(path, staging / "checkpoints" / name)
        write_json(staging / "checkpoints" / "latest.json", {"path": name, "step": entry["step"],
                                                             "tokens_seen": entry["tokens_seen"]})
        if (source / "metrics.jsonl").exists():
            shutil.copyfile(source / "metrics.jsonl", staging / "metrics.jsonl")
            truncate_metrics(staging / "metrics.jsonl", entry["step"])
        write_json(staging / "state.json", {"status": "restored_stage", "experiment_number": config.experiment_number,
                   "step": entry["step"], "tokens_seen": entry["tokens_seen"], "cursors": saved["cursors"],
                   "stage_index": entry["stage_index"], "stage_update": 0, "run_identity": identity,
                   "run_spec": identity_spec, "last_validation": saved["last_validation"], "last_error": None})
        receipt = {"format": "dmt-stage-checkpoint-restore", "version": 1, **entry,
                   "source_checkpoint": str(path), "source_checkpoint_sha256": meta["checkpoint_sha256"],
                   "run_identity": identity, "status": "RESTORED", "output_dir": str(destination)}
        write_json(staging / "stage-restore.json", receipt)
        pin_checkpoint(staging / "checkpoints", plan, entry["step"], identity)
        if destination.exists():
            raise FileExistsError("stage restore output was created while preparing it")
        os.rename(staging, destination)
    return receipt
