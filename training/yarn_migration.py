"""Explicitly fork a stopped Linear PI run before its first extension update."""

from __future__ import annotations

from dataclasses import fields
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tempfile

import torch

from .checkpoint import latest_checkpoint, save_checkpoint, truncate_metrics
from .final_config import FinalConfig, RUNTIME_SOURCES as LEGACY_SOURCES
from .final_config import load_plan as load_legacy_plan
from .final_data import load_data
from .final_io import same_training_config
from .long_document_audit import file_hash, write_json
from .yarn_config import load_plan, make_run_spec, expected_cursors, stage_position


def migrate(config, *, source_run, dry_run=False):
    source, destination = Path(source_run).resolve(), Path(config.output_dir).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("source and YaRN output must be separate, non-nested run directories")
    if not source.is_dir():
        raise FileNotFoundError("source run directory does not exist")
    if destination.exists():
        raise FileExistsError("YaRN output already exists; migration never overwrites a run")
    with (source / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("source trainer is still running; stop it and wait for checkpoint commit first") from error
        path = latest_checkpoint(source / "checkpoints")
        print(f"reading full checkpoint on CPU: {path}; large Adam states can take several minutes ...", flush=True)
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if (saved.get("format"), saved.get("version")) != ("dmt-final-checkpoint", 1):
            raise ValueError("migration requires an original final-training full checkpoint")
        parent = saved["run_spec"]
        plan, reference, _ = load_plan(config)
        old = FinalConfig(**{field.name: getattr(config, field.name) for field in fields(FinalConfig)})
        legacy_plan, _, _ = load_legacy_plan(old)
        data = load_data(config)
        expected = make_run_spec(old, legacy_plan, reference, data.order_sha256,
                                 device_type=parent["device_type"], torch_version=str(torch.__version__),
                                 sources=LEGACY_SOURCES)
        if (not same_training_config(parent["config"], expected["config"])
                or {k: v for k, v in parent.items() if k != "config"}
                != {k: v for k, v in expected.items() if k != "config"}):
            raise ValueError("source checkpoint differs in plan, data, config, Torch version or legacy runtime")
        step = saved["step"]
        if (type(step) is not int or not 0 < step <= plan["stages"][0]["updates"]
                or saved["tokens_seen"] != step * plan["budget"]["tokens_per_update"]
                or saved["cursors"] != expected_cursors(plan, step)
                or saved["scheduler"]["position"] != stage_position(plan, step)):
            raise ValueError("source must be a committed 4K checkpoint before any Linear PI extension update")
        for key in ("model", "optimizer", "python_rng", "numpy_rng", "torch_rng", "cuda_rng", "last_validation"):
            if key not in saved:
                raise ValueError(f"source full checkpoint is missing {key}")
        spec = make_run_spec(config, plan, reference, data.order_sha256,
                             device_type=parent["device_type"], torch_version=str(torch.__version__))
        identity = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
        receipt = {"format": "dmt-yarn-migration", "version": 1, "step": step,
                   "tokens_seen": saved["tokens_seen"], "source_checkpoint": str(path),
                   "source_run_identity": hashlib.sha256(json.dumps(parent, sort_keys=True).encode()).hexdigest(),
                   "run_identity": identity, "source_checkpoint_bytes": path.stat().st_size,
                   "policy": config.rope_policy, "first_yarn_step": plan["stages"][0]["updates"] + 1,
                   "preserved": ["model", "optimizer", "scheduler", "RNG", "cursors", "last_validation"],
                   "tracking": "New run directory and W&B identity; committed historical metrics are copied."}
        if dry_run:
            return {**receipt, "status": "VALIDATED_ONLY"}
        print("hashing original checkpoint and writing independent YaRN checkpoint ...", flush=True)
        receipt["source_checkpoint_sha256"] = file_hash(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f".{destination.name}-migration-", dir=destination.parent) as temporary:
            staging = Path(temporary) / "run"
            staging.mkdir()
            converted = {**saved, "format": "dmt-yarn-checkpoint", "run_spec": spec}
            save_checkpoint(staging / "checkpoints", converted, keep=config.keep_checkpoints)
            if (source / "metrics.jsonl").exists():
                import shutil
                shutil.copyfile(source / "metrics.jsonl", staging / "metrics.jsonl")
                truncate_metrics(staging / "metrics.jsonl", step)
            stage_index, local = stage_position(plan, step)
            write_json(staging / "state.json", {"status": "migrated", "experiment_number": config.experiment_number,
                       "step": step, "tokens_seen": saved["tokens_seen"], "cursors": saved["cursors"],
                       "stage_index": stage_index, "stage_update": local, "run_identity": identity, "run_spec": spec,
                       "last_validation": saved["last_validation"], "last_error": None})
            write_json(staging / "migration.json", {**receipt, "status": "MIGRATED"})
            # Publish the entire completed run together. An existing live run's
            # nonempty output directory makes rename fail rather than overwrite.
            if destination.exists():
                raise FileExistsError("YaRN output was created while migration was in progress")
            os.rename(staging, destination)
        return {**receipt, "status": "MIGRATED", "output_dir": str(destination)}
