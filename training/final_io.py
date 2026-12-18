"""Apply checkpoint I/O policy without changing a resumed model's identity.

The frozen final trainer hashes checkpoint cadence and retention with training
settings. Preserve those identity fields for an existing run while applying the
current I/O policy. All other settings and source hashes remain exact.
"""

from __future__ import annotations

from dataclasses import replace
import fcntl
import json
from pathlib import Path


IO_FIELDS = ("checkpoint_interval", "keep_checkpoints")


def same_training_config(saved, current):
    """Profiles do no checkpoint I/O; only cadence and retention may differ."""
    if not isinstance(saved, dict) or not isinstance(current, dict):
        return False
    if any(type(values.get(key)) is not int or values[key] <= 0
           for values in (saved, current) for key in IO_FIELDS):
        return False
    return ({k: v for k, v in saved.items() if k not in IO_FIELDS}
            == {k: v for k, v in current.items() if k not in IO_FIELDS})


class _CheckpointConfig:
    """Separate effective save policy from the legacy serialized run identity."""

    def __init__(self, configured, identity_policy):
        self.configured = configured
        self.identity = replace(configured, **identity_policy)

    def __getattr__(self, name):
        return getattr(self.configured, name)

    def to_dict(self):
        return self.identity.to_dict()


def run_final(config, *, device="cuda", resume=False, max_steps=None, _plan_loader=None, _runner=None):
    # Imports remain lazy so review and describe continue to work without Torch.
    from .final_config import load_plan
    from .final_training import _run_locked
    from .long_document_audit import write_json
    from .main_training import device_for

    # A separate, versioned continuation runtime can reuse only the I/O wrapper.
    # Default imports and checkpoint identity remain unchanged for legacy runs.
    load_plan = _plan_loader or load_plan
    _run_locked = _runner or _run_locked

    plan, reference, family = load_plan(config)
    if not plan["budget"]["planned_tokens"]:
        return {"status": "disabled", "step": 0, "tokens_seen": 0}
    if max_steps is not None and (type(max_steps) is not int or max_steps <= 0):
        raise ValueError("max_steps must be positive")
    selected = device_for(device, reference)
    output = Path(config.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another main trainer owns this output") from error
        # Do not alter the receipt of a run which cannot be started as requested.
        if not resume and any((output / name).exists() for name in ("state.json", "metrics.jsonl", "checkpoints", "exports")):
            raise FileExistsError("main output contains a run; use --resume or a new output directory")
        identity_policy = {key: getattr(config, key) for key in IO_FIELDS}
        state_path = output / "state.json"
        if resume and state_path.exists():
            state = json.loads(state_path.read_text())
            identity_policy = {key: state["run_spec"]["config"][key] for key in IO_FIELDS}
            if any(type(value) is not int or value <= 0 for value in identity_policy.values()):
                raise ValueError("invalid checkpoint I/O policy in the original run identity")
        effective = _CheckpointConfig(config, identity_policy)
        path = output / "checkpoint-policy.json"
        policy = {"format": "dmt-final-checkpoint-policy", "version": 1,
                  "checkpoint_interval": config.checkpoint_interval, "keep_checkpoints": config.keep_checkpoints,
                  "identity_checkpoint_interval": identity_policy["checkpoint_interval"],
                  "identity_keep_checkpoints": identity_policy["keep_checkpoints"], "resume": resume,
                  "status": "configured", "last_error": None,
                  "scope": "Only checkpoint I/O cadence and retention may differ; all training/data/runtime identity checks remain strict."}
        write_json(path, policy)
        print(f"checkpoint policy: every {config.checkpoint_interval:,} updates; keep {config.keep_checkpoints}; "
              f"original identity interval {identity_policy['checkpoint_interval']:,}, "
              f"keep {identity_policy['keep_checkpoints']}", flush=True)
        try:
            result = _run_locked(effective, plan, reference, family, selected, output, resume, max_steps)
        except BaseException as error:
            write_json(path, {**policy, "status": "failed", "last_error": f"{type(error).__name__}: {error}"})
            raise
        write_json(path, {**policy, "status": result["status"]})
        return result
