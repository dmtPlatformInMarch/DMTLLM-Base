"""Durable state for resumable μP grid searches."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


SEARCH_RESULT_FORMAT = "dmt-mup-search-results"
SEARCH_RESULT_VERSION = 1


@dataclass(frozen=True)
class Trial:
    width: int
    learning_rate: float
    weight_decay: float
    init_mult: float
    input_mult: float
    attn_mult: float
    output_mult: float
    seed: int


@dataclass(frozen=True)
class EvaluationRecord:
    """Losses and the learning rates used for a completed training step."""

    step: int
    tokens_seen: int
    training_loss: float
    mean_training_loss: float
    mean_training_steps: int
    validation_loss: float
    learning_rate: float
    lr_multiplier: float
    parameter_group_lrs: list[float]
    elapsed_seconds: float

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class TrialResult:
    trial: Trial
    parameters: int
    best_validation_loss: float
    final_validation_loss: float
    final_training_loss: float
    elapsed_seconds: float
    tokens_seen: int
    history: list[EvaluationRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {**asdict(self), "trial": asdict(self.trial)}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "TrialResult":
        try:
            trial = Trial(**dict(value["trial"]))
            return cls(
                trial=trial,
                parameters=int(value["parameters"]),
                best_validation_loss=float(value["best_validation_loss"]),
                final_validation_loss=float(value["final_validation_loss"]),
                final_training_loss=float(value["final_training_loss"]),
                elapsed_seconds=float(value["elapsed_seconds"]),
                tokens_seen=int(value["tokens_seen"]),
                history=[EvaluationRecord(**record) for record in value.get("history", [])],
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError("invalid trial result in search state") from error


def timestamp_utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def trial_key(trial: Trial) -> str:
    return json.dumps(asdict(trial), sort_keys=True, separators=(",", ":"))


def _json_normalized(value: Any) -> Any:
    """Return the representation that survives a JSON write/read round trip."""

    return json.loads(json.dumps(value, ensure_ascii=False))


def write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    """Replace a JSON file only after its new contents reach disk."""

    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".part")
    with partial.open("w", encoding="utf-8") as destination:
        json.dump(payload, destination, ensure_ascii=False, indent=2)
        destination.write("\n")
        destination.flush()
        os.fsync(destination.fileno())
    partial.replace(path)


def load_resume_state(
    path: Path,
    *,
    expected_run_spec: Mapping[str, Any],
    planned_trials: Sequence[Trial],
) -> tuple[dict[str, Any], list[TrialResult]]:
    path = Path(path).expanduser().resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"cannot read search state: {path}") from error
    if not isinstance(payload, dict):
        raise ValueError("search state must be a JSON object")
    if payload.get("format") != SEARCH_RESULT_FORMAT:
        raise ValueError("search state has an unsupported format")
    if payload.get("version") != SEARCH_RESULT_VERSION:
        raise ValueError("search state has an unsupported version")
    if payload.get("run_spec") != _json_normalized(expected_run_spec):
        raise ValueError(
            "search state does not match the current config, data, base shapes, "
            "device type, or precision; choose another --output or use --overwrite"
        )

    raw_results = payload.get("results")
    if not isinstance(raw_results, list):
        raise ValueError("search state results must be a list")
    results = [TrialResult.from_dict(value) for value in raw_results]
    planned_keys = {trial_key(trial) for trial in planned_trials}
    observed_keys: set[str] = set()
    for result in results:
        key = trial_key(result.trial)
        if key not in planned_keys:
            raise ValueError("search state contains a trial outside the current grid")
        if key in observed_keys:
            raise ValueError("search state contains a duplicate completed trial")
        observed_keys.add(key)
    return payload, results
