"""A versioned YaRN overlay on the frozen EXP21 plan and prepared orders."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

from .final_config import (FinalConfig, RUNTIME_SOURCES as LEGACY_SOURCES,
                           expected_cursors, microbatches, stage_learning_rate, stage_position)
from .final_config import load_plan as load_legacy_plan


RUNTIME_SOURCES = (*LEGACY_SOURCES, "model/yarn.py", "training/yarn_config.py",
                   "training/yarn_training.py", "training/yarn_export.py", "training/final_io.py",
                   "training/yarn_checkpoint_io.py", "training/yarn_checkpoint_compat.json")


@dataclass(frozen=True)
class YarnConfig(FinalConfig):
    rope_policy: str = "yarn-v1"
    yarn_beta_fast: float = 32.0
    yarn_beta_slow: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if (self.rope_policy != "yarn-v1"
                or not all(math.isfinite(v) for v in (self.yarn_beta_fast, self.yarn_beta_slow))
                or not self.yarn_beta_fast > self.yarn_beta_slow > 0):
            raise ValueError("expected yarn-v1 with finite beta_fast > beta_slow > 0")


def load_plan(config):
    plan, reference, family = load_legacy_plan(config)
    original = plan["stages"][0]["sequence_length"]
    for stage in plan["stages"][1:]:
        factor = stage["sequence_length"] / original
        stage["rope"] = {**stage["rope"], "type": "yarn", "theta": family.rope_theta, "position_scale": factor,
                         "original_context_length": original, "beta_fast": config.yarn_beta_fast,
                         "beta_slow": config.yarn_beta_slow, "attention_factor": 1 + 0.1 * math.log(factor),
                         "sink_temperature_policy": "scale-real-qk-only"}
    plan["model"]["rope_policy"] = config.rope_policy
    return plan, reference, family


def describe(config):
    plan, reference, _ = load_plan(config)
    return {"config": config.to_dict(), "initialization": "explicit full-checkpoint migration or fresh YaRN run",
            "budget": plan["budget"], "stages": plan["stages"], "optimizer": plan["optimizer"],
            "model": plan["model"], "reference": reference.to_dict(),
            "planning": "Original Linear PI throughput receipts do not validate YaRN throughput; profile again."}


def make_run_spec(config, plan, reference, orders, *, device_type, torch_version, sources=RUNTIME_SOURCES):
    from .long_document_audit import PROJECT_ROOT, file_hash
    options = config.to_dict()
    for name in ("output_dir", "prepared_root", "dataset_root", "design_plan", "reference_config"):
        options.pop(name)
    return {"config": options, "plan": plan, "orders_sha256": orders,
            "model_config_sha256": file_hash(Path(reference.model_config)),
            "reference_config_sha256": file_hash(Path(config.reference_config)),
            "base_shapes_sha256": file_hash(Path(reference.base_shapes)),
            "device_type": device_type, "torch_version": torch_version,
            "source_sha256": {name: file_hash(PROJECT_ROOT / name) for name in sources}}
