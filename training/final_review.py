"""Recalculate the 100B timeline from final-recipe profiles without Torch."""

from __future__ import annotations

import json
import math
from pathlib import Path

from .final_config import RUNTIME_SOURCES, load_plan, microbatches
from .final_io import same_training_config
from .long_document_audit import PROJECT_ROOT, file_hash, write_json


def review(config, *, profile_root="training/profiles"):
    plan, reference, _ = load_plan(config)
    target_days = plan["budget"].get("target_planning_days")
    hard_days = plan["budget"].get("deadline_planning_days")
    if target_days is not None and (hard_days is None or type(target_days) not in {int, float}
                                   or not math.isfinite(target_days) or not 0 < target_days <= hard_days):
        raise ValueError("target planning days must be positive and no greater than the hard deadline")
    expected_sources = {name: file_hash(PROJECT_ROOT / name) for name in (*RUNTIME_SOURCES, "training/final_profile.py")}
    expected_inputs = {key: file_hash(Path(value)) for key, value in (
        ("reference_config", config.reference_config), ("model_config", reference.model_config),
        ("base_shapes", reference.base_shapes), ("data_reference_config", config.data_reference_config))}
    rows, problems, orders = [], [], set()
    check_path = Path(config.prepared_root) / "check-model.json"
    try:
        check = json.loads(check_path.read_text())
        check_sources = {name: file_hash(PROJECT_ROOT / name) for name in (*RUNTIME_SOURCES, "training/final_checks.py")}
        if (check.get("result") != "PASS" or not same_training_config(check["config"], config.to_dict()) or check["plan"] != plan
                or check["source_sha256"] != check_sources or not check["device"].startswith("cuda")):
            raise ValueError("model check is not a current CUDA PASS")
    except (OSError, KeyError, ValueError, TypeError) as error:
        problems.append(f"check-model: {error}")
    for index, stage in enumerate(plan["stages"]):
        path = Path(profile_root) / f"exp{config.experiment_number:02d}_{stage['name']}" / "summary.json"
        row = {"stage": stage["name"], "profile": str(path), "status": "MISSING"}
        try:
            value = json.loads(path.read_text())
            row["status"] = value.get("status")
            if (value.get("format"), value.get("version"), value.get("status")) != ("dmt-final-profile", 1, "MEASURED"):
                raise ValueError(f"profile is {value.get('status')}, not MEASURED")
            if (not same_training_config(value["config"], config.to_dict()) or value["plan"] != plan
                    or value["source_sha256"] != expected_sources or value["input_hashes"] != expected_inputs
                    or value["activation_checkpointing"] != stage["activation_checkpointing"]
                    or value["tokens_per_update"] != plan["budget"]["tokens_per_update"]
                    or value["microbatch_schedule"] != [list(row) for row in microbatches(plan, index)]
                    or value["stage"] != stage["name"]):
                raise ValueError("profile identity/execution settings differ from this final recipe")
            if not value["runtime"]["device"].startswith("cuda") or "B200" not in value["runtime"].get("gpu_name", ""):
                raise ValueError("expected a CUDA B200 profile")
            wanted_torch = plan.get("hardware", {}).get("torch_version")
            if wanted_torch is not None and value["runtime"]["torch_version"] != wanted_torch:
                raise ValueError("profile Torch version differs from the final design")
            capacity = value["runtime"].get("total_memory_bytes")
            for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
                if type(value.get(key)) is not int or value[key] <= 0 or (capacity is not None and value[key] > capacity):
                    raise ValueError("profile memory measurement is missing or exceeds device capacity")
            measurements = value["measurements"]
            seconds = sum(r["wall_seconds"] for r in measurements)
            if (not measurements or len(measurements) != value["measure_updates"]
                    or value["completed_updates"] != value["warmup_updates"] + value["measure_updates"]
                    or any(not math.isfinite(r[k]) for r in measurements for k in ("wall_seconds", "loss", "grad_norm_before_clip"))
                    or any(r["wall_seconds"] <= 0 for r in measurements)):
                raise ValueError("invalid measured update history")
            rate = len(measurements) * plan["budget"]["tokens_per_update"] / seconds
            if not math.isclose(rate, value["tokens_per_second"], rel_tol=1e-10):
                raise ValueError("profile throughput differs from measured updates")
            order_hash = value["orders_sha256"]
            if not isinstance(order_hash, str) or len(order_hash) != 64:
                raise ValueError("missing prepared order identity")
            orders.add(order_hash)
            policy = value["optimizer_policy"]
            if (policy["input_embedding_weight_decay"] != reference.embedding_weight_decay
                    or policy["output_weight_decay"] != reference.embedding_weight_decay or not policy["weights_tied"]):
                raise ValueError("profile optimizer policy differs from the final recipe")
            row.update(tokens_per_second=rate, train_days=stage["planned_tokens"] / rate / 86400,
                       profile_checkpoint_interval=value["config"]["checkpoint_interval"],
                       peak_allocated_bytes=value["peak_allocated_bytes"], peak_reserved_bytes=value["peak_reserved_bytes"])
        except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError) as error:
            row["error"] = str(error)
            problems.append(f"{stage['name']}: {error}")
        rows.append(row)
    if len(orders) > 1:
        problems.append("stage profiles used different prepared data orders")
    train_days = sum(r["train_days"] for r in rows) if not problems else None
    fraction = plan["budget"]["planning_train_fraction_of_wall_time"]
    wall_days = train_days / fraction if train_days is not None else None
    result = {"format": "dmt-final-launch-review", "version": 1,
              "status": "INCOMPLETE" if problems else ("PASS" if hard_days is None or wall_days <= hard_days else "OVER_BUDGET"),
              "config": config.to_dict(), "planned_tokens": plan["budget"]["planned_tokens"],
              "stages": rows, "problems": problems, "train_days": train_days,
              "planning_train_fraction": fraction, "wall_days": wall_days,
              "checkpoint_policy": {"interval_updates": config.checkpoint_interval, "keep_checkpoints": config.keep_checkpoints,
                                    "profile_excludes_checkpoint_io": True},
              "scope": "Memory/timing review of the exact recipe; not a long-context quality certification."}
    if target_days is not None:
        result.update(target_planning_days=target_days, hard_limit_days=hard_days,
                      target_status="UNVERIFIED" if wall_days is None else
                          ("WITHIN_TARGET" if wall_days <= target_days else "ABOVE_TARGET"))
    write_json(Path(config.prepared_root) / "launch-review.json", result)
    return result
