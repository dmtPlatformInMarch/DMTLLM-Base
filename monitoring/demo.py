"""Small, explicitly synthetic logs for trying the UI without training data."""

import json
import math
from pathlib import Path
import random
from tempfile import TemporaryDirectory


def create_demo():
    temporary = TemporaryDirectory(prefix="dmt-monitoring-demo-")
    run = Path(temporary.name) / "exp21_demo"
    (run / "checkpoints" / "stages" / "extend8k").mkdir(parents=True)
    randomizer = random.Random(42)
    unit, step = 1048576, 3850
    stages, offset = [], 0
    for name, updates, length in (("base4k", 2600, 4096), ("extend8k", 500, 8192),
                                  ("extend16k", 500, 16384), ("extend32k", 700, 32768)):
        stages.append({"name": name, "updates": updates, "sequence_length": length,
                       "planned_tokens": updates * unit, "activation_checkpointing": length == 32768,
                       "long_micro_batch_size": 4 if length == 4096 else 1,
                       "short_micro_batch_size": 4, "gradient_accumulation_steps": 64,
                       "rope": {"type": "standard" if length == 4096 else "yarn", "position_scale": length / 4096}})
    groups = {"en": -.08, "ko": .15, "ja": .22, "zh": .2, "ar": .4,
              "de": .12, "fr": .05, "code-python": -.12, "code-javascript": -.02}
    rows = []
    for index, stage in enumerate(stages):
        if offset > step:
            break
        rows.append({"event": "stage_start", "step": offset, "tokens_seen": offset * unit, "stage": stage["name"]})
        for current in range((offset // 8 + 1) * 8, min(step, offset + stage["updates"]) + 1, 8):
            loss = 2.9 + 7.8 * math.exp(-current / 650)
            rate = [26300, 23100, 18700, 11200][index]
            row = {"event": "train", "step": current, "tokens_seen": current * unit, "stage": stage["name"],
                   "loss": loss + randomizer.uniform(-.04, .04), "mean_updates": 8,
                   "base_lr": min(current / 1024, 1) * .001 if index == 0 else .0001,
                   "parameter_group_lrs": [.001, .001, .000125], "parameter_group_weight_decays": [0., 0., .1],
                   "grad_norm_before_clip": .13 + randomizer.random() * .12 + (1.1 if current % 640 == 0 else 0),
                   "sink_grad_norm_after_clip": .00003 + randomizer.random() * .0001,
                   "sink_logit_min": -.06 - current / 15000, "sink_logit_max": .01 + current / 30000,
                   "train_tokens_per_second": rate + randomizer.uniform(-200, 200),
                   "peak_allocated_bytes": [143, 149, 151, 155][index] * 1e9,
                   "peak_reserved_bytes": [147, 152, 156, 161][index] * 1e9,
                   "activation_checkpointing": stage["activation_checkpointing"]}
            rows.append(row)
            if current % 64 == 0:
                rows.append({"event": "validation", "step": current, "tokens_seen": current * unit,
                             "stage": stage["name"], "context": 4096, "loss": loss + .08,
                             "tokens": unit, "unique_windows": 256})
                if index:
                    rows.append({"event": "validation_long", "step": current, "tokens_seen": current * unit,
                                 "stage": stage["name"], "context": stage["sequence_length"],
                                 "loss": loss + .22, "tokens": unit, "unique_windows": 32})
            if current % 256 == 0:
                values = {g: {"loss": loss + .08 + delta, "tokens": 131072, "unique_windows": 32}
                          for g, delta in groups.items()}
                rows.append({"event": "validation_groups", "step": current, "tokens_seen": current * unit,
                             "stage": stage["name"], "groups": values})
                if index:
                    rows.append({"event": "validation_long_groups", "step": current, "tokens_seen": current * unit,
                                 "stage": stage["name"], "context": stage["sequence_length"], "groups": values})
        offset += stage["updates"]
    state = {"status": "stopped", "step": rows[-1]["step"], "tokens_seen": rows[-1]["tokens_seen"],
             "total_steps": 4300, "planned_train_tokens": 4300 * unit,
             "run_spec": {"config": {"eval_interval": 64, "group_eval_interval": 256, "checkpoint_interval": 256},
                          "plan": {"budget": {"tokens_per_update": unit}, "stages": stages,
                                   "optimizer": {"max_grad_norm": 1.0}}}}
    (run / "state.json").write_text(json.dumps(state))
    (run / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (run / "checkpoints" / "latest.json").write_text(json.dumps({"step": 3840, "tokens_seen": 3840 * unit}))
    (run / "checkpoints" / "stages" / "extend8k" / "checkpoint.json").write_text(
        json.dumps({"stage": "extend8k", "step": 2600, "tokens_seen": 2600 * unit, "checkpoint_bytes": 40_000_000_000}))
    return temporary
