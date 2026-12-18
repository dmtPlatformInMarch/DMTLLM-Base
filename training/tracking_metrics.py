"""Scalar metric mapping shared by experiment-tracking observers (no Torch)."""

from __future__ import annotations

import math


def metric_points(row):
    """Yield scalar metrics with explicit optimizer steps and subset contexts."""
    step = row.get("step")
    if type(step) is not int or step < 0:
        raise ValueError("metric record needs a nonnegative integer step")
    event = row.get("event")
    if event not in {"train", "validation", "validation_long", "validation_groups", "validation_long_groups"}:
        return
    context = {"subset": "train" if event == "train" else "validation",
               "stage": row.get("stage", "unknown")}
    if event != "train":
        context["context_length"] = row.get("context", 4096)
    if event == "validation_long_groups" and "context" not in row:
        raise ValueError("long group validation needs a context length")

    def scalars(values, ctx):
        for name, value in values.items():
            if type(value) not in {int, float, bool} or not math.isfinite(value):
                continue
            if name in {"step", "context"}:
                continue
            if name in {"peak_allocated_bytes", "peak_reserved_bytes"}:
                name, value = name.replace("_bytes", "_gb"), value / 1e9
            elif name == "tokens":
                name = "evaluation_tokens"
            yield {"value": float(value), "name": name, "step": step, "context": ctx}

    if event.endswith("_groups"):
        for group, values in row["groups"].items():
            if values is not None:
                yield from scalars(values, {**context, "group": group})
    else:
        yield from scalars(row, context)
        for key, name in (("parameter_group_lrs", "parameter_group_lr"),
                          ("parameter_group_weight_decays", "parameter_group_weight_decay")):
            for index, value in enumerate(row.get(key, [])):
                yield from scalars({name: value}, {**context, "parameter_group": index})
