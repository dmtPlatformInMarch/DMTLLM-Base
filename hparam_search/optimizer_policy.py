"""Optional embedding decay policy layered on the existing μP optimizer.

Parameter identity determines the override, so tied input/output weights stay
in one group. The original μP builder and its legacy defaults are preserved.
"""

from __future__ import annotations

import math


def set_embedding_weight_decay(optimizer, model, weight_decay):
    """Split input embedding out of its initial group, preserving μP LRs.

    Call before the first update and before restoring optimizer state. Untied
    output weights keep their existing decay. Existing moments must never be
    reassigned to newly partitioned groups implicitly.
    """
    if type(weight_decay) not in (int, float) or not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("embedding_weight_decay must be finite and non-negative")
    if optimizer.state:
        raise ValueError("set embedding decay before optimizer updates or checkpoint restore")
    embedding = model.token_embedding.weight
    occurrences = sum(p is embedding for g in optimizer.param_groups for p in g["params"])
    if occurrences != 1:
        raise ValueError("input embedding must occur exactly once in optimizer groups")
    groups = []
    for group in optimizer.param_groups:
        shared = [p for p in group["params"] if p is embedding]
        if not shared or group["weight_decay"] == weight_decay:
            groups.append(dict(group))
            continue
        remaining = [p for p in group["params"] if p is not embedding]
        if remaining:
            groups.append({**group, "params": remaining})
        groups.append({**group, "params": shared, "weight_decay": float(weight_decay)})
    optimizer.param_groups.clear()
    for group in groups:
        optimizer.add_param_group(group)


def decay_summary(optimizer, model):
    """Record actual roles and groups without duplicating a tied parameter."""
    embedding, readout = model.token_embedding.weight, model.readout.weight

    def decay(parameter):
        groups = [g for g in optimizer.param_groups if any(p is parameter for p in g["params"])]
        if len(groups) != 1:
            raise ValueError("embedding/readout must occur exactly once in optimizer groups")
        return float(groups[0]["weight_decay"])

    return {
        "weights_tied": embedding is readout,
        "input_embedding_weight_decay": decay(embedding),
        "output_weight_decay": decay(readout),
        "groups": [{"weight_decay": float(g["weight_decay"]),
                    "parameter_tensors": len(g["params"]),
                    "parameter_count": sum(p.numel() for p in g["params"]),
                    "contains_input_embedding": any(p is embedding for p in g["params"]),
                    "contains_output_weight": any(p is readout for p in g["params"])}
                   for g in optimizer.param_groups],
    }
