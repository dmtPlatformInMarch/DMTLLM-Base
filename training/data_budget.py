"""Exact percentage budgets for the complete packed train pool; no Torch needed."""

from __future__ import annotations

from copy import deepcopy
from decimal import Decimal, InvalidOperation
from fractions import Fraction


def data_percent(value) -> Decimal:
    try:
        result = Decimal(str(value))
    except InvalidOperation as error:
        raise ValueError("data percent must be a number from 0 to 100") from error
    if not result.is_finite() or not 0 <= result <= 100:
        raise ValueError("data percent must be finite and between 0 and 100")
    return result


def percentage_budget(source_tokens: int, percent, tokens_per_update: int) -> dict:
    if type(source_tokens) is not int or source_tokens < 0:
        raise ValueError("source train tokens must be a non-negative integer")
    if type(tokens_per_update) is not int or tokens_per_update <= 0:
        raise ValueError("tokens per update must be a positive integer")
    value = data_percent(percent)
    fraction = Fraction(value) / 100
    requested = source_tokens * fraction.numerator // fraction.denominator
    updates = requested // tokens_per_update
    return {
        "data_percent": format(value, "f"), "basis": "complete-train-pool",
        "source_train_tokens": source_tokens, "requested_train_tokens": requested,
        "planned_train_tokens": updates * tokens_per_update, "total_updates": updates,
        "tokens_per_update": tokens_per_update, "rounding": "floor-to-complete-updates",
        "scope": "training exposures; does not select a unique subset of source windows",
    }


def _allocate(total: int, weights: dict[str, int]) -> dict[str, int]:
    if type(total) is not int or total < 0 or any(type(w) is not int or w < 0 for w in weights.values()):
        raise ValueError("allocation counts and weights must be non-negative integers")
    denominator = sum(weights.values())
    if not denominator:
        if total:
            raise ValueError("cannot allocate a positive budget without source weights")
        return {name: 0 for name in weights}
    result = {name: total * weight // denominator for name, weight in weights.items()}
    ranked = sorted(weights, key=lambda name: (-(total * weights[name] % denominator), name))
    for name in ranked[:total - sum(result.values())]:
        result[name] += 1
    return result


def plan_with_data_percent(plan: dict, percent) -> dict:
    """Rebudget a design, keeping stage proportions and complete optimizer updates.

    The input remains unchanged. The returned artifact is still a design, not a
    runnable multi-stage trainer config or a materialized dataset subset.
    """
    result = deepcopy(plan)
    unit = plan["budget"]["tokens_per_update"]
    selection = percentage_budget(plan["data"]["source_train_tokens"], percent, unit)
    stages = plan["stages"]
    weights = {str(i): stage.get("requested_tokens", stage["planned_tokens"])
               for i, stage in enumerate(stages)}
    updates = _allocate(selection["total_updates"], weights)
    for i, stage in enumerate(result["stages"]):
        old_tokens = stages[i]["planned_tokens"]
        count = updates[str(i)]
        stage["updates"] = count
        stage["planned_tokens"] = stage["requested_tokens"] = count * unit
        for key in ("long_channel_tokens", "short_channel_tokens"):
            amount = Fraction(stages[i][key], old_tokens) * stage["planned_tokens"]
            if amount.denominator != 1:
                raise ValueError("stage channel budget is not aligned to a complete update")
            stage[key] = int(amount)
    result["budget"].update(requested_tokens=selection["requested_train_tokens"],
                            planned_tokens=selection["planned_train_tokens"],
                            total_updates=selection["total_updates"])
    result["data_selection"] = selection
    base = result["stages"][0]
    warmup = base.get("lr", {}).get("warmup_updates", 0)
    selection["base_warmup_fits"] = base["updates"] > warmup
    selection["all_context_stages_enabled"] = all(stage["updates"] for stage in result["stages"])
    selection["stage_rule"] = "largest-remainder updates in the reference stage token proportions"
    groups = result["data"]["groups"]
    length = base["sequence_length"]
    weights = {name: values["source_4k_windows"] for name, values in groups.items()}
    base_windows = base["planned_tokens"] // length
    short_windows = sum(stage["short_channel_tokens"] for stage in result["stages"][1:]) // length
    if base_windows + short_windows > sum(weights.values()):
        raise ValueError("budget exceeds distinct base/short-channel source windows")
    base_quota = _allocate(base_windows, weights)
    short_quota = _allocate(short_windows, {name: weight - base_quota[name] for name, weight in weights.items()})
    for name, values in groups.items():
        values.update(base4k_target_windows=base_quota[name], base4k_target_tokens=base_quota[name] * length,
                      extension_short_target_windows=short_quota[name],
                      extension_short_target_tokens=short_quota[name] * length)
    result["data"].update(base4k_order_payload_bytes=base_windows * 4,
                          extension_short_order_payload_bytes=short_windows * 4,
                          quota_rule="Base: largest remainder over source windows; short: over remaining windows.")
    result["planning"].pop("scenario_values_not_measurements", None)
    result["execution_ready"] = False
    return result
