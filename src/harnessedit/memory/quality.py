"""One reward reader for instance estimates and rebuildable Bucket summaries."""
from __future__ import annotations

import math


def quality(outcome: dict, weights: dict | None = None) -> float:
    if "learning_reward" in outcome:
        value = outcome["learning_reward"]
        if (outcome.get("valid") is not True or not outcome.get("evaluation_context_id")
                or isinstance(value, bool) or not isinstance(value, (int, float))
                or not math.isfinite(value) or not 0 <= value <= 1):
            raise ValueError("benchmark Memory requires a valid, contextualized reward in [0,1]")
        return float(value)
    if weights is None:
        return float(outcome.get("overall_quality", 0))
    values = {key: float(outcome.get(key, 0)) for key in (
        "edit_success", "preservation", "visual_quality")}
    denominator = sum(max(0, float(weights.get(key, 0))) for key in values)
    if denominator <= 0:
        raise ValueError("quality weights require one positive value")
    result = sum(max(0, float(weights.get(key, 0))) * value for key, value in values.items()) / denominator
    return result * float(dict(outcome.get("task_specific_scores") or {}).get("core_checks_passed", 1))
