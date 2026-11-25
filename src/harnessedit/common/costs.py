from __future__ import annotations
from collections import Counter


METHOD_COST_SECTIONS = ("routing", "pe", "generator")
CALL_FIELDS = frozenset({"llm_calls", "vlm_calls", "search_calls", "vision_tool_calls",
                         "structure_model_calls", "renderer_calls", "edit_calls"})



def method_cost(costs: dict, weights: dict) -> float:
    totals: Counter = Counter()
    for section in METHOD_COST_SECTIONS:
        for key, value in dict(costs.get(section) or {}).items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                totals[key] += value
    return round(sum(float(weights.get(key, 0)) * value for key, value in totals.items()), 8)


def method_calls(costs: dict) -> int:
    return sum(int(value) for section in METHOD_COST_SECTIONS
               for key, value in dict(costs.get(section) or {}).items() if key in CALL_FIELDS)
