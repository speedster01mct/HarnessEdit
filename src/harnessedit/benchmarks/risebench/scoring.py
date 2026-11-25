"""RISEBench formulas, without model calls or MiniBench score calibration."""
from __future__ import annotations

PROTOCOL_ID = "risebench-reference-flags-normalized"
CATEGORIES = ("temporal_reasoning", "causal_reasoning", "spatial_reasoning", "logical_reasoning")
PATCHES = ("normalize_missing_boolean_flags", "use_per_sample_reasoning_wo_ins")


def applicable(context: dict) -> tuple[str, ...]:
    return tuple(name for name in ("AC", "R", "VP")
                 if not (name == "AC" and context.get("consistency_free"))
                 and not (name == "VP" and context["category"] == "logical_reasoning"))


def score(context: dict, raw: dict[str, int]) -> dict:
    logical = context["category"] == "logical_reasoning"
    if context["category"] not in CATEGORIES or set(raw) != set(applicable(context)):
        raise ValueError("RISEBench category or applicable dimension mismatch")
    allowed = {0, 1} if logical else {1, 2, 3, 4, 5}
    if any(type(value) is not int or value not in allowed for value in raw.values()):
        raise ValueError(f"RISEBench raw scores must be integers in {sorted(allowed)}")
    mapped = {key: (1 + 4 * value if logical else value) for key, value in raw.items()}
    ac, reasoning, vp = (mapped.get(key) for key in ("AC", "R", "VP"))
    if logical:
        total = .3 * ac + .7 * reasoning
    elif context.get("consistency_free"):
        total = .8 * reasoning + .2 * vp
    else:
        total = .3 * ac + .5 * reasoning + .2 * vp
    if reasoning == 1:
        total = max(1, .5 * total)
    percentage = round(25 * (total - 1), 10)
    return {"raw": raw, "AC": ac, "R": reasoning, "VP": vp,
            "accuracy": int(all(value == 5 for value in mapped.values())),
            "score_origin": round(total, 10), "score_percentage": percentage,
            "learning_reward": percentage / 100,
            "completion": all(value == 5 for value in mapped.values())}
