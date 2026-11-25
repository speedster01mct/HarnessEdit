from __future__ import annotations

import math
import re
from collections import Counter

from harnessedit.schemas import SIGNATURE_AXES, TaskSignature
from harnessedit.memory.applicability import task_features


def analysis_similarity(current: dict, historical: dict) -> float:
    """Compare task structure without benchmark metadata or an embedding service."""
    def features(analysis):
        values = set(task_features({}, analysis)["demands"])
        for goal in analysis.get("atomic_goals", []):
            values.add("operation:" + str(goal.get("operation", "")))
        for item in analysis.get("reasoning_requirements", []):
            values.add("inference:" + str(item.get("kind", "")))
            values.update("allow:" + str(change).casefold() for change in item.get("allowed_changes", []))
        for gap in analysis.get("unresolved_gaps", []):
            values.add("gap:" + str(gap.get("kind", "unspecified")))
            values.add("modality:" + str(gap.get("modality") or "text"))
            if gap.get("required_for"):
                values.add("dependency:external")
        for ambiguity in analysis.get("ambiguities", []):
            values.add("ambiguity:" + str(ambiguity.get("kind", "unspecified")))
        if analysis.get("explicit_constraints"):
            values.add("boundary:explicit")
        if analysis.get("preserve_mentions"):
            values.add("boundary:preserve")
        for key, rows in analysis.get("requirements", {}).items():
            if rows:
                values.add("requirement:" + key)
            for row in rows:
                if row.get("relation"):
                    values.add("relation:" + row["relation"].casefold())
        values.update("role:" + str(row.get("role", "")) for row in analysis.get("image_roles", []))
        return values
    left, right = features(current), features(historical)
    return len(left & right) / len(left | right) if left | right else 1.0


def signature_similarity(
    current: TaskSignature,
    historical: TaskSignature,
    axis_weights: dict[str, float] | None = None,
    *,
    verification_focus_weight: float = 0.1,
) -> float:
    """Compare capability demand, not shared absence or classification confidence."""
    weights = {
        axis: max(0.0, float((axis_weights or {}).get(axis, 1.0)))
        for axis in SIGNATURE_AXES
    }
    if not any(weights.values()):
        weights = dict.fromkeys(SIGNATURE_AXES, 1.0)
    active = {
        axis
        for axis in SIGNATURE_AXES
        if axis != "verification_need"
        and max(getattr(current, axis).value, getattr(historical, axis).value) >= 2
    }
    weights["verification_need"] *= 0.25
    if active:
        for axis in weights:
            if axis not in active and axis != "verification_need":
                weights[axis] *= 0.15
    differences = {
        axis: abs(getattr(current, axis).value - getattr(historical, axis).value) / 3.0
        for axis in SIGNATURE_AXES
        if weights[axis] > 0
    }
    mean_distance = sum(
        weights[axis] * value for axis, value in differences.items()
    ) / sum(weights.values())
    # A single large capability mismatch must not disappear in an eight-axis mean.
    peak_distance = max(
        value * (0.25 if axis == "verification_need" else 1.0)
        for axis, value in differences.items()
    )
    changed_ratio = sum(value > 0 for value in differences.values()) / len(differences)
    base = max(0.0, 1.0 - (mean_distance + peak_distance + changed_ratio) / 3.0) ** 2
    current_focus = set(current.verification_need.focus)
    historical_focus = set(historical.verification_need.focus)
    union = current_focus | historical_focus
    jaccard = len(current_focus & historical_focus) / len(union) if union else 1.0
    focus_weight = max(0.0, min(0.25, float(verification_focus_weight)))
    # Focus refines a compatible signature; it cannot rescue an incompatible one.
    return base * ((1.0 - focus_weight) + focus_weight * jaccard)


def text_tokens(text: str) -> Counter:
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    for phrase in re.findall(r"[\u3400-\u9fff]+", text):
        tokens.extend(phrase[index:index + 2] for index in range(max(1, len(phrase) - 1)))
    return Counter(tokens)


def instruction_similarity(current: str, historical: str) -> float:
    """Local lexical cosine: Latin words and Chinese bigrams; no embedding service."""
    left, right = text_tokens(current), text_tokens(historical)
    denominator = math.sqrt(
        sum(value * value for value in left.values())
        * sum(value * value for value in right.values())
    )
    return (
        min(
            1.0,
            sum(value * right.get(key, 0) for key, value in left.items()) / denominator,
        )
        if denominator
        else 0.0
    )
