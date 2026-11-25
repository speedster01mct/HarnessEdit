"""Seven reasoning dimensions and an explicit applicable-metric mean on 0–100."""
from __future__ import annotations

PROTOCOL_ID = "krisbench-applicable-metric-mean"
PATCHES = ("fix_anomaly_task_name", "strict_score_fields", "enforce_if_knowledge_gate",
           "explicit_applicable_metric_mean", "label_source_frames", "normalize_json_output")
CATEGORY_LABELS = {
    "attribute_perception": "Attribute Perception",
    "spatial_perception": "Spatial Perception",
    "temporal_prediction": "Temporal Prediction",
    "social_science": "Social Science",
    "natural_science": "Natural Science",
    "logical_reasoning": "Logical Reasoning",
    "instruction_decomposition": "Instruction Decomposition",
}
CATEGORIES = tuple(CATEGORY_LABELS)
TASKS = {
    **dict.fromkeys(("count_change", "color_change", "size_adjustment", "part_completion",
                     "anomaly_correction"), "attribute_perception"),
    **dict.fromkeys(("position_movement", "viewpoint_change"), "spatial_perception"),
    "temporal_prediction": "temporal_prediction",
    **dict.fromkeys(("humanities", "practical_knowledge"), "social_science"),
    **dict.fromkeys(("biology", "chemistry", "geography", "medicine", "mathematics", "physics"),
                    "natural_science"),
    **dict.fromkeys(("abstract_reasoning", "rule-based_reasoning"), "logical_reasoning"),
    **dict.fromkeys(("multi-instruction_execution", "multi-element_composition"), "instruction_decomposition"),
}


def protocol(context):
    task = context["source_task"]
    if TASKS.get(task) != context["category"]:
        raise ValueError("KRISBench source task / reasoning dimension mismatch")
    if task == "viewpoint_change":
        return "view"
    if task == "temporal_prediction":
        return "temporal"
    if task == "multi-element_composition":
        return "multi"
    if context["category"] in {"social_science", "natural_science", "logical_reasoning"}:
        return "knowledge"
    return "common"


def applicable(context):
    return ("VC", "IF", "VQ", "KP") if protocol(context) == "knowledge" else ("VC", "IF", "VQ")


def score(context, raw):
    if set(raw) != set(applicable(context)):
        raise ValueError("KRISBench must return every applicable score, without extra metrics")
    if any(type(value) is not int or not 1 <= value <= 5 for value in raw.values()):
        raise ValueError("KRISBench scores must be integers from 1 to 5")
    adjusted = dict(raw)
    gated = "KP" in adjusted and adjusted["IF"] <= 2 and adjusted["KP"] != 1
    if "KP" in adjusted and adjusted["IF"] <= 2:
        adjusted["KP"] = 1
    origin = sum(adjusted.values()) / len(adjusted)
    percentage = round(25 * (origin - 1), 10)
    return {"raw": dict(raw), "adjusted": adjusted, "knowledge_gate_applied": gated,
            "score_origin": origin, "score_percentage": percentage,
            "learning_reward": percentage / 100}
