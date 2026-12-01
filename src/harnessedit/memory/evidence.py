"""Compact, structured views of complete Cases; source trajectories stay intact."""
import json

from harnessedit.memory.applicability import record_scope, task_features
from harnessedit.memory.trajectory_store import comparable_pairs, group_cases


def summarize(value, text_limit=600, item_limit=8):
    """Preserve field boundaries and both ends of long text, marking omissions."""
    if isinstance(value, str):
        if len(value) <= text_limit:
            return value
        half = text_limit // 2
        return {"start": value[:half], "end": value[-half:], "truncated": True}
    if isinstance(value, list):
        items = [summarize(item, text_limit, item_limit) for item in value[:item_limit]]
        return items + ([{"omitted_items": len(value) - item_limit}] if len(value) > item_limit else [])
    if isinstance(value, dict):
        # Method outcomes and failure explanations precede verbose intermediate logs.
        priority = ("status", "answer", "conclusion", "target_state", "result", "reason", "error",
                    "feedback", "constraints", "preserve", "image_roles", "role", "purpose")
        keys = sorted(value, key=lambda key: (key not in priority, priority.index(key) if key in priority else key))
        result = {key: summarize(value[key], text_limit, item_limit) for key in keys[:item_limit]}
        if len(keys) > item_limit:
            result["omitted_fields"] = keys[item_limit:]
        return result
    return value


def evidence_packet(records, *, max_bytes=None, descriptions=None):
    packets = []
    for case in group_cases(records):
        if descriptions is not None:
            description = descriptions[case["observations"][0]["trajectory_id"]]
            case.update({key: description.get(key, {}) for key in ("profile", "analysis", "signature")})
        signature = case["signature"].get("needs", case["signature"])
        packet = {"case_id": case["case_id"], "instruction": case["instruction"], "analysis": case["analysis"],
            "profile": case["profile"], "applicability": record_scope(case),
            "task_features": task_features(case["profile"], case["analysis"], case["input_count"]),
            "signature_levels": {axis: need.get("level") for axis, need in signature.items() if isinstance(need, dict)},
            "comparisons": comparable_pairs(case["observations"])}
        for limit in (1200, 500, 180, 80):
            packet["instruction"] = summarize(case["instruction"], limit * 2)
            packet["analysis"] = summarize(case["analysis"], limit)
            packet["observations"] = []
            for row in case["observations"]:
                observation = {key: row.get(key) for key in (
                    "trajectory_id", "selected_workflow", "executed_workflow", "recipe_id",
                    "planned_primitives", "applied_primitives", "status", "valid", "score", "reward",
                    "evaluation_context_id", "protocol_id", "generation_context")}
                for key in ("execution", "judge_evidence", "input_strategy", "deliverables", "generation_stages"):
                    if row.get(key):
                        observation[key] = summarize(row[key], limit)
                observation["costs"] = {key: row.get("costs", {}).get(key, {}) for key in ("routing", "pe", "generator")}
                packet["observations"].append(observation)
            if max_bytes is None or len(json.dumps(packet, ensure_ascii=False).encode()) <= max_bytes:
                break
        packets.append(packet)
    return packets
