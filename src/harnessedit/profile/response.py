"""Normalize analyzer response shapes; recovery uses only the original inputs."""
from __future__ import annotations

from copy import deepcopy
import math

from harnessedit.schemas import (
    INPUT_MODES,
    OPERATION_GROUPS,
    SIGNATURE_AXES,
    TASK_FAMILIES,
    VERIFICATION_FOCUS,
    normalize_operation_group,
)


def _confidence(value, default=.5):
    try:
        number = float(value)
        if not math.isfinite(number):
            return default
        return max(0., min(1., number / 100 if 1 < number <= 100 else number))
    except (TypeError, ValueError):
        return default


def minimal_payload(request):
    reason = "insufficient_visual_evidence" if len(request.images) == 1 else "unknown_multi_image_relation"
    profile = {"task_family": "open_set", "operation_group": "open_set",
               "input_mode": "single_image" if len(request.images) == 1 else "open_set",
               "open_set_reason": reason,
               "confidence": dict.fromkeys(("task_family", "operation_group", "input_mode"), .25)}
    analysis = {"atomic_goals": [{"goal_id": "g1", "operation": "modify", "target": "requested edit",
                                  "desired_change": request.text_instruction, "depends_on": []}],
                **{key: [] for key in ("target_mentions", "explicit_constraints", "preserve_mentions",
                                      "ambiguities", "risk_notes", "unresolved_gaps", "reasoning_requirements")},
                "image_roles": [{"image_id": item.image_id,
                                 "role": "edit_base" if i == 0 else "content_source",
                                 "description": "input order retained; role not inferred", "confidence": .25}
                                for i, item in enumerate(request.images)]}
    signature = {axis: {"level": "low", "rationale": "Input-only recovery; no unsupported visual facts inferred.",
                        "confidence": .25} for axis in SIGNATURE_AXES}
    signature["verification_need"]["focus"] = ["instruction_following", "non_target_preservation"]
    return {"task_profile": profile, "task_analysis": analysis, "task_signature": signature}


def normalize_payload(raw, request, *, normalizations=None):
    if not isinstance(raw, dict):
        raise ValueError("task analyzer output must be a JSON object")
    raw = deepcopy(raw)
    for key in ("result", "analysis", "output"):
        if "task_profile" not in raw and isinstance(raw.get(key), dict) and "task_profile" in raw[key]:
            raw = raw[key]
    for key in ("task_profile", "task_analysis", "task_signature"):
        if not isinstance(raw.get(key), dict):
            raise ValueError(f"task analyzer requires {key}")
    defaults = minimal_payload(request)
    profile, analysis, signature = (raw[key] for key in ("task_profile", "task_analysis", "task_signature"))
    reported = {key: profile.get(key) for key in ("task_family", "operation_group", "input_mode")}
    conf = profile.get("confidence", {})
    profile["confidence"] = {key: _confidence(conf.get(key) if isinstance(conf, dict) else conf)
                             for key in ("task_family", "operation_group", "input_mode")}
    profile["operation_group"] = normalize_operation_group(profile.get("operation_group"))
    for key, allowed in (("task_family", TASK_FAMILIES), ("operation_group", OPERATION_GROUPS),
                         ("input_mode", INPUT_MODES)):
        value = str(profile.get(key) or "").strip().casefold()
        if key == "input_mode" and len(request.images) == 1:
            value = "single_image"
        profile[key] = value if value in allowed else "open_set"
        if value not in allowed:
            profile["confidence"][key] = min(.25, profile["confidence"][key])
    if profile["task_family"] == "open_set":
        profile["open_set_reason"] = "unknown_task_family"
    elif profile["operation_group"] == "open_set":
        profile["open_set_reason"] = "unknown_operation_group"
    elif profile["input_mode"] == "open_set":
        profile["open_set_reason"] = "unknown_multi_image_relation"
    else:
        profile["open_set_reason"] = None
    if normalizations is not None:
        normalizations.update({key: {"from": value, "to": profile[key]}
                               for key, value in reported.items() if value != profile[key]})
    for key in ("target_mentions", "explicit_constraints", "preserve_mentions", "risk_notes"):
        value = analysis.get(key, [])
        analysis[key] = [value] if isinstance(value, str) and value.strip() else value or []
    for key in ("atomic_goals", "ambiguities", "unresolved_gaps", "image_roles", "reasoning_requirements"):
        value = analysis.get(key, [])
        analysis[key] = [value] if isinstance(value, dict) else value or []
    if not analysis["atomic_goals"]:
        analysis["atomic_goals"] = defaults["task_analysis"]["atomic_goals"]
    if not analysis["image_roles"]:
        analysis["image_roles"] = defaults["task_analysis"]["image_roles"]
    for role in analysis["image_roles"]:
        if isinstance(role, dict):
            role["confidence"] = _confidence(role.get("confidence"))
    if isinstance(signature.get("needs"), dict):
        signature = raw["task_signature"] = signature["needs"]
    levels = {0: "none", 1: "low", 2: "medium", 3: "high", "moderate": "medium"}
    for axis in SIGNATURE_AXES:
        item = signature.get(axis, defaults["task_signature"][axis])
        if isinstance(item, (str, int)) and not isinstance(item, bool):
            item = {"level": item}
        if not isinstance(item, dict):
            raise ValueError(f"{axis} must describe a capability need")
        level = item.get("level", "low")
        item["level"] = levels.get(level, str(level).strip().casefold())
        item["rationale"] = str(item.get("rationale") or "Capability level reported by the input analyzer.")
        item["confidence"] = _confidence(item.get("confidence"))
        signature[axis] = item
    focus = signature["verification_need"].get("focus") or []
    if isinstance(focus, str):
        focus = [focus]
    if isinstance(focus, list):
        aliases = {"background_preservation": "non_target_preservation", "physical_consistency": "scene_logic"}
        signature["verification_need"]["focus"] = list(dict.fromkeys(
            aliases.get(value, value) for value in focus if isinstance(value, str)
            and aliases.get(value, value) in VERIFICATION_FOCUS))
    return raw
