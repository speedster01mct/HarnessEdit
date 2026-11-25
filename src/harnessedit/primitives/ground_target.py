from __future__ import annotations

from dataclasses import replace
import math
from typing import Any

from harnessedit.primitives._base import invoke_json
from harnessedit.schemas import (
    PECost,
    PrimitiveTrace,
    TargetBinding,
    TargetBindings,
    TaskAnalysis,
    TaskRequest,
)


class GroundTarget:
    name = "GroundTarget"
    _STATUSES = {"bound", "ambiguous", "not_found"}

    def __init__(self, backend: Any, *, min_bound_confidence: float = 0.60) -> None:
        self.backend = backend
        self.min_bound_confidence = max(0.0, min(1.0, float(min_bound_confidence)))

    def __call__(
        self, request: TaskRequest, analysis: TaskAnalysis
    ) -> tuple[TargetBindings, PrimitiveTrace, PECost]:
        payload, trace, cost = invoke_json(
            self.backend,
            primitive=self.name,
            max_tokens=min(3072, max(768, 192 * len(analysis.atomic_goals))),
            system=(
                "Ground image-edit targets across ordered images to reduce wrong-target risk. Return "
                "JSON with bindings and unbound_goal_ids. Return exactly one binding record per goal. "
                "Each binding has goal_id,status,image_id,target,region_description,bbox,point,confidence,"
                "resolution_reason. status is bound, ambiguous, or not_found. For bound, image_id identifies "
                "the source image and bbox=[x0,y0,x1,y1] or point=[x,y] may be supplied when visually reliable. "
                "Coordinates are normalized and optional. For ambiguous/not_found, use empty image_id, bbox, "
                "and point. Do not guess a precise location when confidence is low. This is semantic target "
                "binding, not segmentation or mask generation. Set coordinate_space to normalized, pixel, "
                "or normalized_1000. Pixel coordinates must refer to the original image dimensions supplied. "
                "Supply geometry_confidence separately. For an addition bind the intended placement region "
                "in the edit base, not a nonexistent new object in a reference image."
            ),
            prompt=(
                f"Instruction: {request.text_instruction}\n"
                f"Image roles: {[item.to_dict() for item in analysis.image_roles]!r}\n"
                f"Original dimensions: {[(item.image_id, item.width, item.height) for item in request.images]!r}\n"
                f"Goals: {[asdict_goal(item) for item in analysis.atomic_goals]!r}"
            ),
            images=[item.data for item in request.images],
        )
        raw = payload.get("bindings")
        if not isinstance(raw, list):
            raise ValueError("GroundTarget.bindings must be a list")
        valid_ids = {item.image_id for item in request.images}
        valid_goal_ids = {item.goal_id for item in analysis.atomic_goals}
        bindings: list[TargetBinding] = []
        seen_goals: set[str] = set()
        for item in raw:
            if not isinstance(item, dict):
                raise ValueError("GroundTarget binding must be an object")
            goal_id = str(item.get("goal_id") or "").strip()
            if goal_id not in valid_goal_ids:
                raise ValueError(f"GroundTarget unknown goal_id: {goal_id}")
            if goal_id in seen_goals:
                raise ValueError(f"GroundTarget returned duplicate goal_id: {goal_id}")
            seen_goals.add(goal_id)
            status = str(item.get("status") or "bound").strip().casefold()
            if status not in self._STATUSES:
                raise ValueError(f"GroundTarget invalid status: {status}")
            image_id = str(item.get("image_id") or "").strip()
            if image_id and image_id not in valid_ids:
                raise ValueError(f"GroundTarget unknown image_id: {image_id}")
            source = next(
                (image for image in request.images if image.image_id == image_id), None
            )
            geometry_error = ""
            try:
                bbox = _coordinates(
                    item.get("bbox"),
                    4,
                    "bbox",
                    item.get("coordinate_space", "normalized"),
                    source,
                )
                point = _coordinates(
                    item.get("point"),
                    2,
                    "point",
                    item.get("coordinate_space", "normalized"),
                    source,
                )
            except (ValueError, TypeError) as exc:
                bbox, point = [], []
                geometry_error = str(exc)
            raw_confidence = item.get("confidence", 0.0)
            if isinstance(raw_confidence, bool) or not isinstance(raw_confidence, (int, float)):
                raise ValueError("GroundTarget confidence must be numeric")
            confidence = float(raw_confidence)
            if not 0.0 <= confidence <= 1.0:
                raise ValueError("GroundTarget confidence must be in [0,1]")
            geometry_confidence = item.get("geometry_confidence", confidence)
            if (
                isinstance(geometry_confidence, bool)
                or not isinstance(geometry_confidence, (int, float))
                or not 0 <= geometry_confidence <= 1
            ):
                geometry_error = (
                    geometry_error or "geometry_confidence must be numeric in [0,1]"
                )
                bbox, point, geometry_confidence = [], [], 0.0
            reason = str(item.get("resolution_reason") or "").strip()
            if status == "bound" and (not image_id or confidence < self.min_bound_confidence):
                status = "ambiguous" if image_id or confidence > 0.0 else "not_found"
                reason = reason or (
                    f"binding confidence {confidence:.2f} is below the "
                    f"{self.min_bound_confidence:.2f} reliability threshold"
                )
            if status != "bound":
                image_id, bbox, point = "", [], []
            bindings.append(
                TargetBinding(
                    goal_id=goal_id,
                    image_id=image_id,
                    target=str(
                        item.get("target") or _goal_target(analysis, goal_id)
                    ).strip(),
                    region_description=str(item.get("region_description") or ""),
                    bbox=bbox,
                    point=point,
                    confidence=confidence,
                    status=status,
                    resolution_reason=reason,
                    geometry_confidence=(
                        0.0 if geometry_error else float(geometry_confidence)
                    ),
                    geometry_error=geometry_error,
                )
            )
        unbound = payload.get("unbound_goal_ids", [])
        if not isinstance(unbound, list):
            raise ValueError("GroundTarget.unbound_goal_ids must be a list")
        declared_unbound = {str(value).strip() for value in unbound if str(value).strip()}
        unknown_unbound = declared_unbound - valid_goal_ids
        if unknown_unbound:
            raise ValueError(
                f"GroundTarget returned unknown unbound goal ids: {sorted(unknown_unbound)}"
            )
        missing = valid_goal_ids - seen_goals
        for goal_id in sorted(missing):
            bindings.append(
                TargetBinding(
                    goal_id=goal_id,
                    image_id="",
                    target=_goal_target(analysis, goal_id),
                    region_description="",
                    confidence=0.0,
                    status="not_found",
                    resolution_reason="backend returned no binding record for this goal",
                )
            )
        unresolved = sorted(
            declared_unbound | {item.goal_id for item in bindings if not item.is_bound}
        )
        result = TargetBindings(bindings, unresolved)
        trace = replace(
            trace,
            status="completed" if result.reliable(self.min_bound_confidence) else "rejected",
            output_summary=(
                f"bound={len(result.reliable(self.min_bound_confidence))}, "
                f"unresolved={len(result.unresolved())}"
            ),
        )
        trace.details["normalized"] = result.to_dict()
        trace.details["risk_reduced"] = "wrong_target"
        trace.details["min_bound_confidence"] = self.min_bound_confidence
        return result, trace, cost


def _coordinates(
    value: Any, size: int, name: str, space: str = "normalized", source: Any = None
) -> list[float]:
    value = value or []
    if not isinstance(value, list) or (value and len(value) != size):
        raise ValueError(f"GroundTarget {name} must be [] or {size} normalized values")
    if any(
        isinstance(item, bool) or not isinstance(item, (int, float)) for item in value
    ):
        raise ValueError(f"GroundTarget {name} values must be numeric")
    result = [float(item) for item in value]
    if space == "pixel":
        if source is None:
            raise ValueError("pixel coordinates require a known source image")
        result = [
            item / (source.width if index % 2 == 0 else source.height)
            for index, item in enumerate(result)
        ]
    elif space == "normalized_1000":
        result = [item / 1000.0 for item in result]
    elif space != "normalized":
        raise ValueError(f"unknown coordinate_space: {space}")
    if any(not math.isfinite(item) or not 0.0 <= item <= 1.0 for item in result):
        raise ValueError(f"GroundTarget {name} values must be in [0,1]")
    if name == "bbox" and result and (result[2] <= result[0] or result[3] <= result[1]):
        raise ValueError("GroundTarget bbox must have positive width and height")
    return result


def _goal_target(analysis: TaskAnalysis, goal_id: str) -> str:
    goal = next((item for item in analysis.atomic_goals if item.goal_id == goal_id), None)
    return goal.target if goal else ""


def asdict_goal(goal: Any) -> dict[str, Any]:
    return {
        "goal_id": goal.goal_id,
        "operation": goal.operation,
        "target": goal.target,
        "desired_change": goal.desired_change,
        "depends_on": list(goal.depends_on),
    }
