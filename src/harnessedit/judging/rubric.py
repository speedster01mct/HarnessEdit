"""Shared, evidence-grounded anchors for final image-edit scores."""
from __future__ import annotations

from typing import Any


EVALUATION_CONTRACT = "strict-atomic-scorecard"
SCORE_DIMENSIONS = ("instruction_following", "visual_consistency", "visual_quality")

STRICT_RUBRIC = """
Use these absolute 1-5 anchors independently for EACH dimension. Do not grade
relative to other methods, reward effort, or assume a plausible image is correct.

Instruction following (IF):
5: Every atomic edit is visibly complete on exactly the intended target. All requested
   identity, attributes, literal strings, counts, facts and spatial relations are exact.
   No omission, extra edit, or unresolved requirement remains.
4: All essential edits are correct; only a minor secondary imperfection remains.
   Wrong text, wrong counts, wrong entity, missing core edits or wrong relations are NOT minor.
3: The main change is recognizable, but execution is incomplete or a secondary
   requirement is wrong/uncertain; a meaningful correction is needed.
2: A core requirement is wrong or missing, the target is wrong, or most edits are incomplete.
1: No requested edit is achieved, the instruction is contradicted, or the result is unusable.

Visual consistency / preservation (VC):
5: All protected identities, non-target objects, geometry, readable text, composition
   and background match the source; no observable unintended alteration remains.
4: Content and identity are preserved with only slight incidental texture/lighting drift.
3: Noticeable unintended changes occur, but the scene and most protected content survive.
2: Major identity, geometry, layout, text or background changes violate preservation requirements.
1: The scene is largely replaced or protected content is destroyed.
Do NOT penalize requested changes or their physically necessary consequences.

Visual quality (VQ):
5: No observable seam, malformed anatomy/geometry, ghosting, blur, pasted edge,
   incoherent material/lighting, or guide leakage; the edit is naturally integrated.
4: Good usable image with a small visible artifact or slight integration imperfection.
3: Clear artifacts or inconsistent integration are visible, but the image is interpretable.
2: Severe artifacts/deformation or compositing defects substantially impair usability.
1: Collapsed, corrupted, or visually unusable output.

Inspect each edit and protected region BEFORE assigning scores. Compare small text,
boundaries, exact counts and reference identity explicitly. Do not infer unseen facts
from a workflow, model name, intended prompt, or generally attractive appearance.
5 is an exceptional, fully evidenced score, not the default for an acceptable result.
If 4 versus 5 is uncertain, choose 4. State concrete observations and deductions for
EACH dimension; generic 'looks good' is not evidence for full marks.
""".strip()


def calibrate_scores(
    scores: dict[str, float], *, checks: list[dict[str, Any]] | None = None,
    failure_types: list[str] | None = None, confidence: float | None = None,
    maximum: float = 5.0,
) -> tuple[dict[str, float], list[dict[str, Any]]]:
    """Apply declared-error/uncertainty ceilings; never invent deductions or increase scores."""
    result = dict(scores)
    limits: list[tuple[str, float, str]] = []
    for check in checks or []:
        dimension = check.get("dimension", "instruction_following")
        if dimension not in scores:
            raise ValueError(f"invalid check score dimension: {dimension}")
        core = bool(check.get("core", True))
        if float(check["confidence"]) < 0.70:
            limits.append((dimension, 3.0 if core else 4.0, f"uncertain check {check['check_id']}"))
        elif not check["passed"]:
            limits.append((dimension, 2.0 if core else 4.0, f"failed check {check['check_id']}"))
    for failure in failure_types or []:
        if failure in {"wrong_target", "missing_change", "missing_requirement", "text_error", "count_error", "layout_error", "evidence_error"}:
            limits.append(("instruction_following", 2.0, failure))
        elif failure in {"background_changed", "identity_changed", "structure_changed", "over_edit"}:
            limits.append(("visual_consistency", 2.0, failure))
        elif failure in {"artifact", "generator_artifact", "implausible_result"}:
            limits.append(("visual_quality", 4.0, failure))
        elif failure == "partial_edit":
            limits.append(("instruction_following", 3.0, failure))
    if confidence is not None and confidence < 0.70:
        limits.extend((key, 4.0, "low evaluator confidence") for key in scores)
    adjustments = []
    for key, anchor, reason in limits:
        ceiling = maximum * anchor / 5.0
        if result[key] > ceiling:
            adjustments.append({"dimension": key, "reported": result[key], "score": ceiling, "reason": reason})
            result[key] = ceiling
    return result, adjustments
