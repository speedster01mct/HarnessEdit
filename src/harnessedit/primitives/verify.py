from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import replace
from typing import Any

from harnessedit.primitives._base import invoke_json, record_attempt_cost
from harnessedit.requirements import LITERAL_TEXT, requirement_lines
from harnessedit.schemas import (
    ConstraintSet,
    FAILURE_CODES,
    PECost,
    PrimitiveTrace,
    TargetBindings,
    TaskAnalysis,
    VerificationCheck,
    VerificationReport,
)


def verification_checklist(
    instruction: str, analysis: TaskAnalysis | None, constraints: ConstraintSet | None,
    condition_requirements: list[str], used_guides: list[str],
) -> list[dict[str, Any]]:
    """Bind a finite checklist to task goals, not a verifier's free-form summary."""
    checks: list[dict[str, Any]] = []
    seen: dict[str, set[str]] = {}
    goal_ids = {goal.goal_id for goal in analysis.atomic_goals} if analysis else set()

    def add(check_id: str, item: str, category: str, failure: str, goal_id: str = "", weight: float = 1.0, target: str = "") -> None:
        text = item.strip()
        prefix, sep, tail = text.partition(": ")
        identifier = prefix.removeprefix("Goal ")
        if sep and identifier in goal_ids:
            goal_id, text = identifier, tail
        key = _fact_key(text)
        matches = seen.get(key, set())
        if text and (not matches or (goal_id and goal_id not in matches and "" not in matches)):
            seen.setdefault(key, set()).add(goal_id)
            checks.append(dict(check_id=check_id, item=text, category=category,
                               failure_code=failure, goal_id=goal_id, weight=weight,
                               **({"target": target} if target else {})))

    if analysis:
        for goal in analysis.atomic_goals:
            add(f"goal:{goal.goal_id}", goal.desired_change,
                "instruction_following", "missing_requirement", goal.goal_id, 1.5, goal.target)
        for kind, rows in analysis.requirements.items():
            for index, row in enumerate(rows):
                for line_index, line in enumerate(requirement_lines({kind: [row]})):
                    add(f"{kind}:{index + 1}:{line_index + 1}", line, "instruction_following",
                        "text_error" if kind == "text_changes" else "missing_requirement", row.get("goal_id", ""), 1.5)
        for index, text in enumerate(analysis.explicit_constraints):
            add(f"constraint:{index + 1}", text, "constraint", "missing_requirement")
        for index, text in enumerate(analysis.preserve_mentions):
            add(f"preserve:{index + 1}", f"Preserve {text}", "non_target_preservation", "over_edit")
    if not any(item["check_id"].startswith("goal:") for item in checks):
        add("goal:instruction", instruction, "instruction_following", "missing_requirement", weight=1.5)
    if constraints:
        for category, texts, failure in (
            ("require", constraints.require, "missing_requirement"),
            ("preserve", constraints.preserve, "over_edit"),
            ("forbid", constraints.forbidden_changes, "over_edit"),
        ):
            for index, text in enumerate(texts):
                wording = f"Do not introduce: {text}" if category == "forbid" else text
                add(f"bound:{category}:{index + 1}", wording, category, failure)
    for index, text in enumerate(condition_requirements):
        add(f"condition:{index + 1}", text, "condition", "missing_requirement")
    allowed = "; ".join(analysis.allowed_changes) if analysis else ""
    add("preserve:other", "Preserve all unrequested content, identities, composition and background; allow requested changes and necessary consequences. "
        + ("Explicitly allowed: " + allowed if allowed else ""),
        "non_target_preservation", "over_edit")
    add("quality:artifacts", "No severe artifact, malformed geometry, pasted boundary or incoherent integration.", "visual_quality", "generator_artifact")
    for index, role in enumerate(dict.fromkeys(used_guides)):
        add(f"guide:{index + 1}", f"Do not copy annotations, boxes, crop boundaries or placeholder colors from the {role} guide.",
            "guide_leakage", "structure_error" if "structure" in role else "input_assembly_error")
    return checks


def _fact_key(text: str) -> str:
    """Normalize wording mechanically; keep literal case, numeric scope and negation."""
    literals = []
    def literal(match):
        literals.append(match.group(0))
        return f" literal{len(literals)} "
    prose = LITERAL_TEXT.sub(literal, text).casefold()
    for number, word in enumerate(("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), 1):
        prose = re.sub(r"\b" + word + r"\b", str(number), prose)
    prose = re.sub(r"\bexactly\b", "", prose)
    return " ".join(re.findall(r"[\w]+", prose)) + repr(literals)


class Verify:
    name = "Verify"

    def __init__(self, backend: Any) -> None:
        self.backend = backend

    def __call__(
        self, *, source_image: bytes, edited_image: bytes, instruction: str,
        focus: list[str], constraint_set: ConstraintSet | None = None,
        target_bindings: TargetBindings | None = None, used_guides: list[str] | None = None,
        condition_requirements: list[str] | None = None, task_analysis: TaskAnalysis | None = None,
        attempt_index: int = 0, references: list[Any] | None = None, refine: bool = False,
    ) -> tuple[VerificationReport, PrimitiveTrace, PECost]:
        checklist = verification_checklist(instruction, task_analysis, constraint_set,
                                           condition_requirements or [], used_guides or [])
        record_attempt_cost(PECost(verify_calls=1))
        reference_roles = [{"image": i + 3, "image_id": item.image_id} for i, item in enumerate(references or [])]
        refinement = (
            " Also return edit_instruction: 1-3 concise natural-language sentences for editing Image 2 next. "
            "Correct only visible unmet requirements or damage. Preserve correct edits and restore original "
            "features accidentally changed. Do not repeat completed additions/removals or invent improvements. "
            "If all requirements are met, give a brief instruction to preserve the current result. "
            "The next Generator receives Image 2 as its edit base, followed by the same user references "
            "(starting at Image 2 in that next request). Bind any references accordingly. "
            "Return the instruction itself, without headings, scores, JSON or analysis inside it."
        ) if refine else ""
        payload, trace, cost = invoke_json(
            self.backend, primitive=self.name,
            system=(
                "Verify one image-edit execution ATOMICALLY. Image 1 is EDIT BASE and Image 2 is FINAL. "
                "Judge EVERY supplied checklist item separately, using visible image evidence only. "
                "Return JSON {checks:[{check_id,passed:boolean,confidence:number,rationale:string,failure_code:string}],summary:string}. "
                "Use exactly the supplied check_id values, each once. Do not merge, omit or invent checks. "
                "Transcribe literal text and enumerate objects when checking text/counts. Check each target and "
                "each preserved region individually. Pass only if clearly satisfied; ambiguity is not a pass. "
                "Give one short concrete visual observation per judgment, not 'looks good'. "
                "Do not repeat the checklist in the summary. Confidence is in [0,1]. "
                "Image aesthetics cannot compensate for a wrong operation, target, identity, fact, count or text. "
                f"For a failed item, failure_code must be one of {sorted(FAILURE_CODES)!r}; otherwise use an empty string. "
                "Images 3 onward are user-supplied references, not alternative edit bases."
                + refinement
            ),
            prompt=json.dumps({
                "instruction": instruction, "focus": focus, "checklist": checklist,
                "targets": target_bindings.to_dict() if target_bindings else None,
                "user_references": reference_roles,
                "original_image_roles": [role.to_dict() for role in task_analysis.image_roles] if task_analysis else [],
            }, ensure_ascii=False),
            images=[source_image, edited_image, *[item.data for item in references or []]], attempt_index=attempt_index,
            validator=lambda payload: self._report(payload, checklist, refine),
            max_tokens=min(4096, max(1024, 384 + 140 * len(checklist))),
        )
        report = self._report(payload, checklist, refine)
        failed_ids = [item.check_id for item in report.checks if not item.passed]
        trace = replace(trace,
            output_summary=f"score={report.score:.3f}; passed={len(report.checks) - len(failed_ids)}/{len(report.checks)} atomic checks",
            details={"failed_check_ids": failed_ids, **({"initial_verification": report.to_dict()} if refine else {})})
        return report, trace, cost + PECost(verify_calls=1)

    @staticmethod
    def _report(payload, checklist, refine):
        instruction = payload.get("edit_instruction", "")
        if refine and (not isinstance(instruction, str) or not instruction.strip()):
            raise ValueError("Verify.edit_instruction must be a nonempty natural-language instruction")
        raw = payload.get("checks")
        if not isinstance(raw, list) or any(not isinstance(item, dict) for item in raw):
            raise ValueError("Verify.checks must be a list of atomic check objects")
        ids = Counter(str(item.get("check_id", "")) for item in raw)
        observed = {str(item.get("check_id", "")): item for item in raw}
        checks: list[VerificationCheck] = []
        failures: list[str] = []
        for expected in checklist:
            check_id = expected["check_id"]
            item = observed.get(check_id)
            if item is None or ids[check_id] != 1:
                passed, confidence, rationale = False, 0.0, "Atomic check omitted or duplicated by verifier."
            else:
                confidence = item.get("confidence")
                if (not isinstance(item.get("passed"), bool) or isinstance(confidence, bool)
                    or not isinstance(confidence, (float, int)) or not 0 <= confidence <= 1):
                    raise ValueError(f"Verify check {check_id} requires boolean passed and confidence in [0,1]")
                rationale = str(item.get("rationale") or "").strip()
                passed = item["passed"] and confidence >= 0.70 and bool(rationale)
                if not rationale:
                    confidence, rationale = 0.0, "No visible evidence supplied for this atomic check."
            checks.append(VerificationCheck(
                item=expected["item"], category=expected["category"], passed=passed,
                confidence=float(confidence), rationale=rationale, check_id=check_id,
                goal_id=expected["goal_id"], weight=expected["weight"],
            ))
            failure = str((item or {}).get("failure_code") or expected["failure_code"])
            if failure not in FAILURE_CODES:
                failure = expected["failure_code"]
            if not passed and failure not in failures:
                failures.append(failure)
        report = VerificationReport(
            checks=checks, failure_codes=failures, summary=str(payload.get("summary") or "Atomic verification completed."),
            confidence=sum(item.confidence for item in checks) / len(checks),
            edit_instruction=instruction.strip() if refine else "",
        )
        return report
