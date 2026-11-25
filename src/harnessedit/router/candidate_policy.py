"""Concrete deliverables and soft task fit, independent of domain preferences."""
from __future__ import annotations

import re

from harnessedit.schemas import SignatureResult, TaskAnalysis

WORKFLOW_NEEDS = {
    "GroundedPE": "target_grounding_need", "ReasonedPE": "reasoning_need",
    "ConstrainedPE": "constraint_need", "EvidencePE": "external_evidence_need",
    "SkillGuidedPE": "domain_guidance_need", "StructurePE": "structure_control_need",
    "VerifyPE": "verification_need",
}


def structure_needed(analysis, instruction=""):
    changes = analysis.requirements.get("text_changes", [])
    relations = analysis.requirements.get("relations", [])
    # An inference kind describes how to obtain an answer, not a 2D deliverable.
    # A single caption or ordinary count is sufficiently expressed in text.
    complex_layout = re.compile(
        r"grid|columns?|rows?|align|spac(?:e|ing)|path|waypoint|route|hierarch|(?:two|three|multi|\d+) (?:lines|blocks)|"
        r"网格|多栏|多行|对齐|间距|路径|路线|层级", re.I)
    explicit_geometry = " ".join([instruction, *(goal.desired_change for goal in analysis.atomic_goals)])
    arrangement = re.search(
        r"\b(grid|columns|rows|aligned|equally spaced|circular layout|two lines|three lines|multiline|multiple text blocks)\b|"
        r"(?:draw|trace|mark).{0,40}(?:route|path|waypoints)|网格|多栏|多行|对齐|等间距|环形布局|绘制路径|标出路线",
        explicit_geometry, re.I)
    return bool(arrangement or len(changes) > 1 or len(relations) > 1 or
                any(complex_layout.search(str(item.get("layout", ""))) for item in changes) or
                any(complex_layout.search(str(item.get("relation", ""))) for item in relations))


def task_evidence(workflow: str, analysis: TaskAnalysis | None) -> list[str]:
    if analysis is None:
        return []
    if workflow == "GroundedPE":
        return [item.description for item in analysis.ambiguities if item.kind.casefold() in {
            "target", "instance", "attribute_binding", "reference", "region", "locality", "small_target"}] + [
            text for text in analysis.risk_notes if re.search(
                r"tiny target|small.*target|adjacent.*target|narrow region|微小目标|相邻物体|狭窄区域", text, re.I)]
    if workflow == "ReasonedPE":
        return [item.required_conclusion for item in analysis.reasoning_requirements]
    if workflow == "EvidencePE":
        return [item.description for item in analysis.unresolved_gaps]
    if workflow == "ConstrainedPE":
        return [*analysis.explicit_constraints, *analysis.preserve_mentions]
    if workflow == "SkillGuidedPE":
        return [text for text in analysis.risk_notes if re.search(
            r"shadow|reflection|occlusion|identity|typograph|material consistency|阴影|反射|遮挡|身份|排版|材质一致", text, re.I)] + [
            key for key in ("text_changes", "counts", "relations") if analysis.requirements.get(key)]
    if workflow == "StructurePE":
        return [key for key in ("text_changes", "relations") if analysis.requirements.get(key)] + [
            item.required_conclusion for item in analysis.reasoning_requirements
            if item.kind in {"relation_arrangement", "part_assembly", "rule_solution"}]
    if workflow == "VerifyPE":
        return [goal.desired_change for goal in analysis.atomic_goals if goal.desired_change]
    return []


def relevant(workflow: str, signature: SignatureResult, analysis: TaskAnalysis | None = None) -> bool:
    if workflow in {"DirectPE", "HybridPE"}:
        return True
    if analysis is None:
        if workflow == "GroundedPE":
            return any(getattr(signature.signature, axis).value > 0
                       for axis in ("target_grounding_need", "region_control_need"))
        axis = WORKFLOW_NEEDS.get(workflow)
        return bool(axis and getattr(signature.signature, axis).value > 0)
    if workflow == "StructurePE":
        return structure_needed(analysis)
    return bool(task_evidence(workflow, analysis))


def constraint_risks(analysis: TaskAnalysis) -> list[str]:
    return [item.description for item in analysis.ambiguities if item.kind.casefold() in {
        "constraint", "conflict", "preservation", "attribute_binding"}] + [
        text for text in analysis.explicit_constraints if re.search(
            r"conflict|exact|only|boundar|within|precise|冲突|精确|仅|边界|范围", text, re.I)
        and not re.search(r"(?:all other|everything else|anything else|其[他余]|其他).*(?:unchanged|same|不变)", text, re.I)]


def task_fit(workflow: str, signature: SignatureResult, analysis: TaskAnalysis | None = None) -> float:
    if workflow == "DirectPE":
        return 1.0 - max((task_fit(name, signature, analysis) for name in WORKFLOW_NEEDS), default=0.0)
    if not relevant(workflow, signature, analysis):
        return 0.0
    axes = [WORKFLOW_NEEDS[workflow]]
    if workflow == "GroundedPE":
        axes.append("region_control_need")
    strength = max(max(0.0, (getattr(signature.signature, axis).value - 1) / 2.0) for axis in axes)
    concrete = bool(task_evidence(workflow, analysis))
    if workflow == "ConstrainedPE" and analysis:
        concrete = bool(constraint_risks(analysis))
    if workflow == "VerifyPE" and analysis:
        concrete = any(analysis.requirements.get(key) for key in ("text_changes", "counts")) or bool(re.search(
            r"tiny|small target|identity|facial|boundary|literal|typograph|微小|身份|五官|边界|字面|排版",
            " ".join(analysis.risk_notes), re.I))
    if concrete:
        strength = max(strength, .5)
    elif analysis and workflow in {"ConstrainedPE", "VerifyPE"}:
        strength *= strength
    return strength


def automatic_reason(workflow: str, analysis: TaskAnalysis, signature: SignatureResult) -> str:
    if workflow == "SkillGuidedPE":
        return ""  # The router checks the bound Skill manifest entry.
    if workflow == "StructurePE":
        return "" if structure_needed(analysis) else "Structure requires a precise 2D deliverable"
    if workflow in WORKFLOW_NEEDS and not relevant(workflow, signature, analysis):
        return "workflow has no task-specific deliverable"
    return ""
