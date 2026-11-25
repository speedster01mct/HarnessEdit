"""One executable recipe shared by the Router, workflows and experience."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from itertools import combinations

from harnessedit.requirements import constraint_model_needed, simple_constraint_assembly
from harnessedit.router.candidate_policy import constraint_risks, relevant

ORDER = ("GroundTarget", "SearchEvidence", "ConsultSkill", "Reason", "Constrain",
         "ConstructStructure", "AssembleInput", "Verify")
AXES = {"GroundTarget": "target_grounding_need", "Reason": "reasoning_need",
        "Constrain": "constraint_need", "SearchEvidence": "external_evidence_need",
        "ConsultSkill": "domain_guidance_need", "ConstructStructure": "structure_control_need"}
PRIMARY = {"GroundedPE": "GroundTarget", "ReasonedPE": "Reason", "ConstrainedPE": "Constrain",
           "EvidencePE": "SearchEvidence", "SkillGuidedPE": "ConsultSkill", "StructurePE": "ConstructStructure"}


def needs_verification(signature, policy) -> bool:
    return policy == "required" or (policy == "auto" and signature.signature.verification_need.value >= 2)


@dataclass(frozen=True)
class WorkflowPlan:
    primitives: tuple[str, ...]
    calls: dict[str, int]
    capabilities: dict[str, float]
    goal_ids: dict[str, list[str]]
    equivalent_workflow: str | None = None
    skill_id: str | None = None
    generation_calls: int = 1
    refinement_base: str = "original"
    model_stages: tuple[str, ...] = ()

    def to_dict(self):
        from harnessedit.common.paths import digest
        body = asdict(self)
        body["primitives"] = list(self.primitives)
        recipe = {"cores": [p for p in self.primitives if p in AXES],
                  "skill_id": self.skill_id, "verify": "Verify" in self.primitives, "contract": "bounded_recipe_v2"}
        if self.generation_calls != 1:
            recipe.update(generation_calls=self.generation_calls, refinement_base=self.refinement_base)
        body["recipe_id"] = digest(recipe)[:24]
        return body


def _plan(steps, signature, analysis, *, equivalent=None, passthrough=False, skill_id=None, refinement=False):
    ordered = tuple(step for step in ORDER if step in steps)
    passthrough = passthrough or (ordered == ("Constrain", "AssembleInput") and
        simple_constraint_assembly(analysis, signature.signature.constraint_need.value))
    calls, model_stages = {}, []
    def add(key, count=1):
        calls[key] = calls.get(key, 0) + count
    for step in ordered:
        if step != "ConsultSkill" and not (step == "AssembleInput" and passthrough) and not (
                step == "Constrain" and not constraint_model_needed(analysis, signature.signature.constraint_need.value)):
            model_stages.append(step)
        if step == "AssembleInput":
            if not passthrough:
                add("vlm_calls")
        elif step == "ConsultSkill":
            pass  # Load the already selected document; no repeated model selection.
        elif step == "SearchEvidence":
            gaps = analysis.unresolved_gaps if analysis else []
            if gaps:
                add("llm_calls")
            for gap in gaps:
                modalities = ("text", "image") if gap.modality == "mixed" else (gap.modality or "text",)
                add("search_calls", len(modalities))
                for modality in modalities:
                    add("vlm_calls" if modality == "image" else "llm_calls")
        elif step == "Constrain":
            if constraint_model_needed(analysis, signature.signature.constraint_need.value):
                add("vlm_calls")
        elif step == "ConstructStructure":
            add("structure_model_calls")
            add("renderer_calls")
        else:
            add("vlm_calls")
            if step == "Verify":
                add("verify_calls")
    capabilities = {AXES[step]: 1.0 for step in ordered if step in AXES}
    if "GroundTarget" in ordered:
        capabilities["region_control_need"] = 1.0
    targets = [g.goal_id for g in analysis.atomic_goals] if analysis else []
    goals = {step: ([g.required_for for g in analysis.unresolved_gaps if g.required_for]
                    if step == "SearchEvidence" and analysis else list(targets))
             for step in ordered if step in AXES}
    return WorkflowPlan(ordered, calls, capabilities, goals, equivalent, skill_id,
                        2 if refinement else 1, "previous_output" if refinement else "original", tuple(model_stages))


def compose_plan(cores, fixed, signature, analysis, *, verify_policy="never"):
    """Validate one bounded proposal; the model cannot add capabilities or loops."""
    supported = {PRIMARY[name] for name, plan in fixed.items() if name in PRIMARY
        and relevant(name, signature, analysis) and (name != "SkillGuidedPE" or plan.skill_id)}
    if (not isinstance(cores, list) or not 2 <= len(cores) <= 3 or
            any(not isinstance(core, str) or core not in supported for core in cores) or len(set(cores)) != len(cores)):
        raise ValueError("Hybrid requires 2–3 distinct task-supported primitives")
    if cores != [step for step in ORDER if step in cores]:
        raise ValueError("Hybrid primitives must follow dependency order")
    if "ConstructStructure" in cores:
        if analysis and analysis.reasoning_requirements and "Reason" not in cores:
            raise ValueError("Structure requires Reason for inferred target states")
        if analysis and analysis.unresolved_gaps and "SearchEvidence" not in cores:
            raise ValueError("Structure requires SearchEvidence for missing facts")
    steps = {*cores, "AssembleInput"}
    if needs_verification(signature, verify_policy):
        steps.add("Verify")
    skill = fixed.get("SkillGuidedPE")
    return _plan(steps, signature, analysis, skill_id=skill.skill_id if skill and "ConsultSkill" in cores else None)


def fixed_plan(workflow, signature, analysis=None, *, verify_policy="never", skill_id=None):
    steps = {"AssembleInput"}
    if workflow in PRIMARY:
        steps.add(PRIMARY[workflow])
    if workflow == "VerifyPE" or needs_verification(signature, verify_policy):
        steps.add("Verify")
    return _plan(steps, signature, analysis, passthrough=workflow in {"DirectPE", "VerifyPE"},
                 skill_id=skill_id, refinement=workflow == "VerifyPE")


def hybrid_plan(fixed, signature, analysis, *, verify_policy="never"):
    supported = {name: plan for name, plan in fixed.items() if name in PRIMARY and relevant(name, signature, analysis)
                 and (name != "SkillGuidedPE" or plan.skill_id)}
    levels = signature.signature.values()
    def complement(left, right):
        pair = {PRIMARY[left], PRIMARY[right]}
        inference = bool(analysis and analysis.reasoning_requirements)
        if "Constrain" in pair:
            return 2 if analysis and constraint_risks(analysis) else 0
        if "GroundTarget" in pair:
            return 2 if relevant("GroundedPE", signature, analysis) else 0
        if pair == {"SearchEvidence", "Reason"}:
            return 4 if inference and analysis.unresolved_gaps else 0
        if pair == {"Reason", "ConstructStructure"}:
            return 4 if inference else 0
        if pair == {"SearchEvidence", "ConstructStructure"}:
            return 3 if analysis and analysis.unresolved_gaps and any(analysis.requirements.get(k) for k in ("counts", "relations", "text_changes")) else 0
        if pair == {"ConsultSkill", "Reason"}:
            return 2 if inference and fixed["SkillGuidedPE"].skill_id else 0
        return 0
    pairs = [(a, b) for a, b in combinations(supported, 2) if complement(a, b)]
    if not pairs:
        equivalent = max(supported, key=lambda name: levels[AXES[PRIMARY[name]]], default="DirectPE")
        return _plan({"AssembleInput"}, signature, analysis, equivalent=equivalent, passthrough=True)
    left, right = max(pairs, key=lambda p: (complement(*p),
        min(levels[AXES[PRIMARY[n]]] for n in p), sum(levels[AXES[PRIMARY[n]]] for n in p), p))
    cores = {PRIMARY[left], PRIMARY[right]}
    if "ConstructStructure" in cores and analysis:
        if analysis.reasoning_requirements:
            cores.add("Reason")
        if analysis.unresolved_gaps:
            cores.add("SearchEvidence")
    try:
        return compose_plan([step for step in ORDER if step in cores], fixed, signature, analysis, verify_policy=verify_policy)
    except ValueError:
        # Missing prerequisites never turn into an unsupported structure recipe.
        alternatives = [p for p in pairs if "StructurePE" not in p]
        if alternatives:
            left, right = max(alternatives, key=lambda p: (complement(*p), p))
            return compose_plan([s for s in ORDER if s in {PRIMARY[left], PRIMARY[right]}],
                                fixed, signature, analysis, verify_policy=verify_policy)
        return _plan({"AssembleInput"}, signature, analysis, equivalent="DirectPE", passthrough=True)
