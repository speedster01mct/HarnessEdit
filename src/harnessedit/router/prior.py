"""Input-only, incremental value prior relative to DirectPE."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from harnessedit.registries import WorkflowSpec
from harnessedit.router.workflow_plan import AXES, WorkflowPlan, fixed_plan, hybrid_plan, PRIMARY
from harnessedit.schemas import SIGNATURE_AXES, SignatureResult, TaskAnalysis
from harnessedit.router.candidate_policy import WORKFLOW_NEEDS, task_evidence, task_fit


DIRECT_CAPABILITIES = {
    "target_grounding_need": .30, "reasoning_need": .35, "constraint_need": .30,
    "external_evidence_need": 0.0, "domain_guidance_need": .40,
    "region_control_need": .25, "structure_control_need": .35,
}


@dataclass(frozen=True)
class PriorEstimate:
    utility: float
    breakdown: dict[str, float]
    reasons: list[str]
    quality_gain: float = 0.0
    mismatch_risk: float = 0.0


class SignaturePrior:
    def __init__(self, config: dict[str, Any]) -> None:
        self.axis_weights = {axis: max(0.0, float(config.get("axis_weights", {}).get(axis, 1.0)))
                             for axis in SIGNATURE_AXES}
        self.gain_scale = float(config.get("max_quality_gain", 0.35))
        self.redundancy_weight = float(config.get("redundancy_weight", 0.04))
        self.direct_capabilities = {axis: float(config.get("direct_capabilities", {}).get(axis, value))
                                    for axis, value in DIRECT_CAPABILITIES.items()}
        self.profile = config.get("prior_profile", "generic")
        self.profiles = config.get("prior_profiles", {})
        self.strength = float(config.get("prior_strength", .01))

    def profile_for(self, analysis):
        if self.profile != "auto":
            return self.profile
        if analysis and analysis.unresolved_gaps:
            return "knowledge_reasoning"
        return "reasoning" if analysis and analysis.reasoning_requirements else "basic_edit"

    def estimate(self, workflow: WorkflowSpec, signature_result: SignatureResult, *,
                 available_backends: dict[str, bool] | None = None,
                 task_analysis: TaskAnalysis | None = None,
                 plan: WorkflowPlan | None = None) -> PriorEstimate:
        scores = signature_result.signature.values()
        if plan is None:
            if workflow.name == "HybridPE":
                available = available_backends or {}
                tools = {"EvidencePE": ("search",), "SkillGuidedPE": ("guidance_skills",),
                         "StructurePE": ("structure", "renderer")}
                fixed = {name: fixed_plan(name, signature_result, task_analysis) for name in PRIMARY
                         if all(available.get(tool, False) for tool in tools.get(name, ()))
                         and (name != "EvidencePE" or (task_analysis and task_analysis.unresolved_gaps))}
                plan = hybrid_plan(fixed, signature_result, task_analysis)
            else:
                plan = fixed_plan(workflow.name, signature_result, task_analysis,
                                  verify_policy=workflow.config.get("verify_policy", "never"))
        capabilities = plan.capabilities
        fits = {name: task_fit(name, signature_result, task_analysis) for name in WORKFLOW_NEEDS}
        needs = {axis: 0.0 for axis in DIRECT_CAPABILITIES}
        for name, axis in WORKFLOW_NEEDS.items():
            if axis in needs:
                needs[axis] = fits[name]
        needs["region_control_need"] = fits["GroundedPE"]
        demand = {axis: self.axis_weights[axis] * value for axis, value in needs.items()}
        gaps = {axis: max(0.0, needs[axis] - self.direct_capabilities[axis]) for axis in needs}
        mass = sum(demand.values())
        coverage = sum(weight * capabilities.get(axis, 0) * gaps[axis]
                       for axis, weight in demand.items()) / mass if mass else 0.0
        critical = [axis for axis in demand if scores[axis] == 3 and demand[axis] > 0]
        bottleneck = min((capabilities.get(axis, 0) * gaps[axis] for axis in critical), default=coverage)
        coverage = .65 * coverage + .35 * bottleneck
        if workflow.name == "HybridPE":
            singles = [sum(weight * (axis == AXES[step]) * gaps[axis] for axis, weight in demand.items()) / mass
                       for step in plan.primitives if step in AXES] if mass else [0.0]
            strongest = .65 * max(singles, default=0.0)
            coverage = strongest + .5 * max(0.0, coverage - strongest)
        gain = self.gain_scale * coverage
        if workflow.name == "VerifyPE":
            gain = self.gain_scale * .25 * fits["VerifyPE"]
        primary = PRIMARY.get(workflow.name)
        primary_axes = [AXES[primary]] if primary else []
        if primary == "GroundTarget":
            primary_axes.append("region_control_need")
        if primary and not any(gaps[axis] > 0 for axis in primary_axes):
            gain = 0.0
        active_steps = [step for step in plan.primitives if step in AXES]
        unsupported = [step for step in active_steps if gaps[AXES[step]] == 0
                       and not (step == "GroundTarget" and ("ConstructStructure" in plan.primitives or gaps["region_control_need"] > 0))
                       and not (step == "Constrain" and "ConstructStructure" in plan.primitives)
                       and not (step == "Reason" and task_analysis and task_analysis.reasoning_requirements)]
        redundancy = len(unsupported) / max(1, len(active_steps))
        risk = self.redundancy_weight * redundancy
        profile = self.profile_for(task_analysis)
        preferred = self.profiles.get(profile, {})
        direct_fit = task_fit("DirectPE", signature_result, task_analysis)
        if workflow.name == "DirectPE":
            fit = direct_fit
        elif workflow.name == "HybridPE":
            fit = min((fits[name] for name, step in PRIMARY.items() if step in plan.primitives), default=0.0)
        else:
            fit = fits.get(workflow.name, 0.0)
        if workflow.name == "SkillGuidedPE":
            fit = max(fit, .5 * signature_result.signature.domain_guidance_need.confidence) if plan.skill_id else 0.0
            if not plan.skill_id:
                gain = 0.0
        adjustment = self.strength * (min(1.0, preferred.get(workflow.name, 0.0) * fit)
                                     - min(1.0, preferred.get("DirectPE", 0.0) * direct_fit))
        if workflow.name == "VerifyPE":
            risk = max(risk, self.redundancy_weight * (1 - fit))
        signature_gain = gain
        gain += adjustment
        if workflow.name == "DirectPE":
            gain, risk = 0.0, 0.0
        breakdown = {"task_fit": fit, "demand_coverage": coverage, "critical_coverage": bottleneck, "signature_gain": signature_gain,
                     "domain_adjustment": adjustment, "prior_quality_gain": gain,
                     "mismatch_risk": risk}
        return PriorEstimate(gain - risk, breakdown,
                             [f"prior_profile={profile}",
                              *[f"task_support={text}" for text in task_evidence(workflow.name, task_analysis)[:3]],
                              *[f"{key}={value:.4f}" for key, value in breakdown.items()]], gain, risk)
