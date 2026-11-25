from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

from harnessedit.registries import Registry, WorkflowSpec, WORKFLOW_IDS
from harnessedit.router.candidate_policy import automatic_reason
from harnessedit.router.plans import WorkflowEstimate
from harnessedit.router.prior import SignaturePrior
from harnessedit.router.workflow_plan import fixed_plan, hybrid_plan
from harnessedit.router.latency import LatencyModel
from harnessedit.schemas import (
    ProfileBuckets,
    SignatureResult,
    TaskAnalysis,
    TaskProfile,
    TaskRequest,
)


@dataclass(frozen=True)
class RouteDecision:
    task_profile: TaskProfile
    task_analysis: TaskAnalysis
    signature_result: SignatureResult
    profile_buckets: ProfileBuckets
    estimates: list[WorkflowEstimate]
    filtered_candidates: dict[str, list[str]]
    primary_workflow: str
    selected_workflow: str
    selected_by: str
    explored: bool
    capability_warnings: list[str]
    fixed_generator: str
    random_seed: int | None = None
    exploration_probability: float = 0.0
    exploration_reason: str = ""
    objective: str = "full"
    decision_evidence: dict[str, Any] = field(default_factory=dict)
    execution_context: dict[str, Any] = field(default_factory=dict)

    @property
    def selected_estimate(self) -> WorkflowEstimate:
        return next(
            item for item in self.estimates if item.workflow == self.selected_workflow
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_profile": self.task_profile.to_dict(),
            "task_analysis": self.task_analysis.to_dict(),
            "task_signature": self.signature_result.to_dict(),
            "profile_buckets": self.profile_buckets.to_dict(),
            "candidates": [item.to_dict() for item in self.estimates],
            "filtered_candidates": dict(self.filtered_candidates),
            "primary_workflow": self.primary_workflow,
            "selected_workflow": self.selected_workflow,
            "selected_by": self.selected_by,
            "explored": self.explored,
            "capability_warnings": list(self.capability_warnings),
            "fixed_generator": self.fixed_generator,
            "random_seed": self.random_seed,
            "exploration_probability": self.exploration_probability,
            "exploration_reason": self.exploration_reason,
            "selected_estimate": self.selected_estimate.to_dict(),
            "objective": self.objective,
            "execution_context": self.execution_context,
            **({"decision_evidence": self.decision_evidence} if self.decision_evidence else {}),
        }


class EditRouter:
    """Workflow-only router using a Need prior and support-resolved experience."""

    def __init__(
        self,
        workflows: Registry[WorkflowSpec],
        *,
        fixed_generator: str,
        routing_config: dict[str, Any],
        available_backends: dict[str, bool] | None = None,
        skill_bank: Any | None = None,
        decision_backend: Any | None = None,
    ) -> None:
        self.workflows = workflows
        self.fixed_generator = fixed_generator
        self.routing = dict(routing_config)
        self.strategy = self.routing.get("strategy", "harness")
        if self.strategy not in {"harness", "llm", "mlp"}:
            raise ValueError("routing.strategy must be harness, llm or mlp")
        self.baseline = dict(self.routing.get("baseline", {}))
        self.decision_backend = decision_backend
        prior_config = dict(self.routing.get("prior", {}))
        prior_config["axis_weights"] = dict(
            self.routing.get("signature_axis_weights", {})
        )
        prior_config.update({key: self.routing[key] for key in ("prior_profile", "prior_strength", "prior_profiles") if key in self.routing})
        self.prior = SignaturePrior(prior_config)
        self.latency = LatencyModel(self.routing)
        self.available = dict(available_backends or {})
        self.skill_bank = skill_bank
        from harnessedit.router.proposal import ProposalPolicy
        self.proposals = ProposalPolicy(self.routing, decision_backend) if self.strategy == "harness" else None

    def available_workflows(self, request):
        return self._hard_filter(request, None, None, None, include_manual_only=True)

    def compile_plans(self, request, profile, analysis, signature, eligible):
        skill = self._skill_id(request, profile, analysis, signature)
        plans = {w.name: fixed_plan(w.name, signature, analysis,
                    verify_policy=w.config.get("verify_policy", "never"),
                    skill_id=skill if w.name == "SkillGuidedPE" else None)
                 for w in eligible if w.name != "HybridPE"}
        hybrid = next((w for w in eligible if w.name == "HybridPE"), None)
        if hybrid:
            plans["HybridPE"] = hybrid_plan(plans, signature, analysis,
                                           verify_policy=hybrid.config.get("verify_policy", "never"))
        return plans

    def select_raw(self, request):
        from harnessedit.router.llm import select
        eligible, _ = self.available_workflows(request)
        return select(self.decision_backend, request, [w.name for w in eligible],
                      objective=self.routing.get("utility", {}).get("objective", "full"),
                      max_retries=int(self.baseline.get("max_retries", 1)))

    def baseline_decision(self, request, profile, analysis, signature, buckets, choice=None):
        eligible, filtered = self.available_workflows(request)
        if not eligible:
            raise RuntimeError(f"no executable workflows; filtered={filtered!r}")
        plans = self.compile_plans(request, profile, analysis, signature, eligible)
        baseline = fixed_plan("DirectPE", signature, analysis)
        settings = self.routing.get("utility", {})
        objective = settings.get("objective", "full")
        estimates = [WorkflowEstimate(w.name, plan=plans[w.name].to_dict(),
                     predicted_incremental_cost=self.latency.incremental(plans[w.name], baseline)[0])
                     for w in sorted(eligible, key=lambda w: WORKFLOW_IDS[w.name])]
        if choice is None:
            from harnessedit.router.mlp import mlp_router
            model = mlp_router(**{k: self.baseline[k] for k in
                ("checkpoint", "encoder_path", "encoder_device", "feature_cache", "cpu_threads") if k in self.baseline})
            choice = model.select(request, signature, estimates, objective)
        if choice.workflow not in plans:
            raise ValueError(f"selected workflow is unavailable: {choice.workflow}")
        estimates = [replace(e, predicted_quality=choice.qualities.get(e.workflow),
            selection_utility=choice.qualities[e.workflow] - (e.predicted_incremental_cost if objective == "full" else 0))
            if e.workflow in choice.qualities else e for e in estimates]
        evidence = {**choice.evidence(), "plan": plans[choice.workflow].to_dict()}
        return RouteDecision(profile, analysis, signature, buckets, estimates, filtered,
            choice.workflow, choice.workflow, choice.strategy, False, [], self.fixed_generator,
            objective=objective, decision_evidence=evidence, execution_context=self.routing.get("execution_context", {}))

    def _skill_id(self, request, profile, analysis, signature):
        names = self.skill_bank.infer_names(request.text_instruction, profile, analysis, signature) if self.skill_bank else []
        return names[0] if names else None

    def select(self, request, profile, analysis, signature, buckets, *, seed=None,
               allow_exploration=False, include_manual_only=False, explain=True):
        if self.strategy != "harness" and not include_manual_only:
            if self.strategy == "llm":
                raise ValueError("raw LLM routing must select before task analysis; use runtime.run")
            return self.baseline_decision(request, profile, analysis, signature, buckets)
        eligible, filtered = self._hard_filter(request, profile, analysis, signature, include_manual_only=include_manual_only)
        if not eligible:
            raise RuntimeError(f"no executable workflows; filtered={filtered!r}")
        settings = self.routing.get("utility", {})
        objective = settings.get("objective", "full")
        plans = self.compile_plans(request, profile, analysis, signature, eligible)
        if not include_manual_only:
            from harnessedit.requirements import structure_blocked_goals
            blocked = structure_blocked_goals(analysis)
            if blocked and all(g.goal_id in blocked for g in analysis.atomic_goals):
                filtered["StructurePE"] = ["target state requires SearchEvidence or Reason before geometry"]
                eligible = [w for w in eligible if w.name != "StructurePE"]
        hybrid = next((w for w in eligible if w.name == "HybridPE"), None)
        if hybrid:
            plan = plans["HybridPE"]
            if plan.equivalent_workflow and not include_manual_only:
                filtered["HybridPE"] = ["no two complementary task-supported interventions"]
                eligible = [w for w in eligible if w.name != "HybridPE"]
            else:
                plans["HybridPE"] = plan
        baseline = fixed_plan("DirectPE", signature, analysis)
        def estimate(spec, context=None, *, guidance_sunk=False):
            prior = self.prior.estimate(spec, signature, task_analysis=analysis, plan=plans[spec.name])
            guidance = self.proposals.needs_guidance(context, spec.name) if context is not None and not include_manual_only and not guidance_sunk else False
            cost, timing = self.latency.incremental(plans[spec.name], baseline, guidance=guidance)
            if spec.name == "DirectPE":
                cost = 0.
            gain = prior.quality_gain - prior.mismatch_risk
            utility = gain - (cost if objective == "full" else 0)
            correction = (context or {}).get("preferences", {}).get(spec.name, {}).get("correction", 0)
            return WorkflowEstimate(spec.name, prior_utility=utility,
                prior_breakdown={**prior.breakdown, **timing, "estimated_incremental_cost": cost}, reasons=prior.reasons,
                plan=plans[spec.name].to_dict(), predicted_quality_gain=gain,
                predicted_incremental_cost=cost, experience_correction=correction,
                selection_utility=utility + correction)
        estimates = [estimate(spec) for spec in eligible]
        recommendation = min(estimates, key=lambda e: (-e.prior_utility, e.workflow != "DirectPE", e.workflow)).workflow
        anchor = max(estimates, key=lambda e: (e.predicted_quality_gain, e.workflow == "DirectPE", e.workflow)).workflow
        context = self.proposals.context(request, analysis, profile, signature, anchor=anchor,
            candidates={item.workflow: item.plan for item in estimates}) if not include_manual_only else {}
        estimates = [estimate(spec, context) for spec in eligible]
        provisional = self.proposals.choose(request, analysis, signature, estimates, recommendation, context, explain=False)
        composition = {}
        if not include_manual_only and explain and provisional["selected_workflow"] == "HybridPE":
            plans["HybridPE"], composition = self.proposals.compose(request, analysis, signature,
                {k: v for k, v in plans.items() if k != "HybridPE"}, plans["HybridPE"], context,
                verify_policy=hybrid.config.get("verify_policy", "never"))
            # Actual recipe IDs govern both comparison compatibility and final costs.
            self.proposals.rebind(context, anchor=anchor,
                candidates={spec.name: plans[spec.name].to_dict() for spec in eligible})
            estimates = [estimate(spec, context, guidance_sunk=bool(composition)) for spec in eligible]
        estimates.sort(key=lambda e: int(WORKFLOW_IDS[e.workflow][1:]))
        recommendation = min(estimates, key=lambda e: (-e.prior_utility, e.workflow != "DirectPE", e.workflow)).workflow
        chosen = (self.proposals.choose(request, analysis, signature, estimates, recommendation, context,
            allow_empty=self.routing.get("experience", {}).get("empty_rerank_control", False),
            explain=explain and not composition) if not include_manual_only else
            {"selected_workflow": recommendation, "decision_basis": "task"})
        if composition:
            chosen["routing_cost"] = composition["routing_cost"]
            chosen["composition_status"] = composition["composition_status"]
            chosen["composition_context"] = composition["composition_context"]
            chosen["guidance_timing"] = composition["guidance_timing"]
            if composition.get("guidance_error"):
                chosen["guidance_error"] = composition["guidance_error"]
            if chosen["selected_workflow"] == "HybridPE":
                context.update({key: composition["composition_context"][key] for key in
                    ("prefix_sha256", "case_ids", "rule_ids", "retrieval_summary")})
                chosen.update({key: composition[key] for key in
                    ("matched_case_ids", "matched_rule_ids", "execution_guidance")})
        selected = chosen["selected_workflow"]
        evidence = {**context, **chosen, "prior_recommendation": recommendation,
                    "plan": plans[selected].to_dict(), "candidate_workflows": [item.workflow for item in estimates]}
        evidence.pop("prefix", None)
        evidence.pop("_execution_memory", None)
        return RouteDecision(profile, analysis, signature, buckets,
            estimates, filtered, recommendation, selected, "experience" if chosen.get("decision_basis") in {"experience", "mixed"} else "task_prior", False,
            _capability_warnings(signature, self.available), self.fixed_generator,
            objective=objective, decision_evidence=evidence if not include_manual_only else {}, execution_context=self.routing.get("execution_context", {}))

    def manual_decision(
        self,
        request: TaskRequest,
        task_profile: TaskProfile,
        task_analysis: TaskAnalysis,
        signature_result: SignatureResult,
        profile_buckets: ProfileBuckets,
        workflow: str,
    ) -> RouteDecision:
        base = self.select(
            request,
            task_profile,
            task_analysis,
            signature_result,
            profile_buckets,
            allow_exploration=False,
            include_manual_only=True,
        )
        if workflow in base.filtered_candidates:
            raise ValueError(
                f"workflow {workflow} is unavailable: {base.filtered_candidates[workflow]}"
            )
        if workflow not in {item.workflow for item in base.estimates}:
            raise ValueError(f"unknown or disabled workflow: {workflow}")
        evidence = {}
        if (self.proposals and self.routing.get("experience", {}).get("snapshot") and
                workflow not in {"DirectPE", "VerifyPE"}):
            estimate = next(e for e in base.estimates if e.workflow == workflow)
            context = self.proposals.context(request, task_analysis, task_profile, signature_result,
                candidates={workflow: estimate.plan})
            chosen = self.proposals.choose(request, task_analysis, signature_result, [estimate], workflow, context)
            evidence = {**context, **chosen, "decision_reason": "fixed workflow control with applicable execution guidance",
                "plan": estimate.plan, "prior_recommendation": workflow, "candidate_workflows": [workflow]}
            evidence.pop("prefix", None)
            evidence.pop("_execution_memory", None)
        return replace(
            base,
            selected_workflow=workflow,
            selected_by="manual",
            decision_evidence=evidence,
            explored=False,
            random_seed=None,
            exploration_probability=0.0,
            exploration_reason="",
        )

    def _hard_filter(
        self,
        request: TaskRequest,
        task_profile: TaskProfile,
        task_analysis: TaskAnalysis,
        signature_result: SignatureResult,
        *,
        include_manual_only: bool = False,
    ) -> tuple[list[WorkflowSpec], dict[str, list[str]]]:
        eligible: list[WorkflowSpec] = []
        filtered: dict[str, list[str]] = {}
        for workflow in self.workflows.values():
            reasons: list[str] = []
            if len(request.images) > 1 and not self.available.get(
                "generator_multi_image", False
            ):
                reasons.append("fixed generator does not support multiple input images")
            for backend in workflow.required_backends:
                if not self.available.get(backend, False):
                    reasons.append(f"required backend unavailable: {backend}")
            config = workflow.config
            if not include_manual_only:
                need_reason = automatic_reason(
                    workflow.name,
                    task_analysis,
                    signature_result,
                )
                if need_reason:
                    reasons.append("task_support: " + need_reason)
                if (workflow.name == "SkillGuidedPE"
                        and not self._skill_id(request, task_profile, task_analysis, signature_result)):
                    reasons.append("task_support: no matching reusable editing rule in the Skill manifest")
            if (
                int(config.get("max_repairs", 0))
                and int(config.get("max_generator_calls", 1)) < 2
            ):
                reasons.append("repair policy requires two generator calls")
            if (
                str(config.get("verify_policy", "")) == "required"
                and int(config.get("max_pe_calls", 0)) < 2
            ):
                reasons.append("required Verify does not fit PE budget")
            if reasons:
                filtered[workflow.name] = reasons
            else:
                eligible.append(workflow)
        return eligible, filtered




def _capability_warnings(
    signature_result: SignatureResult,
    available: dict[str, bool],
) -> list[str]:
    signature = signature_result.signature
    warnings: list[str] = []
    if signature.external_evidence_need.value >= 2 and not available.get(
        "search", False
    ):
        warnings.append(
            "external evidence need is medium/high but Search backend is unavailable"
        )
    if signature.structure_control_need.value >= 2 and not available.get(
        "structure", False
    ):
        warnings.append(
            "structure control need is medium/high but code-sketch backend is unavailable"
        )
    return warnings
