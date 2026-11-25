"""Benchmark-independent, input-only Top-3 plans shared by Warm-up trials."""
from __future__ import annotations

import random
from dataclasses import dataclass, replace, fields
from pathlib import Path
from typing import Any

from harnessedit.router.harnessedit import RouteDecision
from harnessedit.router.plans import WorkflowEstimate
from harnessedit.router.candidate_policy import relevant
from harnessedit.registries import WORKFLOW_IDS
from harnessedit.schemas import (
    PrimitiveTrace,
    ProfilerOutput,
    RoutingCost,
    SignatureResult,
    TaskAnalysis,
    TaskProfile,
    TaskRequest,
)


WARMUP_POLICY = "capability_coverage"


def exploration_order(seed: int, index: int) -> list[str]:
    """Rotate a seeded preference list by input position, independently of worker speed."""
    names = [name for name in WORKFLOW_IDS if name != "DirectPE"]
    random.Random(seed).shuffle(names)
    offset = index % len(names)
    return names[offset:] + names[:offset]


def _interventions(name, route):
    estimate = next(item for item in route.estimates if item.workflow == name)
    needs = route.signature_result.signature.values()
    return {axis for axis, value in estimate.plan.get("capabilities", {}).items()
            if value > 0 and needs.get(axis, 0) >= 2}


def warmup_shortlist(route: RouteDecision, settings: dict | None = None, *,
                     seed: int = 0, order_index: int = 0) -> list[str]:
    """Freeze a baseline, a task-supported intervention and an informative challenger."""
    ranked = [item for item in route.estimates if item.workflow != "DirectPE"
              and relevant(item.workflow, route.signature_result, route.task_analysis)
              and item.prior_breakdown.get("task_fit", 1.0) > 0]
    chosen = ["DirectPE"] if any(item.workflow == "DirectPE" for item in route.estimates) else []
    if not ranked:
        return chosen
    order = exploration_order(seed, order_index)
    weights = {"cost": .15, "missing_coverage": .10, "planned_coverage": .08,
               "uncertainty": .04, "overlap": .08, **(settings or {})}
    def value(item):
        prior = item.prior_breakdown
        gain = prior.get("prior_quality_gain", item.prior_utility)
        return gain - prior.get("mismatch_risk", 0) - weights["cost"] * prior.get("estimated_incremental_cost", 0)
    primary = max([item for item in ranked if item.workflow != "HybridPE"] or ranked,
                  key=lambda item: (value(item), item.workflow))
    chosen.append(primary.workflow)
    selected_axes = _interventions(primary.workflow, route)
    def challenger_value(item):
        axes = _interventions(item.workflow, route)
        union = axes | selected_axes
        overlap = len(axes & selected_axes) / max(1, len(union))
        missing = sum(route.signature_result.signature.values()[axis] / 3 for axis in axes - selected_axes)
        coverage = weights["planned_coverage"] * (1 - order.index(item.workflow) / len(order))
        uncertain = weights["uncertainty"]
        return value(item) + weights["missing_coverage"] * missing + coverage + uncertain - weights["overlap"] * overlap
    remaining = [item for item in ranked if item.workflow != primary.workflow]
    if remaining:
        chosen.append(max(remaining, key=lambda item: (challenger_value(item), item.workflow)).workflow)
    return chosen


@dataclass(frozen=True)
class WarmupPlan:
    task: dict[str, Any]
    profiled: ProfilerOutput
    route: RouteDecision
    workflows: list[str]
    router_seconds: float
    collection: str = "top3"

    def to_dict(self) -> dict[str, Any]:
        route = self.route.to_dict()
        route = {
            key: value
            for key, value in route.items()
            if key
            not in {
                "task_profile",
                "task_analysis",
                "task_signature",
                "profile_buckets",
                "selected_estimate",
            }
        }
        return {
            "selection_policy": "frozen_policy" if self.collection == "selected_workflow" else WARMUP_POLICY,
            "collection": self.collection,
            "selection_reasons": {name: ("policy_choice" if self.collection == "selected_workflow" else "all_legal" if self.collection == "dense" else "baseline" if i == 0 else "seeded_coverage" if self.collection == "coverage" else "primary_value" if i == 1
                                        else "coverage_or_counterfactual") for i, name in enumerate(self.workflows)},
            "task": self.task,
            "task_profile": self.profiled.task_profile.to_dict(),
            "task_analysis": self.profiled.task_analysis.to_dict(),
            "task_signature": self.profiled.signature_result.signature.to_dict(),
            "route": route,
            "workflows": self.workflows,
            "shared_cost": self.profiled.routing_cost.to_dict(),
            "profiling_seconds": self.profiled.latency,
            **({"analysis_cache": self.profiled.trace.details["analysis_cache"]}
               if self.profiled.trace.details.get("analysis_cache") else {}),
            "router_seconds": self.router_seconds,
            "analysis_adjustments": {
                key: self.profiled.trace.details[key]
                for key in ("profile_normalization", "signature_calibration", "analysis_recovery")
                if self.profiled.trace.details.get(key)
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any], request: TaskRequest) -> "WarmupPlan":
        task = payload["task"]
        if (
            task.get("input_roles", []) != list(request.image_roles)
            or task.get("task_id") != request.task_id
            or task.get("text_instruction") != request.text_instruction
            or [item["sha256"] for item in task["images"]]
            != [item.sha256 for item in request.images]
        ):
            raise ValueError("Warm-up plan belongs to a different task")
        profile = TaskProfile.from_dict(payload["task_profile"], len(request.images))
        analysis = TaskAnalysis.from_dict(
            payload["task_analysis"], [item.image_id for item in request.images]
        )
        signature = SignatureResult.from_profiler_dict(payload["task_signature"])
        from harnessedit.profile import ProfileBucketizer

        buckets = ProfileBucketizer().bucketize(profile)
        raw = payload["route"]
        route = RouteDecision(
            task_profile=profile,
            task_analysis=analysis,
            signature_result=signature,
            profile_buckets=buckets,
            estimates=[WorkflowEstimate(**{k: v for k, v in item.items() if k in {f.name for f in fields(WorkflowEstimate)}}) for item in raw["candidates"]],
            filtered_candidates=raw["filtered_candidates"],
            primary_workflow=raw["primary_workflow"],
            selected_workflow=raw["selected_workflow"],
            selected_by=raw["selected_by"],
            explored=False,
            capability_warnings=raw["capability_warnings"],
            fixed_generator=raw["fixed_generator"],
            objective=raw.get("objective", "full"),
            decision_evidence=raw.get("decision_evidence", {}),
            execution_context=raw.get("execution_context", {}),
        )
        workflows = payload["workflows"]
        collection = payload.get("collection", "top3")
        selected = collection == "selected_workflow"
        if (
            not workflows
            or payload.get("selection_policy") != ("frozen_policy" if selected else WARMUP_POLICY)
            or (selected and workflows != [route.selected_workflow])
            or (not selected and workflows[0] != "DirectPE")
            or collection not in {"top3", "dense", "coverage", "selected_workflow"}
            or len(workflows) > (1 if selected else len(WORKFLOW_IDS) if collection == "dense" else 3)
            or len(set(workflows)) != len(workflows)
            or any(
                name not in {item.workflow for item in route.estimates}
                for name in workflows
            )
        ):
            raise ValueError("invalid or repeated Warm-up shortlist")
        profiled = ProfilerOutput(
            profile,
            analysis,
            signature,
            PrimitiveTrace("TaskAnalyzer", "shared_plan", stage="routing",
                           details=payload.get("analysis_adjustments", {})),
            RoutingCost(**payload["shared_cost"]),
            float(payload["profiling_seconds"]),
        )
        return cls(task, profiled, route, workflows, float(payload["router_seconds"]), payload.get("collection", "top3"))

    def trial(self, workflow: str, path: Path):
        if workflow not in self.workflows:
            raise ValueError("workflow is not in this frozen Warm-up shortlist")
        trace = replace(
            self.profiled.trace,
            status="reused",
            latency=0.0,
            token_usage={},
            output_summary="shared task analysis; see frozen Warm-up plan",
            details={"shared_plan_path": str(path), "task": self.task},
        )
        profiled = replace(
            self.profiled, trace=trace
        )
        if self.collection == "selected_workflow":
            return profiled, self.route.profile_buckets, self.route
        route = replace(
            self.route,
            selected_workflow=workflow,
            selected_by="warmup_" + self.collection,
            explored=workflow != self.route.primary_workflow,
            exploration_reason="warmup_" + self.collection,
            exploration_probability=0.0,
            random_seed=None,
        )
        return profiled, route.profile_buckets, route
