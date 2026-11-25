from __future__ import annotations
from harnessedit.backends.image_payloads import request_image_cache

import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from harnessedit.artifacts import write_failure_artifact, write_run_artifacts
from harnessedit.judging.outcome import EvaluationResult, OutcomeEvaluator
from harnessedit.profile.bucket import ProfileBucketizer
from harnessedit.profile.task_profiler import TaskProfiler
from harnessedit.registries import Registry, WorkflowSpec
from harnessedit.router.harnessedit import EditRouter, RouteDecision
from harnessedit.runtime.generator_node import GeneratorNode
from harnessedit.schemas import (
    EvaluationTrace,
    OutcomeEvaluation,
    PECost,
    RoutingCost,
    ProfileBuckets,
    ProfilerOutput,
    TaskRequest,
    WorkflowResult,
)
from harnessedit.workflows.factory import build_workflow
from harnessedit.serving.pool import model_queue_seconds
from harnessedit.timing import editing_latency


@dataclass(frozen=True)
class RunOutcome:
    payload: dict[str, Any]
    paths: dict[str, str]
    route_decision: RouteDecision | None
    workflow_result: WorkflowResult | None
    evaluation: EvaluationResult | None


class RunExecutionError(RuntimeError):
    """An early failure with a task-local diagnostic, not a fabricated edit result."""


class EditRuntime:
    def __init__(
        self,
        *,
        profiler: TaskProfiler,
        bucketizer: ProfileBucketizer,
        router: EditRouter,
        workflows: Registry[WorkflowSpec],
        skill_bank: Any,
        mllm: Any,
        generator_node: GeneratorNode,
        evaluator: OutcomeEvaluator,
        available_backends: dict[str, bool] | None = None,
        search_backend: Any | None = None,
        structure_backend: Any | None = None,
        search_config: dict[str, Any] | None = None,
        structure_config: dict[str, Any] | None = None,
    ) -> None:
        self.profiler = profiler
        self.bucketizer = bucketizer
        self.router = router
        self.workflows = workflows
        self.skill_bank = skill_bank
        self.mllm = mllm
        self.generator_node = generator_node
        self.evaluator = evaluator
        self.available_backends = dict(available_backends or {})
        self.search_backend = search_backend
        self.structure_backend = structure_backend
        self.search_config = dict(search_config or {})
        self.structure_config = dict(structure_config or {})

    @request_image_cache()
    def analyze(self, request: TaskRequest) -> tuple[ProfilerOutput, ProfileBuckets]:
        queued = model_queue_seconds()
        profiled = self.profiler.profile(request)
        self.router.latency.observe({"TaskAnalyzer": max(0., profiled.latency - (model_queue_seconds() - queued))})
        buckets = self.bucketizer.bucketize(profiled.task_profile)
        return profiled, buckets

    @request_image_cache()
    def run(
        self,
        request: TaskRequest,
        *,
        output_dir: str,
        workflow_name: str | None = None,
        seed: int = 0,
        evaluate_outcome: bool = True,
        exploration: dict[str, Any] | None = None,
        artifact_dir: str | None = None,
        prepared: tuple[ProfilerOutput, ProfileBuckets] | tuple[ProfilerOutput, ProfileBuckets, RouteDecision] | None = None,
        started_at: float | None = None,
        queued_at: float | None = None,
    ) -> RunOutcome:
        started = time.perf_counter() if started_at is None else started_at
        queued_at = model_queue_seconds() if queued_at is None else queued_at
        run_dir = Path(artifact_dir) if artifact_dir is not None else Path(output_dir) / request.task_id
        run_dir.parent.mkdir(parents=True, exist_ok=True)
        try:
            run_dir.mkdir(exist_ok=False)
        except FileExistsError as exc:
            raise FileExistsError(
                f"task-id already has an artifact directory: {request.task_id} ({run_dir})"
            ) from exc
        stage = "task_analysis"
        route: RouteDecision | None = None
        choice = None
        try:
            if self.router.strategy == "llm" and not workflow_name:
                if prepared is not None:
                    raise ValueError("raw LLM Router cannot receive prepared task analysis")
                stage = "routing"
                choice = self.router.select_raw(request)
                if choice.workflow == "DirectPE":
                    from harnessedit.runtime.direct import execute
                    payload, paths = execute(request, self.generator_node, run_dir,
                        generator=self.router.fixed_generator, seed=seed, choice=choice,
                        objective=self.router.routing.get("utility", {}).get("objective", "full"),
                        started_at=started, queued_at=queued_at,
                        evaluator=self.evaluator if evaluate_outcome else None)
                    return RunOutcome(payload, paths, None, None, None)
                stage = "task_analysis"
            profiled, buckets = (
                self.analyze(request) if prepared is None else prepared[:2]
            )
            stage = "routing"
            router_started = time.perf_counter()
            if prepared is not None:
                task = profiled.trace.details.get("task", {})
                if (task.get("task_id") != request.task_id or task.get("text_instruction") != request.text_instruction
                        or [image["sha256"] for image in task.get("images", [])] != [image.sha256 for image in request.images]):
                    raise ValueError("prepared task analysis does not match request inputs")
            if prepared is not None and len(prepared) == 3:
                route = prepared[2]
                if (
                    route.fixed_generator != self.router.fixed_generator
                    or route.signature_result != profiled.signature_result
                ):
                    raise ValueError(
                        "prepared route signature/generator does not match runtime"
                    )
                if workflow_name and workflow_name != route.selected_workflow:
                    raise ValueError("prepared route does not match requested workflow")
            elif choice is not None:
                route = self.router.baseline_decision(request, profiled.task_profile, profiled.task_analysis,
                    profiled.signature_result, buckets, choice)
            elif workflow_name:
                route = self.router.manual_decision(
                    request,
                    profiled.task_profile,
                    profiled.task_analysis,
                    profiled.signature_result,
                    buckets,
                    workflow_name,
                )
            else:
                route = self.router.select(
                    request,
                    profiled.task_profile,
                    profiled.task_analysis,
                    profiled.signature_result,
                    buckets,
                    seed=seed,
                )
            router_seconds = (
                time.perf_counter() - router_started
            ) + (choice.seconds if choice else 0)
            stage = "workflow_execution"
            return self.execute_analyzed(
                request,
                profiled,
                buckets,
                route,
                output_dir=output_dir,
                artifact_dir=str(run_dir),
                seed=seed,
                exploration=exploration,
                started=started,
                router_seconds=router_seconds,
                queued_at=queued_at,
                evaluate_outcome=evaluate_outcome,
            )
        except Exception as exc:
            diagnostic = ""
            try:
                path = write_failure_artifact(
                    request=request,
                    run_dir=run_dir,
                    stage=stage,
                    error=exc,
                    requested_workflow=workflow_name,
                    selected_workflow=route.selected_workflow if route else choice.workflow if choice else None,
                )
                diagnostic = f"; diagnostic={path}"
            except OSError as write_error:
                diagnostic = f"; diagnostic could not be saved: {write_error}"
            raise RunExecutionError(
                f"{stage}: {type(exc).__name__}: {exc}{diagnostic}"
            ) from exc

    @request_image_cache()
    def execute_analyzed(
        self,
        request: TaskRequest,
        profiled: ProfilerOutput,
        buckets: ProfileBuckets,
        route: RouteDecision,
        *,
        output_dir: str,
        seed: int,
        exploration: dict[str, Any] | None = None,
        started: float | None = None,
        router_seconds: float = 0.0,
        queued_at: float | None = None,
        evaluate_outcome: bool = True,
        artifact_dir: str | None = None,
    ) -> RunOutcome:
        start = time.perf_counter() if started is None else started
        queued_at = model_queue_seconds() if queued_at is None else queued_at
        spec = self.workflows.get(route.selected_workflow)
        workflow_config = spec.config.to_dict()
        plan = route.selected_estimate.plan
        workflow_config["planned_primitives"] = plan["primitives"]
        workflow_config["skill_id"] = plan.get("skill_id")
        workflow_config["execution_guidance"] = (route.decision_evidence.get("execution_guidance", "")
            if self.router.routing.get("execution_guidance", True) else "")
        parameters = dict(workflow_config.get("generation_parameters", {}) or {})
        parameters["seed"] = int(seed)
        workflow_config["generation_parameters"] = parameters
        decision_cost = route.decision_evidence.get("routing_cost", {})
        if decision_cost:
            profiled = replace(profiled, routing_cost=profiled.routing_cost + RoutingCost(**decision_cost))
        workflow = build_workflow(
            route.selected_workflow,
            self.skill_bank,
            mllm=self.mllm,
            generator_node=self.generator_node,
            config=workflow_config,
            search_backend=self.search_backend,
            structure_backend=self.structure_backend,
            search_config=self.search_config,
            structure_config=self.structure_config,
        )
        run_dir = str(Path(artifact_dir) if artifact_dir is not None else Path(output_dir) / request.task_id)
        result = workflow.run(
            request,
            profiled.task_profile,
            profiled.task_analysis,
            profiled.signature_result,
            buckets,
            run_dir=run_dir,
        )
        timing = editing_latency(time.perf_counter() - start, model_queue_seconds() - queued_at)
        base_id = profiled.task_analysis.edit_base_id()
        base = next(image for image in request.images if image.image_id == base_id)
        if result.final_image and evaluate_outcome:
            evaluation = self.evaluator.evaluate(
                base.data,
                request.text_instruction,
                result.final_image,
                profiled.task_analysis,
                profiled.signature_result.signature.verification_need.focus,
                result.constraint_set,
            )
        elif not result.final_image:
            workflow_error = {
                "stage": "workflow_execution",
                "message": result.error or "workflow produced no final image",
            }
            evaluation = EvaluationResult(
                OutcomeEvaluation(
                    0.0, 0.0, 0.0, 0.0,
                    ["no_final_image"],
                    "generator_execution",
                    result.error or "workflow produced no final image",
                    False,
                    {},
                    0.0,
                ),
                EvaluationTrace(
                    backend="not_called",
                    input_summary=request.text_instruction[:160],
                    output_summary="skipped: no final image",
                    token_usage={},
                    latency=0.0,
                    status="skipped",
                    error=result.error,
                ),
                PECost(),
                workflow_error,
            )
        else:
            evaluation = EvaluationResult(
                OutcomeEvaluation(
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    [],
                    None,
                    "deferred to the fixed external benchmark judge",
                    False,
                    {},
                    0.0,
                ),
                EvaluationTrace(
                    backend="deferred_external_judge",
                    input_summary=request.text_instruction[:160],
                    output_summary="deferred",
                    token_usage={},
                    latency=0.0,
                    status="skipped",
                    error="",
                ),
                PECost(),
                None,
            )
        end_to_end = time.perf_counter() - start
        system_error = evaluation.system_error
        if result.status != "completed":
            system_error = {
                "stage": "workflow_execution",
                "message": result.error or f"workflow ended with status={result.status}",
            }
        result = replace(
            result,
            latency_record=replace(
                result.latency_record,
                method_seconds=timing["method_seconds"],
                queue_seconds=timing["queue_seconds"],
                profiling_seconds=0.0 if profiled.trace.status == "reused" else profiled.latency,
                router_seconds=router_seconds,
                evaluation_seconds=evaluation.trace.latency,
                end_to_end_seconds=end_to_end,
            ),
        )
        payload, paths = write_run_artifacts(
            request=request,
            profiler_output=profiled,
            profile_buckets=buckets,
            route_decision=route,
            workflow_result=result,
            outcome=evaluation.outcome,
            evaluation_cost=evaluation.cost,
            evaluation_trace=evaluation.trace,
            output_dir=output_dir,
            artifact_dir=run_dir,
            end_to_end_seconds=end_to_end,
            exploration=exploration,
            system_error=system_error,
        )
        return RunOutcome(payload, paths, route, result, evaluation)
