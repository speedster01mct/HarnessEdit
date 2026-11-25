from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Any

from harnessedit.primitives import (
    AssembleInput,
    Constrain,
    ConstructStructure,
    ConsultSkill,
    GroundTarget,
    Reason,
    SearchEvidence,
    Verify,
)
from harnessedit.router.workflow_plan import AXES, PRIMARY, ORDER, fixed_plan, needs_verification
from harnessedit.runtime.generator_node import GeneratorNode, GeneratorNodeError
from harnessedit.schemas import (
    EditState,
    ConstraintSet,
    GoalResult,
    ReasonResult,
    GeneratorTrace,
    LatencyRecord,
    PrimitiveTrace,
    ProfileBuckets,
    SignatureResult,
    TaskAnalysis,
    TaskProfile,
    TaskRequest,
    WorkflowResult,
)
from harnessedit.primitives._base import capture_attempt_costs
from harnessedit.requirements import (
    requirement_sentences,
    effective_requirements,
    requirement_lines,
    solution_lines,
)
from harnessedit.serving.pool import model_queue_seconds
from harnessedit.execution_progress import report_progress


PRIMITIVE_STAGE = {
    "GroundTarget": 0,
    "SearchEvidence": 0,
    "Reason": 1,
    "Constrain": 1,
    "ConsultSkill": 1,
    "ConstructStructure": 2,
    "AssembleInput": 3,
    "Verify": 5,
}

class WorkflowBudgetExceeded(RuntimeError):
    pass


@dataclass(frozen=True)
class WorkflowBudget:
    max_pe_calls: int
    max_generator_calls: int
    max_repairs: int
    timeout_seconds: float

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "WorkflowBudget":
        return cls(
            max_pe_calls=max(1, int(config.get("max_pe_calls", 9))),
            max_generator_calls=max(1, int(config.get("max_generator_calls", 1))),
            max_repairs=max(0, min(1, int(config.get("max_repairs", 0)))),
            timeout_seconds=max(1.0, float(config.get("timeout_seconds", 900))),
        )


class BasePEWorkflow:
    name = "BasePE"

    def __init__(
        self,
        *,
        ground_target: GroundTarget,
        reason: Reason,
        constrain: Constrain,
        search_evidence: SearchEvidence,
        consult_skill: ConsultSkill,
        construct_structure: ConstructStructure,
        assemble_input: AssembleInput,
        verify: Verify,
        generator_node: GeneratorNode,
        config: dict[str, Any],
    ) -> None:
        self.ground_target = ground_target
        self.reason = reason
        self.constrain = constrain
        self.search_evidence = search_evidence
        self.consult_skill = consult_skill
        self.construct_structure = construct_structure
        self.assemble_input = assemble_input
        self.verify = verify
        self.generator_node = generator_node
        self.config = dict(config)
        self._initial_config = dict(config)
        self.budget = WorkflowBudget.from_config(config)
        self.verify_policy = str(config.get("verify_policy") or "never")
        if self.verify_policy not in {"never", "auto", "required"}:
            raise ValueError(f"invalid verify_policy: {self.verify_policy}")
        self._started = 0.0
        self._queue_started = model_queue_seconds()
        self._pass_index = 0
        self._executed_by_pass: dict[int, set[str]] = {}
        self._last_stage = -1

    def run(
        self,
        request: TaskRequest,
        task_profile: TaskProfile,
        task_analysis: TaskAnalysis,
        signature_result: SignatureResult,
        profile_buckets: ProfileBuckets,
        *,
        run_dir: str,
    ) -> WorkflowResult:
        state = EditState(
            request=request,
            task_profile=task_profile,
            task_analysis=task_analysis,
            task_signature=signature_result,
            profile_buckets=profile_buckets,
            run_dir=run_dir,
            execution_guidance=str(self.config.get("execution_guidance", "")),
        )
        self._executed_by_pass = {}
        self.config = dict(self._initial_config)
        self.budget = WorkflowBudget.from_config(self.config)
        self.verify_policy = str(self.config.get("verify_policy") or "never")
        self._started = time.perf_counter()
        self._queue_started = model_queue_seconds()
        self._begin_pass(0)
        status, error = "completed", ""
        try:
            self._run(state)
            self._after_generation(state)
        except WorkflowBudgetExceeded as exc:
            status, error = "budget_exhausted", str(exc)
        except GeneratorNodeError as exc:
            state.history.append(exc.trace)
            state.generator_cost = state.generator_cost + exc.cost
            status, error = "failed", str(exc)
        except Exception as exc:
            status, error = "failed", f"{type(exc).__name__}: {exc}"
        return self._result(state, status=status, error=error)

    def _run(self, state: EditState) -> None:
        steps = self.config.get("planned_primitives")
        if steps is None:
            if self.name == "HybridPE":
                raise ValueError("HybridPE requires a compiled bounded recipe")
            steps = fixed_plan(self.name, state.task_signature, state.task_analysis,
                               verify_policy=self.verify_policy).primitives
        cores = [step for step in steps if step in AXES]
        expected = [] if self.name == "DirectPE" else [PRIMARY.get(self.name)]
        if (self.name == "HybridPE" and not 2 <= len(set(cores)) <= 3) or (self.name != "HybridPE" and cores != expected):
            raise ValueError("workflow plan does not match its core intervention")
        if tuple(steps) != tuple(step for step in ORDER if step in steps):
            raise ValueError("workflow plan has an invalid primitive order")
        if self.name == "HybridPE":
            from harnessedit.schemas import HybridPlan
            state.hybrid_plan = HybridPlan(list(steps), "compiled complementary interventions")
        state.selected_skill_id = self.config.get("skill_id")
        actions = {"GroundTarget": self._ground, "SearchEvidence": self._search,
                   "ConsultSkill": self._consult_skill, "Reason": self._reason,
                   "Constrain": self._constrain, "ConstructStructure": self._construct_structure}
        for name in cores:
            actions[name](state)
        delivered = (state.target_bindings or state.reason_result or state.constraint_set
                     or state.evidence_items or state.skill_guidance or state.structure_condition)
        self._assemble(state, passthrough=not cores or not delivered)
        self._generate(state)

    def _after_generation(self, state: EditState) -> None:
        self._verify_and_repair(state)

    def _begin_pass(self, pass_index: int) -> None:
        self._pass_index = pass_index
        self._executed_by_pass.setdefault(pass_index, set())
        self._last_stage = -1

    def _check_time(self) -> None:
        elapsed = time.perf_counter() - self._started - (model_queue_seconds() - self._queue_started)
        if elapsed > self.budget.timeout_seconds:
            raise WorkflowBudgetExceeded(
                f"{self.name} exceeded timeout_seconds={self.budget.timeout_seconds}"
            )

    def _invoke(self, state: EditState, primitive: str, call: Any) -> Any:
        self._check_time()
        executed = self._executed_by_pass[self._pass_index]
        if primitive in executed:
            raise RuntimeError(
                f"{primitive} may execute at most once in pass {self._pass_index}"
            )
        stage = PRIMITIVE_STAGE[primitive]
        if stage < self._last_stage:
            raise RuntimeError(
                f"illegal primitive order in pass {self._pass_index}: {primitive} follows stage {self._last_stage}"
            )
        count = sum(
            isinstance(item, PrimitiveTrace) and item.stage == "primitive"
            for item in state.history
        )
        if count >= self.budget.max_pe_calls:
            raise WorkflowBudgetExceeded(
                f"{self.name} exceeded max_pe_calls={self.budget.max_pe_calls}"
            )
        attempts = []
        report_progress(f'{self.name}: running {primitive}')
        started = time.perf_counter()
        queued = model_queue_seconds()
        try:
            with capture_attempt_costs() as attempts:
                value, trace, cost = call()
        except Exception as exc:
            for attempted_cost in attempts:
                state.pe_cost = state.pe_cost + attempted_cost
            executed.add(primitive)
            self._last_stage = stage
            state.history.append(
                PrimitiveTrace(
                    primitive=primitive,
                    backend="unavailable_or_invalid",
                    input_summary=state.request.text_instruction[:160],
                    output_summary="primitive failed; auxiliary output rejected",
                    details={
                        "pass_index": self._pass_index,
                        "output_rejected": True,
                    },
                    status="failed",
                    error=f"{type(exc).__name__}: {exc}",
                    attempt_index=self._pass_index,
                    latency=time.perf_counter() - started,
                    token_usage={
                        "input_tokens": sum(cost.input_tokens for cost in attempts),
                        "output_tokens": sum(cost.output_tokens for cost in attempts),
                    },
                )
            )
            raise
        if trace.primitive != primitive:
            raise RuntimeError(
                f"primitive trace mismatch: expected {primitive}, got {trace.primitive}"
            )
        executed.add(primitive)
        self._last_stage = stage
        timing = {**trace.details.get("timing", {}), "queue_seconds": model_queue_seconds() - queued}
        state.history.append(replace(trace, attempt_index=self._pass_index,
                                     details={**trace.details, "timing": timing}))
        state.pe_cost = state.pe_cost + cost
        self._check_time()
        return value

    def _skip(self, state: EditState, primitive: str, reason: str) -> None:
        state.history.append(
            PrimitiveTrace(
                primitive=primitive,
                backend="workflow_policy",
                stage="workflow_control",
                input_summary=state.request.text_instruction[:160],
                output_summary="skipped",
                details={"reason": reason, "pass_index": self._pass_index},
                status="skipped",
            )
        )

    def _ground(self, state: EditState) -> bool:
        try:
            state.target_bindings = self._invoke(
                state,
                "GroundTarget",
                lambda: self.ground_target(state.request, state.task_analysis),
            )
        except WorkflowBudgetExceeded:
            raise
        except Exception:
            state.target_bindings = None
            return False
        if not state.target_bindings.reliable(self.ground_target.min_bound_confidence):
            return False
        return True

    def _reason(self, state: EditState) -> None:
        try:
            state.reason_result = self._invoke(state, "Reason", lambda: self.reason(state))
        except WorkflowBudgetExceeded:
            raise
        except Exception as exc:
            state.reason_result = ReasonResult([], [], ["Reason unavailable; no answer was invented."],
                [GoalResult(item.goal_id, "unresolved", "Reason unavailable; original edit intent retained")
                 for item in state.task_analysis.reasoning_requirements])
            self._recovery(state, "Reason", exc, "retain input requirements; no speculative conclusion")

    def _constrain(self, state: EditState) -> None:
        try:
            state.constraint_set = self._invoke(state, "Constrain", lambda: self.constrain(state))
        except WorkflowBudgetExceeded:
            raise
        except Exception as exc:
            state.constraint_set = ConstraintSet(
                [goal.desired_change for goal in state.task_analysis.atomic_goals]
                + requirement_sentences(effective_requirements(state.task_analysis, state.reason_result)),
                list(state.task_analysis.preserve_mentions), list(state.task_analysis.allowed_changes), [], [])
            self._recovery(state, "Constrain", exc, "recover constraints from validated Task Analysis")

    def _recovery(self, state: EditState, component: str, error: Exception, action: str) -> None:
        state.history.append(PrimitiveTrace("WorkflowRecovery", "workflow_policy", stage="workflow_control",
            input_summary=component, output_summary=action, status="recovered",
            error=f"{type(error).__name__}: {error}"[:800]))

    def _search(self, state: EditState) -> bool:
        try:
            state.evidence_items = self._invoke(
                state,
                "SearchEvidence",
                lambda: self.search_evidence(state, check_budget=self._check_time),
            )
        except WorkflowBudgetExceeded:
            raise
        except Exception:
            state.evidence_items = []
            return False
        return bool(state.evidence_items)

    def _consult_skill(self, state: EditState) -> bool:
        try:
            state.skill_guidance = self._invoke(
                state, "ConsultSkill", lambda: self.consult_skill(state)
            )
        except WorkflowBudgetExceeded:
            raise
        except Exception:
            state.skill_guidance = []
            return False
        if not state.skill_guidance:
            return False
        return True

    def _construct_structure(self, state: EditState) -> bool:
        if state.structure_condition is not None and self._pass_index == 0:
            raise RuntimeError("only one primary StructureCondition is allowed")
        try:
            state.structure_condition = self._invoke(
                state, "ConstructStructure", lambda: self.construct_structure(state)
            )
        except WorkflowBudgetExceeded:
            raise
        except Exception:
            state.structure_condition = None
            return False
        if state.structure_condition is None:
            return False
        return True

    def _assemble(
        self,
        state: EditState,
        *,
        passthrough: bool = False,
        repair_additions: list[str] | None = None,
    ) -> None:
        parameters = dict(self.config.get("generation_parameters", {}) or {})
        state.generator_input = self._invoke(
            state,
            "AssembleInput",
            lambda: self.assemble_input(
                state,
                passthrough=passthrough,
                generation_parameters=parameters,
                repair_additions=repair_additions,
            ),
        )

    def _generate(self, state: EditState, attempt_index: int = 0) -> None:
        self._check_time()
        count = sum(isinstance(item, GeneratorTrace) for item in state.history)
        if count >= self.budget.max_generator_calls:
            raise WorkflowBudgetExceeded(
                f"{self.name} exceeded max_generator_calls={self.budget.max_generator_calls}"
            )
        if self._last_stage > 4:
            raise RuntimeError("Generator cannot run after Verify in the same pass")
        if state.generator_input is None:
            raise RuntimeError("GeneratorInput must be assembled before Generator")
        report_progress(f'{self.name}: generating image {count + 1}/{self.budget.max_generator_calls}')
        result = self.generator_node.run(
            state.generator_input, attempt_index=attempt_index, run_dir=state.run_dir
        )
        state.generator_output = result.image
        # A report for the previous image must not describe a newly generated image.
        state.verification = None
        state.generator_cost = state.generator_cost + result.cost
        state.history.append(result.trace)
        self._last_stage = 4
        self._check_time()

    def _should_verify(self, state: EditState) -> bool:
        return needs_verification(state.task_signature, self.verify_policy)

    def _verify(self, state: EditState, attempt_index: int = 0, *, refine: bool = False) -> None:
        if state.generator_output is None:
            raise RuntimeError("Verify requires Generator output")
        base_id = state.task_analysis.edit_base_id()
        source = next(item for item in state.request.images if item.image_id == base_id)
        guides = [
            item.role
            for item in (state.generator_input.images if state.generator_input else [])
            if item.producer != "user"
        ]
        condition_requirements: list[str] = requirement_lines(
            effective_requirements(state.task_analysis, state.reason_result)
        )
        condition_requirements.extend(solution_lines(state.reason_result, state.task_analysis))
        if state.task_analysis.allowed_changes:
            condition_requirements.append("Explicitly permitted changes: " + "; ".join(state.task_analysis.allowed_changes)
                                          + ". Do not fail preservation for these requested changes.")
        condition_requirements.extend(
            f"Check goal {item.provenance.get('goal_id', '')} against this supported evidence: {item.content[:500]}"
            for item in state.evidence_items
            if item.kind == "text"
        )
        if state.structure_condition:
            condition_requirements.append(
                f"Check the final image against the explicit {state.structure_condition.sketch_type} "
                "code-sketch structure requirement and "
                "reject copied guide lines, boxes, labels, or placeholder colors."
            )
            for value in state.structure_condition.spec.get("required_text_values", []):
                condition_requirements.append(
                    f"Verify that the exact visible string {value!r} is correct in the final image."
                )
            for goal_id, count in state.structure_condition.spec.get(
                "required_instance_counts", {}
            ).items():
                condition_requirements.append(
                    f"Verify exact instance count {count} for structured goal {goal_id}."
                )
        state.verification = self._invoke(
            state,
            "Verify",
            lambda: self.verify(
                source_image=source.data,
                edited_image=state.generator_output or b"",
                instruction=state.request.text_instruction,
                task_analysis=state.task_analysis,
                focus=list(state.task_signature.signature.verification_need.focus),
                constraint_set=state.constraint_set,
                target_bindings=state.target_bindings,
                used_guides=guides,
                condition_requirements=condition_requirements,
                attempt_index=attempt_index,
                references=[item for item in state.request.images if item.image_id != base_id],
                refine=refine,
            ),
        )

    def _verify_and_repair(self, state: EditState) -> None:
        if not self._should_verify(state) or not self._safe_verify(state):
            return
        failed = [check for check in state.verification.checks
                  if not check.passed and check.confidence >= self.config.get("repair_min_confidence", .70)]
        if not failed or not self.budget.max_repairs:
            return
        pe_calls = sum(isinstance(t, PrimitiveTrace) and t.stage == "primitive" for t in state.history)
        if pe_calls + 1 > self.budget.max_pe_calls or self.budget.max_generator_calls < 2:
            state.history.append(PrimitiveTrace("BoundedRepairPolicy", "workflow_policy", stage="workflow_control",
                output_summary="repair skipped", status="skipped", details={"reason": "insufficient repair budget"}))
            return
        feedback = [state.verification.summary]
        state.history.append(PrimitiveTrace("BoundedRepairPolicy", "workflow_policy", stage="workflow_control",
            input_summary=", ".join(state.verification.failure_codes), output_summary="revise final prompt once"))
        self._begin_pass(1)
        original = state.generator_input
        try:
            self._assemble(state, repair_additions=feedback)
        except Exception as exc:
            state.generator_input = original
            self._recovery(state, "PromptRepair", exc, "retain the generated image and original input")
            return
        self._generate(state, attempt_index=1)

    def _safe_verify(self, state: EditState, attempt_index: int = 0) -> bool:
        try:
            self._verify(state, attempt_index=attempt_index)
        except Exception as exc:
            state.verification = None
            self._recovery(state, "Verify", exc, "retain generated image; verification unavailable, no speculative repair")
            return False
        return True

    def _result(
        self, state: EditState, *, status: str, error: str
    ) -> WorkflowResult:
        primitive_latency = sum(
            float(item.latency)
            for item in state.history
            if isinstance(item, PrimitiveTrace) and item.stage == "primitive"
        )
        generator_traces = [
            item for item in state.history if isinstance(item, GeneratorTrace)
        ]
        return WorkflowResult(
            task_id=state.request.task_id,
            workflow=self.name,
            requested_workflow=self.name,
            generator=self.generator_node.name,
            final_prompt=(
                state.generator_input.prompt
                if state.generator_input
                else state.request.text_instruction
            ),
            final_image=state.generator_output or b"",
            generator_input=state.generator_input,
            target_bindings=state.target_bindings,
            constraint_set=state.constraint_set,
            evidence_items=list(state.evidence_items),
            verification=state.verification,
            hybrid_plan=state.hybrid_plan,
            structure_condition=state.structure_condition,
            trace=list(state.history),
            generator_traces=generator_traces,
            pe_cost=state.pe_cost,
            generator_cost=state.generator_cost,
            latency_record=LatencyRecord(
                workflow_pe_seconds=primitive_latency,
                generator_seconds=sum(float(item.latency) for item in generator_traces),
            ),
            repair_count=self._pass_index if self.name != "VerifyPE" else 0,
            status=status,
            error=error,
        )
