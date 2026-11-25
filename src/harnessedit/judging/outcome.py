from __future__ import annotations

from harnessedit.common.usage import usage as _usage

import time
from dataclasses import dataclass
from typing import Any

from harnessedit.backends.image_payloads import image_data_url
from harnessedit.schemas import (
    ConstraintSet,
    EvaluationTrace,
    OutcomeEvaluation,
    PECost,
    TaskAnalysis,
)
from harnessedit.requirements import requirement_lines
from harnessedit.judging.rubric import STRICT_RUBRIC, calibrate_scores


FAILURE_STAGES = {
    "intent_understanding",
    "grounding",
    "boundary_specification",
    "reasoning",
    "evidence_acquisition",
    "evidence_binding",
    "planning",
    "control_construction",
    "structure_construction",
    "input_assembly",
    "generator_execution",
    "verification",
    "unknown",
}

FAILURE_STAGE_ALIASES = {
    "output": "generator_execution",
    "generator": "generator_execution",
    "generation": "generator_execution",
    "input": "input_assembly",
}


@dataclass(frozen=True)
class EvaluationResult:
    outcome: OutcomeEvaluation
    trace: EvaluationTrace
    cost: PECost
    system_error: dict[str, str] | None = None


class OutcomeEvaluator:
    def __init__(
        self,
        backend: Any,
        *,
        quality_weights: dict[str, float],
        max_retries: int = 1,
    ) -> None:
        self.backend = backend
        self.weights = {
            "edit_success": float(quality_weights.get("edit_success", 0.50)),
            "preservation": float(quality_weights.get("preservation", 0.30)),
            "visual_quality": float(quality_weights.get("visual_quality", 0.20)),
        }
        if sum(max(0.0, value) for value in self.weights.values()) <= 0.0:
            raise ValueError("OutcomeEvaluator requires positive quality weights")
        self.max_retries = max(0, int(max_retries))

    def evaluate(
        self,
        source_image: bytes,
        instruction: str,
        edited_image: bytes,
        task_analysis: TaskAnalysis,
        verification_focus: list[str],
        constraint_set: ConstraintSet | None = None,
    ) -> EvaluationResult:
        start = time.perf_counter()
        last_error = "invalid evaluator output"
        total_cost = PECost()
        total_usage: dict[str, int] = {}
        for attempt in range(self.max_retries + 1):
            # Transport/schema failures still consumed an evaluator call.
            total_cost = total_cost + PECost(vlm_calls=1)
            try:
                payload = self.backend.think_json_messages(self._messages(
                    source_image,
                    instruction,
                    edited_image,
                    task_analysis,
                    verification_focus,
                    constraint_set,
                    validation_error=last_error if attempt else "",
                ))
                usage = _usage(self.backend)
                for key, value in usage.items():
                    total_usage[key] = total_usage.get(key, 0) + value
                total_cost = total_cost + PECost(
                    input_tokens=usage.get("prompt_tokens", usage.get("input_tokens", 0)),
                    output_tokens=usage.get("completion_tokens", usage.get("output_tokens", 0)),
                )
                outcome = self._parse(payload)
                latency = time.perf_counter() - start
                return EvaluationResult(
                    outcome,
                    EvaluationTrace(
                        backend=str(getattr(self.backend, "name", "unknown_vlm")),
                        input_summary=instruction[:160],
                        output_summary=(
                            f"edit={outcome.edit_success:.3f}, preserve={outcome.preservation:.3f}, "
                            f"visual={outcome.visual_quality:.3f}"
                        ),
                        token_usage=total_usage,
                        latency=latency,
                    ),
                    total_cost,
                )
            except Exception as exc:
                last_error = str(exc)
                if attempt < self.max_retries:
                    continue
        latency = time.perf_counter() - start
        invalid = OutcomeEvaluation(
            0.0, 0.0, 0.0, 0.0,
            ["evaluation_invalid"], "unknown", last_error, False, {}, 0.0,
        )
        return EvaluationResult(
            invalid,
            EvaluationTrace(
                backend=str(getattr(self.backend, "name", "unknown_vlm")),
                input_summary=instruction[:160],
                output_summary="invalid evaluator output",
                token_usage=total_usage,
                latency=latency,
                status="failed",
                error=last_error,
            ),
            total_cost,
            {"stage": "outcome_evaluation", "message": last_error},
        )

    def _parse(self, payload: Any) -> OutcomeEvaluation:
        if not isinstance(payload, dict):
            raise ValueError("OutcomeEvaluator response must be a JSON object")
        scores = {}
        for key in self.weights:
            value = payload.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"OutcomeEvaluator.{key} must be numeric")
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"OutcomeEvaluator.{key} must be in [0,1]")
            scores[key] = float(value)
        tags = payload.get("failure_tags") or []
        if not isinstance(tags, list):
            raise ValueError("OutcomeEvaluator.failure_tags must be a list")
        stage = payload.get("failure_stage")
        if isinstance(stage, str):
            stage = FAILURE_STAGE_ALIASES.get(stage.strip().casefold(), stage.strip())
        if stage is not None and stage not in FAILURE_STAGES:
            raise ValueError(f"invalid failure_stage: {stage}")
        rationale = str(payload.get("rationale") or "").strip()
        if not rationale:
            raise ValueError("OutcomeEvaluator.rationale must not be empty")
        task_specific = payload.get("task_specific_scores", {})
        if not isinstance(task_specific, dict):
            raise ValueError("OutcomeEvaluator.task_specific_scores must be an object")
        parsed_specific: dict[str, float] = {}
        for key, value in task_specific.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"OutcomeEvaluator.task_specific_scores.{key} must be numeric")
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"OutcomeEvaluator.task_specific_scores.{key} must be in [0,1]")
            parsed_specific[str(key)] = float(value)
        confidence = payload.get("evaluator_confidence")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
            raise ValueError("OutcomeEvaluator.evaluator_confidence must be numeric")
        if not 0.0 <= float(confidence) <= 1.0:
            raise ValueError("OutcomeEvaluator.evaluator_confidence must be in [0,1]")
        axes = {"edit_success": "instruction_following", "preservation": "visual_consistency", "visual_quality": "visual_quality"}
        calibrated, adjustments = calibrate_scores(
            {axis: scores[key] for key, axis in axes.items()},
            failure_types=[str(item) for item in tags], confidence=float(confidence), maximum=1.0,
        )
        scores = {key: calibrated[axis] for key, axis in axes.items()}
        if adjustments:
            rationale += " Score ceilings: " + "; ".join(
                f"{item['dimension']} {item['reported']:g}->{item['score']:g} ({item['reason']})"
                for item in adjustments
            )
        denominator = sum(max(0.0, value) for value in self.weights.values())
        overall = sum(max(0.0, self.weights[key]) * scores[key] for key in scores) / denominator
        return OutcomeEvaluation(
            scores["edit_success"],
            scores["preservation"],
            scores["visual_quality"],
            overall,
            [str(item) for item in tags],
            stage,
            rationale,
            True,
            parsed_specific,
            float(confidence),
        )

    def _messages(
        self,
        source_image: bytes,
        instruction: str,
        edited_image: bytes,
        task_analysis: TaskAnalysis,
        verification_focus: list[str],
        constraint_set: ConstraintSet | None,
        *,
        validation_error: str,
    ) -> list[dict[str, Any]]:
        retry = f" Previous output was invalid: {validation_error}." if validation_error else ""
        system = (
            "Evaluate one image edit with a consistent three-part rubric. Image 1 is SOURCE and Image 2 is EDITED. "
            "edit_success checks the requested change; preservation checks identity, structure, layout, background, "
            "and every non-target area for unintended change; visual_quality checks naturalness, coherence, and artifacts. "
            "Return only JSON with edit_success, preservation, visual_quality in [0,1], "
            "task_specific_scores, evaluator_confidence in [0,1], failure_tags, failure_stage "
            f"(exactly one of {sorted(FAILURE_STAGES)!r}, or null), and a non-empty rationale. "
            "Task-specific scores may include count, text_accuracy, "
            "target_identity, typography, spatial_relation, material, style, scene_logic, or guide_leakage "
            "when requested by the focus. Do not output an overall score. "
            "Use the strict anchors below, scaled by /5 into [0,1]: 5=1.0, 4=0.8, 3=0.6, 2=0.4, 1=0.2; "
            "0 is allowed for complete failure. Intermediate scores are allowed, not automatic near-perfect scores. "
            "Explain observed evidence and deductions for all three dimensions in rationale.\n" + STRICT_RUBRIC + retry
        )
        prompt = (
            f"Instruction: {instruction}\nTask Analysis: {task_analysis.to_dict()!r}\n"
            f"Verification Focus: {verification_focus!r}\n"
            f"ConstraintSet: {constraint_set.to_dict() if constraint_set else None!r}"
            f"\nExplicit strings/counts/relations: {requirement_lines(task_analysis.requirements)!r}. "
            "Assess each requested change independently; aesthetics cannot compensate for wrong target, text or count."
        )
        return [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image_data_url(source_image)}},
                    {"type": "image_url", "image_url": {"url": image_data_url(edited_image)}},
                    {"type": "text", "text": prompt},
                ],
            },
        ]


