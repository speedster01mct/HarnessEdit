from __future__ import annotations

import tempfile
import unittest
import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from harnessedit.judging import OutcomeEvaluator
from harnessedit.backends.chat import ChatBackendSpec, ChatCompletionBackend
from harnessedit.testing import FakeVLMBackend
from harnessedit.profile import ProfileValidationError
from harnessedit.runtime.orchestrator import RunExecutionError
from harnessedit.workflows.factory import build_workflow
from harnessedit.workflows.base import WorkflowBudgetExceeded
from harnessedit.primitives.verify import Verify, verification_checklist
from harnessedit.schemas import AtomicGoal
from tests.helpers import build_runtime, request


class TrackingVLM(FakeVLMBackend):
    def __init__(self) -> None:
        super().__init__()
        self.verify_image_count = 0

    def think_json_messages(self, messages):
        system = str(messages[0].get("content") or "")
        if "Verify one image-edit execution" in system:
            content = messages[1]["content"]
            self.verify_image_count = sum(item.get("type") == "image_url" for item in content)
        return super().think_json_messages(messages)


class InvalidEvaluator(FakeVLMBackend):
    def think_json_messages(self, messages):
        system = str(messages[0].get("content") or "")
        if "Evaluate one image edit" in system:
            return {
                "edit_success": 2.0,
                "preservation": 0.9,
                "visual_quality": 0.9,
                "task_specific_scores": {},
                "evaluator_confidence": 1.0,
                "failure_tags": [],
                "failure_stage": None,
                "rationale": "invalid score",
            }
        return super().think_json_messages(messages)


class BudgetAndErrorTests(unittest.TestCase):
    def test_failed_chat_request_does_not_reuse_previous_token_usage(self) -> None:
        backend = ChatCompletionBackend(ChatBackendSpec("offline", "http://127.0.0.1:8011/v1", "fake"))
        backend.last_usage = {"prompt_tokens": 123}
        with patch("harnessedit.backends.chat.urlopen_with_retry", side_effect=TimeoutError("offline failure")):
            with self.assertRaises(TimeoutError):
                backend.think_json_messages([])
        self.assertEqual(backend.last_usage, {})

    def test_in_primitive_timeout_keeps_failed_step(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            task = request("primitive-timeout")
            profiled, buckets = runtime.analyze(task)
            workflow = build_workflow("ReasonedPE", runtime.skill_bank, mllm=runtime.mllm,
                                      generator_node=runtime.generator_node,
                                      config={"max_pe_calls": 4, "verify_policy": "never"})
            with patch.object(workflow, "reason", side_effect=WorkflowBudgetExceeded("primitive timed out")):
                result = workflow.run(task, profiled.task_profile, profiled.task_analysis,
                                      profiled.signature_result, buckets, run_dir=temp)
            self.assertEqual(result.status, "budget_exhausted")
            failed = next(item for item in result.trace
                          if getattr(item, "primitive", "") == "Reason")
            self.assertEqual(failed.status, "failed")
            self.assertGreater(failed.latency, 0)

    def test_failed_repair_is_counted_and_preserves_first_image(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = build_runtime(root, verify_pass=False, repairs=True)
            original = runtime.generator_node.backend.generate
            calls = []

            def generate(**kwargs):
                calls.append(kwargs)
                if len(calls) == 2:
                    raise RuntimeError("repair generator unavailable")
                return original(**kwargs)

            with patch.object(runtime.generator_node.backend, "generate", side_effect=generate):
                outcome = runtime.run(
                    request("repair-failure"), output_dir=str(root / "runs"),
                    workflow_name="ConstrainedPE",
                    evaluate_outcome=False,
                )
            self.assertEqual(outcome.workflow_result.status, "failed")
            self.assertEqual(outcome.workflow_result.repair_count, 1)
            self.assertEqual(outcome.workflow_result.generator_cost.edit_calls, 2)
            self.assertTrue(outcome.workflow_result.final_image)
            self.assertEqual(outcome.payload["generator"]["final_image_attempt"], 1)

    def test_optional_repair_requires_budget_for_whole_chain(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = build_runtime(root, verify_pass=False, repairs=True)
            task = request("repair-budget")
            profiled, buckets = runtime.analyze(task)
            workflow = build_workflow(
                "ConstrainedPE", runtime.skill_bank, mllm=runtime.mllm,
                generator_node=runtime.generator_node,
                config={"max_pe_calls": 3, "max_generator_calls": 2,
                        "max_repairs": 1, "verify_policy": "required"},
            )
            result = workflow.run(task, profiled.task_profile, profiled.task_analysis,
                                  profiled.signature_result, buckets, run_dir=str(root / "run"))
            self.assertEqual(result.status, "completed", result.error)
            self.assertEqual(result.repair_count, 0)
            self.assertEqual(result.generator_cost.edit_calls, 1)
            policy = next(item for item in result.trace
                          if getattr(item, "primitive", "") == "BoundedRepairPolicy")
            self.assertEqual(policy.status, "skipped")
            self.assertIn("budget", policy.details["reason"])

    def test_new_image_does_not_reuse_old_verification(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp), verify_pass=False)
            task = request("repair-verify-failure")
            profiled, buckets = runtime.analyze(task)
            workflow = build_workflow(
                "ConstrainedPE", runtime.skill_bank, mllm=runtime.mllm,
                generator_node=runtime.generator_node,
                config={"max_pe_calls": 8, "max_generator_calls": 2,
                        "max_repairs": 1, "verify_policy": "required"},
            )
            verify = workflow._verify

            def verify_once(state, attempt_index=0):
                if attempt_index:
                    raise RuntimeError("repair verification unavailable")
                return verify(state, attempt_index)

            with patch.object(workflow, "_verify", side_effect=verify_once):
                result = workflow.run(task, profiled.task_profile, profiled.task_analysis,
                                      profiled.signature_result, buckets, run_dir=temp)
            self.assertEqual(result.status, "completed")
            self.assertEqual(result.repair_count, 1)
            self.assertEqual(len(result.generator_traces), 2)
            self.assertIsNone(result.verification)
            self.assertEqual(sum(getattr(item, "primitive", "") == "Verify" for item in result.trace), 1)

    def test_transport_failures_are_counted_in_evaluator_cost(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            task = request()
            analysis = build_runtime(Path(temp)).analyze(task)[0].task_analysis
        evaluator = OutcomeEvaluator(FakeVLMBackend(), quality_weights={}, max_retries=1)
        with patch.object(evaluator.backend, "think_json_messages", side_effect=TimeoutError("offline failure")):
            result = evaluator.evaluate(task.images[0].data, task.text_instruction,
                                        task.images[0].data, analysis, [])
        self.assertFalse(result.outcome.valid)
        self.assertEqual(result.cost.vlm_calls, 2)

    def test_verify_binds_each_atomic_goal_and_preservation_item(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            task = request()
            analysis = build_runtime(Path(temp)).analyze(task)[0].task_analysis
        analysis = replace(analysis, atomic_goals=[
            AtomicGoal("g1", "modify", "left square", "turn red"),
            AtomicGoal("g2", "remove", "small label", "remove the visible label"),
        ])
        backend = TrackingVLM()
        report, _, cost = Verify(backend)(
            source_image=task.images[0].data, edited_image=task.images[0].data,
            instruction=task.text_instruction, focus=[], task_analysis=analysis,
        )
        ids = [item.check_id for item in report.checks]
        self.assertIn("goal:g1", ids)
        self.assertIn("goal:g2", ids)
        self.assertIn("preserve:1", ids)
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(report.score, 1)
        self.assertEqual(cost.vlm_calls, 1)
        self.assertEqual(backend.verify_image_count, 2)

    def test_verify_missing_duplicate_or_uncertain_checks_do_not_pass(self) -> None:
        for mode in ("missing", "duplicate", "uncertain", "no_evidence"):
            with self.subTest(mode=mode):
                backend = TrackingVLM()
                original = backend.think_json_messages

                def respond(messages):
                    payload = original(messages)
                    if mode == "missing":
                        payload["checks"] = payload["checks"][1:]
                    elif mode == "duplicate":
                        payload["checks"].append(dict(payload["checks"][0]))
                    elif mode == "uncertain":
                        payload["checks"][0]["confidence"] = 0.4
                    else:
                        payload["checks"][0]["rationale"] = ""
                    return payload

                backend.think_json_messages = respond
                image = request().images[0].data
                report, _, _ = Verify(backend)(source_image=image, edited_image=image, instruction="Recolor the square", focus=[])
                self.assertFalse(report.passed)
                self.assertFalse(report.checks[0].passed)
                self.assertLess(report.score, 1)

    def test_text_and_layout_requirements_get_distinct_atomic_check_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            analysis = build_runtime(Path(temp)).analyze(request())[0].task_analysis
        analysis = replace(analysis, requirements={"text_changes": [{
            "goal_id": "g1", "operation": "replace", "old_text": "OLD", "new_text": "NEW", "layout": "two lines",
        }]})
        checks = verification_checklist("Replace text", analysis, None, [], [])
        ids = [item["check_id"] for item in checks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertIn("text_changes:1:1", ids)
        self.assertIn("text_changes:1:2", ids)

    def test_runtime_evaluator_caps_declared_failure_and_uncertain_full_marks(self) -> None:
        evaluator = OutcomeEvaluator(TrackingVLM(), quality_weights={})
        base = {
            "edit_success": 1.0, "preservation": 1.0, "visual_quality": 1.0,
            "rationale": "The wrong object was edited.", "failure_tags": ["wrong_target"],
            "evaluator_confidence": 0.95,
        }
        outcome = evaluator._parse(base)
        self.assertEqual(outcome.edit_success, 0.4)
        self.assertEqual(outcome.preservation, 1.0)
        self.assertIn("Score ceilings", outcome.rationale)
        uncertain = evaluator._parse({**base, "failure_tags": [], "evaluator_confidence": 0.4})
        self.assertEqual(uncertain.overall_quality, 0.8)

    def test_analysis_failure_saves_diagnostic_without_inventing_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = build_runtime(root)
            task = request("invalid-analysis")
            with patch.object(
                runtime,
                "analyze",
                side_effect=ProfileValidationError("invalid operation_group"),
            ):
                with self.assertRaises(RunExecutionError):
                    runtime.run(task, output_dir=str(root / "runs"))
            folder = root / "runs" / task.task_id
            failure = json.loads((folder / "failure.json").read_text())
            self.assertEqual(failure["failure_stage"], "task_analysis")
            self.assertIsNone(failure["selected_workflow"])
            self.assertFalse((folder / "result.json").exists())
            self.assertFalse((folder / "memory").exists())

    def test_post_decision_failure_preserves_actual_selection(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = build_runtime(root)
            task = request("failed-workflow-setup")
            with patch.object(
                runtime, "execute_analyzed", side_effect=RuntimeError("setup failed")
            ):
                with self.assertRaises(RunExecutionError):
                    runtime.run(
                        task, output_dir=str(root / "runs"), workflow_name="ReasonedPE"
                    )
            failure = json.loads(
                (root / "runs" / task.task_id / "failure.json").read_text()
            )
            self.assertEqual(failure["selected_workflow"], "ReasonedPE")
            self.assertEqual(failure["failure_stage"], "workflow_execution")

    def test_evaluator_normalizes_output_failure_stage(self) -> None:
        evaluator = OutcomeEvaluator(
            FakeVLMBackend(),
            quality_weights={"edit_success": 0.45, "preservation": 0.35, "visual_quality": 0.20},
        )
        outcome = evaluator._parse(
            {
                "edit_success": 0.0,
                "preservation": 0.0,
                "visual_quality": 0.0,
                "task_specific_scores": {},
                "evaluator_confidence": 1.0,
                "failure_tags": ["no_final_image"],
                "failure_stage": "output",
                "rationale": "The generator returned an unusable output.",
            }
        )
        self.assertEqual(outcome.failure_stage, "generator_execution")

    def test_budget_stops_before_over_budget_primitive_call(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = build_runtime(root)
            task = request()
            profiled, buckets = runtime.analyze(task)
            config = runtime.workflows.get("GroundedPE").config.to_dict()
            config["max_pe_calls"] = 1
            workflow = build_workflow(
                "GroundedPE",
                runtime.skill_bank,
                mllm=runtime.mllm,
                generator_node=runtime.generator_node,
                config=config,
            )
            result = workflow.run(
                task,
                profiled.task_profile,
                profiled.task_analysis,
                profiled.signature_result,
                buckets,
                run_dir=str(root / "runs" / task.task_id),
            )
            sequence = [
                item.primitive
                for item in result.trace
                if getattr(item, "stage", "") == "primitive"
            ]
            self.assertEqual(result.status, "budget_exhausted")
            self.assertEqual(sequence, ["GroundTarget"])
            self.assertEqual(result.generator_cost.edit_calls, 0)

    def test_verify_receives_edit_base_and_final_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp), repairs=True)
            tracking = TrackingVLM()
            runtime.mllm = tracking
            runtime.run(
                request("verify-images"),
                output_dir=str(Path(temp) / "runs"),
                workflow_name="ConstrainedPE",
            )
            self.assertEqual(tracking.verify_image_count, 2)

    def test_invalid_evaluator_is_system_error_and_not_valid_memory(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            runtime.evaluator = OutcomeEvaluator(
                InvalidEvaluator(),
                quality_weights={"edit_success": 0.45, "preservation": 0.35, "visual_quality": 0.20},
                max_retries=1,
            )
            result = runtime.run(
                request("invalid-evaluator"),
                output_dir=str(Path(temp) / "runs"),
                workflow_name="DirectPE",
            )
            self.assertFalse(result.evaluation.outcome.valid)
            self.assertFalse(result.payload["outcome"]["valid"])

    def test_compiled_hybrid_does_not_call_a_model_planner(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            runtime.mllm = FakeVLMBackend()
            result = runtime.run(
                replace(request("compiled-hybrid"), text_instruction="Among identical objects, edit the second one after being roasted by fire."),
                output_dir=str(Path(temp) / "runs"),
                workflow_name="HybridPE",
            )
            self.assertEqual(len([p for p in result.workflow_result.hybrid_plan.selected_primitives
                                  if p not in {"AssembleInput", "Verify"}]), 2)
            self.assertEqual(result.workflow_result.workflow, "HybridPE")
