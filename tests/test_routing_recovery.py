from __future__ import annotations

import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import harnessedit.experiments.engine.execution as execution
from harnessedit.common.samples import BenchmarkSample
from harnessedit.common.concurrency import parallel_samples
from harnessedit.registries import WORKFLOW_NAMES
from harnessedit.common.paths import atomic_json, read_json
from harnessedit.training.planning import warmup_shortlist
from harnessedit.profile import TaskProfiler
from harnessedit.profile.calibration import calibrate_needs
from harnessedit.router.candidate_policy import relevant
from harnessedit.router.prior import PriorEstimate
from harnessedit.schemas import (
    InformationGap,
    Need,
    ReasoningRequirement,
    SIGNATURE_AXES,
    SignatureResult,
)
from harnessedit.testing import FakeVLMBackend
from harnessedit.workflows.factory import build_workflow
from tests.helpers import ROOT, build_runtime, request


def low(signature):
    return SignatureResult(replace(signature.signature, **{
        axis: replace(getattr(signature.signature, axis), level="low") for axis in SIGNATURE_AXES}))


class BrokenVLM:
    name = "broken-offline-fixture"
    last_usage = {}

    def think_json_messages(self, messages):
        raise ValueError("invalid model response fixture")


class RoutingRecoveryTests(unittest.TestCase):
    def test_invalid_analyzer_recovers_original_request_without_inventing_facts(self):
        task = replace(request("recover-analysis"), text_instruction="Draw the top view of the object.")
        result = TaskProfiler(BrokenVLM(), max_retries=1).profile(task)
        self.assertEqual(result.trace.status, "recovered")
        self.assertEqual(result.routing_cost.vlm_calls, 2)
        self.assertEqual(result.task_analysis.atomic_goals[0].desired_change, task.text_instruction)
        self.assertEqual(result.task_analysis.reasoning_kinds, {"view_transform"})
        self.assertFalse(result.task_analysis.unresolved_gaps)

    def test_all_framework_model_failures_keep_one_generator_call_and_a_real_route(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            runtime = build_runtime(root)
            runtime.profiler = TaskProfiler(BrokenVLM(), max_retries=0)
            runtime.mllm = BrokenVLM()
            result = runtime.run(replace(request("all-aux-failed"), text_instruction="Draw the top view."),
                                 output_dir=str(root / "runs"), evaluate_outcome=False)
            self.assertEqual(result.workflow_result.status, "completed")
            self.assertEqual(result.route_decision.selected_workflow, "ReasonedPE")
            self.assertTrue(result.workflow_result.final_image)
            self.assertEqual(len(result.workflow_result.generator_traces), 1)
            self.assertTrue(any(getattr(t, "primitive", "") == "WorkflowRecovery" for t in result.workflow_result.trace))

    def test_specialist_external_premise_enters_evidence_candidates_and_warmup(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = build_runtime(Path(temporary))
            task = request()
            base, buckets = runtime.analyze(task)
            clean = replace(base.task_analysis, unresolved_gaps=[], risk_notes=[], preserve_mentions=[],
                            explicit_constraints=[], requirements={}, reasoning_requirements=[])
            task = replace(task, text_instruction="Show the chemical reaction after adding sodium to water.")
            analysis, signature = calibrate_needs(task, base.task_profile, clean, low(base.signature_result))
            self.assertTrue(analysis.unresolved_gaps)
            self.assertGreaterEqual(signature.signature.external_evidence_need.value, 2)
            route = runtime.router.select(task, base.task_profile, analysis, signature, buckets,
                                          allow_exploration=False)
            self.assertNotIn("EvidencePE", route.filtered_candidates)
            self.assertIn("EvidencePE", warmup_shortlist(route))

    def test_inference_alone_does_not_make_skill_relevant(self):
        with tempfile.TemporaryDirectory() as temporary:
            base, _ = build_runtime(Path(temporary)).analyze(request())
        analysis = replace(base.task_analysis, reasoning_requirements=[ReasoningRequirement(
            "g1", "state_prediction", "infer future state", "explicit request", [])])
        self.assertFalse(relevant("SkillGuidedPE", low(base.signature_result), analysis))

    def test_internal_gap_is_not_converted_into_an_internet_question(self):
        with tempfile.TemporaryDirectory() as temporary:
            base, _ = build_runtime(Path(temporary)).analyze(request())
        analysis = replace(base.task_analysis, unresolved_gaps=[InformationGap("rule_solution", "solve the visible maze")])
        signature = SignatureResult(replace(low(base.signature_result).signature,
            external_evidence_need=Need("high", "rule not solved", .7)))
        analysis, signature = calibrate_needs(request(), base.task_profile, analysis, signature)
        self.assertFalse(analysis.unresolved_gaps)
        self.assertLess(signature.signature.external_evidence_need.value, 2)

    def test_preserved_shadow_does_not_raise_reason_and_skill(self):
        with tempfile.TemporaryDirectory() as temporary:
            base, _ = build_runtime(Path(temporary)).analyze(request())
        task = replace(request(), text_instruction="Recolor the square red; preserve the shadow and background.")
        analysis = replace(base.task_analysis, reasoning_requirements=[], risk_notes=["preserve shadow"],
                           requirements={}, ambiguities=[], preserve_mentions=[])
        _, signature = calibrate_needs(task, base.task_profile, analysis, low(base.signature_result))
        self.assertLess(signature.signature.reasoning_need.value, 2)
        self.assertLess(signature.signature.domain_guidance_need.value, 2)

    def test_locality_need_uses_grounding_without_a_region_backend(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = build_runtime(Path(temporary))
            task = request()
            base, buckets = runtime.analyze(task)
            signature = SignatureResult(replace(low(base.signature_result).signature,
                region_control_need=Need("medium", "small adjacent target needs isolation", .9)))
            analysis = replace(base.task_analysis, risk_notes=["small adjacent target needs isolation"])
            route = runtime.router.select(task, base.task_profile, analysis, signature, buckets,
                                          allow_exploration=False)
            grounded = next(item for item in route.estimates if item.workflow == "GroundedPE")
            self.assertIn("GroundTarget", grounded.plan["primitives"])
            self.assertTrue(grounded.relevant)
            self.assertGreater(grounded.prior_breakdown["prior_quality_gain"], 0)
            self.assertNotIn("RegionPE", runtime.workflows.names())

    def test_optional_verify_failure_does_not_discard_a_valid_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = build_runtime(Path(temporary))
            from harnessedit.primitives.verify import Verify
            with patch.object(Verify, "__call__", side_effect=ValueError("malformed Verify response")):
                result = runtime.run(request("verify-unavailable"), workflow_name="ConstrainedPE",
                    output_dir=temporary + "/runs", evaluate_outcome=False)
            self.assertEqual(result.workflow_result.status, "completed")
            self.assertTrue(result.workflow_result.final_image)
            self.assertIsNone(result.workflow_result.verification)
            self.assertEqual(len(result.workflow_result.generator_traces), 1)


    def test_response_shape_recovery_preserves_valid_goals_and_needs(self):
        class MessyVLM(FakeVLMBackend):
            def think_json_messages(self, messages):
                raw = super().think_json_messages(messages)
                raw["task_profile"].update(task_family="unrecognized", operation_group="remove", confidence="90")
                raw["task_analysis"]["explicit_constraints"] = "keep the background"
                raw["task_signature"]["reasoning_need"] = "moderate"
                return {"result": raw}
        result = TaskProfiler(MessyVLM(), max_retries=0).profile(request())
        self.assertEqual(result.trace.status, "completed")
        self.assertEqual(result.task_profile.task_family, "open_set")
        self.assertLessEqual(result.task_profile.confidence["task_family"], .25)
        self.assertEqual(result.task_analysis.atomic_goals[0].target, "left blue square")
        self.assertIn("keep the background", result.task_analysis.explicit_constraints)
        self.assertEqual(result.signature_result.signature.reasoning_need.level, "low")
        self.assertEqual(result.trace.details["signature_calibration"]["reasoning_need"]["from"], "medium")

    def test_failed_execution_and_resume_keep_the_decision(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.png"
            source.write_bytes(request().images[0].data)
            sample = BenchmarkSample("saved-selection", "source", "Draw top view", (source,), {"category": "fixture"})
            def fail(*args, **kwargs):
                folder = Path(kwargs["output_dir"]) / sample.sample_id
                folder.mkdir(parents=True)
                atomic_json(folder / "failure.json", {"selected_workflow": "ReasonedPE",
                    "failure_stage": "workflow_execution", "error": "fixture error after decision"})
                raise ValueError("fixture error after decision")
            runtime = SimpleNamespace(run=unittest.mock.Mock(side_effect=fail))
            options = dict(experiment=root / "experiment", seed=0, order=0, mode="warm-frozen",
                           workflow="", config=None, judge=SimpleNamespace(benchmark="krisbench"),
                           context_id="offline", weights={}, runtime=runtime)
            for _ in range(2):
                row = execution.evaluate_sample(sample, **options)
                self.assertEqual(row["selected_workflow"], "ReasonedPE")
                self.assertEqual(row["failure_stage"], "workflow_execution")
                self.assertEqual(row["status"], "failed")
            self.assertEqual(runtime.run.call_count, 1)


    def test_optional_repair_preparation_failure_restores_the_existing_image_context(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = build_runtime(Path(temporary), verify_pass=False)
            task = request()
            base, buckets = runtime.analyze(task)
            workflow = build_workflow("ConstrainedPE", runtime.skill_bank, mllm=runtime.mllm,
                generator_node=runtime.generator_node, config={"max_pe_calls": 8,
                    "max_generator_calls": 2, "max_repairs": 1, "verify_policy": "required"})
            original = {}
            def fail(state, **kwargs):
                original["constraints"] = state.constraint_set
                original["input"] = state.generator_input
                raise ValueError("optional repair preparation unavailable")
            original_assemble = workflow._assemble
            def assemble(state, **kwargs):
                if kwargs.get("repair_additions"):
                    return fail(state, **kwargs)
                return original_assemble(state, **kwargs)
            with patch.object(workflow, "_assemble", side_effect=assemble):
                result = workflow.run(task, base.task_profile, base.task_analysis,
                                      base.signature_result, buckets, run_dir=temporary)
            self.assertEqual(result.status, "completed")
            self.assertEqual(len(result.generator_traces), 1)
            self.assertIs(result.constraint_set, original["constraints"])
            self.assertIs(result.generator_input, original["input"])
            self.assertIsNotNone(result.verification)


if __name__ == "__main__":
    unittest.main()
