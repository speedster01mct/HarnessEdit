from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from harnessedit.judging.rubric import calibrate_scores
from harnessedit.training.planning import WarmupPlan, warmup_shortlist
from harnessedit.primitives.reason import Reason
from harnessedit.primitives.sketch.validate import validate_semantics
from harnessedit.requirements import compatible_preservation, effective_requirements, solution_lines
from harnessedit.profile.calibration import calibrate_needs
from harnessedit.router.workflow_plan import fixed_plan
from harnessedit.schemas import (
    AtomicGoal,
    ImageRoleBinding,
    GoalResult,
    Need,
    ReasoningRequirement,
    ReasonResult,
    EditState,
    SIGNATURE_AXES,
    SignatureResult,
    TaskSignature,
    VerificationNeed,
)
from tests.helpers import build_runtime, request


def low_signature():
    values = {
        axis: Need("low", "ordinary instruction sufficient", 1.0)
        for axis in SIGNATURE_AXES[:-1]
    }
    return SignatureResult(
        TaskSignature(
            **values,
            verification_need=VerificationNeed(
                "low", "generic checks", 1.0, ["visual_quality"]
            ),
        )
    )


class TaskAlignedRoutingTests(unittest.TestCase):
    def test_short_inference_requests_raise_reasoning_without_benchmark_metadata(self):
        cases = [("Draw what it will look like ten years later.", "state_prediction"),
                 ("Draw the top view.", "view_transform"),
                 ("Draw what it will look like after being roasted by fire.", "causal_effect"),
                 ("Assemble these components into an object.", "part_assembly"),
                 ("Stack these blocks in order from bottom to top.", "relation_arrangement"),
                 ("Draw the shortest path from node 1 to node 4.", "rule_solution")]
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            base, _ = runtime.analyze(request())
            for text, kind in cases:
                with self.subTest(kind=kind):
                    analysis, signature = calibrate_needs(replace(request(), text_instruction=text),
                        base.task_profile, base.task_analysis, low_signature())
                    self.assertIn(kind, analysis.reasoning_kinds)
                    self.assertGreaterEqual(signature.signature.reasoning_need.value, 2)
                    self.assertFalse(analysis.unresolved_gaps)

    def test_quoted_puzzle_words_are_not_an_inference_request(self):
        with tempfile.TemporaryDirectory() as temp:
            base, _ = build_runtime(Path(temp)).analyze(request())
        analysis, _ = calibrate_needs(replace(request(), text_instruction="Write 'correct answer' on the sign."),
                                     base.task_profile, base.task_analysis, low_signature())
        self.assertEqual(analysis.reasoning_requirements, [])

    def test_warmup_has_real_baseline_and_relevant_challengers(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            task = request()
            profiled, buckets = runtime.analyze(task)
            route = runtime.router.select(task, profiled.task_profile, profiled.task_analysis,
                                          profiled.signature_result, buckets, allow_exploration=False)
            selected = warmup_shortlist(route)
            self.assertEqual(selected[0], "DirectPE")
            self.assertEqual(len(set(selected)), len(selected))
            self.assertLessEqual(len(selected), 3)
            low_route = runtime.router.select(task, profiled.task_profile, profiled.task_analysis,
                                              low_signature(), buckets, allow_exploration=False)
            self.assertEqual(warmup_shortlist(low_route), ["DirectPE"])

    def test_no_cost_ties_do_not_create_meaningless_pe_choices(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            base, buckets = runtime.analyze(request())
            runtime.router.routing["utility"]["cost_weights"] = {}
            runtime.router.prior.redundancy_weight = 0
            decision = runtime.router.select(request(), base.task_profile, base.task_analysis,
                                             low_signature(), buckets, allow_exploration=False)
            self.assertEqual(decision.selected_workflow, "DirectPE")

    def test_reason_covers_inference_goal_and_retains_all_effects(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            task = request()
            base, buckets = runtime.analyze(task)
            analysis = replace(base.task_analysis, reasoning_requirements=[
                ReasoningRequirement("g1", "rule_solution", "solve", "input", [])])
            state = EditState(task, base.task_profile, analysis, base.signature_result, buckets, temp)
            class Backend:
                name = "offline-solver"
                def think_json_messages(self, messages):
                    return {"goal_results": [{"goal_id": "g1", "status": "solved", "conclusion": "Use path 1,2,4",
                            "required_changes": ["Draw this route in red"]}],
                            "necessary_effects": [f"effect {i}" for i in range(6)], "assumptions": [], "rejected_speculation": []}
            value, trace, _ = Reason(Backend())(state)
            self.assertEqual(value.goal_results[0].conclusion, "Use path 1,2,4")
            self.assertEqual(len(value.necessary_effects), 6)
            self.assertEqual(trace.status, "completed")
            class Incomplete(Backend):
                def think_json_messages(self, messages):
                    value = super().think_json_messages(messages)
                    value["goal_results"] = []
                    return value
            value, trace, _ = Reason(Incomplete())(state)
            self.assertEqual(value.goal_results[0].status, "unresolved")
            self.assertEqual(trace.status, "rejected")
            class Unresolved(Backend):
                def think_json_messages(self, messages):
                    return {"goal_results": [{"goal_id": "g1", "status": "unresolved", "conclusion": "Cannot read the route"}],
                            "necessary_effects": [], "assumptions": [], "rejected_speculation": []}
            _, trace, _ = Reason(Unresolved())(state)
            self.assertEqual(trace.status, "unresolved")

    def test_user_requirements_override_derived_answers_and_unresolved_cannot_execute(self):
        with tempfile.TemporaryDirectory() as temp:
            base, _ = build_runtime(Path(temp)).analyze(request())
        original = {"counts": [{"goal_id": "g1", "value": 2, "scope": "final", "target": "blocks"}]}
        derived = {"counts": [{"goal_id": "g1", "value": 3, "scope": "final", "target": "blocks"}]}
        analysis = replace(base.task_analysis, requirements=original)
        reason = ReasonResult([], goal_results=[GoalResult("g1", "solved", "three blocks", requirements=derived)])
        self.assertEqual(effective_requirements(analysis, reason)["counts"][0]["value"], 2)
        self.assertEqual(solution_lines(reason, analysis), [])
        with self.assertRaises(ValueError):
            GoalResult.from_dict({"goal_id": "g1", "status": "unresolved", "conclusion": "unknown",
                                  "required_changes": ["write 42"]})

    def test_viewpoint_changes_are_allowed_without_enabling_unrelated_structure(self):
        from harnessedit.router.candidate_policy import automatic_reason
        with tempfile.TemporaryDirectory() as temp:
            base, _ = build_runtime(Path(temp)).analyze(request())
        analysis, signature = calibrate_needs(replace(request(), text_instruction="Draw the top view."),
                                              base.task_profile, base.task_analysis, low_signature())
        self.assertIn("viewpoint", analysis.allowed_changes)
        self.assertEqual(compatible_preservation(analysis, ["Keep camera unchanged", "Keep the blue color"]), ["Keep the blue color"])
        self.assertTrue(automatic_reason("StructurePE", analysis, signature))
        self.assertFalse(automatic_reason("ReasonedPE", analysis, signature))

    def test_structure_checks_drawn_instances_and_relation_direction(self):
        records = [{"id": "g1", "name": "red", "count": 1}, {"id": "g2", "name": "blue", "count": 1}]
        svg = '<svg><rect data-record="g1" x="1" y="1" width="5" height="5"/><rect data-record="g2" x="20" y="1" width="5" height="5"/></svg>'
        requirements = {"counts": [{"goal_id": "g1", "target": "red", "value": 1}],
                        "relations": [{"target": "red", "reference": "blue", "relation": "left of"}]}
        checks = validate_semantics(svg, "svg", records, requirements)
        self.assertEqual((checks["checked_counts"], checks["checked_relations"]), (1, 1))
        with self.assertRaisesRegex(ValueError, "violates"):
            validate_semantics(svg, "svg", records, {"relations": [{"target": "red", "reference": "blue", "relation": "right of"}]})
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            validate_semantics(svg.replace('data-record="g1"', ''), "svg", records, requirements)

    def test_structure_path_checks_real_waypoints_not_just_render_success(self):
        records = [{"id": "route", "kind": "path", "name": "route", "count": 1,
                    "path_points": [[1, 1], [5, 1], [5, 8]]}]
        svg = '<svg><polyline data-record="route" points="1,1 5,1 5,8"/></svg>'
        self.assertEqual(validate_semantics(svg, "svg", records, {})["checked_paths"], 1)
        with self.assertRaisesRegex(ValueError, "waypoints/endpoints"):
            validate_semantics(svg.replace("5,8", "8,5"), "svg", records, {})

    def test_factual_question_creates_gap_without_reading_reference_answers(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            base, _ = runtime.analyze(request())
        task = replace(
            request(),
            text_instruction="Add a placard showing the host city of ICLR 2025. Keep the woman unchanged.",
        )
        analysis = replace(
            base.task_analysis,
            atomic_goals=[AtomicGoal("g1", "add", "placard", "show the host city")],
        )
        analysis, signature = calibrate_needs(
            task, base.task_profile, analysis, low_signature()
        )
        self.assertEqual(signature.signature.external_evidence_need.level, "high")
        self.assertEqual(analysis.unresolved_gaps[0].modality, "text")
        self.assertNotIn("SINGAPORE", analysis.unresolved_gaps[0].description)

    def test_new_named_entity_requires_reference_but_supplied_reference_closes_it(self):
        with tempfile.TemporaryDirectory() as temp:
            base, _ = build_runtime(Path(temp)).analyze(request())
        text = "Replace the car with a Xiaomi YU7. Keep the road unchanged."
        task = replace(request(), text_instruction=text)
        analysis, signature = calibrate_needs(
            task, base.task_profile, base.task_analysis, low_signature()
        )
        self.assertEqual(signature.signature.external_evidence_need.level, "high")
        self.assertEqual(analysis.unresolved_gaps[0].modality, "image")
        supplied = replace(request(image_count=2), text_instruction=text)
        analysis = replace(
            base.task_analysis,
            image_roles=[
                *base.task_analysis.image_roles,
                ImageRoleBinding(
                    "img_1", "appearance_reference", "Xiaomi YU7 reference", 1.0
                ),
            ],
        )
        analysis, signature = calibrate_needs(
            supplied, base.task_profile, analysis, low_signature()
        )
        self.assertFalse(analysis.unresolved_gaps)
        self.assertEqual(signature.signature.external_evidence_need.level, "low")

    def test_physical_preservation_and_structure_risks_do_not_raise_every_axis(self):
        with tempfile.TemporaryDirectory() as temp:
            base, _ = build_runtime(Path(temp)).analyze(request())
        task = replace(
            request(),
            text_instruction="Remove the vase, reconstruct the hidden wall and preserve consistent shadows.",
        )
        analysis = replace(
            base.task_analysis,
            atomic_goals=[AtomicGoal("g1", "remove", "vase", "remove it")],
            preserve_mentions=["wall color", "table geometry", "frame"],
        )
        _, signature = calibrate_needs(
            task, base.task_profile, analysis, low_signature()
        )
        self.assertEqual(signature.signature.reasoning_need.level, "medium")
        self.assertEqual(signature.signature.constraint_need.level, "low")
        self.assertEqual(signature.signature.domain_guidance_need.level, "medium")
        self.assertEqual(signature.signature.external_evidence_need.level, "low")
        self.assertEqual(signature.signature.structure_control_need.level, "low")
        layout = replace(
            request(), text_instruction="Add two objects equally spaced in a row."
        )
        structured = replace(
            base.task_analysis,
            requirements={
                "text_changes": [],
                "relations": [],
                "counts": [
                    {"goal_id": "g1", "value": 2, "scope": "add", "target": "objects"}
                ],
            },
        )
        _, signature = calibrate_needs(
            layout, base.task_profile, structured, low_signature()
        )
        self.assertEqual(signature.signature.structure_control_need.level, "high")

    def test_literal_text_is_not_a_named_entity_search(self):
        with tempfile.TemporaryDirectory() as temp:
            base, _ = build_runtime(Path(temp)).analyze(request())
        task = replace(
            request(),
            text_instruction="Add the text 'HELLO WORLD'. Keep the background unchanged.",
        )
        analysis, signature = calibrate_needs(
            task,
            base.task_profile,
            replace(
                base.task_analysis,
                requirements={
                    "text_changes": [
                        {
                            "goal_id": "g1",
                            "operation": "add",
                            "new_text": "HELLO WORLD",
                            "old_text": "",
                            "layout": "",
                        }
                    ],
                    "counts": [],
                    "relations": [],
                },
            ),
            low_signature(),
        )
        self.assertFalse(analysis.unresolved_gaps)
        self.assertEqual(signature.signature.external_evidence_need.level, "low")

    def test_physical_risk_accepts_singular_and_plural_without_raising_other_axes(self):
        with tempfile.TemporaryDirectory() as temp:
            base, _ = build_runtime(Path(temp)).analyze(request())
        for term in (
            "shadow", "shadows", "reflection", "reflections", "occlusion", "occlusions"
        ):
            with self.subTest(term=term):
                task = replace(request(), text_instruction=f"Preserve consistent {term}.")
                _, signature = calibrate_needs(
                    task, base.task_profile, base.task_analysis, low_signature()
                )
                self.assertEqual(signature.signature.reasoning_need.level, "medium")
                self.assertEqual(signature.signature.domain_guidance_need.level, "medium")
                self.assertEqual(signature.signature.external_evidence_need.level, "low")
                self.assertEqual(signature.signature.structure_control_need.level, "low")

    def test_inconsistent_high_evidence_need_is_not_silently_filtered(self):
        with tempfile.TemporaryDirectory() as temp:
            base, _ = build_runtime(Path(temp)).analyze(request())
        signature = SignatureResult(
            replace(
                low_signature().signature,
                external_evidence_need=Need("high", "needs missing data", 1.0),
            )
        )
        analysis, calibrated = calibrate_needs(request(), base.task_profile, base.task_analysis, signature)
        self.assertTrue(analysis.unresolved_gaps)
        self.assertEqual(calibrated.signature.external_evidence_need.level, "high")
        self.assertIn(request().text_instruction, analysis.unresolved_gaps[0].description)

    def test_warmup_shortlist_is_distinct_and_reuses_the_same_analysis(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            task = replace(request("top-three"), text_instruction="Show the object ten years later, with its resulting shadows.")
            profiled, buckets = runtime.analyze(task)
            route = runtime.router.select(
                task,
                profiled.task_profile,
                profiled.task_analysis,
                profiled.signature_result,
                buckets,
                allow_exploration=False,
            )
            self.assertGreaterEqual(len(route.estimates), 3)
            workflows = warmup_shortlist(route)
            self.assertEqual(len(set(workflows)), 3)
            plan = WarmupPlan(task.metadata(), profiled, route, workflows, 0.0)
            restored = WarmupPlan.from_dict(
                json.loads(json.dumps(plan.to_dict())), task
            )
            for workflow in workflows:
                shared, _, selected = restored.trial(workflow, Path(temp) / "plan.json")
                self.assertEqual(shared.routing_cost.vlm_calls, plan.profiled.routing_cost.vlm_calls)
                self.assertEqual(shared.trace.status, "reused")
                self.assertEqual(selected.selected_workflow, workflow)
                self.assertEqual(selected.selected_by, "warmup_top3")
            with self.assertRaises(ValueError):
                WarmupPlan.from_dict(
                    plan.to_dict(), replace(task, text_instruction="different task")
                )

    def test_missing_critical_capability_is_penalized_beyond_complexity(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            signature = SignatureResult(
                replace(
                    low_signature().signature,
                    external_evidence_need=Need("high", "fact unavailable", 1.0),
                )
            )
            direct = runtime.router.prior.estimate(
                runtime.workflows.get("DirectPE"), signature
            )
            evidence = runtime.router.prior.estimate(
                runtime.workflows.get("EvidencePE"), signature
            )
            self.assertGreater(evidence.utility, direct.utility)
            self.assertEqual(direct.quality_gain, 0)
            self.assertGreater(evidence.quality_gain, direct.quality_gain)

    def test_core_failure_does_not_earn_full_routing_quality(self):
        scores, adjustments = calibrate_scores(
            {"instruction_following": 5, "visual_consistency": 5, "visual_quality": 5},
            checks=[{"check_id": "target", "core": True, "passed": False, "confidence": 0.99}],
        )
        self.assertEqual(scores["instruction_following"], 2)
        self.assertEqual(scores["visual_consistency"], 5)
        self.assertEqual(len(adjustments), 1)

    def test_task_specific_priors_cover_all_specialized_capabilities(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            for axis, workflow in {
                "target_grounding_need": "GroundedPE",
                "reasoning_need": "ReasonedPE",
                "constraint_need": "ConstrainedPE",
                "external_evidence_need": "EvidencePE",
                "domain_guidance_need": "SkillGuidedPE",
                "region_control_need": "GroundedPE",
                "structure_control_need": "StructurePE",
            }.items():
                with self.subTest(axis=axis):
                    signature = SignatureResult(
                        replace(
                            low_signature().signature,
                            **{axis: Need("high", "critical task requirement", 1.0)},
                        )
                    )
                    direct = runtime.router.prior.estimate(
                        runtime.workflows.get("DirectPE"), signature
                    )
                    specialist = runtime.router.prior.estimate(
                        runtime.workflows.get(workflow), signature,
                        **({"plan": fixed_plan(workflow, signature, skill_id="physical_effect_consistency")}
                           if workflow == "SkillGuidedPE" else {})
                    )
                    self.assertGreater(specialist.utility, direct.utility)

    def test_factual_answer_is_not_guessed_before_search(self):
        with tempfile.TemporaryDirectory() as temp:
            base, _ = build_runtime(Path(temp)).analyze(request())
        task = replace(
            request(), text_instruction="Write the host city of ICLR 2025 on the sign."
        )
        analysis = replace(
            base.task_analysis,
            atomic_goals=[AtomicGoal("g1", "add", "sign", "write a guessed city")],
            requirements={
                "text_changes": [
                    {"goal_id": "g1", "operation": "add", "new_text": "guessed city"}
                ],
                "counts": [],
                "relations": [],
            },
        )
        analysis, signature = calibrate_needs(
            task, base.task_profile, analysis, low_signature()
        )
        self.assertFalse(analysis.requirements["text_changes"])
        self.assertEqual(analysis.atomic_goals[0].desired_change, task.text_instruction)
        self.assertEqual(signature.signature.external_evidence_need.level, "high")


if __name__ == "__main__":
    unittest.main()
