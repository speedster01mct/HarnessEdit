"""Soft domain preferences, task deliverables and online comparisons, using fakes."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from harnessedit.artifacts import _compact_route
from harnessedit.experiments.engine.learning import probe_candidates
from harnessedit.common.paths import atomic_json
from harnessedit.registries import WORKFLOW_IDS
from harnessedit.router.candidate_policy import task_fit
from harnessedit.router.workflow_plan import fixed_plan, hybrid_plan
from harnessedit.schemas import Ambiguity, InformationGap, Need, SignatureResult, VerificationNeed
from tests.helpers import build_runtime, inference_analysis, request


class SoftRoutingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.runtime = build_runtime(self.root)
        self.runtime.router.policy = "vlm_experience"
        self.request = request()
        self.profiled, self.buckets = self.runtime.analyze(self.request)

    def select(self, analysis=None, signature=None):
        return self.runtime.router.select(self.request, self.profiled.task_profile,
            analysis or self.profiled.task_analysis, signature or self.profiled.signature_result,
            self.buckets, allow_exploration=False)

    def signature(self, level="high", confidence=.9):
        base = self.profiled.signature_result.signature
        return SignatureResult(replace(base, **{
            axis: VerificationNeed(level, "observed task requirement", confidence, ["instruction_following"])
            if axis == "verification_need" else Need(level, "observed task requirement", confidence)
            for axis in base.values()}))

    def rich_analysis(self):
        return replace(inference_analysis(self.profiled.task_analysis),
            ambiguities=[Ambiguity("instance", "Bind the second of several identical signs", ["g1"])],
            explicit_constraints=["Only edit within the sign boundary"],
            risk_notes=["Maintain identity and typography"],
            unresolved_gaps=[InformationGap("fact", "Find the requested official lettering", "g1", modality="text")],
            requirements={"text_changes": [{"goal_id": "g1", "operation": "replace", "old_text": "old",
                "new_text": "new", "layout": "two lines"}], "counts": [], "relations": []})

    def test_complete_catalog_is_in_id_order_and_shared_between_objectives(self):
        analysis, signature = self.rich_analysis(), self.signature()
        full = self.select(analysis, signature)
        self.runtime.router.routing["utility"]["objective"] = "quality"
        quality = self.select(analysis, signature)
        expected = [name for name in WORKFLOW_IDS if name != "StructurePE"]
        self.assertEqual([e.workflow for e in full.estimates], expected)
        self.assertEqual([e.workflow for e in quality.estimates], expected)
        self.assertIn("StructurePE", full.filtered_candidates)  # Missing target-state prerequisites.
        self.assertEqual(full.selected_workflow, full.primary_workflow)
        self.assertEqual(full.decision_evidence["routing_cost"], {})
        self.assertEqual(full.signature_result, signature)

    def test_analysis_keeps_ground_reason_evidence_and_skill_with_low_needs(self):
        route = self.select(self.rich_analysis(), self.signature("low"))
        names = {e.workflow for e in route.estimates}
        self.assertTrue({"GroundedPE", "ReasonedPE", "EvidencePE", "SkillGuidedPE"} <= names)
        self.assertNotIn("StructurePE", names)
        self.assertTrue(next(e for e in route.estimates if e.workflow == "SkillGuidedPE").plan["skill_id"])

    def test_domain_profiles_cannot_create_missing_deliverables(self):
        analysis = replace(self.profiled.task_analysis, ambiguities=[], reasoning_requirements=[],
            unresolved_gaps=[], risk_notes=[], requirements={})
        names = []
        for profile in ("reasoning", "knowledge_reasoning", "basic_edit", "generic"):
            self.runtime.router.prior.profile = profile
            route = self.select(analysis, self.signature())
            names.append([e.workflow for e in route.estimates])
            self.assertTrue({"EvidencePE", "ReasonedPE", "GroundedPE", "StructurePE"} <= route.filtered_candidates.keys())
        self.assertTrue(all(value == names[0] for value in names))

    def test_need_strength_is_separate_from_classification_confidence(self):
        self.runtime.router.prior.profile = "reasoning"
        analysis = inference_analysis(self.profiled.task_analysis)
        high = self.select(analysis, self.signature(confidence=1))
        low = self.select(analysis, self.signature(confidence=.2))
        for route in (high, low):
            self.assertTrue(all(abs(e.prior_breakdown["domain_adjustment"]) <= self.runtime.router.prior.strength
                                for e in route.estimates))
        adjustment = lambda route: next(e for e in route.estimates if e.workflow == "ReasonedPE").prior_breakdown["domain_adjustment"]
        self.assertEqual(adjustment(high), adjustment(low))

    def test_basic_edit_boosts_verify_without_changing_task_gain_or_cost(self):
        self.runtime.router.prior.profile = "basic_edit"
        analysis, signature = self.rich_analysis(), self.signature("medium", .6)
        boosted = next(e for e in self.select(analysis, signature).estimates if e.workflow == "VerifyPE")
        self.runtime.router.prior.profiles["basic_edit"]["VerifyPE"] = 1.0
        baseline = next(e for e in self.select(analysis, signature).estimates if e.workflow == "VerifyPE")
        self.assertGreater(boosted.prior_breakdown["domain_adjustment"], baseline.prior_breakdown["domain_adjustment"])
        self.assertEqual(boosted.prior_breakdown["signature_gain"], baseline.prior_breakdown["signature_gain"])
        self.assertEqual(boosted.predicted_incremental_cost, baseline.predicted_incremental_cost)
        self.assertLessEqual(abs(boosted.prior_breakdown["domain_adjustment"]), self.runtime.router.prior.strength)

    def test_empty_memory_cannot_freely_override_the_numerical_route(self):
        cold = self.select()
        self.runtime.router.routing.setdefault("experience", {})["empty_rerank_control"] = True
        alternative = next(e.workflow for e in cold.estimates if e.workflow != cold.selected_workflow)
        context = self.runtime.router.proposals.context(self.request, self.profiled.task_analysis)
        context.update(snapshot_id="fixture", prefix="")
        answer = {"selected_workflow": alternative, "decision_basis": "task",
            "decision_reason": "This deliverable addresses the requested boundary",
            "matched_case_ids": [], "matched_rule_ids": [], "execution_guidance": "Preserve the explicit boundary."}
        with patch.object(self.runtime.router.proposals, "context", return_value=context), \
             patch.object(self.runtime.router.proposals.backend, "think_json_messages", return_value=answer) as backend:
            warm = self.select()
        self.assertEqual(backend.call_count, 0)
        self.assertEqual(warm.selected_workflow, cold.selected_workflow)
        self.assertEqual(warm.primary_workflow, cold.selected_workflow)
        self.assertEqual(warm.decision_evidence["decision_basis"], "task")
        self.assertEqual(warm.decision_evidence["matched_case_ids"], [])
        compact = _compact_route(warm.to_dict())
        self.assertEqual(compact["prior_recommendation"], cold.selected_workflow)
        self.assertNotIn("anchor_workflow", compact)

    def test_experience_claims_need_real_references_but_task_choices_do_not(self):
        route = self.select()
        choice = {"selected_workflow": route.selected_workflow, "decision_reason": "current requirement",
            "decision_basis": "task", "execution_guidance": ""}
        context = {"case_ids": ["case1"], "rule_ids": []}
        policy = self.runtime.router.proposals
        self.assertEqual(policy.validate(choice, route.estimates, context)["matched_case_ids"], [])
        with self.assertRaises(ValueError):
            policy.validate({**choice, "decision_basis": "experience", "matched_case_ids": ["invented"]}, route.estimates, context)
        value = policy.validate({**choice, "decision_basis": "mixed", "matched_case_ids": ["case1"]}, route.estimates, context)
        self.assertEqual(value["matched_case_ids"], ["case1"])

    def test_guidance_receives_the_fixed_recipe_without_another_candidate_catalog(self):
        route = self.select(self.rich_analysis(), self.signature())
        policy = self.runtime.router.proposals
        estimates = [replace(e, selection_utility=1 if e.workflow == "ReasonedPE" else 0) for e in route.estimates]
        context = policy.context(self.request, route.task_analysis)
        with patch.object(policy.backend, "think_json_messages", return_value={"execution_guidance": "Use the solved target state."}) as backend:
            value = policy.choose(self.request, route.task_analysis, route.signature_result, estimates,
                                  "ReasonedPE", context, allow_empty=True)
        prompt = json.loads(next(item["text"] for item in backend.call_args[0][0][1]["content"] if item["type"] == "text"))
        self.assertEqual(prompt["selected_workflow"], "ReasonedPE")
        self.assertNotIn("candidates", prompt)
        self.assertEqual(value["selected_workflow"], "ReasonedPE")

    def test_hybrid_does_not_add_constraint_for_generic_preservation(self):
        analysis = replace(inference_analysis(self.profiled.task_analysis), explicit_constraints=["Keep everything else unchanged"], ambiguities=[])
        signature = self.signature("low")
        fixed = {name: fixed_plan(name, signature, analysis) for name in ("ReasonedPE", "ConstrainedPE")}
        plan = hybrid_plan(fixed, signature, analysis)
        self.assertIsNotNone(plan.equivalent_workflow)
        analysis = replace(analysis, ambiguities=[Ambiguity("instance", "Which identical object is intended?", ["g1"])])
        fixed["GroundedPE"] = fixed_plan("GroundedPE", signature, analysis)
        plan = hybrid_plan(fixed, signature, analysis)
        self.assertIsNone(plan.equivalent_workflow)
        self.assertEqual(set(plan.primitives), {"GroundTarget", "Reason", "AssembleInput"})

    def test_probe_compares_hybrid_to_a_core_instead_of_a_fixed_anchor(self):
        candidates = [{"workflow": name, "predicted_quality_gain": gain, "plan": plan}
            for name, gain, plan in [
                ("HybridPE", .4, {"primitives": ["Reason", "SearchEvidence", "AssembleInput"]}),
                ("DirectPE", .3, {}), ("ReasonedPE", .1, {}), ("EvidencePE", .2, {})]]
        path = self.root / "runs/example/result.json"
        atomic_json(path, {"route": {"candidates": candidates, "anchor_workflow": "DirectPE"},
                           "task_analysis": {"reasoning_requirements": [], "unresolved_gaps": []}})
        row = {"sample_id": "example", "judge_valid": True, "score": .4, "order_index": 0,
            "selected_workflow": "HybridPE", "result_path": path.relative_to(self.root).as_posix()}
        jobs = probe_candidates([row], self.root, 1)
        self.assertEqual(jobs[0][1]["workflow"], "EvidencePE")
        row["selected_workflow"] = "ReasonedPE"
        self.assertEqual(probe_candidates([row], self.root, 1)[0][1]["workflow"], "DirectPE")

    def test_basic_task_fit_does_not_require_expensive_support(self):
        analysis = replace(self.profiled.task_analysis, reasoning_requirements=[], unresolved_gaps=[],
            risk_notes=[], ambiguities=[], explicit_constraints=[], preserve_mentions=[], requirements={})
        signature = self.signature("low")
        self.assertEqual(task_fit("DirectPE", signature, analysis), 1)
        self.assertEqual(self.select(analysis, signature).selected_workflow, "DirectPE")
