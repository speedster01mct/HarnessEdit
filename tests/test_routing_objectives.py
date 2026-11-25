"""Real routing decisions and offline contracts for plans, objectives and paired Memory."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from harnessedit.experiments.engine.analysis_cache import prepare_analysis
from harnessedit.experiments.engine.execution import configure_run
from harnessedit.experiments.modes import canonical_mode, is_online_mode
from harnessedit.reporting.aggregate import warm_comparison
from harnessedit.schemas import (
    Ambiguity,
    InformationGap,
    Need,
    SignatureResult,
    TaskSignature,
    VerificationNeed,
)
from tests.helpers import build_runtime, request, inference_analysis


def needs(**levels):
    names = ("target_grounding_need", "reasoning_need", "constraint_need", "external_evidence_need",
             "domain_guidance_need", "region_control_need", "structure_control_need")
    return SignatureResult(TaskSignature(*(Need(levels.get(name, "none"), "input requirement", 1) for name in names),
                                         VerificationNeed("medium", "check requested changes", 1, [])))


class RoutingObjectivesTests(unittest.TestCase):
    def select(self, runtime, signature, analysis=None):
        task = request("route-probe")
        base, buckets = runtime.analyze(task)
        if analysis is None and (signature.signature.reasoning_need.value >= 2 or signature == base.signature_result):
            analysis = inference_analysis(base.task_analysis)
        return runtime.router.select(task, base.task_profile, analysis or base.task_analysis,
                                     signature, buckets, allow_exploration=False)

    def test_fixed_workflows_do_not_absorb_other_high_need_capabilities(self):
        with TemporaryDirectory() as directory:
            runtime = build_runtime(Path(directory))
            base, _ = runtime.analyze(request("route-probe"))
            for name, core in (("ConstrainedPE", "Constrain"), ("EvidencePE", "SearchEvidence"), ("StructurePE", "ConstructStructure")):
                from harnessedit.router.workflow_plan import fixed_plan
                plan = fixed_plan(name, needs(reasoning_need="high"), base.task_analysis)
                self.assertEqual(plan.primitives, (core, "AssembleInput"))

    def test_need_strength_is_not_cancelled_by_coverage_normalization(self):
        with TemporaryDirectory() as directory:
            runtime = build_runtime(Path(directory))
            for axis, workflow in (("target_grounding_need", "GroundedPE"), ("reasoning_need", "ReasonedPE"),
                                   ("constraint_need", "ConstrainedPE"), ("external_evidence_need", "EvidencePE"),
                                   ("domain_guidance_need", "SkillGuidedPE"), ("region_control_need", "GroundedPE"),
                                   ("structure_control_need", "StructurePE")):
                with self.subTest(axis=axis):
                    from harnessedit.router.workflow_plan import fixed_plan
                    def estimate(level):
                        signature = needs(**{axis: level})
                        return runtime.router.prior.estimate(runtime.workflows.get(workflow), signature,
                            plan=fixed_plan(workflow, signature, skill_id="physical_effect_consistency")
                            if workflow == "SkillGuidedPE" else None)
                    medium, high = estimate("medium"), estimate("high")
                    self.assertLess(medium.quality_gain, high.quality_gain)

    def test_ordinary_preservation_keeps_direct_and_critical_constraints_use_pe(self):
        with TemporaryDirectory() as directory:
            runtime = build_runtime(Path(directory))
            for objective in ("quality", "full"):
                runtime.router.routing["utility"]["objective"] = objective
                with self.subTest(objective=objective):
                    ordinary = self.select(runtime, needs(constraint_need="medium"))
                    critical = self.select(runtime, needs(constraint_need="high"))
                    self.assertEqual(ordinary.selected_workflow, "DirectPE")
                    self.assertEqual(critical.selected_workflow, "ConstrainedPE")

    def test_unneeded_primary_does_not_borrow_a_secondary_primitives_gain(self):
        with TemporaryDirectory() as directory:
            runtime = build_runtime(Path(directory))
            route = self.select(runtime, needs(reasoning_need="high"))
            reasoned = next(row for row in route.estimates if row.workflow == "ReasonedPE")
            self.assertGreater(reasoned.prior_breakdown["prior_quality_gain"], 0)
            constrained = next(row for row in route.estimates if row.workflow == "ConstrainedPE")
            self.assertLessEqual(constrained.predicted_quality_gain, 0)
            self.assertEqual(constrained.plan["primitives"], ["Constrain", "AssembleInput"])
            self.assertEqual(reasoned.plan["primitives"], ["Reason", "AssembleInput"])






    def test_real_complementary_outputs_keep_hybrid_and_charge_their_tools(self):
        with TemporaryDirectory() as directory:
            runtime = build_runtime(Path(directory))
            base, _ = runtime.analyze(request("route-probe"))
            analysis = replace(base.task_analysis, reasoning_requirements=[],
                unresolved_gaps=[InformationGap("current_fact", "verified fact", "g1", modality="text")],
                requirements={"counts": [{"goal_id": "g1", "target": "squares", "scope": "final", "value": 2}],
                    "text_changes": [{"goal_id": "g1", "new_text": "A", "layout": "top"},
                                     {"goal_id": "g1", "new_text": "B", "layout": "bottom"}]})
            route = self.select(runtime, needs(external_evidence_need="high", structure_control_need="high"), analysis)
            self.assertEqual(route.selected_workflow, "HybridPE")
            plan = route.selected_estimate.plan
            self.assertIn("SearchEvidence", plan["primitives"])
            self.assertIn("ConstructStructure", plan["primitives"])
            self.assertEqual(plan["calls"]["search_calls"], 1)
            self.assertEqual(plan["calls"]["structure_model_calls"], 1)
            self.assertEqual(plan["calls"]["renderer_calls"], 1)
            self.assertNotIn("ConstructRegion", plan["primitives"])
            self.assertFalse(route.selected_estimate.prior_breakdown["latency_calibrated"])

    def test_automatic_hybrid_executes_scored_steps_without_another_planner_draw(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = build_runtime(root)
            base, _ = runtime.analyze(request("pipeline"))
            runtime.profiler.profile = lambda task: replace(base,
                signature_result=needs(target_grounding_need="high", reasoning_need="high"),
                task_analysis=replace(inference_analysis(base.task_analysis),
                    ambiguities=[Ambiguity("instance", "Which identical target should change?", ["g1"])]))
            result = runtime.run(request("pipeline"), output_dir=str(root / "runs"))
            self.assertEqual(result.route_decision.selected_workflow, "HybridPE")
            self.assertEqual(result.workflow_result.status, "completed")
            self.assertEqual(result.workflow_result.hybrid_plan.selected_primitives,
                             result.route_decision.selected_estimate.plan["primitives"])
            self.assertNotIn("HybridPlanner", [getattr(t, "primitive", "") for t in result.workflow_result.trace])

    def test_quality_maximizes_shared_quality_estimate_without_zeroing_accounting(self):
        with TemporaryDirectory() as directory:
            runtime = build_runtime(Path(directory))
            signature = needs(reasoning_need="high", constraint_need="high")
            full = self.select(runtime, signature)
            runtime.router.routing["utility"]["objective"] = "quality"
            quality = self.select(runtime, signature)
            self.assertGreaterEqual(quality.selected_estimate.predicted_quality_gain,
                                    next(row for row in quality.estimates if row.workflow == full.selected_workflow).predicted_quality_gain)
            self.assertEqual(quality.selected_estimate.prior_utility, quality.selected_estimate.predicted_quality_gain)
            self.assertFalse(quality.selected_estimate.prior_breakdown["latency_calibrated"])
            for estimate in full.estimates:
                self.assertAlmostEqual(estimate.prior_utility,
                                       estimate.predicted_quality_gain - estimate.predicted_incremental_cost)
            self.assertEqual({row.workflow: row.predicted_quality_gain for row in full.estimates},
                             {row.workflow: row.predicted_quality_gain for row in quality.estimates})

    def test_objectives_share_risk_weights_budgets_and_online_updates(self):
        with TemporaryDirectory() as directory:
            from harnessedit.config import load_project_config
            base = load_project_config(Path(__file__).resolve().parents[1] / "configs")
            with patch("harnessedit.experiments.engine.execution.with_service_group", return_value=base):
                full = configure_run(base, 0, Path(directory)/"full", "warm-online-full", False, .75)
                quality = configure_run(base, 0, Path(directory)/"quality", "warm-online-quality", False, .75)
            self.assertEqual(full.default["routing"]["utility"]["cost_weights"], quality.default["routing"]["utility"]["cost_weights"])
            self.assertEqual(full.default["routing"]["prior"], quality.default["routing"]["prior"])
            self.assertEqual(full.workflows, quality.workflows)
            self.assertNotIn("exploration", full.default)
            self.assertEqual(quality.default["routing"]["utility"]["objective"], "quality")
            self.assertEqual(full.default["routing"]["utility"]["objective"], "full")
            self.assertNotIn("exploration", quality.default)
            self.assertNotIn("exploration", full.default)
            self.assertTrue(is_online_mode("warm-online-quality"))
            self.assertTrue(is_online_mode("warm-online-full"))
            self.assertEqual(canonical_mode("no-cost"), "warm-online")
            self.assertEqual(canonical_mode("warm-online"), "warm-online")






    def test_cache_reuses_analysis_for_new_runtime_but_never_reuses_a_route(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            runtime = build_runtime(root / "first")
            task = request("cached")
            with patch.object(runtime, "analyze", wraps=runtime.analyze) as analyze:
                first = prepare_analysis(runtime, task, root / "analysis", "method")
                cold = runtime.run(task, prepared=first, output_dir=str(root / "cold-runs"))
                self.assertEqual(cold.workflow_result.status, "completed")
                second = prepare_analysis(runtime, task, root / "analysis", "method")
                self.assertEqual(analyze.call_count, 1)
                self.assertEqual(first[0].signature_result, second[0].signature_result)
                self.assertEqual(first[0].routing_cost, second[0].routing_cost)
                prepare_analysis(runtime, task, root / "analysis", "changed-method")
                self.assertEqual(analyze.call_count, 2)
            other = build_runtime(root / "other")
            other.router.routing["utility"]["objective"] = "quality"
            with patch.object(other.profiler, "profile", side_effect=AssertionError("analysis should be reused")):
                result = other.run(task, prepared=second, output_dir=str(root / "runs"))
            self.assertEqual(result.workflow_result.status, "completed")
            self.assertEqual(second[0].trace.status, "reused")

    def test_quality_full_pairing_uses_same_valid_samples_only(self):
        rows = [dict(method=mode, seed=0, sample_id="a", Score=score, category="reasoning", order_index=0,
                     selected_workflow="ReasonedPE") for mode, score in (("warm-online-full", 65), ("warm-online-quality", 62))]
        specifications = {row["method"]: {"snapshot_sha256": "same", "config_fingerprint": "same",
                                          "single_pass": True, "routing_cost_scale": .75} for row in rows}
        pairs, summary, info = warm_comparison(rows, specifications, baseline="warm-online-full", target="warm-online-quality")
        self.assertTrue(info["available"])
        self.assertEqual(pairs[0]["Delta"], -3)
        self.assertEqual(summary[0]["Delta"], -3)  # Never enforce the expected ordering.


if __name__ == "__main__":
    unittest.main()
