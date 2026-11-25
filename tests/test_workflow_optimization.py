"""Regressions for partial enhancements, portable geometry and natural editor inputs."""
from __future__ import annotations

import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from harnessedit.primitives import Constrain, ConstructStructure, SearchEvidence
from harnessedit.backends.search import SearchBackendSpec, SerperSearchBackend
from harnessedit.backends.generator import ImageEditGeneratorBackend
from harnessedit.primitives.assemble_input import _instruction_in_editor_order, _references_image
from harnessedit.primitives.construct_structure import _structure_spec, sanitize_svg
from harnessedit.primitives.search import (
    EvidenceBundle,
    SearchPlan,
    _coalesce_plans,
    _coverage,
    _parse_search_plans,
    _search_plans,
    _source_excerpt,
)
from harnessedit.primitives.sketch.render import RenderEnvironmentError, render_sketch
from harnessedit.primitives.verify import verification_checklist
from harnessedit.requirements import effective_requirements, resolved_goals, unique_clauses
from harnessedit.schemas import (
    GeneratorSpec,
    InputItem,
    AtomicGoal,
    ConstraintSet,
    EditState,
    EvidenceItem,
    GoalResult,
    InformationGap,
    Need,
    ReasonResult,
    ReasoningRequirement,
)
from harnessedit.testing import FakeSearchBackend, FakeStructureBackend
from tests.helpers import build_runtime, request


class WorkflowOptimizationTests(unittest.TestCase):
    def state(self, root):
        runtime = build_runtime(root)
        task = request("optimized")
        profiled, buckets = runtime.analyze(task)
        return EditState(task, profiled.task_profile, profiled.task_analysis, profiled.signature_result, buckets, str(root)), runtime

    def test_explicit_constrain_uses_no_model_and_preserves_boundaries(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self.state(Path(temp))
            state.task_analysis = replace(state.task_analysis, ambiguities=[], unresolved_gaps=[], reasoning_requirements=[])
            state.task_signature = replace(state.task_signature, signature=replace(state.task_signature.signature, constraint_need=Need("low", "explicit", 1)))
            value, trace, cost = Constrain(None)(state)
            self.assertIn(state.task_analysis.atomic_goals[0].desired_change, value.require)
            self.assertEqual(value.preserve, state.task_analysis.preserve_mentions)
            self.assertFalse(trace.details["model_called"])
            self.assertEqual(cost.vlm_calls + cost.llm_calls, 0)

    def test_solved_inference_is_organized_without_another_constraint_model_call(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self.state(Path(temp))
            state.task_analysis = replace(state.task_analysis, ambiguities=[], unresolved_gaps=[],
                reasoning_requirements=[ReasoningRequirement("g1", "state_prediction", "wood becomes weathered", "elapsed time")])
            state.task_signature = replace(state.task_signature, signature=replace(
                state.task_signature.signature, constraint_need=Need("medium", "resolved boundaries", 1)))
            state.reason_result = ReasonResult([], [], [], [GoalResult("g1", "solved", "Show weathered wood")])
            constraints, trace, cost = Constrain(None)(state)
            self.assertIn("Show weathered wood", constraints.require)
            self.assertFalse(trace.details["model_called"])
            self.assertEqual(cost.vlm_calls, 0)

    def test_conflicting_solution_is_excluded_from_every_derived_fact(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self.state(Path(temp))
            count = {"goal_id": "g1", "scope": "add", "target": "birds", "value": 2}
            state.task_analysis = replace(state.task_analysis, requirements={"counts": [count]})
            reason = ReasonResult([], [], [], [GoalResult("g1", "solved", "Add three birds", requirements={"counts": [{**count, "value": 3}]})])
            self.assertEqual(resolved_goals(reason, state.task_analysis), [])
            self.assertEqual(effective_requirements(state.task_analysis, reason)["counts"], [count])
            self.assertEqual(len(unique_clauses(['write "A.B"', 'write "AB"', 'write "ab"'])), 3)

    def test_search_keeps_first_condition_when_second_is_empty(self):
        class Search(FakeSearchBackend):
            def text(self, query, top_k=5):
                return [] if "missing" in query else super().text(query, top_k=top_k)
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self.state(Path(temp))
            state.task_analysis = replace(state.task_analysis, unresolved_gaps=[
                InformationGap("fact", "event city", "g1", modality="text"),
                InformationGap("fact", "missing event date", "g1", modality="text")])
            items, trace, cost = SearchEvidence(Search())(state)
            self.assertEqual(len(items), 1)
            self.assertEqual(trace.status, "partial")
            self.assertEqual(trace.details["coverage"]["covered_conditions"], ["condition_1"])
            report = json.loads(Path(trace.details["manifest_path"]).read_text())
            self.assertEqual(report["coverage"]["missing_conditions"][0]["condition_id"], "condition_2")
            self.assertEqual(cost.search_calls, 2)

    def test_search_deduplicates_after_planning_without_losing_gap_indices(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self.state(Path(temp))
            state.task_analysis = replace(state.task_analysis, unresolved_gaps=[
                InformationGap("fact", "same query", "g1", modality="text"),
                InformationGap("fact", "same query", "g2", modality="text"),
                InformationGap("fact", "different query", "g3", modality="text")])
            original = _search_plans(state, adaptive=True)
            payload = {"plans": [{"gap_index": i, "query": row.query, "modality": row.modality, "entity": row.entity, "reason": row.reason} for i, row in enumerate(original)]}
            plans = _coalesce_plans(_parse_search_plans(payload, state, original))
            self.assertEqual(plans[0].gap_indices, (0, 1))
            self.assertEqual(plans[0].goal_ids, ("g1", "g2"))
            self.assertEqual(plans[1].gap_indices, (2,))
            self.assertEqual(plans[1].goal_id, "g3")

    def test_mixed_bundle_is_partial_until_both_modalities_are_available(self):
        plan = SearchPlan("c1", "query", "mixed", "need both")
        item = EvidenceItem("text", "verified fact", "external_context")
        coverage = _coverage([plan], [EvidenceBundle("c1", "text", [item])])
        self.assertEqual(coverage["status"], "partial")
        self.assertEqual(coverage["missing_conditions"][0]["missing_modalities"], ["image"])

    def test_source_excerpt_normalizes_formatting_and_returns_source_not_paraphrase(self):
        source = "Host: Ｐａｒｉｓ\u00a0 &amp;  Lyon."
        self.assertEqual(_source_excerpt(source, "Paris & Lyon"), "Ｐａｒｉｓ\u00a0 &amp;  Lyon")
        self.assertEqual(_source_excerpt(source, "Host is Berlin"), "")

    def test_straight_svg_paths_and_nested_transforms_render_in_one_pass(self):
        svg = sanitize_svg('<svg width="100" height="100"><g transform="translate(10 20)"><path data-record="g1" transform="scale(2)" d="M 1 1 h 10 v 10 h -10 z" fill="red"/></g></svg>')
        root = ET.fromstring(svg)
        polygon = next(node for node in root.iter() if node.get("data-record"))
        self.assertEqual(polygon.get("points"), "12,22 32,22 32,42 12,42")
        self.assertFalse(any(node.get("transform") for node in root.iter()))
        with tempfile.TemporaryDirectory() as temp, patch("harnessedit.primitives.sketch.render._browser_executable", return_value=None):
            path = Path(temp) / "guide.png"
            self.assertEqual(render_sketch("svg", svg, path, 100, 100), "pillow_svg")
            self.assertTrue(path.is_file())

    def test_structure_keeps_independent_goals_and_blocks_only_dependencies(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self.state(Path(temp))
            state.task_analysis = replace(state.task_analysis, atomic_goals=[
                AtomicGoal("g1", "add", "title", "add title"),
                AtomicGoal("g2", "add", "path", "solve route"),
                AtomicGoal("g3", "add", "endpoint", "mark endpoint", depends_on=["g2"])])
            state.reason_result = ReasonResult([], [], [], [GoalResult("g2", "unresolved", "route unsolved")])
            spec = _structure_spec(state, 100, 100)
            self.assertEqual(spec["target_goal_ids"], ["g1"])
            self.assertEqual(spec["blocked_goal_ids"], ["g2", "g3"])

    def test_missing_render_resource_does_not_trigger_three_model_attempts(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self.state(Path(temp))
            backend = FakeStructureBackend()
            with patch("harnessedit.primitives.construct_structure.render_sketch", side_effect=RenderEnvironmentError("font unavailable")):
                condition, trace, cost = ConstructStructure(backend, {"enabled": True, "max_repair_attempts": 2})(state)
            self.assertIsNone(condition)
            self.assertEqual(cost.structure_model_calls, 1)
            report = json.loads((Path(temp) / "pe/structure_validation.json").read_text())
            self.assertEqual(report["attempts"][0]["phase"], "render")
            self.assertEqual(len(report["attempts"]), 1)
            self.assertTrue((Path(temp) / "pe/structure.svg").is_file())

    def test_search_expansion_reuses_response_but_a_new_search_refreshes_it(self):
        backend = SerperSearchBackend(SearchBackendSpec("serper", "https://example.invalid", "", default_params={"fetch_pages": "auto"}))
        payload = {"organic": [{"title": "Host city", "link": "https://example.invalid/host", "snippet": "Paris"}]}
        with patch.object(backend, "_post", side_effect=lambda *args: {"organic": list(payload["organic"])} ) as post, patch.object(backend, "_fetch_text", return_value={"retrieved_text": "Host city: Paris"}) as fetch:
            backend.text("event host city", top_k=3)
            backend.text("event host city", top_k=6)
            self.assertEqual(post.call_count, 1)
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual(backend.last_tool_calls, 0)
            backend.text("event host city", top_k=3)
            self.assertEqual(post.call_count, 2)
            self.assertEqual(fetch.call_count, 2)

    def test_condition_budget_preserves_results_and_reports_deferred_gaps(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self.state(Path(temp))
            state.task_analysis = replace(state.task_analysis, unresolved_gaps=[
                InformationGap("fact", "event city", "g1", modality="text"),
                InformationGap("fact", "event year", "g1", modality="text")])
            items, trace, cost = SearchEvidence(FakeSearchBackend(), {"default_params": {"max_conditions": 1}})(state)
            self.assertEqual(len(items), 1)
            self.assertEqual(cost.search_calls, 1)
            self.assertEqual(trace.status, "partial")
            report = json.loads(Path(trace.details["manifest_path"]).read_text())
            self.assertEqual(len(report["plans"]), 2)
            self.assertIn("1/2", report["diagnostics"]["stopped_reason"])

    def test_uniform_scaling_keeps_inherited_text_size_and_paint(self):
        svg = sanitize_svg('<svg width="100" height="100"><g transform="scale(2)" fill="red" style="font-size:8px"><text x="5" y="10">A</text><path d="M 1 1 L 10 1 L 10 10 Z"/></g></svg>')
        root = ET.fromstring(svg)
        text = next(node for node in root.iter() if node.tag.endswith("text"))
        polygon = next(node for node in root.iter() if node.tag.endswith("polygon"))
        self.assertEqual((text.get("x"), text.get("y"), text.get("font-size")), ("10", "20", "16"))
        self.assertIsNone(polygon.get("fill"))  # Inherit red; do not introduce black.

    def test_quoted_image_label_is_not_treated_as_a_reference_binding(self):
        self.assertFalse(_references_image('Write "Image 2" on the sign.', 2))
        self.assertTrue(_references_image("Use the second image for the car shape.", 2))
        self.assertTrue(_references_image("参考第二张图中的车辆外形。", 2))

    def test_generator_image_limit_is_reported_before_network_or_image_loading(self):
        backend = ImageEditGeneratorBackend(GeneratorSpec("editor", model="Qwen-Image-2.1", generation_modes=["image2image"]))
        with patch("urllib.request.urlopen") as network:
            with self.assertRaisesRegex(ValueError, "at most 10 images"):
                backend.generate("edit", b"source", ["unused.png"] * 10)
            network.assert_not_called()

    def test_reordered_base_remaps_references_but_preserves_visible_labels(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self.state(Path(temp))
            state.request = request("reorder", image_count=2)
            state.request = replace(state.request, text_instruction='Edit the second image using Image 1. 把第二张图改成第一张图的风格，写上“Image 2”与"A  B"。')
            ordered = [InputItem("img_1", "edit_base", data=b"base"), InputItem("img_0", "user_reference", data=b"ref")]
            text = _instruction_in_editor_order(state, ordered)
            self.assertEqual(text, 'Edit the first image using Image 2. 把第一张图改成第二张图的风格，写上“Image 2”与"A  B"。')
            self.assertEqual(unique_clauses(['  write "A  B"  ', 'write "A B"']), ['write "A  B"', 'write "A B"'])

    def test_structure_service_error_does_not_trigger_code_repairs(self):
        class Unavailable:
            name = "unavailable"
            def think_json(self, *args, **kwargs):
                raise ConnectionError("service offline")
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self.state(Path(temp))
            condition, _, cost = ConstructStructure(Unavailable(), {"enabled": True, "max_repair_attempts": 2})(state)
            self.assertIsNone(condition)
            self.assertEqual(cost.structure_model_calls, 1)
            report = json.loads((Path(temp) / "pe/structure_validation.json").read_text())
            self.assertEqual(len(report["attempts"]), 1)
            self.assertEqual(report["attempts"][0]["phase"], "generation")

    def test_verify_keeps_distinct_target_checks_even_when_desired_colors_match(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self.state(Path(temp))
            analysis = replace(state.task_analysis, atomic_goals=[
                AtomicGoal("g1", "modify", "left car", "make red"),
                AtomicGoal("g2", "modify", "right bicycle", "make red")], requirements={})
            checks = verification_checklist("make both red", analysis, None, [], [])
            goals = [item for item in checks if item["check_id"].startswith("goal:")]
            self.assertEqual(len(goals), 2)
            self.assertEqual([item["target"] for item in goals], ["left car", "right bicycle"])

    def test_verify_deduplicates_counts_without_merging_distinct_scopes_or_goals(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self.state(Path(temp))
            analysis = replace(state.task_analysis, atomic_goals=[AtomicGoal("g1", "add", "birds", "Add two birds")], requirements={"counts": [
                {"goal_id": "g1", "scope": "add", "value": 2, "target": "birds"},
                {"goal_id": "g1", "scope": "final", "value": 3, "target": "birds"}]})
            checks = verification_checklist("Add two birds", analysis, ConstraintSet(["Add exactly 2 birds"], [], [], []), ["g1: add exactly 2 birds."], [])
            bird_checks = [item for item in checks if "birds" in item["item"]]
            self.assertEqual(len(bird_checks), 2)
            self.assertTrue(any("final total" in item["item"] for item in bird_checks))


if __name__ == "__main__":
    unittest.main()
