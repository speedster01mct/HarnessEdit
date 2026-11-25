from __future__ import annotations
from harnessedit.memory.similarity import signature_similarity

import hashlib
import io
import tempfile
import unittest
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from harnessedit.primitives import ConstructStructure, GroundTarget, SearchEvidence
from harnessedit.primitives.construct_structure import (
    _build_structure_guide,
    _parse_payload,
    _structure_spec,
    sanitize_html,
    sanitize_svg,
    validate_html,
    validate_svg,
)
from harnessedit.primitives.sketch import render_sketch
from harnessedit.primitives._base import capture_attempt_costs
from harnessedit.requirements import infer_requirements
from harnessedit.schemas import AtomicGoal, ImageRoleBinding, Need, SignatureResult
from harnessedit.testing import FakeVLMBackend, FakeSearchBackend, FakeStructureBackend
from harnessedit.workflows.factory import build_workflow
from tests.helpers import build_runtime, request


class FrameworkTests(unittest.TestCase):


    def test_text_replacement_requires_only_new_string_and_count_is_increment(self):
        goals = [AtomicGoal("g1", "replace", "sign", "replace its text")]
        values = infer_requirements(
            "Replace the text 'SHEFFIELD' with 'EDINBURGH'", goals
        )
        self.assertEqual(values["text_changes"][0]["old_text"], "SHEFFIELD")
        self.assertEqual(values["text_changes"][0]["new_text"], "EDINBURGH")
        values = infer_requirements("add two white goats on the left", goals)
        self.assertEqual(values["counts"][0]["value"], 2)
        self.assertEqual(values["counts"][0]["scope"], "add")
        self.assertEqual(values["counts"][0]["target"], "white goats")

    def test_grounding_preserves_semantics_when_geometry_is_invalid(self):
        class Ground(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = super().think_json_messages(messages)
                if "bindings" in payload:
                    payload["bindings"][0].update(bbox=[100, 200, 400, 500], point=[])
                return payload

        task = request()
        with tempfile.TemporaryDirectory() as temp:
            analysis = build_runtime(Path(temp)).analyze(task)[0].task_analysis
            bound, trace, cost = GroundTarget(Ground())(task, analysis)
        self.assertTrue(bound.bindings[0].is_bound)
        self.assertEqual(bound.bindings[0].bbox, [])
        self.assertTrue(bound.bindings[0].geometry_error)
        self.assertIn("output", trace.details)
        self.assertEqual(cost.vlm_calls, 1)

    def test_quoted_colors_are_not_misinterpreted_as_text_edits(self):
        goals = [AtomicGoal("g1", "modify", "car", "change color")]
        values = infer_requirements("Change the car from 'red' to 'blue'", goals)
        self.assertEqual(values["text_changes"], [])
        values = infer_requirements("Change the text 'OLD' to 'NEW'", goals)
        self.assertEqual(values["text_changes"][0]["operation"], "replace")
        self.assertEqual(values["text_changes"][0]["old_text"], "OLD")

    def test_declared_pixel_coordinates_convert_using_source_dimensions(self):
        class Ground(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = super().think_json_messages(messages)
                if "bindings" in payload:
                    payload["bindings"][0].update(
                        bbox=[16, 25, 64, 75], point=[], coordinate_space="pixel"
                    )
                return payload

        task = request()
        with tempfile.TemporaryDirectory() as temp:
            analysis = build_runtime(Path(temp)).analyze(task)[0].task_analysis
            bound, _, _ = GroundTarget(Ground())(task, analysis)
        self.assertEqual(bound.bindings[0].bbox, [0.1, 0.25, 0.4, 0.75])

    def test_structure_spec_does_not_require_removed_text(self):
        with tempfile.TemporaryDirectory() as temp:
            task = replace(
                request(), text_instruction="Replace the text 'OLD' with 'NEW'"
            )
            analysis = build_runtime(Path(temp)).analyze(task)[0].task_analysis
            state = SimpleNamespace(
                execution_guidance="",
                task_analysis=analysis,
                request=task,
                target_bindings=None,
                constraint_set=None,
            )
            spec = _structure_spec(state, 160, 100)
        self.assertEqual(spec["required_text_values"], ["NEW"])
        svg = '<svg width="160" height="100" viewBox="0 0 160 100"><text x="10" y="40" data-goal-id="g1">NEW</text></svg>'
        validate_svg(svg, spec, max_elements=50, max_text_nodes=10, max_bytes=4096)
        with self.assertRaisesRegex(ValueError, "viewBox"):
            validate_svg(
                svg.replace("0 0 160 100", "0 0 16 10"),
                spec,
                max_elements=50,
                max_text_nodes=10,
                max_bytes=4096,
            )

    def test_code_sketch_payload_fills_records_from_edit_goals(self):
        spec = {
            "canvas": {"width": 160, "height": 100},
            "instruction": "add two goats in a row",
            "required_instance_counts": {"g1": 2},
            "goals": [
                {
                    "goal_id": "g1",
                    "target": "goats",
                    "desired_change": "add two goats in a row",
                }
            ],
        }
        payload = _parse_payload(
            {
                "sketch_type": "svg",
                "code": '<svg width="160" height="100" viewBox="0 0 160 100"><rect x="10" y="10" width="20" height="20"/></svg>',
            },
            "auto",
            spec,
        )
        self.assertEqual(payload["records"][0]["id"], "g1")
        self.assertEqual(payload["records"][0]["count"], 2)

    def test_html_code_sketch_is_safe_and_renderable_without_browser(self):
        html = sanitize_html(
            '<html><body><div style="position:absolute;left:10px;top:20px;'
            'width:80px;height:30px;border:2px solid black">NEW</div></body></html>'
        )
        spec = {
            "canvas": {"width": 160, "height": 100},
            "required_text_values": ["NEW"],
            "removed_text_values": ["OLD"],
        }
        validate_html(html, spec, max_bytes=4096)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "guide.png"
            with patch.dict("os.environ", {"EDITROUTER_BROWSER_RENDERING": "0"}):
                renderer = render_sketch("html_css", html, path, 160, 100)
            self.assertEqual(renderer, "pillow_html_css")
            self.assertTrue(path.is_file())

    def test_structure_text_replacement_can_extend_the_old_string(self):
        spec = {
            "canvas": {"width": 160, "height": 100},
            "required_text_values": ["AAAI 2027"],
            "removed_text_values": ["AAAI"],
        }
        svg = (
            '<svg width="160" height="100" viewBox="0 0 160 100">'
            '<text x="10" y="40">AAAI 2027</text></svg>'
        )
        validate_svg(svg, spec, max_elements=50, max_text_nodes=10, max_bytes=4096)
        with self.assertRaisesRegex(ValueError, "retained"):
            validate_svg(
                svg.replace("</svg>", '<text x="10" y="80">AAAI</text></svg>'),
                spec, max_elements=50, max_text_nodes=10, max_bytes=4096,
            )

    def test_html_exact_text_uses_visible_decoded_content(self):
        spec = {
            "canvas": {"width": 160, "height": 100},
            "required_text_values": ["R&D"],
            "removed_text_values": [],
        }
        validate_html(
            '<html><body><div>R&amp;D</div></body></html>',
            spec, max_bytes=4096,
        )
        with self.assertRaisesRegex(ValueError, "missing required exact text"):
            validate_html(
                '<html><head><title>R&amp;D</title></head><body>OTHER</body></html>',
                spec, max_bytes=4096,
            )

    def test_html_fallback_preserves_parent_offsets_and_rejects_unsupported_layout(self):
        html = (
            '<html><body><div style="position:relative;left:30px;top:20px">'
            '<div style="position:absolute;left:10px;top:10px;width:20px;height:20px;'
            'background:black"></div></div></body></html>'
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "guide.png"
            with patch.dict("os.environ", {"EDITROUTER_BROWSER_RENDERING": "0"}):
                render_sketch("html_css", html, path, 160, 100)
                with Image.open(path) as rendered:
                    self.assertEqual(rendered.getpixel((45, 35)), (0, 0, 0))
                    self.assertEqual(rendered.getpixel((15, 15)), (255, 255, 255))
                with self.assertRaisesRegex(ValueError, "pixel positions"):
                    render_sketch(
                        "html_css", html.replace("position:relative", "display:grid"),
                        path, 160, 100,
                    )

    def test_structure_vlm_receives_edit_base_first_when_user_inputs_are_reversed(self):
        class RecordingSketch(FakeStructureBackend):
            def think_json(self, prompt, images=None):
                self.images = images
                return super().think_json(prompt, images=images)

        with tempfile.TemporaryDirectory() as temp:
            task = request("structure-input-order", image_count=2)
            buffer = io.BytesIO()
            Image.new("RGB", (160, 100), "blue").save(buffer, format="PNG")
            base_bytes = buffer.getvalue()
            task = replace(
                task,
                images=[
                    task.images[0],
                    replace(task.images[1], data=base_bytes, sha256=hashlib.sha256(base_bytes).hexdigest()),
                ],
            )
            analysis = build_runtime(Path(temp)).analyze(task)[0].task_analysis
            analysis = replace(
                analysis,
                image_roles=[
                    ImageRoleBinding("img_0", "appearance_reference", "reference", 1.0),
                    ImageRoleBinding("img_1", "edit_base", "image to edit", 1.0),
                ],
            )
            for uses_all_images in (False, True):
                with self.subTest(uses_all_images=uses_all_images):
                    backend = RecordingSketch()
                    state = SimpleNamespace(
                        execution_guidance="",
                        request=task, task_analysis=analysis,
                        target_bindings=None, constraint_set=None,
                        run_dir=str(Path(temp) / str(uses_all_images)),
                    )
                    condition, trace, cost = ConstructStructure(
                        backend, {"enabled": True, "uses_all_images": uses_all_images}
                    )(state)
                    self.assertIsNotNone(condition)
                    expected = ["img_1", "img_0"] if uses_all_images else ["img_1"]
                    self.assertEqual(
                        [item["image_id"] for item in condition.spec["structure_input_order"]],
                        expected,
                    )
                    self.assertEqual(len(backend.images), len(expected))
                    self.assertEqual(backend.images[0], base_bytes)
                    if uses_all_images:
                        self.assertEqual(backend.images[1], task.images[0].data)
                    self.assertEqual(cost.structure_model_calls, 1)
                    self.assertGreater(trace.latency, 0)

    def test_structure_overlay_is_registered_to_edit_base(self):
        task = request("structure-overlay")
        svg = (
            '<svg width="160" height="100" viewBox="0 0 160 100">'
            '<rect x="16" y="25" width="48" height="50" fill="none" stroke="black"/>'
            "</svg>"
        )
        with tempfile.TemporaryDirectory() as temp:
            raw = Path(temp) / "raw.png"
            overlay = Path(temp) / "overlay.png"
            render_sketch("svg", svg, raw, 160, 100)
            _build_structure_guide(
                task.images[0].data,
                raw,
                overlay,
                mode="overlay",
                opacity=0.68,
            )
            with Image.open(overlay) as rendered:
                self.assertEqual(rendered.size, (160, 100))
                self.assertNotEqual(
                    rendered.convert("RGB").getpixel((16, 25)),
                    (255, 255, 255),
                )

    def test_fixed_structure_workflow_runs_code_sketch_without_skill_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = build_runtime(root).run(
                request("preserve-fallback"),
                output_dir=str(root / "runs"),
                workflow_name="StructurePE",
            )
        self.assertIsNone(result.workflow_result.constraint_set)
        self.assertEqual(result.payload["route"]["selected_workflow"], "StructurePE")
        fallbacks = [
            item
            for item in result.workflow_result.trace
            if getattr(item, "primitive", "") == "WorkflowFallback"
        ]
        self.assertEqual(fallbacks, [])
        self.assertIsNotNone(result.workflow_result.structure_condition)

    def test_svg_contract_excludes_obsolete_gradient_and_marker_render_paths(self):
        for content in (
            '<linearGradient id="paint"/>',
            '<marker id="arrow"/>',
            '<rect width="20" height="20" fill="url(#paint)"/>',
            '<path d="M 0 0 Q 20 10 20 20"/>',
            '<rect width="20" height="20" transform="rotate(20)"/>',
        ):
            with self.subTest(content=content), self.assertRaises(ValueError):
                sanitize_svg(f'<svg width="160" height="100">{content}</svg>')

    def test_formal_svg_shapes_still_render_without_browser(self):
        from PIL import Image

        svg = sanitize_svg(
            '<svg width="160" height="100">'
            '<rect x="10" y="10" width="50" height="50" fill="black"/>'
            '<line x1="20" y1="80" x2="120" y2="80" stroke="black"/>'
            '</svg>'
        )
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "guide.png"
            with patch.dict("os.environ", {"EDITROUTER_BROWSER_RENDERING": "0"}):
                renderer = render_sketch("svg", svg, path, 160, 100)
            self.assertEqual(renderer, "pillow_svg")
            with Image.open(path) as image:
                self.assertEqual(image.size, (160, 100))
                self.assertEqual(image.convert("L").getextrema(), (0, 255))

    def test_no_information_gap_never_queries_search(self):
        backend = SimpleNamespace(
            name="must-not-call", text=lambda *a, **k: self.fail("unexpected search")
        )
        state = SimpleNamespace(
            execution_guidance="",
            task_analysis=SimpleNamespace(unresolved_gaps=[]), request=request()
        )
        values, trace, cost = SearchEvidence(backend)(state)
        self.assertEqual(values, [])
        self.assertEqual(trace.status, "no_op")
        self.assertEqual(cost.search_calls, 0)

    def test_rejected_search_is_saved_and_failed_calls_are_counted(self):
        class Reject:
            name = "reject"
            last_usage = {"prompt_tokens": 5}

            def think_json_messages(self, messages):
                return {
                    "candidates": [{"index": 0, "relevant": False, "confidence": 0.99}]
                }

        from harnessedit.schemas import InformationGap

        with tempfile.TemporaryDirectory() as temp:
            task = request("reject-search")
            profiled = build_runtime(Path(temp)).analyze(task)[0]
            state = SimpleNamespace(
                execution_guidance="",
                request=task,
                run_dir=temp,
                task_profile=profiled.task_profile,
                task_analysis=replace(
                    profiled.task_analysis,
                    unresolved_gaps=[
                        InformationGap("fact", "unknown fact", "g1", modality="text")
                    ],
                ),
            )
            with capture_attempt_costs() as costs:
                items, trace, cost = SearchEvidence(FakeSearchBackend(), selector_backend=Reject())(state)
            self.assertEqual(items, [])
            self.assertEqual(trace.status, "unavailable")
            self.assertEqual((cost.search_calls, cost.llm_calls), (1, 1))
            self.assertTrue((Path(temp) / "evidence/search_evidence.json").is_file())
            self.assertEqual(sum(item.search_calls for item in costs), 1)
            self.assertEqual(sum(item.llm_calls for item in costs), 1)

    def test_reused_workflow_restores_repair_budget_after_fallback(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = build_runtime(root, verify_pass=False)
            workflow = build_workflow(
                "StructurePE",
                runtime.skill_bank,
                mllm=runtime.mllm,
                generator_node=runtime.generator_node,
                config={
                    "max_pe_calls": 11,
                    "max_generator_calls": 2,
                    "max_repairs": 1,
                    "verify_policy": "required",
                },
                structure_backend=FakeStructureBackend(),
                structure_config={"enabled": True, "renderer_enabled": True},
            )
            first = request("first")
            profiled, buckets = runtime.analyze(first)
            result = workflow.run(
                first,
                profiled.task_profile,
                profiled.task_analysis,
                profiled.signature_result,
                buckets,
                run_dir=str(root / "first"),
            )
            self.assertEqual(result.generator_cost.edit_calls, 2)
            profile = replace(profiled.task_profile, task_family="layout_structure")
            signature = SignatureResult(
                replace(
                    profiled.signature_result.signature,
                    structure_control_need=Need("high", "explicit layout", 1.0),
                )
            )
            second = request("second")
            result = workflow.run(
                second,
                profile,
                profiled.task_analysis,
                signature,
                buckets,
                run_dir=str(root / "second"),
            )
            self.assertEqual(result.generator_cost.edit_calls, 2)
            self.assertEqual(result.repair_count, 1)


    def test_active_capability_similarity_does_not_reward_shared_none_dimensions(self):
        with tempfile.TemporaryDirectory() as temp:
            original = (
                build_runtime(Path(temp))
                .analyze(request())[0]
                .signature_result.signature
            )
        low = {
            name: Need("none", "no need", 1.0)
            for name in original.values()
            if name != "verification_need"
        }
        first = replace(
            original,
            **{**low, "external_evidence_need": Need("high", "fact missing", 1.0)},
        )
        second = replace(
            original, **{**low, "structure_control_need": Need("high", "layout", 1.0)}
        )
        self.assertLess(signature_similarity(first, second), 0.5)







if __name__ == "__main__":
    unittest.main()
