from __future__ import annotations

import json
import base64
import hashlib
import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from harnessedit.artifacts import expand_run_artifact
from harnessedit.config import load_project_config
from harnessedit.primitives import AssembleInput, GroundTarget
from harnessedit.registries import WORKFLOW_IDS, WORKFLOW_NAMES, build_workflow_registry
from harnessedit.schemas import (
    ConstraintSet,
    EditState,
    EvidenceItem,
    ImageRoleBinding,
    Need,
    PEImage,
    GoalResult,
    ReasonedEffect,
    ReasonResult,
    SignatureResult,
    SkillGuidance,
    StructureCondition,
    TaskProfile,
    VerificationNeed,
    Ambiguity,
)
from harnessedit.testing import FakeVLMBackend
from harnessedit.workflows.factory import WORKFLOW_CLASSES, build_workflow
from tests.helpers import build_runtime, request


class WorkflowArtifactTests(unittest.TestCase):
    def test_registry_rejects_required_verify_without_budget(self) -> None:
        config = load_project_config(Path(__file__).resolve().parents[1] / "configs")
        changed = {name: dict(values) for name, values in config.workflows.items()}
        changed["EvidencePE"].update(max_pe_calls=2, verify_policy="required")
        with self.assertRaisesRegex(ValueError, "below mandatory topology"):
            build_workflow_registry(changed)

    def test_registry_has_nine_workflows_with_stable_ids(self) -> None:
        root = Path(__file__).resolve().parents[1]
        config = load_project_config(root / "configs")
        registry = build_workflow_registry(config.workflows)
        self.assertEqual(set(registry.names()), set(WORKFLOW_IDS))
        self.assertEqual(
            {item.name: item.workflow_id for item in registry.values()},
            WORKFLOW_IDS,
        )
        self.assertEqual(WORKFLOW_IDS, dict(zip(WORKFLOW_IDS, ("W0", "W1", "W2", "W3", "W4", "W5", "W7", "W8", "W9"))))
        self.assertEqual(set(WORKFLOW_NAMES), set(WORKFLOW_IDS))
        self.assertEqual(set(WORKFLOW_CLASSES), set(WORKFLOW_IDS))
        import harnessedit.workflows as workflows

        self.assertEqual(
            set(workflows.__all__), {cls.__name__ for cls in WORKFLOW_CLASSES.values()}
        )
        self.assertTrue(all(cls.name == name for name, cls in WORKFLOW_CLASSES.items()))
        with self.assertRaisesRegex(ValueError, "workflow config mismatch"):
            build_workflow_registry({**config.workflows, "RepairPE": {}})
        with self.assertRaisesRegex(ValueError, "workflow config mismatch"):
            build_workflow_registry(
                {name: values for name, values in config.workflows.items() if name != "HybridPE"}
            )
        self.assertTrue(config.default["search"]["enabled"])
        self.assertEqual(config.default["search"]["default"], "serper_search")
        self.assertTrue(config.default["search"]["default_params"]["adaptive_modalities"])
        self.assertEqual(config.default["search"]["default_params"]["max_conditions"], 4)
        search_defaults = config.default["search"]["default_params"]
        self.assertEqual(search_defaults["candidate_pool_size"], 3)
        self.assertFalse(search_defaults["planner_uses_images"])
        self.assertEqual(search_defaults["fetch_pages"], "auto")
        self.assertEqual(search_defaults["max_candidate_pool_size"], 6)
        self.assertEqual(search_defaults["max_seconds"], 300)
        self.assertTrue(search_defaults["progress"])
        self.assertTrue(config.default["structure"]["enabled"])
        self.assertEqual(
            config.default["structure"]["backend"], "qwen3_vl_structure"
        )
        self.assertEqual(
            config.default["structure"]["base_url"], "http://127.0.0.1:8011/v1"
        )
        self.assertEqual(config.default["structure"]["max_repair_attempts"], 1)
        self.assertEqual(config.default["structure"]["sketch_type"], "layout_v1")
        self.assertEqual(config.default["structure"]["guide_mode"], "raw")
        self.assertFalse(config.default["structure"]["enable_thinking"])


    def test_service_endpoint_environment_keeps_judge_on_the_worker_vlm(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with patch.dict(
            "os.environ",
            {
                "EDITROUTER_VLM_BASE_URL": "http://127.0.0.1:8031/v1/",
                "EDITROUTER_GENERATOR_BASE_URL": "http://127.0.0.1:8028/v1/",
                "EDITROUTER_JUDGE_BASE_URLS": "http://127.0.0.1:9011/v1,http://127.0.0.1:9021/v1",
            },
        ):
            config = load_project_config(root / "configs")
        for section in ("signature_llm", "mllm", "structure"):
            self.assertEqual(
                config.default[section]["base_url"],
                "http://127.0.0.1:8031/v1",
            )
        self.assertNotIn("base_urls", config.default["evaluator"])
        self.assertEqual(config.default["evaluator"]["base_url"], "http://127.0.0.1:8031/v1")
        self.assertEqual(config.default["evaluator"]["model"], "Qwen3.8-27B")
        self.assertEqual(
            config.generators["qwen_image_edit_local"]["base_url"],
            "http://127.0.0.1:8028/v1",
        )


    def test_service_group_environment_resolves_matching_endpoint_pair(self) -> None:
        root = Path(__file__).resolve().parents[1]
        with patch.dict(
            "os.environ",
            {
                "EDITROUTER_SERVICE_GROUP": "3",
                "EDITROUTER_VLM_BASE_URL": "",
                "EDITROUTER_GENERATOR_BASE_URL": "",
                "EDITROUTER_SERVICE_HOST": "127.0.0.1",
                "EDITROUTER_VLM_BASE_PORT": "8011",
                "EDITROUTER_GENERATOR_BASE_PORT": "8008",
                "EDITROUTER_SERVICE_PORT_STRIDE": "10",
            },
        ):
            config = load_project_config(root / "configs")
        self.assertEqual(config.default["signature_llm"]["base_url"], "http://127.0.0.1:8041/v1")
        self.assertEqual(
            config.generators["qwen_image_edit_local"]["base_url"],
            "http://127.0.0.1:8038/v1",
        )


    def test_grounded_edit_keeps_only_the_user_images(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            result = runtime.run(
                request("local-edit"),
                output_dir=str(Path(temp) / "runs"),
                workflow_name="GroundedPE",
            )
            self.assertEqual(result.workflow_result.status, "completed")
            self.assertTrue(result.workflow_result.target_bindings.bindings)
            self.assertEqual(len(result.workflow_result.generator_input.images), 1)
            self.assertEqual(len(WORKFLOW_CLASSES), 9)
            self.assertNotIn("RegionPE", WORKFLOW_CLASSES)


    def test_structure_code_sketch_does_not_invoke_guidance_skill(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = build_runtime(root)
            task = request("structure-independent")
            profiled, buckets = runtime.analyze(task)
            signature = replace(
                profiled.signature_result.signature,
                structure_control_need=Need("high", "explicit layout", 1.0),
                verification_need=VerificationNeed(
                    "high", "check spatial layout", 1.0, ["spatial_relation", "guide_leakage"]
                ),
            )
            profiled = replace(
                profiled,
                task_profile=TaskProfile(
                    "layout_structure",
                    profiled.task_profile.operation_group,
                    profiled.task_profile.input_mode,
                    {
                        "task_family": 1.0,
                        "operation_group": 1.0,
                        "input_mode": 1.0,
                    },
                ),
                signature_result=SignatureResult(signature),
            )
            buckets = runtime.bucketizer.bucketize(profiled.task_profile)
            route = runtime.router.manual_decision(
                task,
                profiled.task_profile,
                profiled.task_analysis,
                profiled.signature_result,
                buckets,
                "StructurePE",
            )
            result = runtime.execute_analyzed(
                task,
                profiled,
                buckets,
                route,
                output_dir=str(root / "runs"),
                seed=0,
            )
            primitives = [
                item.primitive
                for item in result.workflow_result.trace
                if getattr(item, "stage", "") == "primitive"
            ]
            self.assertNotIn("ConsultSkill", primitives)
            self.assertIsNotNone(result.workflow_result.structure_condition)
            self.assertEqual(result.workflow_result.structure_condition.sketch_type, "svg")
            self.assertTrue(result.workflow_result.structure_condition.validation["valid"])
            self.assertEqual(result.workflow_result.generator_input.images[0].producer, "user")
            self.assertEqual(result.workflow_result.generator_input.images[-1].producer, "ConstructStructure")
            condition = result.workflow_result.structure_condition
            self.assertTrue(Path(condition.code_path).is_file())
            self.assertTrue(Path(condition.image.provenance["plan_path"]).is_file())
            self.assertIn(condition.render_prompt, result.workflow_result.final_prompt)


    def test_structure_html_plan_reaches_the_fixed_editor_as_a_rendered_reference(self):
        class HTMLSketch:
            name = "html_sketch"
            last_usage = {"prompt_tokens": 8, "completion_tokens": 16}

            def think_json(self, prompt, images=None):
                return {
                    "sketch_type": "html_css",
                    "code": (
                        '<html><body style="margin:0;padding:0;width:160px;height:100px">'
                        '<div style="position:absolute;left:16px;top:25px;width:48px;'
                        'height:50px;border:2px solid black">NEW</div></body></html>'
                    ),
                    "render_prompt": "Follow the exact NEW label position in the rendered sketch.",
                }

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = build_runtime(root)
            runtime.structure_backend = HTMLSketch()
            runtime.structure_config["sketch_type"] = "html_css"
            task = replace(request("structure-html"), text_instruction="Add the text 'NEW' to the left square.")
            with patch.dict("os.environ", {"EDITROUTER_BROWSER_RENDERING": "0"}):
                result = runtime.run(task, workflow_name="StructurePE", output_dir=str(root / "runs"))
            self.assertEqual(result.workflow_result.status, "completed")
            self.assertEqual(result.workflow_result.workflow, "StructurePE")
            condition = result.workflow_result.structure_condition
            self.assertEqual(condition.sketch_type, "html_css")
            self.assertEqual(Path(condition.code_path).suffix, ".html")
            self.assertEqual(condition.validation["renderer"], "pillow_html_css")
            generator_input = result.workflow_result.generator_input
            self.assertEqual(generator_input.images[1].path, condition.image.path)
            self.assertIn(condition.render_prompt, generator_input.prompt)
            self.assertEqual(result.workflow_result.generator_cost.edit_calls, 1)


    def test_structure_exhausted_repairs_keep_the_edit_and_account_for_all_calls(self):
        class BrokenSketch:
            name = "broken_sketch"
            last_usage = {"prompt_tokens": 8, "completion_tokens": 16}

            def __init__(self):
                self.calls = 0

            def think_json(self, prompt, images=None):
                self.calls += 1
                return {"sketch_type": "svg", "code": "not renderable"}

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = build_runtime(root)
            backend = BrokenSketch()
            runtime.structure_backend = backend
            runtime.structure_config["max_repair_attempts"] = 2
            result = runtime.run(
                request("structure-failure"), workflow_name="StructurePE",
                output_dir=str(root / "runs"),
            )
            self.assertEqual(result.payload["route"]["selected_workflow"], "StructurePE")
            self.assertEqual(result.workflow_result.workflow, "StructurePE")
            self.assertEqual(result.workflow_result.status, "completed")
            self.assertIsNone(result.workflow_result.structure_condition)
            self.assertEqual(backend.calls, 3)
            self.assertEqual(result.workflow_result.pe_cost.structure_model_calls, 3)
            self.assertEqual(result.workflow_result.pe_cost.renderer_calls, 0)
            self.assertEqual(result.workflow_result.generator_cost.edit_calls, 1)
            structure_trace = next(
                trace for trace in result.workflow_result.trace
                if getattr(trace, "primitive", "") == "ConstructStructure"
            )
            self.assertEqual(structure_trace.status, "fallback")
            self.assertGreater(structure_trace.latency, 0)
            self.assertTrue(Path(structure_trace.details["validation_path"]).is_file())


    def test_structure_repairs_renderer_incompatible_svg_before_generation(self) -> None:
        class RepairingSketch:
            name = "repairing_sketch"
            last_usage = {"prompt_tokens": 8, "completion_tokens": 16}

            def __init__(self) -> None:
                self.calls = 0

            def think_json(self, prompt, images=None):
                del prompt
                self.calls += 1
                from PIL import Image
                import io

                with Image.open(io.BytesIO(images[0])) as opened:
                    width, height = opened.size
                transform = ' transform="rotate(30)"' if self.calls == 1 else ""
                return {
                    "reasoning": ["place the requested structure"],
                    "sketch_type": "svg",
                    "records": [
                        {
                            "id": "g1",
                            "kind": "entity",
                            "name": "target",
                            "count": 1,
                            "details": "left region",
                        }
                    ],
                    "code": (
                        f'<svg width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
                        f'<rect x="16" y="25" width="48" height="50"'
                        f'{transform} fill="none" stroke="black"/></svg>'
                    ),
                    "render_prompt": "Follow the requested target geometry.",
                }

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = build_runtime(root)
            task = request("structure-repair")
            profiled, buckets = runtime.analyze(task)
            profiled = replace(
                profiled,
                task_profile=TaskProfile(
                    "layout_structure",
                    profiled.task_profile.operation_group,
                    profiled.task_profile.input_mode,
                    {
                        "task_family": 1.0,
                        "operation_group": 1.0,
                        "input_mode": 1.0,
                    },
                ),
                signature_result=SignatureResult(
                    replace(
                        profiled.signature_result.signature,
                        structure_control_need=Need("high", "explicit layout", 1.0),
                    )
                ),
            )
            backend = RepairingSketch()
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
                structure_backend=backend,
                structure_config={
                    "enabled": True,
                    "renderer_enabled": True,
                    "max_repair_attempts": 1,
                    "guide_mode": "raw",
                },
            )
            result = workflow.run(
                task,
                profiled.task_profile,
                profiled.task_analysis,
                profiled.signature_result,
                buckets,
                run_dir=str(root / "run"),
            )
            self.assertEqual(result.workflow, "StructurePE")
            self.assertEqual(backend.calls, 2)
            self.assertIsNotNone(result.structure_condition)
            self.assertEqual(result.structure_condition.repair_count, 1)
            self.assertEqual(
                result.structure_condition.validation["construction"],
                "code_sketch_repair",
            )
            self.assertEqual(
                result.structure_condition.validation["guide_mode"],
                "raw",
            )


    def test_skill_documents_cover_text_count_and_spatial_edits(self) -> None:
        instructions = [
            ("Replace the text 'OLD' with 'NEW'.", "text_rendering"),
            ("Add two white goats on the left.", "quantity_counting"),
        ]
        for index, (instruction, skill) in enumerate(instructions):
            with self.subTest(skill=skill), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                runtime = build_runtime(root)
                result = runtime.run(
                    replace(request(f"skill-specialist-{index}"), text_instruction=instruction),
                    workflow_name="SkillGuidedPE", output_dir=str(root / "runs"),
                )
                self.assertEqual(result.workflow_result.workflow, "SkillGuidedPE")
                details = expand_run_artifact(result.payload, result.paths["result_path"])
                self.assertEqual(details["workflow_outputs"]["skills"][0]["skill_id"], skill)


    def test_skill_bank_contains_only_edit_guidance(self) -> None:
        root = Path(__file__).resolve().parents[1]
        config = load_project_config(root / "configs")
        from harnessedit.knowledge.skill_bank import SkillBank

        bank = SkillBank.from_config(config.skills)
        self.assertEqual(
            set(bank.available("guidance")),
            {
                "identity_form_preservation",
                "physical_effect_consistency",
                "attribute_binding",
                "style_appearance_consistency",
                "text_rendering",
                "quantity_counting",
                "spatial_layout",
                "state_evolution", "viewpoint_geometry", "component_assembly", "rule_solution",
            },
        )
        self.assertEqual(bank.available("condition"), [])
        self.assertEqual(len(bank.manifest()), 11)
        self.assertTrue(all(set(row) == {"skill_id", "description"} for row in bank.manifest()))
        bank.max_guidance_skills = 2
        selected = bank.select(["attribute_binding", "attribute_binding", "text_rendering", "spatial_layout"])
        self.assertEqual([skill.name for skill in selected], ["attribute_binding", "text_rendering"])


    def test_missing_configured_skill_is_not_silently_ignored(self) -> None:
        from harnessedit.knowledge.skill_bank import SkillBank

        with tempfile.TemporaryDirectory() as temp:
            config = {"guidance_skills": {"items": {"absent": {"source_path": str(Path(temp) / "absent.md")}}}}
            with self.assertRaisesRegex(FileNotFoundError, "configured editing skill not found"):
                SkillBank.from_config(config)
            config["guidance_skills"]["enabled"] = False
            self.assertEqual(SkillBank.from_config(config).manifest(), [])


    def test_ground_target_drops_low_confidence_coordinates(self) -> None:
        class LowConfidenceGrounding(FakeVLMBackend):
            def think_json_messages(self, messages):
                system = str(messages[0].get("content") or "")
                if "Ground image-edit targets" in system:
                    return {
                        "bindings": [
                            {
                                "goal_id": "g1",
                                "status": "bound",
                                "image_id": "img_0",
                                "target": "left blue square",
                                "region_description": "uncertain location",
                                "bbox": [0.1, 0.2, 0.4, 0.8],
                                "point": [0.25, 0.5],
                                "confidence": 0.2,
                            }
                        ],
                        "unbound_goal_ids": [],
                    }
                return super().think_json_messages(messages)

        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            task = request("low-grounding")
            profiled, _ = runtime.analyze(task)
            bindings, _, _ = GroundTarget(LowConfidenceGrounding())(
                task, profiled.task_analysis
            )
            self.assertEqual(bindings.bindings[0].status, "ambiguous")
            self.assertEqual(bindings.bindings[0].bbox, [])
            self.assertEqual(bindings.bindings[0].point, [])
            self.assertEqual(bindings.unbound_goal_ids, ["g1"])


class AssembleInputTests(unittest.TestCase):
    class Backend:
        name = "recording_rewrite"
        last_usage = {"prompt_tokens": 11, "completion_tokens": 7}

        def __init__(self, response):
            self.response = response
            self.messages = []

        def think_json_messages(self, messages):
            self.messages.append(messages)
            if isinstance(self.response, Exception):
                raise self.response
            return self.response

    def _state(self, root, task=None):
        runtime = build_runtime(root)
        task = task or request("assemble")
        profiled, buckets = runtime.analyze(task)
        return EditState(
            request=task, task_profile=profiled.task_profile,
            task_analysis=profiled.task_analysis, task_signature=profiled.signature_result,
            profile_buckets=buckets, run_dir=str(root / "run"),
        ), runtime

    def test_vlm_sees_every_editor_image_in_the_same_order_and_receives_pe_context(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            state, runtime = self._state(root, request("assembly-order", image_count=2))
            buffer = io.BytesIO()
            Image.new("RGB", (160, 100), "blue").save(buffer, format="PNG")
            base_data = buffer.getvalue()
            state.request = replace(state.request, images=[
                state.request.images[0],
                replace(state.request.images[1], data=base_data, sha256=hashlib.sha256(base_data).hexdigest()),
            ])
            state.task_analysis = replace(state.task_analysis, image_roles=[
                ImageRoleBinding("img_0", "appearance_reference", "user reference", 1.0),
                ImageRoleBinding("img_1", "edit_base", "base to edit", 1.0),
            ])
            paths = []
            for name, color in (("search", "red"), ("structure", "green")):
                path = root / f"{name}.png"
                Image.new("RGB", (160, 100), color).save(path, format="PNG")
                paths.append(path)
            state.evidence_items = [
                EvidenceItem("image", "Xiaomi YU7 visual reference", "evidence_reference", local_path=str(paths[0]), provenance={"entity": "Xiaomi YU7", "goal_id": "g1"}),
                EvidenceItem("text", "The verified host city is Paris.", "factual_evidence", source_url="https://example.invalid/official", provenance={"goal_id": "g1"}),
            ]
            state.constraint_set = ConstraintSet(["edit only the intended target"], ["preserve bystanders"], [], ["do not redesign the background"])
            state.reason_result = ReasonResult([ReasonedEffect("adjust only the target contact shadow")])
            skill = runtime.skill_bank.get("attribute_binding")
            state.skill_guidance = [SkillGuidance(skill.name, skill.version, skill.stage, skill.instructions, "binding risk")]
            state.structure_condition = StructureCondition("svg", "structure.svg", PEImage("structure", "structure_guide", "ConstructStructure", str(paths[1]), "", 160, 100), "sketch", render_prompt="use the requested two-line layout")
            rewritten = "Edit Image 1 using the Xiaomi YU7 appearance in Image 3; write Paris on the sign and preserve bystanders."
            backend = self.Backend({"rewritten_prompt": rewritten})
            value, trace, cost = AssembleInput(backend)(state)
            content = backend.messages[0][1]["content"]
            received = [base64.b64decode(item["image_url"]["url"].split(",", 1)[1]) for item in content if item["type"] == "image_url"]
            context = json.loads(next(item["text"] for item in content if item["type"] == "text"))
            self.assertEqual(received, [item.data for item in value.images])
            self.assertEqual(received[0], base_data)
            self.assertEqual([item.image_id for item in value.images[:2]], ["img_1", "img_0"])
            self.assertEqual([item["image_number"] for item in context["images"]], [1, 2, 3, 4])
            self.assertEqual(context["images"][0]["original_position"], 2)
            self.assertEqual(context["images"][1]["original_position"], 1)
            self.assertEqual(context["evidence"][0]["image_number"], 3)
            self.assertIn("Paris", context["evidence"][1]["content"])
            self.assertEqual(context["skills"][0]["instructions"], skill.instructions)
            self.assertEqual(context["structure"]["render_prompt"], state.structure_condition.render_prompt)
            self.assertEqual(context["reasoning"]["necessary_effects"][0]["effect"], "adjust only the target contact shadow")
            self.assertEqual(trace.details["assembly_mode"], "vlm_rewrite")
            self.assertEqual((cost.vlm_calls, cost.input_tokens, cost.output_tokens), (1, 11, 7))
            self.assertTrue(value.prompt.startswith(rewritten))
            self.assertNotIn("IMAGE ROLE BINDING", value.prompt)
            self.assertNotIn(state.request.text_instruction, value.prompt)
            self.assertNotIn("SKILL-GUIDED EDIT:", value.prompt)

    def test_rewrite_omissions_preserve_literal_text_and_count_scope(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self._state(Path(temp))
            state.task_analysis = replace(state.task_analysis, requirements={
                "text_changes": [{"goal_id": "g1", "operation": "replace", "old_text": "OLD", "new_text": "AAAI 2027"}],
                "counts": [{"goal_id": "g1", "value": 2, "scope": "add", "target": "birds"}],
                "relations": [],
            })
            backend = self.Backend({"rewritten_prompt": "Update the sign and add birds above it."})
            value, trace, _ = AssembleInput(backend)(state)
            self.assertIn("AAAI 2027", value.prompt)
            self.assertIn("add exactly 2 birds", value.prompt)
            self.assertNotIn("final total must be", value.prompt)
            self.assertEqual(trace.details["guard_count"], 2)

    def test_evidence_rewrite_resolves_a_question_without_copying_it_into_final_text(self):
        with tempfile.TemporaryDirectory() as temp:
            instruction = "Write the verified host city of ICLR 2025 on the sign; preserve its position."
            state, _ = self._state(Path(temp), replace(request("assembly-fact"), text_instruction=instruction))
            state.evidence_items = [EvidenceItem("text", "Verified host city: Singapore.", "factual_evidence", source_url="https://example.invalid/official")]
            rewritten = 'Replace the sign lettering with exactly "Singapore"; keep the sign position, material and background unchanged.'
            backend = self.Backend({"rewritten_prompt": rewritten})
            value, trace, _ = AssembleInput(backend)(state)
            content = backend.messages[0][1]["content"]
            context = json.loads(next(item["text"] for item in content if item["type"] == "text"))
            self.assertEqual(context["instruction"], instruction)
            self.assertIn("Singapore", context["evidence"][0]["content"])
            self.assertIn('"Singapore"', value.prompt)
            self.assertNotIn("host city of ICLR 2025", value.prompt)
            self.assertEqual(trace.details["assembly_mode"], "vlm_rewrite")

    def test_rewrite_keeps_solved_answers_but_not_unresolved_or_conflicting_guesses(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self._state(Path(temp))
            state.task_analysis = replace(state.task_analysis, requirements={
                "counts": [{"goal_id": "g1", "value": 2, "scope": "final", "target": "blocks"}]})
            state.reason_result = ReasonResult([], goal_results=[
                GoalResult("g1", "solved", "There must be three blocks", requirements={
                    "counts": [{"goal_id": "g1", "value": 3, "scope": "final", "target": "blocks"}]}),
                GoalResult("g2", "solved", "Use route 1 to 2 to 4", ["Draw the route in red"]),
                GoalResult("g3", "unresolved", "Maybe the answer is 42"),
            ])
            for response in ({"rewritten_prompt": "Update the image."}, {"rewritten_prompt": ""}):
                with self.subTest(response=response):
                    backend = self.Backend(response)
                    value, _, _ = AssembleInput(backend)(state)
                    self.assertIn("Use route 1 to 2 to 4", value.prompt)
                    self.assertIn("Draw the route in red", value.prompt)
                    self.assertIn("exactly 2 blocks", value.prompt)
                    self.assertNotIn("three blocks", value.prompt)
                    self.assertNotIn("Maybe the answer is 42", value.prompt)
                    self.assertEqual(len(backend.messages), 1)

    def test_visible_text_that_mentions_an_image_number_is_not_a_reference_error(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self._state(Path(temp))
            state.task_analysis = replace(state.task_analysis, requirements={
                "text_changes": [{"goal_id": "g1", "operation": "add", "old_text": "", "new_text": "Image 99"}],
                "counts": [], "relations": [],
            })
            value, trace, _ = AssembleInput(self.Backend({"rewritten_prompt": 'On Image 1, write "Image 99" on the sign.'}))(state)
            self.assertEqual(trace.details["assembly_mode"], "vlm_rewrite")
            self.assertIn('"Image 99"', value.prompt)

    def test_bad_rewrites_fall_back_once_without_losing_context_or_cost(self):
        responses = [
            {"rewritten_prompt": ""}, {"rewritten_prompt": {"invalid": "shape"}},
            {"rewritten_prompt": "Edit Image 8."}, RuntimeError("rewrite unavailable"),
        ]
        for response in responses:
            with self.subTest(response=response), tempfile.TemporaryDirectory() as temp:
                state, _ = self._state(Path(temp))
                state.evidence_items = [EvidenceItem("text", "Verified answer: Paris", "factual_evidence")]
                backend = self.Backend(response)
                value, trace, cost = AssembleInput(backend)(state)
                self.assertEqual(len(backend.messages), 1)
                self.assertEqual(cost.vlm_calls, 1)
                self.assertEqual(trace.details["assembly_mode"], "deterministic_fallback")
                self.assertTrue(trace.error)
                self.assertIn("Verified answer: Paris", value.prompt)
                self.assertIn(state.request.text_instruction, value.prompt)

    def test_passthrough_avoids_model_call_but_repair_uses_rewrite_feedback(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self._state(Path(temp))
            backend = self.Backend({"rewritten_prompt": "Keep the target shape in place while changing only its color."})
            primitive = AssembleInput(backend)
            _, initial_trace, initial_cost = primitive(state, passthrough=True)
            self.assertEqual(backend.messages, [])
            self.assertEqual(initial_cost.vlm_calls, 0)
            state.history.append(initial_trace)
            _, trace, _ = primitive(state, passthrough=True, repair_additions=["restore the original target position"])
            content = backend.messages[0][1]["content"]
            context = json.loads(next(item["text"] for item in content if item["type"] == "text"))
            self.assertEqual(context["verified_corrections"], ["restore the original target position"])
            self.assertEqual(trace.attempt_index, 1)
            self.assertEqual(trace.details["assembly_mode"], "vlm_rewrite")

    def test_missing_selected_reference_fails_before_model_or_generation(self):
        with tempfile.TemporaryDirectory() as temp:
            state, _ = self._state(Path(temp))
            state.evidence_items = [EvidenceItem("image", "reference", "evidence_reference", local_path=str(Path(temp) / "missing.png"))]
            backend = self.Backend({"rewritten_prompt": "unused"})
            with self.assertRaises(FileNotFoundError):
                AssembleInput(backend)(state)
            self.assertEqual(backend.messages, [])


from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from harnessedit.router.workflow_plan import PRIMARY, fixed_plan, hybrid_plan
from harnessedit.schemas import Need
from harnessedit.workflows.factory import build_workflow
from tests.helpers import build_runtime, request


class WorkflowContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.runtime = build_runtime(self.root / 'memory')

    def test_each_fixed_workflow_has_exactly_one_core_and_one_generation(self):
        for name in ('DirectPE', *PRIMARY):
            with self.subTest(workflow=name):
                result = self.runtime.run(request(name), output_dir=str(self.root), workflow_name=name,
                                          evaluate_outcome=False).workflow_result
                self.assertEqual(result.status, 'completed', result.error)
                steps = [t.primitive for t in result.trace if t.stage == 'primitive']
                self.assertEqual(steps, ([PRIMARY[name]] if name in PRIMARY else []) + ['AssembleInput'])
                self.assertEqual(len(result.generator_traces), 1)
                self.assertIsNone(result.verification)

    def test_core_failure_does_not_run_a_different_enhancement(self):
        with patch('harnessedit.primitives.consult_skill.ConsultSkill.__call__', side_effect=ValueError('fixture')):
            result = self.runtime.run(request('failed-skill'), output_dir=str(self.root), workflow_name='SkillGuidedPE',
                                      evaluate_outcome=False).workflow_result
        self.assertEqual(result.status, 'completed', result.error)
        self.assertEqual([t.primitive for t in result.trace if t.stage == 'primitive'], ['ConsultSkill', 'AssembleInput'])
        self.assertEqual(len(result.generator_traces), 1)
        self.assertEqual(result.workflow, 'SkillGuidedPE')
        self.assertFalse(any(getattr(t, "primitive", "") == "ConsultSkill" and t.status == "completed" for t in result.trace))

    def test_skill_load_does_not_invoke_a_selector_model(self):
        self.runtime.router._skill_id = lambda *args: "style_appearance_consistency"
        with patch.object(self.runtime.mllm, 'think_json_messages', wraps=self.runtime.mllm.think_json_messages) as calls:
            result = self.runtime.run(request('bound-skill', image_count=2), output_dir=str(self.root), workflow_name='SkillGuidedPE',
                                      evaluate_outcome=False).workflow_result
        systems = [str(call.args[0][0]['content']) for call in calls.call_args_list]
        self.assertFalse(any('strategic Skill Router' in text for text in systems))
        self.assertTrue(any(getattr(t, "primitive", "") == "ConsultSkill" and t.status == "completed" for t in result.trace))
        self.assertFalse(any(getattr(t, "primitive", "") == "Reason" for t in result.trace))

    def test_ground_and_reason_form_a_valid_two_core_hybrid(self):
        q = request('hybrid-ground-reason')
        profiled, _ = self.runtime.analyze(q)
        signature = replace(profiled.signature_result, signature=replace(profiled.signature_result.signature,
            target_grounding_need=Need('high', 'second of identical targets', .9),
            reasoning_need=Need('high', 'derive its target state', .9)))
        from tests.helpers import inference_analysis
        analysis = replace(inference_analysis(profiled.task_analysis),
            ambiguities=[Ambiguity('instance', 'Select the second of identical targets', ['g1'])])
        fixed = {n: fixed_plan(n, signature, analysis) for n in ('GroundedPE', 'ReasonedPE')}
        plan = hybrid_plan(fixed, signature, analysis)
        self.assertEqual(plan.primitives, ('GroundTarget', 'Reason', 'AssembleInput'))
        self.assertIsNone(plan.equivalent_workflow)

    def test_hybrid_executes_only_the_compiled_pair(self):
        q = request('hybrid')
        profiled, buckets = self.runtime.analyze(q)
        flow = build_workflow('HybridPE', self.runtime.skill_bank, mllm=self.runtime.mllm,
            generator_node=self.runtime.generator_node, config={'planned_primitives': ['GroundTarget', 'Reason', 'AssembleInput'],
            'max_pe_calls': 3, 'max_generator_calls': 1, 'verify_policy': 'never'})
        result = flow.run(q, profiled.task_profile, profiled.task_analysis, profiled.signature_result,
                          buckets, run_dir=str(self.root / 'hybrid'))
        self.assertEqual(result.status, 'completed', result.error)
        self.assertEqual([t.primitive for t in result.trace if t.stage == 'primitive'], ['GroundTarget', 'Reason', 'AssembleInput'])

    def test_invalid_fixed_recipe_is_rejected_before_generation(self):
        q = request('invalid')
        p, b = self.runtime.analyze(q)
        flow = build_workflow('SkillGuidedPE', self.runtime.skill_bank, mllm=self.runtime.mllm,
            generator_node=self.runtime.generator_node, config={'planned_primitives': ['ConsultSkill', 'Reason', 'AssembleInput']})
        result = flow.run(q, p.task_profile, p.task_analysis, p.signature_result, b, run_dir=str(self.root / 'invalid'))
        self.assertEqual(result.status, 'failed')
        self.assertFalse(result.generator_traces)

    def test_common_repair_rewrites_prompt_without_repeating_core(self):
        runtime = build_runtime(self.root / 'repair-memory', verify_pass=False)
        q = request('repair')
        p, b = runtime.analyze(q)
        flow = build_workflow('ReasonedPE', runtime.skill_bank, mllm=runtime.mllm,
            generator_node=runtime.generator_node, config={'verify_policy': 'required',
            'max_pe_calls': 5, 'max_generator_calls': 2, 'max_repairs': 1})
        result = flow.run(q, p.task_profile, p.task_analysis, p.signature_result, b, run_dir=str(self.root / 'repair'))
        self.assertEqual(result.status, 'completed', result.error)
        cores = [t.primitive for t in result.trace if t.stage == 'primitive']
        self.assertEqual(cores.count('Reason'), 1)
        self.assertEqual(cores.count('AssembleInput'), 2)
        self.assertEqual(cores.count('Verify'), 1)
        self.assertEqual(len(result.generator_traces), 2)

    def test_single_pass_disables_verification_for_every_workflow(self):
        from harnessedit.config import load_project_config
        from harnessedit.experiments.engine.execution import configure_run
        from tests.helpers import ROOT
        config = configure_run(load_project_config(ROOT / 'configs'), 0, self.root, 'cold-frozen', True)
        self.assertFalse(config.workflows['VerifyPE']['enabled'])
        self.assertTrue(all(v['verify_policy'] == 'never' and v['max_generator_calls'] == 1
                            and v['max_repairs'] == 0 for v in config.workflows.values() if v['enabled']))
