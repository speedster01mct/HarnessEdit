from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harnessedit.artifacts import artifact_contains_image_payload, expand_run_artifact
from harnessedit.backends.generator import ImageEditGeneratorBackend
from harnessedit.backends.image_payloads import decode_base64_image
from harnessedit.runtime.generator_node import GeneratorNode, GeneratorNodeError
from harnessedit.schemas import GeneratorInput, GeneratorSpec, InputItem
from tests.helpers import build_runtime, request


class ArtifactOutcomeTests(unittest.TestCase):
    def test_audit_keeps_explored_selection_outside_the_top_three(self):
        from harnessedit.reporting.aggregate import _audit
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "method/runs/seed-0/task"
            folder.mkdir(parents=True)
            candidates = [{"workflow": name, "score": 1 / (index + 1)} for index, name in enumerate(
                ("HybridPE", "StructurePE", "ReasonedPE", "GroundedPE", "DirectPE"))]
            (folder / "result.json").write_text(json.dumps({"route": {
                "selected_workflow": "GroundedPE", "primary_workflow": "HybridPE", "candidates": candidates,
                "objective": "quality"}, "execution": {}}))
            audit = _audit(folder, {"method": "warm-online-quality", "sample_id": "task", "seed": 0,
                "order_index": 0, "selected_workflow": "GroundedPE", "executed_workflow": "GroundedPE"})
            names = {row["workflow"] for row in json.loads(audit["candidates"])}
            self.assertTrue({"HybridPE", "GroundedPE", "DirectPE"} <= names)
            self.assertEqual(audit["objective"], "quality")

    def test_generator_snapshot_matches_http_upload_and_effective_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = request().images[0].data
            reference = root / "reference.png"
            reference.write_bytes(base)
            spec = GeneratorSpec(
                name="qwen", model="local-editor", base_url="http://unused.invalid/v1",
                generation_modes=["image2image"],
                default_params={"steps": 40, "seed": 7, "negative_prompt": "blurry", "max_reference_size": 64},
            )
            node = GeneratorNode(ImageEditGeneratorBackend(spec))
            value = GeneratorInput(
                "Use Image 2 as an appearance reference only.",
                [InputItem("img_0", "edit_base", data=base),
                 InputItem("reference", "visual_reference", path=str(reference), producer="SearchEvidence")],
                generation_parameters={"seed": 11},
            )
            sent = {}

            def respond(request, **kwargs):
                sent.update(json.loads(request.data))
                return base, "image/png"

            with patch("harnessedit.backends.generator.urlopen_with_retry", side_effect=respond):
                invocation = node.run(value, run_dir=root / "run")
            record = invocation.trace.request
            self.assertEqual(record["prompt"], sent["prompt"])
            self.assertEqual(record["parameters"]["steps"], 40)
            self.assertEqual(record["parameters"]["seed"], 11)
            self.assertEqual(record["negative_prompt"], "blurry")
            self.assertNotIn("max_reference_size", record["parameters"])
            self.assertEqual(record["images"][1]["width"], 64)
            for item, uploaded in zip(record["images"], sent["images"]):
                self.assertEqual(Path(item["path"]).read_bytes(), decode_base64_image(uploaded))
            self.assertEqual(reference.read_bytes(), base)
            reference.write_bytes(b"changed after upload")
            self.assertEqual(Path(record["images"][1]["path"]).read_bytes(), decode_base64_image(sent["images"][1]))
            reference.write_bytes(base)
            self.assertEqual(invocation.cost.steps, 40)
            with patch("harnessedit.backends.generator.urlopen_with_retry", side_effect=RuntimeError("HTTP 500")):
                with self.assertRaises(GeneratorNodeError) as caught:
                    node.run(value, run_dir=root / "failed")
            self.assertEqual(caught.exception.trace.request["prompt"], value.prompt)
            self.assertTrue(Path(caught.exception.trace.request["images"][0]["path"]).is_file())

    def test_not_called_generator_does_not_report_prepared_input_as_submitted(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = build_runtime(root)
            with patch("harnessedit.workflows.base.BasePEWorkflow._generate", side_effect=RuntimeError("stopped before generator")):
                result = runtime.run(request("not-called"), workflow_name="DirectPE", output_dir=root / "runs")
            self.assertIsNotNone(result.workflow_result.generator_input)
            self.assertEqual(result.payload["generator"]["status"], "not_called")
            self.assertEqual(result.payload["generator"]["call_count"], 0)
            self.assertIsNone(result.payload["generator"]["prompt"])
            self.assertEqual(result.payload["generator"]["images"], [])
            details = json.loads(Path(result.paths["details_path"]).read_text())
            self.assertIn("prepared_generator_input", details)

    def test_repair_records_last_attempt_without_duplicating_its_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = build_runtime(root, verify_pass=False, repairs=True).run(
                request("repair-input"), workflow_name="ConstrainedPE", output_dir=root / "runs"
            )
            self.assertEqual(result.payload["generator"]["call_count"], 2)
            self.assertEqual(result.payload["generator"]["attempt"], 2)
            self.assertEqual(result.payload["generator"]["final_image_attempt"], 2)
            details = json.loads(Path(result.paths["details_path"]).read_text())
            self.assertEqual(len(details["generator_attempts"]), 2)
            self.assertEqual(details["generator_attempts"][0]["attempt"], 1)
            second = result.workflow_result.generator_traces[-1].request
            self.assertEqual(result.payload["generator"]["prompt"], second["prompt"])
            self.assertNotEqual(result.payload["generator"]["prompt"], details["generator_attempts"][0]["prompt"])
            self.assertEqual(result.workflow_result.generator_traces[0].request["images"][0]["path"], second["images"][0]["path"])

    def test_failed_repair_identifies_previous_successful_image_source(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = build_runtime(root, verify_pass=False, repairs=True)
            with patch.object(runtime.generator_node.backend, "generate", side_effect=[request().images[0].data, RuntimeError("generation failed")]):
                result = runtime.run(request("failed-repair"), workflow_name="ConstrainedPE", output_dir=root / "runs")
            generator = result.payload["generator"]
            self.assertEqual(generator["status"], "failed")
            self.assertEqual(generator["attempt"], 2)
            self.assertEqual(generator["final_image_attempt"], 1)
            self.assertTrue(Path(result.payload["images"]["final"]["path"]).is_file())

    def test_artifact_outcome_and_cost_separation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = build_runtime(root).run(
                request(), output_dir=str(root / "runs"), seed=0
            )
            payload = json.loads(
                Path(result.paths["result_path"]).read_text(encoding="utf-8")
            )
            self.assertTrue(
                set(payload["outcome"])
                >= {"edit_success", "preservation", "visual_quality"}
            )
            self.assertEqual(
                set(payload["costs"]), {"routing", "pe", "generator", "evaluation"}
            )
            self.assertFalse(
                artifact_contains_image_payload(result.paths["result_path"])
            )
            self.assertFalse(
                artifact_contains_image_payload(result.paths["trace_path"])
            )
            self.assertEqual(payload["images"]["inputs"][0]["image_id"], "img_0")
            self.assertNotIn("task_analysis", payload)
            self.assertNotIn("workflow_outputs", payload)
            self.assertNotIn("candidates", payload["route"])
            self.assertNotIn("steps", payload["execution"])
            self.assertEqual(payload, result.payload)
            self.assertEqual(payload["details_path"], "details.json")
            self.assertLess(
                len(json.dumps(payload)),
                len(json.dumps(expand_run_artifact(payload, result.paths["result_path"]))) * 0.6,
            )
            self.assertFalse(artifact_contains_image_payload(result.paths["details_path"]))
            generator = payload["generator"]
            self.assertEqual(generator["status"], "completed")
            self.assertEqual(generator["call_count"], 1)
            self.assertEqual(generator["prompt"], result.workflow_result.generator_input.prompt)
            self.assertEqual(generator["images"][0]["index"], 1)
            self.assertEqual(generator["images"][0]["role"], "edit_base")
            self.assertEqual(Path(generator["images"][0]["path"]).read_bytes(), request().images[0].data)
            self.assertFalse(
                {
                    "generator_input",
                    "evidence_items",
                    "target_bindings",
                    "constraint_set",
                    "internal_verification",
                }
                & set(payload)
            )
            events = [
                json.loads(line)
                for line in Path(result.paths["trace_path"])
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertTrue(all("action" in event for event in events))
            self.assertTrue(all("input_summary" not in event for event in events))

    def test_normal_route_executes_one_workflow(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = build_runtime(root).run(
                request(), output_dir=str(root / "runs"), seed=0
            )
            self.assertEqual(
                result.payload["workflow"], result.route_decision.selected_workflow
            )
            expanded = expand_run_artifact(result.payload, result.paths["result_path"])
            self.assertEqual(len(expanded["route"]["candidates"]), len(result.route_decision.estimates))
            self.assertNotIn("RegionPE", {item["workflow"] for item in expanded["route"]["candidates"]})
            self.assertTrue(expanded["execution"]["steps"])
            events = [
                json.loads(line)
                for line in Path(result.paths["trace_path"]).read_text().splitlines()
            ]
            for step in expanded["execution"]["steps"]:
                self.assertEqual(
                    events[step["trace_line"] - 1]["action"], step["action"]
                )
                self.assertNotIn("decision", step)
            self.assertIn("selection_reason", result.payload["route"])
            self.assertEqual(result.workflow_result.generator_cost.edit_calls, 1)


    def test_benchmark_run_can_defer_outcome_evaluation(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = build_runtime(root).run(
                request("deferred-evaluation"),
                output_dir=str(root / "runs"),
                seed=0,
                evaluate_outcome=False,
            )
            self.assertFalse(result.payload["outcome"]["valid"])
            self.assertEqual(result.payload["costs"]["evaluation"]["vlm_calls"], 0)
            self.assertFalse((root / "instance.jsonl").exists())

    def test_structure_trace_links_to_details_without_repeating_code(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = build_runtime(root).run(
                request("structure-artifacts"), workflow_name="StructurePE",
                output_dir=str(root / "runs"),
            )
            details = expand_run_artifact(result.payload, result.paths["result_path"])
            structure = details["workflow_outputs"]["structure"]
            self.assertTrue(Path(structure["plan_path"]).is_file())
            events = [
                json.loads(line)
                for line in Path(result.paths["trace_path"]).read_text().splitlines()
            ]
            event = next(item for item in events if item["action"] == "ConstructStructure")
            self.assertTrue(Path(event["validation_path"]).is_file())
            self.assertNotIn("code", event)
            self.assertNotIn("records", event)
            assembly = next(item for item in events if item["action"] == "AssembleInput")
            self.assertEqual(assembly["assembly_mode"], "vlm_rewrite")
            self.assertEqual(details["workflow_outputs"]["assembly"]["assembly_mode"], "vlm_rewrite")
            self.assertNotIn("rewritten_prompt", assembly)


if __name__ == "__main__":
    unittest.main()
