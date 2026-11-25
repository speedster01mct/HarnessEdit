import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from harnessedit.config import load_project_config
from harnessedit.router.candidate_policy import relevant
from harnessedit.router.prior import SignaturePrior
from harnessedit.router.workflow_plan import fixed_plan
from harnessedit.schemas import Need, VerificationNeed
from harnessedit.benchmarks.risebench.judge import parse_score, recover_dimension
from tests.helpers import ROOT, build_runtime, request


class VerifyAndPriorTests(unittest.TestCase):
    def test_offline_reparse_keeps_original_judgement_and_binary_zero(self):
        from tools.reparse_risebench import reparse
        from harnessedit.common.paths import atomic_json
        from harnessedit.benchmarks.risebench.scoring import PROTOCOL_ID
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            path = root / "judge.json"
            atomic_json(path, {"judge_identity": {"protocol_id": PROTOCOL_ID}, "dimensions": {
                "AC": {"raw_score": 0, "attempts": []}, "R": {"attempts": [{"answer": '{"score": 1}'}]}},
                "evaluation": {"valid": False}})
            atomic_json(root / "sample.json", {"category": "logical_reasoning"})
            original = path.read_bytes()
            summary = reparse(root)
            self.assertEqual(summary["model_calls"], 0)
            self.assertEqual(summary["recovered_dimensions"], 1)
            self.assertEqual(path.read_bytes(), original)
            record = json.loads((root / "judge.reparsed.json").read_text())
            self.assertEqual(record["dimensions"]["AC"]["raw_score"], 0)
            self.assertEqual(record["evaluation"]["score"], 70)

    def test_invalid_feedback_retries_once_and_counts_both_vlm_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            original = runtime.mllm.think_json_messages
            attempts = []
            def diagnose(messages):
                value = original(messages)
                if "Verify one image-edit execution" in messages[0]["content"]:
                    attempts.append(1)
                    if len(attempts) == 1:
                        value["edit_instruction"] = ""
                return value
            with patch.object(runtime.mllm, "think_json_messages", side_effect=diagnose):
                value = runtime.run(request(), output_dir=temp, workflow_name="VerifyPE",
                                    evaluate_outcome=False).workflow_result
            self.assertEqual(value.status, "completed", value.error)
            self.assertEqual(value.pe_cost.vlm_calls, 2)
            self.assertEqual(value.generator_cost.edit_calls, 2)

    def test_refinement_edits_initial_output_and_records_both_requests(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            runtime = build_runtime(root, verify_pass=False)
            backend = runtime.generator_node.backend
            task = request("verify", image_count=2)
            with patch.object(backend, "generate", wraps=backend.generate) as generate:
                result = runtime.run(task, output_dir=str(root), artifact_dir=str(root / "run"),
                                     workflow_name="VerifyPE", evaluate_outcome=False)
            value = result.workflow_result
            self.assertEqual(value.status, "completed", value.error)
            self.assertEqual(generate.call_count, 2)
            self.assertEqual(value.generator_cost.edit_calls, 2)
            self.assertEqual(value.pe_cost.vlm_calls, 1)
            self.assertEqual(value.pe_cost.verify_calls, 1)
            initial = (root / "run/initial_image.png").read_bytes()
            self.assertEqual(generate.call_args_list[0].kwargs["source_image"], task.images[0].data)
            self.assertEqual(generate.call_args_list[1].kwargs["source_image"], initial)
            self.assertNotEqual(initial, task.images[0].data)
            self.assertEqual(value.generator_input.images[0].producer, "generator")
            self.assertEqual(len(value.generator_input.images), 2)
            self.assertIsNone(value.verification)
            self.assertEqual(value.repair_count, 0)
            details = json.loads((root / "run/details.json").read_text())
            self.assertEqual(len(details["generator_attempts"]), 2)
            self.assertIn("edit_instruction", details["workflow_outputs"]["initial_verification"])
            final = json.loads((root / "run/result.json").read_text())
            self.assertEqual(final["generator"]["prompt"], generate.call_args.kwargs["prompt"])
            self.assertIn("initial", final["images"])

    def test_second_generation_failure_keeps_initial_and_cost(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            backend = runtime.generator_node.backend
            first = backend.generate(prompt="red", source_image=request().images[0].data)
            with patch.object(backend, "generate", side_effect=[first, RuntimeError("second generation failed")]):
                result = runtime.run(request(), output_dir=temp, workflow_name="VerifyPE", evaluate_outcome=False)
            value = result.workflow_result
            self.assertEqual(value.status, "failed")
            self.assertEqual(value.final_image, first)
            self.assertEqual(value.generator_cost.edit_calls, 2)
            self.assertEqual(value.generator_traces[-1].status, "failed")

    def test_domain_preferences_do_not_create_task_needs(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            profiled, _ = runtime.analyze(request())
            analysis = replace(profiled.task_analysis, ambiguities=[], risk_notes=[], reasoning_requirements=[],
                               unresolved_gaps=[], explicit_constraints=[], requirements={})
            signature = profiled.signature_result
            self.assertFalse(relevant("EvidencePE", signature, analysis))
            self.assertFalse(relevant("StructurePE", signature, analysis))
            config = load_project_config(ROOT / "configs")
            routing = config.default["routing"]
            prior = SignaturePrior({**routing["prior"], **{k: routing[k] for k in
                ("prior_profile", "prior_profiles", "prior_strength")}})
            self.assertEqual(prior.profile_for(analysis), "basic_edit")
            signature = replace(signature, signature=replace(signature.signature,
                verification_need=VerificationNeed("high", "exact text", 1, ["text_accuracy"])))
            spec = runtime.workflows.get("VerifyPE")
            plan = fixed_plan("VerifyPE", signature, analysis)
            estimate = prior.estimate(spec, signature, task_analysis=analysis, plan=plan)
            self.assertAlmostEqual(estimate.utility, estimate.quality_gain - estimate.mismatch_risk)
            self.assertEqual(plan.generation_calls, 2)
            self.assertEqual(plan.refinement_base, "previous_output")

    def test_explicit_score_formats_and_recovery(self):
        for value in ('4', '{"final_score": 4}', '{"score": 4, "reason": "visible change"}', '```json\n{"final_score": 4}\n```',
                      '<think>1 or 2</think>\nFinal Score: [4]', 'Final Score: 4\nFinal Score: 4',
                      '> Final Score: 2\nFinal Score：4'):
            self.assertEqual(parse_score(value, False), 4)
        for value in ('Final Score: 4\nFinal Score: 5', 'Final Score: 4.5', 'I count 4 objects',
                      '<think>Final Score: 4', '{"final_score": 4.0}', 'Final Score: 0', 'Final Score: 80%',
                      '{"final_score": 4, "final_score": 5}', '{"final_score": 4, "score": 3}'):
            with self.assertRaises(ValueError, msg=value):
                parse_score(value, False)
        dimension = {"attempts": [{"answer": '{"final_score": 4}', "error": "old parser"}]}
        self.assertTrue(recover_dimension(dimension, False))
        self.assertEqual(dimension["raw_score"], 4)
        self.assertEqual(dimension["parsing"]["attempt"], 1)
