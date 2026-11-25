"""Offline selector, sparse-learning and publication checks; no model services."""
import json
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from harnessedit.config import load_mapping, load_project_config, with_router
from harnessedit.common.paths import atomic_json, atomic_text, digest, read_json
from harnessedit.router.llm import RouterChoice, RouterSelectionError, select
from harnessedit.router.mlp import (
    FEATURE_CONTRACT,
    WORKFLOWS,
    TaskEncoder,
    MLPRouter,
    masked_quality_loss,
    signature_features,
)
from harnessedit.training.router_baselines import (
    fit_model,
    grouped_split,
    observation_table,
    targets_for,
    train,
    _compiler,
)
from tests.helpers import ROOT, build_runtime, request


class RawLLMTests(unittest.TestCase):
    def backend(self, name):
        def answer(prompt, images):
            self.assertNotIn("task_signature", prompt)
            self.assertNotIn("prior_recommendation", prompt)
            self.assertNotIn("knowledge_id", prompt)
            self.assertEqual(len(images), 1)
            return {"selected_workflow": name, "decision_reason": "A specific target needs binding."}
        return SimpleNamespace(think_json=Mock(side_effect=answer), last_usage={})

    def test_direct_chooses_before_analysis_and_uses_original_prompt(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            runtime.router.strategy = "llm"
            runtime.router.decision_backend = self.backend("DirectPE")
            with patch.object(runtime.profiler, "profile", side_effect=AssertionError("no pre-analysis")), \
                 patch.object(runtime.router.prior, "estimate", side_effect=AssertionError("no prior")):
                result = runtime.run(request(), output_dir=temp, evaluate_outcome=False)
            self.assertEqual(result.payload["route"]["selected_workflow"], "DirectPE")
            self.assertEqual(result.payload["costs"]["routing"]["vlm_calls"], 1)
            self.assertEqual(result.payload["generator"]["prompt"], request().text_instruction)
            self.assertNotIn("task_signature", result.payload)
            self.assertEqual(result.payload["execution"]["status"], "completed")

    def test_grounding_analyzes_only_after_choice_and_never_runs_prior(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            runtime.router.strategy = "llm"
            backend = self.backend("GroundedPE")
            runtime.router.decision_backend = backend
            original = runtime.profiler.profile
            def profile(req):
                self.assertEqual(backend.think_json.call_count, 1)
                return original(req)
            with patch.object(runtime.profiler, "profile", side_effect=profile), \
                 patch.object(runtime.router.prior, "estimate", side_effect=AssertionError("no prior")):
                result = runtime.run(request(), output_dir=temp, evaluate_outcome=False)
            self.assertEqual(result.payload["route"]["selected_workflow"], "GroundedPE")
            self.assertEqual(result.payload["route"]["router_strategy"], "llm")
            self.assertNotIn("knowledge_id", result.payload["route"])
            self.assertEqual(result.payload["costs"]["routing"]["vlm_calls"], 2)

    def test_retry_accounts_for_both_calls_without_substituting_prior(self):
        backend = SimpleNamespace(last_usage={})
        def answer(*args):
            backend.last_usage = {"prompt_tokens": 10, "completion_tokens": 2}
            return {"selected_workflow": "invalid", "decision_reason": "bad"}
        backend.think_json = answer
        with self.assertRaises(RouterSelectionError) as caught:
            select(backend, request(), ["DirectPE"], max_retries=1)
        self.assertEqual(caught.exception.routing_cost.vlm_calls, 2)
        self.assertEqual(caught.exception.routing_cost.input_tokens, 20)

    def test_mlp_does_not_use_task_prior_or_its_candidate_filter(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            runtime.router.strategy = "mlp"
            runtime.router.baseline = {"checkpoint": "fixture"}
            profiled, buckets = runtime.analyze(request())
            def predict(req, signature, estimates, objective):
                self.assertIn("ReasonedPE", [e.workflow for e in estimates])
                return RouterChoice("ReasonedPE", "learned quality", "fixture", "mlp",
                                    qualities={w: .9 if w == "ReasonedPE" else .1 for w in WORKFLOWS})
            with patch("harnessedit.router.mlp.mlp_router", return_value=SimpleNamespace(select=predict)), \
                 patch.object(runtime.router.prior, "estimate", side_effect=AssertionError("no prior")):
                route = runtime.router.select(request(), profiled.task_profile, profiled.task_analysis,
                                              profiled.signature_result, buckets)
            self.assertEqual(route.selected_workflow, "ReasonedPE")
            self.assertTrue(all(e.prior_utility is None for e in route.estimates))


class SparseTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_missing_scores_have_no_gradient_and_true_zero_is_observed(self):
        prediction = torch.tensor([[.8, .2], [.5, .5]], requires_grad=True)
        targets = torch.tensor([[0., 999.], [.5, .5]])
        mask = torch.tensor([[1., 0.], [1., 1.]])
        loss = masked_quality_loss(prediction, targets, mask)
        loss.backward()
        self.assertEqual(prediction.grad[0, 1], 0)
        self.assertGreater(prediction.grad[0, 0], 0)
        self.assertAlmostEqual(float(loss), .16)

    def test_internal_split_keeps_shared_images_together(self):
        rows = [{"parent_group_id": str(i), "input_hashes": ["shared" if i < 2 else str(i)]}
                for i in range(12)]
        train_ids, val_ids = grouped_split(rows, .25, 0)
        self.assertEqual(0 in train_ids, 1 in train_ids)
        self.assertFalse(set(train_ids) & set(val_ids))
        self.assertEqual(set(train_ids) | set(val_ids), set(range(12)))

    def test_nonfinite_and_out_of_range_targets_are_rejected(self):
        for value in (float("nan"), float("inf"), -0.1, 1.1):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "finite in"):
                targets_for([{"qualities": {"DirectPE": value}}])

    def test_head_learns_quality_from_synthetic_observations(self):
        features = torch.eye(len(WORKFLOWS)).repeat(6, 1)
        targets = .1 + .8 * features
        mask = torch.ones_like(targets)
        settings = {"seed": 0, "hidden_dims": [32, 16], "dropout": 0., "learning_rate": .02,
                    "weight_decay": .0001, "batch_size": 18, "max_epochs": 100, "patience": 15}
        model, report = fit_model(features, targets, mask, settings, list(range(45)), list(range(45, 54)))
        with torch.inference_mode():
            prediction = model(torch.eye(len(WORKFLOWS)))
        self.assertTrue(torch.equal(prediction.argmax(1), torch.arange(len(WORKFLOWS))))
        self.assertLess(report["best_loss"], .005)

    def test_legacy_compound_recipe_and_unscored_trials_are_excluded(self):
        with tempfile.TemporaryDirectory() as temp:
            runtime = build_runtime(Path(temp))
            task = request()
            profiled, _ = runtime.analyze(task)
            sample = SimpleNamespace(sample_id=task.task_id, instruction=task.text_instruction,
                provenance={"image_sha256s": [i.sha256 for i in task.images], "parent_group_id": "source"},
                images=task.images, request=lambda: task)
            compiler = _compiler(load_project_config(ROOT / "configs"))
            plans = compiler.compile_plans(task, profiled.task_profile, profiled.task_analysis,
                                          profiled.signature_result, compiler.workflows.values())
            row = {"trajectory_id": "a", "task_id": task.task_id, "instruction": task.text_instruction,
                   "input_hashes": sample.provenance["image_sha256s"], "selected_workflow": "DirectPE",
                   "valid": True, "reward": 0., "signature": profiled.signature_result.to_dict(),
                   "profile": profiled.task_profile.to_dict(), "analysis": profiled.task_analysis.to_dict(),
                   "planned_primitives": plans["DirectPE"].to_dict()["primitives"],
                   "recipe_id": plans["DirectPE"].to_dict()["recipe_id"],
                   "evaluation_context_id": "score", "judge_identity": {}}
            records = [row, {**row, "trajectory_id": "b", "planned_primitives": ["Reason", "ConsultSkill", "AssembleInput"]},
                       {**row, "trajectory_id": "c", "valid": False}]
            rows, audit = observation_table(records, [sample], compiler)
            self.assertEqual(rows[0]["qualities"], {"DirectPE": 0.})
            self.assertEqual(len(audit["excluded"]), 2)
            target, mask = targets_for(rows)
            self.assertEqual(float(target[0, 0]), 0)
            self.assertEqual(float(mask.sum()), 1)
            self.assertEqual(signature_features(row["signature"]).shape, (16,))

    def test_training_publication_and_full_quality_selection(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            settings = load_mapping(ROOT / "configs/training/router.yaml")
            settings.update(root=str(root), seed=0)
            settings["mlp"].update(signature_source="history", hidden_dims=[[8, 4]],
                                   weight_decay=[.001], max_epochs=4, patience=2)
            atomic_json(root / "settings.json", settings)
            with tempfile.TemporaryDirectory() as fake_runtime:
                signature = build_runtime(Path(fake_runtime)).analyze(request())[0].signature_result.signature.to_dict()
            samples, rows = [], []
            for i in range(12):
                samples.append(SimpleNamespace(sample_id=f"s{i}", instruction=request().text_instruction,
                    provenance={"image_sha256s": [str(i)], "parent_group_id": str(i)}, request=lambda: request()))
                rows.append({"sample_id": f"s{i}", "instruction": request().text_instruction,
                    "parent_group_id": str(i), "input_hashes": [str(i)],
                    "signature": signature, "qualities": {w: .1 + j / 12 for j, w in enumerate(WORKFLOWS)}})
            table = "".join(json.dumps(r) + "\n" for r in rows)
            atomic_json(root / "observations/manifest.json", {"dataset": {"data": "fixture"},
                "observations_sha256": digest(table.encode()),
                "source_generator": {"id": "qwen_image_edit_local", "model": "fixture"}, "source": {"history": "fixture"}, "audit": {}})
            atomic_text(root / "observations/observations.jsonl", table)
            encoder = SimpleNamespace(encode=lambda *_: np.arange(6, dtype=np.float32),
                                      identity={"sha256": "encoder", "contract": FEATURE_CONTRACT}, parameter_count=0)
            with patch("harnessedit.training.router_baselines.dataset.load_dataset", return_value=({"train": samples, "dev": []}, {"data": "fixture"})), \
                 patch("harnessedit.training.router_baselines.task_encoder", return_value=encoder):
                trained = train(settings_path=root / "settings.json", observations=root / "observations")
            folder = Path(trained["checkpoint"])
            self.assertEqual(read_json(folder / "manifest.json")["trainable_parameters"], 265)
            self.assertIn("fit_seconds", read_json(folder / "training_report.json")["timing"])
            with patch("harnessedit.router.mlp.encoder_identity", return_value=encoder.identity):
                model = MLPRouter(folder)
            # Fix predictions to test the objective switch independently of training noise.
            model.model = lambda _: torch.tensor([[.6, .65] + [.1] * 7])
            estimates = [SimpleNamespace(workflow="DirectPE", predicted_incremental_cost=0.),
                         SimpleNamespace(workflow="GroundedPE", predicted_incremental_cost=.1)]
            from harnessedit.schemas import SignatureResult
            signature_result = SignatureResult.from_profiler_dict(signature)
            with patch("harnessedit.router.mlp.task_encoder", return_value=encoder):
                self.assertEqual(model.select(request(), signature_result, estimates, "quality").workflow, "GroundedPE")
                self.assertEqual(model.select(request(), signature_result, estimates, "full").workflow, "DirectPE")
            (folder / "checkpoint.pt").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checkpoint content"):
                with_router(load_project_config(ROOT / "configs"), "mlp", checkpoint=folder)


class SuiteBaselineTests(unittest.TestCase):
    def test_router_study_dispatches_real_strategies_without_warm_memory_for_baselines(self):
        from tests.test_experiment_suite import SuiteTests
        fixture = SuiteTests()
        fixture.setUp()
        try:
            with patch("harnessedit.experiments.recipes.resolve_snapshot", side_effect=AssertionError("baseline needs no memory")):
                result = fixture.run_suite(study="router", benchmarks=["risebench"], methods=["direct", "cold-frozen", "llm-router"])
            self.assertEqual([call["router_strategy"] for call in fixture.calls], ["harness", "harness", "llm"])
            self.assertEqual({call["settings_override"]["experiment"]["prior_profile"] for call in fixture.calls}, {"auto"})
            self.assertEqual(len({job["experiment"] for job in result["jobs"]}), 3)
        finally:
            fixture.doCleanups()

    def test_native_runner_rejects_train_images_before_requesting_services(self):
        from harnessedit.experiments.engine.runner import run_experiment
        sample = SimpleNamespace(sample_id="new-task-id", provenance={"image_sha256s": ["train-image"]})
        adapter = (SimpleNamespace(load_dataset=lambda *_: ([sample], {}, Path("unused")),
            split_dataset=lambda samples, *_: ([], samples, {})), None, None, None, None)
        metadata = {"source_task_ids": ["train-task"], "source_input_hashes": ["train-image"]}
        with patch("harnessedit.experiments.engine.runner.adapter", return_value=adapter), \
             patch("harnessedit.experiments.engine.runner.with_router", side_effect=lambda config, *_args, **_kwargs: config), \
             patch("harnessedit.router.mlp.load_manifest", return_value=(Path("fixture"), metadata)), \
             patch("harnessedit.experiments.engine.runner.resolve_groups", side_effect=AssertionError("no service calls")):
            with self.assertRaisesRegex(ValueError, "overlap benchmark test"):
                run_experiment(mode="cold-frozen", router_strategy="mlp", router_checkpoint="fixture")

    def test_router_report_plots_all_selectors_without_an_online_figure(self):
        from harnessedit.benchmarks.geditbench.scoring import CATEGORIES
        from harnessedit.benchmarks.geditbench.report import aggregate
        from harnessedit.benchmarks.geditbench.visualize import plot
        with tempfile.TemporaryDirectory() as temp:
            root, sources = Path(temp), {}
            for method, workflow in (("llm-router", "GroundedPE"), ("mlp-router", "DirectPE")):
                folder = root / method
                ids = list(CATEGORIES)
                atomic_json(folder / "manifest.json", {"benchmark": "geditbench", "generator_id": "qwen_image_edit_local",
                    "mode": "cold-frozen", "experiment_label": method, "objective": "full", "workflow": "", "seeds": [0],
                    "router_study": True, "router_strategy": method[:3], "evaluation_context_id": "fixture",
                    "cost_scope": "primary_method_only_learning_excluded",
                    "judge_identity": {"model": "fixture"}, "config_fingerprint": method, "single_pass": False,
                    "split": {"protocol": "full_test", "sha256": "same", "warmup_ids": []},
                    "samples": [{"sample_id": sid, "category": sid} for sid in ids], "order": {"0": ids}})
                for sid in ids:
                    run = folder / "runs/seed-0" / sid
                    atomic_json(run / "sample.json", {"sample_id": sid, "seed": 0, "status": "completed",
                        "judge_valid": True, "score": 70., "method_cost": .1, "selected_workflow": workflow})
                    atomic_json(run / "judge.json", {"evaluation": {"evaluation_context_id": "fixture", "valid": True,
                        "score": 70., "metrics": {}}})
                sources[method] = folder
            aggregate(root / "view", experiments=sources)
            self.assertEqual(read_json(root / "view/report/protocol.json")["study"], "router")
            result = plot(root / "view")
            self.assertEqual({Path(p).stem for p in result["figures"]}, {"overall_score", "score_cost", "routing"})
            self.assertEqual(len(result["figures"]), 6)


class FrozenFeatureTests(unittest.TestCase):
    def test_all_instruction_tokens_and_reference_images_are_encoded_and_cached(self):
        from tokenizers import Tokenizer, models, pre_tokenizers, processors
        from transformers import PreTrainedTokenizerFast
        words = "alpha beta gamma delta epsilon zeta eta theta".split()
        vocab = {"[PAD]": 0, "[EOS]": 1, "[UNK]": 2, **{word: i + 3 for i, word in enumerate(words)}}
        backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
        backend.pre_tokenizer = pre_tokenizers.Whitespace()
        backend.post_processor = processors.TemplateProcessing(single="$A [EOS]", special_tokens=[("[EOS]", 1)])
        tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]",
                                            unk_token="[UNK]", padding_side="left")
        # New Tokenizers backends need only the public callable interface.
        class CallableTokenizer:
            def __call__(self, *args, **kwargs):
                return tokenizer(*args, **kwargs)
        class Batch(dict):
            def to(self, device):
                return self
        class Processor:
            def __call__(self, images, **kwargs):
                return Batch(pixel_values=torch.eye(len(images)))
        processor = Processor()
        processor.tokenizer = CallableTokenizer()
        encoder = TaskEncoder.__new__(TaskEncoder)
        encoder.processor, encoder.identity = processor, {"fixture": "encoder"}
        encoder.device, encoder.lock = torch.device("cpu"), threading.Lock()
        model = SimpleNamespace(config=SimpleNamespace(text_config=SimpleNamespace(max_position_embeddings=4)),
            get_text_features=Mock(return_value=torch.ones(3, 3)), get_image_features=Mock(return_value=torch.eye(3)))
        encoder.model = model
        with tempfile.TemporaryDirectory() as temp:
            task = replace(request(image_count=3), text_instruction="ALPHA beta gamma delta epsilon zeta eta theta")
            value = encoder.encode(task, temp)
            inputs = model.get_text_features.call_args.kwargs
            self.assertEqual(set(inputs), {"input_ids", "attention_mask"})
            self.assertEqual(inputs["input_ids"].tolist(), [[3, 4, 5, 1], [6, 7, 8, 1], [0, 9, 10, 1]])
            self.assertEqual(inputs["attention_mask"].tolist(), [[1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 1, 1]])
            np.testing.assert_allclose(value[3:6], [1., 0., 0.])
            np.testing.assert_allclose(value[6:9], [0., 2 ** -.5, 2 ** -.5], atol=1e-6)
            self.assertEqual(value[-2:].tolist(), [3., 1.])
            np.testing.assert_array_equal(value, encoder.encode(task, temp))
            self.assertEqual(model.get_text_features.call_count, 1)
            from concurrent.futures import ThreadPoolExecutor
            tasks = [replace(task, text_instruction=task.text_instruction + " " + word) for word in words[:6]]
            with ThreadPoolExecutor(max_workers=6) as executor:
                values = list(executor.map(lambda item: encoder.encode(item, temp), tasks))
            self.assertEqual(model.get_text_features.call_count, 7)
            for actual in values:
                np.testing.assert_allclose(actual, value)

    def test_six_threads_load_one_shared_encoder(self):
        from concurrent.futures import ThreadPoolExecutor
        from harnessedit.router.mlp import task_encoder, _task_encoder
        _task_encoder.cache_clear()
        with patch("harnessedit.router.mlp.TaskEncoder", return_value=object()) as constructor:
            with ThreadPoolExecutor(max_workers=6) as executor:
                encoders = list(executor.map(lambda _: task_encoder("fixture-encoder"), range(6)))
            self.assertEqual(constructor.call_count, 1)
            self.assertTrue(all(item is encoders[0] for item in encoders))
        _task_encoder.cache_clear()


if __name__ == "__main__":
    unittest.main()
