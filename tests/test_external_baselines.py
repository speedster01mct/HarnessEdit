"""Offline checks for one-rewrite/one-edit external baseline experiments."""
import csv
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from contextlib import ExitStack
from unittest.mock import Mock, patch

import harnessedit.baselines.prompt_edit as prompt_edit
from harnessedit.config import load_project_config
from harnessedit.judging.contracts import BenchmarkEvaluation
from harnessedit.common.samples import BenchmarkSample
from harnessedit.common.identity import method_configuration
from harnessedit.experiments.engine.execution import evaluate_sample
from harnessedit.common.paths import atomic_json, read_json, digest
from harnessedit.experiments.recipes import methods_for
from harnessedit.testing.fakes import FakeGeneratorBackend
from tests.helpers import ROOT, image_bytes, request
from tests import test_experiment_suite as suite_fixtures


class PromptTests(unittest.TestCase):
    def setUp(self):
        self.base = load_project_config(ROOT / "configs")

    def test_qwen_and_boogu_are_official_edit_prompts(self):
        qwen = prompt_edit.messages(request(), "qwen-edit-prompt")
        boogu = prompt_edit.messages(request(), "boogu-edit-prompt")
        self.assertIn("rewritten_prompt", qwen[0]["content"])
        self.assertIn("# Edit Instruction Rewriter", boogu[0]["content"])
        self.assertNotIn("Four beautiful girls", boogu[0]["content"])
        self.assertEqual(qwen[-1]["content"][-1]["text"], request().text_instruction)
        for name in ("qwen-edit-prompt", "boogu-edit-prompt"):
            config = prompt_edit.configure(self.base, name)
            self.assertEqual(config.default["external_baseline"]["model"], self.base.default["mllm"]["model"])
        self.assertNotIn("external_baseline", self.base.default)

    def test_qwen_parses_only_rewritten_prompt_preserving_ratio_metadata(self):
        text, values = prompt_edit.parse_answer('```json\n{"rewritten_prompt":"Make it red.","wh_ratio":"",'
            '"ratio_follow":"<image1>"}\n```', "qwen-edit-prompt")
        self.assertEqual(text, "Make it red.")
        self.assertEqual(values["ratio_follow"], "<image1>")
        with self.assertRaisesRegex(ValueError, "rewritten_prompt"):
            prompt_edit.parse_answer('{"prompt":"wrong schema"}', "qwen-edit-prompt")

    def test_plain_rewrite_and_thinking_must_be_finished(self):
        self.assertEqual(prompt_edit.parse_answer("<think>internal</think>Keep the background.", "boogu-edit-prompt"),
            ("Keep the background.", {}))
        for answer in ("", "<think>unfinished"):
            with self.assertRaises(ValueError):
                prompt_edit.parse_answer(answer, "hunyuan-promptenhancer-edit")

    def test_hunyuan_uses_dedicated_model_and_official_message_wrapper(self):
        config = prompt_edit.configure(self.base, "hunyuan-promptenhancer-edit")
        client = prompt_edit.backend(config)
        self.assertEqual(client.spec.model, "PromptEnhancer-Img2img-Edit")
        self.assertEqual(client.spec.base_url, "http://127.0.0.1:8079/v1")
        self.assertEqual(client.spec.default_params["temperature"], .1)
        value = prompt_edit.messages(request(), "hunyuan-promptenhancer-edit")
        self.assertEqual(value[0]["content"], prompt_edit.HUNYUAN_SYSTEM)
        self.assertTrue(value[1]["content"][0]["text"].startswith("输入图片为:<image>,编辑指令为:"))
        self.assertEqual(value[1]["content"][1]["type"], "image_url")

    def test_official_qwen_uses_native_weights_thinking_and_production_sampling(self):
        config = prompt_edit.configure(self.base, "qwen-edit-pe")
        client = prompt_edit.backend(config, 1)
        self.assertEqual(client.spec.model, "Qwen-Image-2.1-PE-I2I")
        self.assertNotEqual(client.spec.model, self.base.default["mllm"]["model"])
        self.assertEqual(client.spec.default_params, {"max_tokens": 24000, "temperature": 1.,
            "top_p": .95, "top_k": 20, "seed": 42, "enable_thinking": True})
        value = prompt_edit.messages(request(image_count=2), "qwen-edit-pe")
        self.assertEqual(value[0]["content"][0]["type"], "text")
        self.assertEqual([item["type"] for item in value[1]["content"]], ["image_url", "image_url", "text"])

    def test_official_qwen_splits_prefilled_thinking_before_parsing_final_json(self):
        prompt, _ = prompt_edit.parse_answer('reasoning example: {"rewritten_prompt":"wrong"}\n</think>\n'
            '{"rewritten_prompt":"Keep the car red.","ratio_follow":"<image1>","wh_ratio":""}', "qwen-edit-pe")
        self.assertEqual(prompt, "Keep the car red.")
        self.assertEqual(prompt_edit.parse_answer('{"rewrited_prompt":"Corrected typo."}', "qwen-edit-pe")[0], "Corrected typo.")

    def test_worker_vlm_and_enhancer_endpoints_remain_separate(self):
        config = prompt_edit.configure(self.base, "boogu-edit-prompt")
        config.default["mllm"]["base_url"] = "http://worker-5/v1"
        with patch.object(prompt_edit, "load_pool", side_effect=AssertionError("Boogu uses the framework VLM")):
            client = prompt_edit.backend(config, 5)
            prompt_edit.check_service(config)
        self.assertEqual(client.spec.base_url, "http://worker-5/v1")
        self.assertEqual(client.spec.model, "Qwen3.5-9B")
        self.assertNotEqual(client.spec.model, self.base.default["evaluator"]["model"])
        self.assertEqual(client.spec.default_params, {"max_tokens": 2048, "temperature": 0, "enable_thinking": False})
        native = prompt_edit.configure(self.base, "hunyuan-promptenhancer-edit")
        native.default["external_baseline"]["base_urls"] = ["http://pe0/v1", "http://pe1/v1"]
        self.assertEqual(prompt_edit.backend(native, 5).spec.base_url, "http://pe1/v1")

    def test_endpoint_changes_do_not_change_experiment_identity_but_prompt_budget_does(self):
        config = prompt_edit.configure(self.base, "hunyuan-promptenhancer-edit")
        values = method_configuration(config)
        config.default["external_baseline"]["base_urls"] = ["http://another-host/v1"]
        config.default["external_baseline"]["model_path"] = "../models/vlms/moved"
        self.assertEqual(method_configuration(config), values)
        config.default["external_baseline"]["max_tokens"] = 100
        self.assertNotEqual(method_configuration(config), values)

    def test_hunyuan_launcher_reads_yaml_without_loading_a_model(self):
        from harnessedit.serving.prompt_enhancer import arguments
        args = arguments(["--visible-devices", "5"])
        self.assertEqual(args.model_path, "../models/vlms/PromptEnhancer-Img2img-Edit")
        self.assertEqual(args.model_name, "PromptEnhancer-Img2img-Edit")
        self.assertEqual(args.port, 8079)
        self.assertEqual(args.max_new_tokens, 2048)

    def test_official_qwen_launcher_and_checkpoint_prompt_identity(self):
        from harnessedit.serving.prompt_enhancer import arguments, main
        args = arguments(["--method", "qwen-edit-pe", "--visible-devices", "0"])
        self.assertEqual(args.model_path, "../models/vlms/Qwen-Image-2.1-PE-I2I")
        self.assertTrue(args.enable_thinking)
        self.assertEqual(args.max_new_tokens, 24000)
        self.assertEqual(args.image_max_pixels, 1048576)
        with tempfile.TemporaryDirectory() as temporary:
            target = Path(temporary) / "system_prompt.txt"
            target.write_bytes((prompt_edit.PROMPTS / "qwen_edit.txt").read_bytes())
            with patch("harnessedit.serving.prompt_enhancer.serve") as serve:
                main(["--method", "qwen-edit-pe", "--visible-devices", "0", "--model-path", temporary])
                self.assertEqual(serve.call_args.args[0].system_prompt_sha256, digest(target.read_bytes()))
                target.write_text("wrong prompt")
                with self.assertRaisesRegex(ValueError, "system_prompt.txt"):
                    main(["--method", "qwen-edit-pe", "--visible-devices", "0", "--model-path", temporary])

    def test_hunyuan_health_rejects_framework_vlm_as_the_enhancer(self):
        config = prompt_edit.configure(self.base, "hunyuan-promptenhancer-edit")
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = b'{"model":"Qwen3.8-27B"}'
        with patch.object(prompt_edit, "build_opener") as opener:
            opener.return_value.open.return_value = response
            with self.assertRaisesRegex(ValueError, "expected 'PromptEnhancer-Img2img-Edit'"):
                prompt_edit.check_service(config)

    def test_native_pe_uses_registered_pool_and_checks_both_replicas(self):
        import json
        config = prompt_edit.configure(self.base, "qwen-edit-pe")
        pool = {"prompt_enhancer": [{"method": "qwen-edit-pe", "model": "Qwen-Image-2.1-PE-I2I",
                                     "base_url": f"http://127.0.0.1:{port}/v1"} for port in (9001, 9011)]}
        health = {"model": "Qwen-Image-2.1-PE-I2I", "image_max_pixels": 1048576,
                  "system_prompt_sha256": config.default["external_baseline"]["source"]["sha256"]}
        response = Mock()
        response.__enter__ = Mock(return_value=response)
        response.__exit__ = Mock(return_value=False)
        response.read.return_value = json.dumps(health).encode()
        with patch.object(prompt_edit, "load_pool", return_value=pool), patch.object(prompt_edit, "build_opener") as opener:
            self.assertEqual(prompt_edit.backend(config, worker=4).spec.base_url, "http://127.0.0.1:9001/v1")
            opener.return_value.open.return_value = response
            prompt_edit.check_service(config)
            self.assertEqual([call.args[0] for call in opener.return_value.open.call_args_list],
                             ["http://127.0.0.1:9001/health", "http://127.0.0.1:9011/health"])
            health["system_prompt_sha256"] = "wrong-checkpoint"
            response.read.return_value = json.dumps(health).encode()
            with self.assertRaisesRegex(ValueError, "system_prompt.txt"):
                prompt_edit.check_service(config)


class ExecutionTests(unittest.TestCase):
    def test_native_runner_dispatches_external_samples_to_all_workers_without_harness(self):
        from harnessedit.experiments.engine.runner import run_experiment
        with tempfile.TemporaryDirectory(dir=ROOT / "data") as temporary, ExitStack() as stack:
            root = Path(temporary)
            stack.enter_context(patch("harnessedit.router.latency.project_path", return_value=root / "timing"))
            samples = [SimpleNamespace(sample_id=f"task-{i}", evaluation_context={"category": "fixture", "subtask": "fixture"}) for i in range(3)]
            dataset = SimpleNamespace(load_dataset=lambda *_: (samples, {"dataset_sha256": "test"}, root),
                split_dataset=lambda values, *_: ([], values, {"protocol": "full_test"}),
                select_test_subset=lambda values, _: (values, None), order_samples=lambda values, *_: values)
            judge = Mock(return_value=SimpleNamespace(context_id="judge", identity={}))
            prompts = SimpleNamespace(load_prompts=lambda *_: ({}, "prompt"))
            stack.enter_context(patch("harnessedit.experiments.engine.runner.adapter", return_value=(dataset, judge, prompts, None, None)))
            stack.enter_context(patch("harnessedit.experiments.engine.runner.resolve_groups", return_value=[0, 1, 2]))
            stack.enter_context(patch("harnessedit.experiments.engine.execution.check_services"))
            stack.enter_context(patch("harnessedit.experiments.engine.execution.with_service_group", side_effect=lambda c, _: c))
            stack.enter_context(patch("harnessedit.experiments.engine.execution.judge_backend", return_value=None))
            barrier, workers = threading.Barrier(3), set()
            def evaluate(sample, **kwargs):
                workers.add(kwargs["worker"])
                self.assertEqual(kwargs["config"].default["external_baseline"]["method"], "boogu-edit-prompt")
                barrier.wait(timeout=10)
                return {"seed": 0, "order_index": kwargs["order"], "sample_id": sample.sample_id,
                    "status": "completed", "judge_valid": True, "category": "fixture",
                    "result_path": f"runs/seed-0/{sample.sample_id}/result.json"}
            stack.enter_context(patch("harnessedit.experiments.engine.execution.evaluate_sample", side_effect=evaluate))
            result = run_experiment(mode="boogu-edit-prompt", experiment_root=root / "experiment",
                settings_override={"benchmark": {}, "judge": {}, "experiment": {"resume": True}})
            self.assertEqual(workers, {0, 1, 2})
            self.assertEqual(result["valid_samples"], 3)
            self.assertFalse((root / "experiment/memory").exists())

    def test_rewrite_is_sent_once_with_original_images_and_native_judge_then_resumes(self):
        import harnessedit.experiments.engine.execution as execution
        for method in prompt_edit.METHODS:
            with self.subTest(method=method), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                image = root / "source.png"
                image.write_bytes(image_bytes())
                sample = BenchmarkSample("task", "source", "Turn it red.", (image, image), {"category": "test"},
                    {"image_sha256s": [digest(image.read_bytes())] * 2})
                config = prompt_edit.configure(load_project_config(ROOT / "configs"), method)
                config.default["benchmark_seed"] = 3
                config.default["routing"].setdefault("latency", {})["directory"] = str(root / "timing")
                client = Mock(last_finish_reason="stop", last_usage={"prompt_tokens": 30, "completion_tokens": 10}, last_timing={}, last_base_url="http://pe/v1")
                client.spec.default_params = {"max_tokens": 2048}
                client.think_messages.return_value = '{"rewritten_prompt":"Make the car red."}' if method in {"qwen-edit-prompt", "qwen-edit-pe"} else "Make the car red."
                fake = FakeGeneratorBackend()
                fake.generate = Mock(wraps=fake.generate)
                judge = Mock(benchmark="test")
                judge.evaluate.return_value = BenchmarkEvaluation("test", "test", "judge", True, {}, 75., .75, True, {})
                clock = SimpleNamespace(value=0.)
                def tick():
                    clock.value += 1
                    return clock.value
                def judgement(*args):
                    clock.value += 1000
                    return judge.evaluate.return_value
                judge.evaluate.side_effect = judgement
                with patch.object(prompt_edit, "backend", return_value=client), \
                        patch("harnessedit.backends.generator.build_generator_backend", return_value=fake), \
                        patch.object(execution, "build_runtime", side_effect=AssertionError("no harness routing")), \
                        patch.object(execution.time, "perf_counter", side_effect=tick):
                    row = evaluate_sample(sample, experiment=root, seed=3, order=0, mode=method, workflow="", config=config,
                        judge=judge, context_id="judge", weights={})
                    self.assertTrue(row["judge_valid"])
                    self.assertLess(row["method_seconds"], 1000)
                    run = root / "runs/seed-3/task"
                    payload = read_json(run / "result.json")
                    self.assertEqual(payload["task"]["text_instruction"], sample.instruction)
                    self.assertEqual(payload["generator"]["prompt"], "Make the car red.")
                    self.assertEqual(len(payload["generator"]["images"]), 2)
                    self.assertIsNone(payload["route"]["selected_workflow"])
                    self.assertEqual(payload["costs"]["pe"]["vlm_calls"], 1)
                    self.assertEqual(read_json(run / "rewrite.json")["status"], "completed")
                    client.think_messages.assert_called_once()
                    self.assertEqual(fake.generate.call_count, 1)
                    evaluate_sample(sample, experiment=root, seed=3, order=0, mode=method, workflow="", config=config,
                        judge=judge, context_id="judge", weights={}, judge_only=True)
                    self.assertEqual(fake.generate.call_count, 1)
                    client.think_messages.assert_called_once()

    def test_failed_rewrite_preserves_diagnostic_without_generator_fallback(self):
        with tempfile.TemporaryDirectory() as temporary:
            config = prompt_edit.configure(load_project_config(ROOT / "configs"), "qwen-edit-prompt")
            client = Mock(last_finish_reason="length", last_usage={}, last_timing={}, last_base_url=None)
            client.spec.default_params = {}
            client.think_messages.return_value = "unfinished"
            with patch.object(prompt_edit, "backend", return_value=client), self.assertRaisesRegex(ValueError, "max_tokens"):
                prompt_edit.rewrite(request(), config, Path(temporary))
            self.assertEqual(read_json(Path(temporary) / "rewrite.json")["status"], "failed")
            self.assertEqual(read_json(Path(temporary) / "failure.json")["failure_stage"], "prompt_rewrite")


class ExternalSuiteTests(unittest.TestCase):
    setUp = suite_fixtures.SuiteTests.setUp
    run_suite = suite_fixtures.SuiteTests.run_suite

    def test_external_matrix_never_requires_memory_or_router_checkpoint(self):
        self.options["router_checkpoints"] = {}
        atomic_json(self.settings, self.options)
        with patch("harnessedit.experiments.recipes.resolve_snapshot", side_effect=AssertionError("no memory")):
            for generator in suite_fixtures.GENERATORS:
                result = self.run_suite(study="external", generator=generator, methods=["direct", *prompt_edit.METHODS])
                self.assertEqual(len(result["jobs"]), 20)
                self.assertEqual({job["method"] for job in result["jobs"]}, {"direct", *prompt_edit.METHODS})
        self.assertEqual(len(self.calls), 60)
        self.assertEqual({call["benchmark"] for call in self.calls}, set(suite_fixtures.BENCHMARKS))
        self.assertTrue(all(call["memory_source_generator"] is None for call in self.calls))

    def test_main_study_keeps_all_existing_settings_and_adds_only_implemented_baselines(self):
        methods = methods_for(self.options, "main")
        self.assertEqual(len(methods), 8)
        self.assertEqual(len(set(methods)), 8)
        self.assertIn("qwen-edit-pe", methods)
        self.assertIn("mlp-router", methods)
        self.assertNotIn("editthinker", methods)
        self.assertNotIn("atr", methods)

    def test_default_external_study_focuses_on_direct_and_official_qwen_pe(self):
        result = self.run_suite(study="external", benchmarks=["imgedit"])
        self.assertEqual([job["method"] for job in result["jobs"]], ["direct", "qwen-edit-pe"])

    def test_boogu_selection_includes_direct_on_all_four_benchmarks(self):
        self.options["router_checkpoints"] = {}
        atomic_json(self.settings, self.options)
        with patch("harnessedit.experiments.recipes.resolve_snapshot", side_effect=AssertionError("no memory")):
            result = self.run_suite(study="external", methods=["boogu-edit-prompt"])
        for benchmark in suite_fixtures.BENCHMARKS:
            self.assertEqual([job["method"] for job in result["jobs"] if job["benchmark"] == benchmark],
                             ["direct", "boogu-edit-prompt"])
        self.assertEqual(len(self.calls), 8)
        self.assertTrue(all(call["expected_sample_ids"] == ["sample"] for call in self.calls))

    def test_explicit_direct_keeps_one_reference_and_the_same_experiment_paths(self):
        expected_paths = None
        for methods in (["boogu-edit-prompt"], ["direct", "boogu-edit-prompt"], ["boogu-edit-prompt", "direct"]):
            with self.subTest(methods=methods):
                result = self.run_suite(study="external", benchmarks=["imgedit"], methods=methods)
                self.assertEqual([job["method"] for job in result["jobs"]], ["direct", "boogu-edit-prompt"])
                paths = [job["experiment"] for job in result["jobs"]]
                if expected_paths is None:
                    expected_paths = paths
                self.assertEqual(paths, expected_paths)

    def test_external_yaml_without_direct_still_runs_the_reference_first(self):
        self.options["external"]["methods"] = ["boogu-edit-prompt"]
        atomic_json(self.settings, self.options)
        result = self.run_suite(study="external", benchmarks=["geditbench"])
        self.assertEqual([job["method"] for job in result["jobs"]], ["direct", "boogu-edit-prompt"])


class ReportTests(unittest.TestCase):
    def test_external_report_uses_native_accuracy_and_rewrite_latency_without_missing_routes(self):
        from harnessedit.benchmarks.risebench.report import aggregate
        from harnessedit.benchmarks.risebench.visualize import plot
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for method, seconds in (("direct", 10), ("qwen-edit-prompt", 15), ("hunyuan-promptenhancer-edit", 20), ("editthinker", 40)):
                folder = root / method
                atomic_json(folder / "manifest.json", {"benchmark": "risebench", "mode": method,
                    "workflow": "", "cost_scope": "primary_method_only_learning_excluded", "seeds": [0],
                    "evaluation_context_id": "ctx", "order": {"0": ["sample"]},
                    "samples": [{"sample_id": "sample", "category": "temporal_reasoning"}]})
                run = folder / "runs/seed-0/sample"
                atomic_json(run / "sample.json", {"status": "completed", "judge_valid": True,
                    "method_seconds": seconds, "queue_seconds": 0, "latency_clock": "editing_wall"})
                atomic_json(run / "judge.json", {"evaluation": {"valid": True, "evaluation_context_id": "ctx",
                    "score": 95, "completion": True, "metrics": {"accuracy": 1}}})
            aggregate(root)
            with (root / "report/overall.csv").open() as handle:
                rows = {row["method"]: row for row in csv.DictReader(handle)}
            self.assertEqual(float(rows["qwen-edit-prompt"]["Cost"]), 1.5)
            self.assertEqual(float(rows["hunyuan-promptenhancer-edit"]["Cost"]), 2)
            self.assertEqual(float(rows["editthinker"]["Cost"]), 4)
            self.assertEqual(float(rows["qwen-edit-prompt"]["Score"]), 100)
            protocol = read_json(root / "report/protocol.json")
            self.assertEqual(protocol["study"], "external")
            self.assertEqual(protocol["missing_decisions"], {})
            figures = plot(root)
            self.assertEqual({Path(path).stem for path in figures["figures"]}, {"overall_score", "score_cost"})
            self.assertEqual(len(figures["figures"]), 4)

    def test_main_table_collects_models_and_benchmarks_without_filling_missing_scores(self):
        from harnessedit.experiments.recipes import export_main_table
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for generator in suite_fixtures.GENERATORS:
                for benchmark in suite_fixtures.BENCHMARKS:
                    path = root / "studies/external" / generator / benchmark / "report/overall.csv"
                    path.parent.mkdir(parents=True)
                    path.write_text("method,Score,Cost\ndirect,3.5,1.0\nqwen-edit-prompt,,1.2\n")
            export_main_table(root, "external")
            with (root / "studies/external/main_table.csv").open() as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(len(rows), 6)
            self.assertEqual(rows[0]["risebench.RelativeLatency"], "1.0")
            self.assertEqual(rows[1]["geditbench.Quality"], "")


if __name__ == "__main__":
    unittest.main()
