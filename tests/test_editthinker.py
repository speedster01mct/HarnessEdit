"""Offline EditThinker protocol, editing loop and experiment integration checks."""
import tempfile
import unittest
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import harnessedit.baselines as baselines
import harnessedit.baselines.editthinker as editthinker
import harnessedit.baselines.prompt_edit as prompt_edit
from harnessedit.config import load_mapping, load_project_config
from harnessedit.judging.contracts import BenchmarkEvaluation
from harnessedit.common.samples import BenchmarkSample
from harnessedit.experiments.engine.execution import evaluate_sample
from harnessedit.common.paths import atomic_json, digest, read_json
from harnessedit.runtime.generator_node import GeneratorNode
from harnessedit.testing.fakes import FakeGeneratorBackend
from harnessedit.serving.pool import record_server_queue
from tests import test_experiment_suite as suite_fixtures
from tests.helpers import ROOT, image_bytes, request


def response(prompt="Make it red.", semantic=7, quality=7):
    return f'<think>Compare the images.</think><score>{{"semantic":{semantic},"quality":{quality}}}</score><answer>{prompt}</answer>'


def configured(root):
    template = "<image><image>Original: {original_instruction}\nPrevious: {rewritten_prompt}"
    prompt = root / "prompt_template.txt"
    prompt.write_text(template)
    settings = load_mapping(ROOT / "configs/runtime/external_baselines.yaml")
    settings["editthinker"]["prompt_path"] = str(prompt)
    path = root / "settings.json"
    atomic_json(path, settings)
    with patch.object(editthinker, "PROMPT_SHA256", digest(prompt.read_bytes())):
        config = baselines.configure(load_project_config(ROOT / "configs"), "editthinker", str(path))
    config.default["benchmark_seed"] = 3
    config.default["routing"].setdefault("latency", {})["directory"] = str(root / "timing")
    return config, path


def client(*answers):
    value = Mock(last_finish_reason="stop", last_usage={"prompt_tokens": 30, "completion_tokens": 10},
                 last_timing={}, last_base_url="http://thinker/v1")
    value.spec.default_params = {"max_tokens": 4096, "temperature": .7}
    value.think_messages.side_effect = answers
    return value


class ProtocolTests(unittest.TestCase):
    def test_bundled_official_prompt_is_ready_without_downloading(self):
        config = baselines.configure(load_project_config(ROOT / "configs"), "editthinker")
        template = config.default["external_baseline"]["prompt_template"]
        self.assertIn("{original_instruction}", template)
        self.assertIn("{rewritten_prompt}", template)
        source = read_json(prompt_edit.PROMPTS / "sources.json")["editthinker"]
        self.assertEqual(digest((prompt_edit.PROMPTS / source["file"]).read_bytes()), editthinker.PROMPT_SHA256)

    def test_specialized_model_settings_and_judge_remain_separate(self):
        with tempfile.TemporaryDirectory() as temporary:
            config, _ = configured(Path(temporary))
            for worker in range(5):
                thinker = prompt_edit.backend(config, worker)
                self.assertEqual(thinker.spec.model, "EditThinker-8B")
                self.assertIn(thinker.spec.base_url, config.default["external_baseline"]["base_urls"])
            self.assertEqual(config.default["mllm"]["model"], "Qwen3.8-27B")
            self.assertTrue(thinker.spec.default_params["enable_thinking"])
            self.assertEqual(thinker.spec.default_params["top_p"], .8)
            self.assertEqual(config.default["external_baseline"]["max_edit_turns"], 5)

    def test_official_prompt_required_and_hash_checked(self):
        with tempfile.TemporaryDirectory() as temporary:
            _, settings = configured(Path(temporary))
            base = load_project_config(ROOT / "configs")
            with self.assertRaisesRegex(ValueError, "pinned official prompt"):
                baselines.configure(base, "editthinker", str(settings))
            (Path(temporary) / "prompt_template.txt").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "EDITTHINKER.md"):
                baselines.configure(base, "editthinker", str(settings))

    def test_two_images_are_original_then_previous_output(self):
        from harnessedit.backends.image_payloads import image_data_url
        source = request()
        edited = FakeGeneratorBackend().generate(prompt="red", source_image=source.images[0].data)
        result = editthinker.messages(source, edited, "a {literal} prompt", "<image><image>{original_instruction}|{rewritten_prompt}")
        content = result[0]["content"]
        self.assertEqual(content[0]["image_url"]["url"], image_data_url(source.images[0].data))
        self.assertEqual(content[1]["image_url"]["url"], image_data_url(edited))
        self.assertEqual(content[2]["text"], source.text_instruction + "|a {literal} prompt")

    def test_scores_unchanged_and_empty_prompts_have_upstream_stop_semantics(self):
        for text in (response("different", 8, 8), response("same", 2, 3), response("", 0, 0)):
            self.assertTrue(editthinker.parse_answer(text, "same")["is_satisfied"])
        self.assertFalse(editthinker.parse_answer(response("different", 8, 7), "same")["is_satisfied"])
        parsed = editthinker.parse_answer(response("different", "[7]", '"6.5"'), "same")
        self.assertEqual(parsed["scores"], {"semantic": 7., "quality": 6.5})

    def test_reasoning_examples_are_not_parsed_as_feedback(self):
        text = '<think><score>{"semantic":10,"quality":10}</score><answer>wrong</answer></think>'
        parsed = editthinker.parse_answer(text + response("correct", 6, 7), "previous")
        self.assertEqual(parsed["next_prompt"], "correct")

    def test_invalid_feedback_does_not_silently_stop(self):
        for text in ("unfinished", response("new", "true", 7), response("new", 11, 8),
                     response("new", "NaN", 8), response("new", "[7,8]", 7)):
            with self.subTest(text=text), self.assertRaises(ValueError):
                editthinker.parse_answer(text, "previous")

    def test_launcher_uses_editthinker_weights(self):
        from harnessedit.serving.prompt_enhancer import arguments
        args = arguments(["--method", "editthinker", "--visible-devices", "0"])
        self.assertEqual(args.model_name, "EditThinker-8B")
        self.assertEqual(args.model_path, "../models/vlms/EditThinker-8B")
        self.assertEqual(args.max_new_tokens, 4096)


class EditingTests(unittest.TestCase):
    def run_loop(self, root, thinker, *, turns=5, fake=None):
        config, _ = configured(root)
        config.default["external_baseline"]["max_edit_turns"] = turns
        fake = fake or FakeGeneratorBackend()
        fake.generate = Mock(wraps=fake.generate)
        run = root / "run"
        run.mkdir()
        with patch.object(prompt_edit, "backend", return_value=thinker):
            payload, _ = editthinker.execute(request(), config, GeneratorNode(fake), run)
        return payload, fake, run

    def test_stops_after_initial_generation_without_changing_the_prompt(self):
        with tempfile.TemporaryDirectory() as temporary:
            thinker = client(response("unused", 8, 8))
            payload, fake, run = self.run_loop(Path(temporary), thinker)
            self.assertEqual(fake.generate.call_count, 1)
            self.assertEqual(payload["generator"]["prompt"], request().text_instruction)
            self.assertEqual(payload["preparation"]["stop_reason"], "satisfied")
            self.assertEqual(payload["costs"]["pe"]["vlm_calls"], 1)
            self.assertEqual(payload["costs"]["generator"]["edit_calls"], 1)
            self.assertTrue((run / "turns/turn_1.png").is_file())

    def test_regenerates_original_image_not_previous_generation(self):
        with tempfile.TemporaryDirectory() as temporary:
            thinker = client(response("Make the target red."), response("new unused instruction", 9, 8))
            payload, fake, run = self.run_loop(Path(temporary), thinker)
            self.assertEqual(fake.generate.call_count, 2)
            self.assertEqual([call.kwargs["source_image"] for call in fake.generate.call_args_list],
                             [request().images[0].data] * 2)
            self.assertEqual([call.kwargs["seed"] for call in fake.generate.call_args_list], [3, 3])
            self.assertEqual(payload["generator"]["prompt"], "Make the target red.")
            self.assertEqual(payload["costs"]["generator"]["edit_calls"], 2)
            self.assertEqual(payload["costs"]["pe"]["input_tokens"], 60)
            saved = read_json(run / "editthinker.json")
            self.assertEqual(len(saved["turns"]), 2)
            self.assertEqual(saved["turns"][1]["generator"]["images"][0]["index"], 1)
            self.assertEqual((run / "final_image.png").read_bytes(), (run / "turns/turn_2.png").read_bytes())

    def test_budget_includes_initial_edit_and_has_no_final_extra_feedback(self):
        with tempfile.TemporaryDirectory() as temporary:
            thinker = client(*(response(f"Rewrite {index}") for index in range(4)))
            payload, fake, run = self.run_loop(Path(temporary), thinker)
            self.assertEqual(fake.generate.call_count, 5)
            self.assertEqual(thinker.think_messages.call_count, 4)
            self.assertEqual(payload["preparation"]["stop_reason"], "max_edit_turns")
            self.assertEqual(len(list((run / "turns").glob("*.png"))), 5)

    def test_one_turn_budget_is_exactly_direct(self):
        with tempfile.TemporaryDirectory() as temporary:
            thinker = client()
            payload, fake, _ = self.run_loop(Path(temporary), thinker, turns=1)
            self.assertEqual(fake.generate.call_count, 1)
            thinker.think_messages.assert_not_called()
            self.assertEqual(payload["preparation"]["feedback_calls"], 0)

    def test_feedback_format_retry_does_not_repeat_generation(self):
        with tempfile.TemporaryDirectory() as temporary:
            thinker = client("invalid output", response("unused", 8, 8))
            payload, fake, run = self.run_loop(Path(temporary), thinker)
            self.assertEqual(fake.generate.call_count, 1)
            self.assertEqual(thinker.think_messages.call_count, 2)
            self.assertEqual(payload["costs"]["pe"]["vlm_calls"], 2)
            self.assertEqual(len(read_json(run / "editthinker.json")["turns"][0]["feedback"]["attempts"]), 2)

    def test_exhausted_feedback_is_failed_with_history_not_a_direct_result(self):
        with tempfile.TemporaryDirectory() as temporary:
            payload, fake, run = self.run_loop(Path(temporary), client("wrong", "wrong", "wrong"))
            self.assertEqual(fake.generate.call_count, 1)
            self.assertEqual(payload["execution"]["status"], "failed")
            self.assertIsNone(payload["images"]["final"])
            self.assertEqual(read_json(run / "failure.json")["failure_stage"], "editthinker_feedback")
            self.assertTrue((run / "turns/turn_1.png").is_file())

    def test_generator_error_counts_failed_attempt_and_does_not_return_earlier_image(self):
        fake = FakeGeneratorBackend()
        generate = fake.generate
        calls = []
        def fail_second(**kwargs):
            calls.append(kwargs)
            if len(calls) == 2:
                raise RuntimeError("generator unavailable")
            return generate(**kwargs)
        fake.generate = fail_second
        with tempfile.TemporaryDirectory() as temporary:
            payload, _, run = self.run_loop(Path(temporary), client(response()), fake=fake)
            self.assertEqual(payload["execution"]["status"], "failed")
            self.assertEqual(payload["costs"]["generator"]["edit_calls"], 2)
            self.assertEqual(read_json(run / "failure.json")["failure_stage"], "generator_execution")
            self.assertFalse((run / "final_image.png").exists())

    def test_native_benchmark_judges_only_final_output_and_resume_never_regenerates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config, _ = configured(root)
            image = root / "source.png"
            image.write_bytes(image_bytes())
            sample = BenchmarkSample("task", "source", "Turn it red.", (image,), {"category": "test"},
                                    {"image_sha256s": [digest(image.read_bytes())]})
            fake = FakeGeneratorBackend()
            fake.generate = Mock(wraps=fake.generate)
            thinker = client(response("unused", 8, 8))
            judge = Mock(benchmark="test")
            judge.evaluate.return_value = BenchmarkEvaluation("test", "test", "judge", True, {}, 75., .75, True, {})
            clock = SimpleNamespace(value=0.)
            def tick():
                clock.value += 1
                return clock.value
            def judgement(*args):
                clock.value += 1000
                record_server_queue(1000)
                return judge.evaluate.return_value
            judge.evaluate.side_effect = judgement
            generate = fake.generate
            def queued_generation(*args, **kwargs):
                clock.value += 110  # 100 waiting + 10 generating.
                record_server_queue(100)
                return generate(*args, **kwargs)
            def queued_feedback(*args):
                clock.value += 220  # 200 waiting + 20 reasoning.
                record_server_queue(200)
                return response("unused", 8, 8)
            thinker.think_messages.side_effect = queued_feedback
            with patch.object(prompt_edit, "backend", return_value=thinker), \
                 patch("harnessedit.backends.generator.build_generator_backend", return_value=fake), \
                 patch("harnessedit.serving.pool._QUEUE_SECONDS", ContextVar("test_queue", default=0.)), \
                 patch.object(fake, "generate", side_effect=queued_generation), \
                 patch("harnessedit.experiments.engine.execution.build_runtime", side_effect=AssertionError("no harness routing")), \
                 patch("harnessedit.experiments.engine.execution.time.perf_counter", side_effect=tick):
                options = dict(experiment=root, seed=3, order=0, mode="editthinker", workflow="", config=config,
                               judge=judge, context_id="judge", weights={})
                row = evaluate_sample(sample, **options)
                self.assertTrue(row["judge_valid"])
                self.assertGreaterEqual(row["method_seconds"], 30)
                self.assertLess(row["method_seconds"], 100)
                self.assertEqual(row["queue_seconds"], 300)
                self.assertEqual(judge.evaluate.call_count, 1)
                self.assertEqual(row["method_calls"], 2)
                evaluate_sample(sample, **options, judge_only=True)
                self.assertEqual(fake.generate.call_count, 1)
                thinker.think_messages.assert_called_once()


class SuiteTests(unittest.TestCase):
    setUp = suite_fixtures.SuiteTests.setUp
    run_suite = suite_fixtures.SuiteTests.run_suite

    def test_direct_editthinker_matrix_for_every_generator_and_benchmark(self):
        root = self.root
        template = root / "prompt.txt"
        template.write_text("{original_instruction} {rewritten_prompt}")
        values = load_mapping(ROOT / "configs/runtime/external_baselines.yaml")
        values["editthinker"]["prompt_path"] = str(template)
        settings = root / "external.json"
        atomic_json(settings, values)
        with patch.object(editthinker, "PROMPT_SHA256", digest(template.read_bytes())), \
             patch("harnessedit.experiments.recipes.resolve_snapshot", side_effect=AssertionError("no memory")):
            for generator in suite_fixtures.GENERATORS:
                result = self.run_suite(study="external", generator=generator, methods=["direct", "editthinker"],
                                        external_settings=str(settings))
                self.assertEqual(len(result["jobs"]), 8)
                self.assertEqual({job["method"] for job in result["jobs"]}, {"direct", "editthinker"})
        self.assertTrue(all(call["memory_source_generator"] is None for call in self.calls))
