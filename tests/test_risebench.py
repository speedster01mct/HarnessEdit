from __future__ import annotations

import json
import copy
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harnessedit.common.samples import BenchmarkSample
from harnessedit.common.paths import atomic_json, digest, read_json
from harnessedit.benchmarks.risebench.dataset import flag, load_dataset
from harnessedit.benchmarks.risebench.judge import RISEBenchJudge, dimension_inputs, parse_score
from harnessedit.benchmarks.risebench.prompts import NAMES, load_prompts
from harnessedit.benchmarks.risebench.report import aggregate
from harnessedit.benchmarks.risebench.scoring import score
from tests.helpers import image_bytes, build_runtime


class StubJudge:
    def __init__(self, answers=None):
        self.answers = iter(answers) if answers is not None else None
        self.calls = []
        self.last_usage = {}

    def think_messages(self, messages):
        self.calls.append(messages)
        self.last_usage = {"prompt_tokens": 100, "completion_tokens": 10}
        return next(self.answers) if self.answers is not None else "Final Score: 5"


class RISEBenchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.image = self.root / "source.png"
        self.image.write_bytes(image_bytes())
        self.output = self.root / "output.png"
        self.output.write_bytes(image_bytes())
        self.prompts = {name: f"{name}: {{instruct}} {{reference}}" for name in NAMES}
        self.sample = BenchmarkSample("risebench-example", "example", "edit the square", (self.image,), {
            "category": "temporal_reasoning", "subtask": "Life Progression", "reference": "secret reference",
            "reference_txt": None, "reference_image": None, "reasoning_img": False,
            "consistency_free": False, "reasoning_wo_ins": False},
            {"sample_digest": "sample", "image_sha256": digest(self.image.read_bytes())})

    def tearDown(self):
        self.temporary.cleanup()

    def judge(self, backend, **config):
        return RISEBenchJudge(backend, self.prompts, "prompts", {"model": "local", "format_retries": 0, **config})

    def test_boolean_flags_are_explicit(self):
        for value in (None, False, "False", "", float("nan")):
            self.assertFalse(flag(value))
        self.assertTrue(flag("True"))
        with self.assertRaises(ValueError):
            flag("maybe")

    def test_official_weights_and_penalty(self):
        context = self.sample.evaluation_context
        self.assertEqual(score(context, {"AC": 5, "R": 5, "VP": 5})["score_percentage"], 100)
        self.assertEqual(score(context, {"AC": 5, "R": 1, "VP": 5})["score_percentage"], 12.5)
        exempt = score({**context, "consistency_free": True}, {"R": 4, "VP": 5})
        self.assertIsNone(exempt["AC"])
        self.assertAlmostEqual(exempt["score_origin"], 4.2)
        with self.assertRaises(ValueError):
            score(context, {"AC": 5, "R": 5, "VP": True})

    def test_logical_binary_zero_is_valid(self):
        context = {**self.sample.evaluation_context, "category": "logical_reasoning"}
        result = score(context, {"AC": 0, "R": 1})
        self.assertEqual(result["score_percentage"], 70)
        self.assertIsNone(result["VP"])
        self.assertEqual(score(context, {"AC": 0, "R": 0})["score_percentage"], 0)
        self.assertEqual(score(context, {"AC": 1, "R": 0})["score_percentage"], 2.5)
        self.assertEqual(parse_score("**Final Score**: **0**", True), 0)
        self.assertEqual(parse_score("Final Score：[[4]]", False), 4)
        self.assertEqual(parse_score("Final Score: 4/5", False), 4)
        self.assertEqual(parse_score("Final Score: (1)", True), 1)
        for text in ("Final Score: 4.5", "Final Score: 5/1", "Final Score: [5)"):
            with self.assertRaises(ValueError):
                parse_score(text, False)
        for text in ("Final Score: 5", "Final Score: 0.5", "Final Score: 1\nFinal Score: 0", "<think>Final Score: 1"):
            with self.assertRaises(ValueError):
                parse_score(text, True)

    def test_reference_roles_and_exempt_dimensions(self):
        context = dict(self.sample.evaluation_context)
        context.update(category="logical_reasoning", reference_image=self.image, reasoning_wo_ins=True)
        from dataclasses import replace
        sample = replace(self.sample, evaluation_context=context)
        values = dimension_inputs(sample, self.output, self.prompts)
        self.assertEqual(set(values), {"AC", "R"})
        self.assertEqual(values["R"]["prompt_name"], "prompt_logical_img_wo_q")
        self.assertEqual(values["AC"]["images"], [self.image, self.output])
        context = {**self.sample.evaluation_context, "consistency_free": True}
        self.assertEqual(set(dimension_inputs(replace(self.sample, evaluation_context=context), self.output, self.prompts)), {"R", "VP"})
        for category in ("temporal_reasoning", "causal_reasoning", "spatial_reasoning"):
            context = {**self.sample.evaluation_context, "category": category, "reasoning_img": True}
            values = dimension_inputs(replace(self.sample, evaluation_context=context), self.output, self.prompts)
            self.assertEqual(values["R"]["images"], [self.image, self.output])
        reference = self.root / "reference.png"
        reference.write_bytes(image_bytes())
        context = {**context, "reference_image": reference}
        values = dimension_inputs(replace(self.sample, evaluation_context=context), self.output, self.prompts)
        self.assertEqual(values["R"]["prompt_name"], "prompt_spatial_ref_img")
        self.assertEqual(values["AC"]["images"], [reference, self.output])
        context = {**self.sample.evaluation_context, "category": "logical_reasoning", "reference_txt": "answer"}
        values = dimension_inputs(replace(self.sample, evaluation_context=context), self.output, self.prompts)
        self.assertEqual(values["R"]["images"], [self.output])
        self.assertEqual(values["AC"]["prompt_name"], "prompt_logical_cons_ans")

    def test_resume_only_missing_dimensions(self):
        path = self.root / "judge.json"
        backend = StubJudge(["Final Score: 5", "malformed"])
        self.assertFalse(self.judge(backend).evaluate(self.sample, self.output, path).valid)
        backend = StubJudge(["Final Score: 4", "Final Score: 5"])
        evaluation = self.judge(backend).evaluate(self.sample, self.output, path)
        self.assertTrue(evaluation.valid)
        self.assertEqual(len(backend.calls), 2)
        self.judge(backend).evaluate(self.sample, self.output, path)
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(len(read_json(path)["dimensions"]["R"]["attempts"]), 2)

    def test_changed_output_cannot_reuse_cache(self):
        path = self.root / "judge.json"
        self.judge(StubJudge()).evaluate(self.sample, self.output, path)
        self.output.write_bytes(self.output.read_bytes() + b"changed")
        with self.assertRaises(ValueError):
            self.judge(StubJudge()).evaluate(self.sample, self.output, path)

    def test_source_is_static_not_imported(self):
        path = self.root / "utils.py"
        path.write_text("raise RuntimeError('must not execute')\n" + "\n".join(f"{key} = {value!r}" for key, value in self.prompts.items()), encoding="utf-8")
        prompts, fingerprint = load_prompts(path)
        self.assertEqual(prompts, self.prompts)
        self.assertEqual(len(fingerprint), 64)

    def test_dataset_and_reference_separation(self):
        benchmark = self.root / "RISEBench"
        (benchmark / "data").mkdir(parents=True)
        (benchmark / "data/input.png").write_bytes(self.image.read_bytes())
        row = {"index": "one", "category": "temporal_reasoning", "subtask": "Life Progression",
               "image": "input.png", "instruction": "change it", "reference": "secret"}
        atomic_json(benchmark / "datav2_total_w_subtask.json", [row])
        samples, identity, _ = load_dataset({"benchmark": {}}, str(self.root))
        self.assertEqual(identity["count"], 1)
        self.assertNotIn("secret", json.dumps(samples[0].request().metadata()))
        atomic_json(benchmark / "datav2_total_w_subtask.json", [{**row, "image": "../source.png"}])
        with self.assertRaises(ValueError):
            load_dataset({"benchmark": {}}, str(self.root))


    def test_report_averages_only_valid_samples_and_keeps_sample_counts(self):
        root = self.root / "results"
        experiment = root / "direct"
        manifest = {"benchmark": "risebench", "cost_scope": "method_only", "mode": "direct", "workflow": "",
                    "evaluation_context_id": "context", "seeds": [0], "order": {"0": ["one", "two"]},
                    "samples": [{"sample_id": name, "category": "logical_reasoning", "subtask": "Puzzle"} for name in ("one", "two")]}
        atomic_json(experiment / "manifest.json", manifest)
        run = experiment / "runs/seed-0/one"
        atomic_json(run / "sample.json", {"status": "completed", "judge_valid": True, "method_cost": 1})
        atomic_json(run / "judge.json", {"evaluation": {"valid": True, "evaluation_context_id": "context", "score": 100,
                    "completion": True, "metrics": {"AC": 5, "R": 5, "VP": None}}})
        aggregate(root)
        import csv
        with (root / "report/overall.csv").open() as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(set(row), {"method", "Score", "Valid", "N", "Cost", "LatencySeconds", "LatencyN", "TimingPairs", "DirectReferenceSeconds"})
        self.assertEqual((int(row["Valid"]), int(row["N"])), (1, 2))
        self.assertEqual(float(row["Score"]), 100)
        self.assertNotIn("AC", row)
        from harnessedit.benchmarks.risebench.visualize import plot
        result = plot(root)
        self.assertEqual(len(result["figures"]), 8)
        self.assertEqual(set(result["unavailable"]), {"routing", "warm_comparison", "score_cost"})

    def test_report_excludes_invalid_scores_but_retains_real_zero_and_failed_costs(self):
        import csv
        from harnessedit.common.paths import atomic_text
        root = self.root / "invalid-results"
        cases = {"zero": ("completed", True, 0), "full": ("completed", True, 100),
                 "failed": ("failed", True, 100), "unjudged": ("completed", False, None),
                 "nan": ("completed", True, float("nan")), "bool": ("completed", True, True),
                 "out-of-range": ("completed", True, 101)}
        atomic_json(root / "direct/manifest.json", {
            "benchmark": "risebench", "cost_scope": "method_only", "mode": "direct", "workflow": "",
            "evaluation_context_id": "context", "seeds": [0], "order": {"0": list(cases)},
            "samples": [{"sample_id": name} for name in cases]})
        for name, (status, valid, value) in cases.items():
            run = root / "direct/runs/seed-0" / name
            atomic_json(run / "sample.json", {"status": status, "judge_valid": valid,
                                              "method_cost": 9 if name == "failed" else 2, "method_seconds": 9 if name == "failed" else 2,
                                              "queue_seconds": 0, "latency_clock": "editing_wall"})
            # Simulate a malformed legacy cache, including non-standard JSON NaN.
            atomic_text(run / "judge.json", json.dumps({"evaluation": {"valid": valid, "score": value,
                        "evaluation_context_id": "context", "completion": (value == 100) if type(value) is int and 0 <= value <= 100 else None, "metrics": {"AC": 5, "R": 5}}}))
        aggregate(root)
        with (root / "report/overall.csv").open() as handle:
            row = next(csv.DictReader(handle))
        self.assertEqual(float(row["Score"]), 50)
        self.assertEqual((int(row["Valid"]), int(row["N"])), (2, 7))
        self.assertEqual(float(row["Cost"]), 1)
        self.assertEqual(float(row["LatencySeconds"]), 3)

    def test_empty_scores_still_plot_all_methods_as_na(self):
        import csv
        from matplotlib.figure import Figure
        from harnessedit.benchmarks.risebench.visualize import plot
        root = self.root / "empty-results"
        for method in ("direct", "warm-online-full"):
            atomic_json(root / method / "manifest.json", {
                "benchmark": "risebench", "cost_scope": "method_only", "mode": method, "workflow": "",
                "evaluation_context_id": "context", "seeds": [0], "order": {"0": ["one", "two"]},
                "samples": [{"sample_id": name, "category": "temporal_reasoning", "subtask": "Life Progression"}
                            for name in ("one", "two")]})
        aggregate(root)
        with (root / "report/overall.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertTrue(all(row["Score"] == "" and row["Valid"] == "0" for row in rows))
        figures, save = [], Figure.savefig
        def capture(figure, *args, **kwargs):
            figures.append(figure)
            return save(figure, *args, **kwargs)
        with patch.object(Figure, "savefig", new=capture):
            result = plot(root)
        self.assertEqual(len(result["figures"]), 8)
        self.assertEqual([text.get_text() for text in figures[0].axes[0].texts], ["N/A", "N/A"])
        self.assertEqual(len(figures[0].axes[0].patches), 0)
        self.assertEqual([label.get_text() for label in figures[0].axes[0].get_xticklabels()],
                         ["Direct\nn=0/2", "Warm-Online-Full\nn=0/2"])

    def test_cli_continues_after_sample_failures_but_propagates_integrity_errors(self):
        import io
        from harnessedit.experiments.engine.runner import main
        summary = {"status": "completed_with_errors", "judge_invalid": 2,
                   "generation_failed": 1, "generation_pending": 0}
        with patch("harnessedit.experiments.engine.runner.run_experiment", return_value=summary), \
             patch("sys.stdout", new_callable=io.StringIO) as output:
            main(["run", "--mode", "direct"])
        self.assertEqual(json.loads(output.getvalue()), summary)
        with patch("harnessedit.experiments.engine.runner.run_experiment", side_effect=ValueError("context mismatch")):
            with self.assertRaisesRegex(ValueError, "context mismatch"):
                main(["run", "--mode", "direct"])




    def test_failed_judge_keeps_image_without_feedback(self):
        from harnessedit.experiments.engine.execution import evaluate_sample
        from harnessedit.config import load_project_config
        from tests.helpers import ROOT
        from dataclasses import replace
        config = load_project_config(ROOT / "configs")
        default = dict(config.default)
        default["paths"] = {"experience_bank": str(self.root / "memory/experience.jsonl"),
                            "bucket_memory": str(self.root / "memory/bucket.jsonl")}
        config = replace(config, default=default)
        kwargs = dict(experiment=self.root / "experiment", seed=0, order=0, mode="cold-online",
                      workflow="DirectPE", config=config, context_id="unused", weights={"edit_calls": 1})
        with patch("harnessedit.experiments.engine.execution.build_runtime", return_value=build_runtime(self.root / "runtime")) as factory:
            result = evaluate_sample(self.sample, judge=self.judge(StubJudge(["bad"])), **kwargs)
            self.assertEqual(result["status"], "completed")
            self.assertFalse(result["judge_valid"])
            self.assertFalse(Path(default["paths"]["experience_bank"]).exists())
            self.assertTrue((kwargs["experiment"] / result["final_image_path"]).is_file())
            self.assertEqual(factory.call_count, 1)

    def test_direct_baseline_bypasses_task_analyzer(self):
        from dataclasses import replace
        from harnessedit.config import load_project_config
        from harnessedit.experiments.engine.execution import evaluate_sample
        from harnessedit.testing import FakeGeneratorBackend
        from tests.helpers import ROOT
        config = load_project_config(ROOT / "configs")
        config = replace(config, default={**config.default, "benchmark_seed": 0})
        config.default["routing"]["latency"]["directory"] = str(self.root / "timing")
        judge = self.judge(StubJudge())
        with patch("harnessedit.backends.generator.build_generator_backend", return_value=FakeGeneratorBackend()), \
             patch("harnessedit.experiments.engine.execution.build_runtime") as factory:
            row = evaluate_sample(self.sample, experiment=self.root / "experiment", seed=0, order=0, mode="direct",
                       workflow="", config=config, judge=judge, context_id=judge.context_id, weights={"edit_calls": 1})
        factory.assert_not_called()
        self.assertEqual(row["method_calls"], 1)
        self.assertIsNone(row["method_cost"])
        self.assertGreater(row["method_seconds"], 0)
        self.assertTrue(row["judge_valid"])




    def test_no_cost_changes_routing_not_method_accounting(self):
        from harnessedit.config import load_project_config
        from harnessedit.experiments.engine.execution import configure_run
        from harnessedit.common.costs import method_cost
        from tests.helpers import ROOT
        base = load_project_config(ROOT / "configs")
        original = copy.deepcopy(base.default)
        with patch("harnessedit.experiments.engine.execution.with_service_group", return_value=base):
            config = configure_run(base, 0, self.root / "memory", "warm-online-quality", False)
        routing = config.default["routing"]
        self.assertEqual(routing["utility"]["objective"], "quality")
        self.assertEqual(routing["utility"]["cost_weights"], {})
        self.assertGreater(routing["utility"]["latency_weight"], 0)
        self.assertNotIn("complexity_weight", routing["prior"])
        self.assertEqual(routing["prior"]["redundancy_weight"], base.default["routing"]["prior"]["redundancy_weight"])
        self.assertNotIn("exploration", config.default)
        self.assertEqual(base.default["routing"]["utility"]["cost_weights"], {})
        self.assertEqual(base.default, original)

    def test_suite_report_excludes_warmup_and_unrequested_methods(self):
        root = self.root / "suite"
        for name in ("direct", "cold-online", "warmup"):
            manifest = {"benchmark": "minibench" if name == "warmup" else "risebench",
                        "cost_scope": "method_only", "mode": name, "workflow": "",
                        "evaluation_context_id": "context", "seeds": [0],
                        "order": {"0": ["one"]}, "samples": [{"sample_id": "one"}]}
            atomic_json(root / name / "manifest.json", manifest)
        result = aggregate(root, modes=("direct",))
        self.assertEqual(result["methods"], 1)
        self.assertEqual(result["planned_evaluations"], 1)

    def test_report_does_not_mix_online_round_sizes(self):
        root = self.root / "mixed-policy"
        for seed, size in ((0, 2), (1, 4)):
            atomic_json(root / f"online-{seed}" / "manifest.json", {
                "benchmark": "risebench", "cost_scope": "method_only", "mode": "warm-online-full", "workflow": "",
                "evaluation_context_id": "context", "seeds": [seed], "order": {str(seed): ["one"]},
                "samples": [{"sample_id": "one"}], "feedback": {"mode": "batched", "batch_size": size}})
        with self.assertRaisesRegex(ValueError, "feedback protocols"):
            aggregate(root)

    def test_report_rejects_frozen_or_malformed_no_cost_protocols_without_rewriting_history(self):
        for feedback in (None, {"mode": "batched", "batch_size": 0}):
            with self.subTest(feedback=feedback):
                root = self.root / "invalid-warm-online-quality"
                path = root / "manifest.json"
                manifest = {"benchmark": "risebench", "mode": "warm-online-quality", "workflow": "",
                            "cost_scope": "method_only", "evaluation_context_id": "context",
                            "feedback": feedback, "samples": []}
                atomic_json(path, manifest)
                original = path.read_bytes()
                with self.assertRaisesRegex(ValueError, "Warm-Online-Quality results lack Online|invalid Online feedback"):
                    aggregate(root)
                self.assertEqual(path.read_bytes(), original)
