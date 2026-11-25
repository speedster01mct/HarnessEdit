from __future__ import annotations

import copy
import csv
import importlib.util
import io
import json
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from PIL import Image

from harnessedit.config import load_mapping
import harnessedit.benchmarks.imgedit.dataset as dataset
import harnessedit.benchmarks.imgedit.report as report
import harnessedit.benchmarks.imgedit.visualize as visualize
from harnessedit.benchmarks.imgedit.judge import ImgEditJudge, parse_scores
from harnessedit.benchmarks.imgedit.prompts import load_prompts
from harnessedit.benchmarks.imgedit.scoring import CATEGORIES, score
from harnessedit.experiments.modes import SUITE_MODES
from harnessedit.common.paths import atomic_json, read_json
from harnessedit.reporting.aggregate import score_curve, score_mean
from harnessedit.experiments.engine.runner import run_experiment
from tests.helpers import ROOT, build_runtime, image_bytes

spec = importlib.util.spec_from_file_location("prepare_imgedit", ROOT / "tools/prepare_imgedit_bench.py")
prepare_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_module)


class StubJudge:
    def __init__(self, answers=None):
        self.answers = iter(answers) if answers else None
        self.calls = []
        self.last_usage = {}

    def think_messages(self, messages):
        self.calls.append(messages)
        self.last_usage = {"prompt_tokens": 50, "completion_tokens": 10}
        return next(self.answers) if self.answers else '{"scores":[4,3,4]}'


class ImgEditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / "data", prefix="test-imgedit-")
        self.root = Path(self.temporary.name)
        self.source = self.root / "source"
        folder = self.source / "Benchmark/singleturn"
        folder.mkdir(parents=True)
        rows, prompts = {}, {}
        for index, category in enumerate(CATEGORIES):
            Image.new("RGB", (16, 12), (index * 20, 100, 200)).save(folder / f"{index}.png")
            rows[str(index)] = {"id": f"{index}.png", "prompt": f"Original edit {index}", "edit_type": category}
            prompts[category] = ("Official anchors for " + category +
                ". The second and third score should no higher than first score!!!\n"
                "Example Response Format:\nBrief reasoning: Visual evidence.\n"
                "First Axis: A number from 1 to 5.\nSecond Axis: A number from 1 to 5.\n"
                "Third Axis: A number from 1 to 5.\nediting instruction is : <edit_prompt>.")
        atomic_json(folder / "singleturn.json", rows)
        atomic_json(folder / "judge_prompt.json", prompts)
        self.benchmark = self.root / "benchmarks/ImgEdit"
        prepare_module.prepare(self.benchmark, source=self.source)
        self.settings = copy.deepcopy(load_mapping(ROOT / "configs/benchmarks/imgedit.yaml"))
        self.settings["test_subset"] = {"fraction": 1, "seed": 0}
        self.samples, self.identity, _ = dataset.load_dataset(self.settings, str(self.benchmark.parent))
        self.prompts, self.prompt_digest = load_prompts(self.benchmark / "Benchmark/singleturn/judge_prompt.json")
        self.output = self.root / "result.png"
        self.output.write_bytes(image_bytes())

    def tearDown(self):
        self.temporary.cleanup()

    def judge(self, backend, **config):
        return ImgEditJudge(backend, self.prompts, self.prompt_digest,
                            {"model": "fixture", "transport_retries": 0, "format_retries": 1, **config})

    def test_prepare_is_offline_idempotent_and_preserves_existing_files(self):
        manifest = (self.benchmark / "source_manifest.json").read_bytes()
        with patch.object(prepare_module, "download_basic") as download:
            prepare_module.prepare(self.benchmark, download=True)
        download.assert_not_called()
        self.assertEqual((self.benchmark / "source_manifest.json").read_bytes(), manifest)
        annotation = self.benchmark / "Benchmark/singleturn/singleturn.json"
        annotation.write_text('{}')
        with self.assertRaises(ValueError):
            prepare_module.prepare(self.benchmark, source=self.source)
        self.assertEqual(annotation.read_text(), '{}')

    def test_prepare_rejects_unsafe_archive_paths(self):
        archive = self.root / "unsafe.tar"
        with tarfile.open(archive, "w") as tar:
            data = b"bad"
            item = tarfile.TarInfo("Benchmark/singleturn/../../outside.txt")
            item.size = len(data)
            tar.addfile(item, io.BytesIO(data))
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            prepare_module.extract_basic(archive, self.root / "extracted")

    def test_dataset_uses_original_keys_and_never_passes_category_to_request(self):
        self.assertEqual(self.identity["count"], 9)
        self.assertEqual(set(self.identity["categories"]), set(CATEGORIES))
        sample = self.samples[0]
        self.assertEqual(sample.instruction, "Original edit 0")
        request = sample.request().metadata()
        self.assertNotIn("category", request)
        self.assertNotIn("evaluation_context", request)
        selected, subset = dataset.select_test_subset(self.samples, {"test_subset": {"count": 9}})
        self.assertIsNone(subset)
        self.assertEqual(len(selected), 9)
        with self.assertRaises(ValueError):
            dataset.select_test_subset(self.samples, {"test_subset": {"count": 8}})
        ordered = dataset.order_samples(self.samples, 2)
        self.assertEqual(ordered, dataset.order_samples(self.samples, 99, [s.sample_id for s in ordered]))

    def test_freeze_detects_changed_images_and_training_reencoding(self):
        package = self.root / "warmup"
        source = self.samples[0].images[0]
        (package / "data").mkdir(parents=True)
        with Image.open(source) as image:
            image.save(package / "data/reencoded.bmp")
        row = {"sample_id": "private-training", "images": ["data/reencoded.bmp"], "reference_target": None}
        (package / "data/train.jsonl").write_text(json.dumps(row) + "\n")
        (package / "data/dev.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "overlaps Warm-up train"):
            dataset.validate_training_overlap(self.samples, package)
        source.write_bytes(source.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "source_manifest"):
            dataset.load_dataset(self.settings, str(self.benchmark.parent))

    def test_three_axis_contract_caps_and_reward(self):
        metrics = score([4, 3, 4])
        self.assertEqual(metrics["score_origin"], 3.67)
        self.assertAlmostEqual(metrics["score_percentage"], 73.4)
        self.assertAlmostEqual(metrics["learning_reward"], .734)
        self.assertEqual(score([1, 1, 1])["learning_reward"], .2)
        self.assertEqual(score([5, 5, 5])["learning_reward"], 1)
        self.assertEqual(parse_scores('```json\n{"scores":[4,3,4]}\n```')["reason"], "")
        for values in ([4, 5, 3], [1, 1], [True, 1, 1], [0, 1, 1], [5.0, 4, 3]):
            with self.assertRaises(ValueError):
                score(values)
        for answer in ('{"scores":[4,3,4],"scores":[5,5,5]}', '<think>{"scores":[5,5,5]}'):
            with self.assertRaises(ValueError):
                parse_scores(answer)

    def test_judge_corrects_invalid_response_and_reuses_completed_cache(self):
        backend = StubJudge(['{"scores":[2,5,5]}', '{"scores":[4,3,4],"reason":""}'])
        judge = self.judge(backend)
        path = self.root / "judge.json"
        result = judge.evaluate(self.samples[0], self.output, path)
        self.assertTrue(result.valid)
        self.assertEqual(len(backend.calls), 2)
        self.assertIn("must not exceed", backend.calls[1][0]["content"][0]["text"])
        self.assertEqual(result.metrics["axes"], ["First Axis", "Second Axis", "Third Axis"])
        self.assertEqual(sum(item["type"] == "image_url" for item in backend.calls[0][0]["content"]), 2)
        judge.evaluate(self.samples[0], self.output, path)
        self.assertEqual(len(backend.calls), 2)
        self.assertEqual(len(read_json(path)["dimensions"]["basic"]["attempts"]), 2)

    def test_style_and_extract_roles_match_the_two_actual_images(self):
        prompts = copy.deepcopy(self.prompts)
        prompts["style"] = ("You will be given an input image, a reference style, and the styled result. "
                            "Match the exemplar. " + prompts["style"])
        prompts["extract"] = ("You will be given an image with the object extracted on a white background. "
                              + prompts["extract"])
        judge = ImgEditJudge(StubJudge(), prompts, "roles", {"model": "fixture"})
        for category in ("style", "extract"):
            sample = next(s for s in self.samples if s.evaluation_context["category"] == category)
            inputs = judge.inputs(sample, self.output)["basic"]
            self.assertEqual(inputs["images"], [sample.images[0], self.output])
            self.assertNotIn("a reference style", inputs["prompt"])
            self.assertIn("a source image and", inputs["prompt"])

    def test_explicit_download_recovers_missing_local_assets_without_overwrite(self):
        destination = self.root / "incomplete"
        annotation = destination / "Benchmark/singleturn/singleturn.json"
        annotation.parent.mkdir(parents=True)
        annotation.write_bytes((self.source / "Benchmark/singleturn/singleturn.json").read_bytes())
        def downloaded(target):
            import shutil
            shutil.copytree(self.source, target, dirs_exist_ok=True)
            return {"dataset": "sysuyy/ImgEdit", "revision": "fixture-revision", "asset": "Benchmark.tar"}
        with patch.object(prepare_module, "download_basic", side_effect=downloaded) as download:
            frozen = prepare_module.prepare(destination, download=True)
        self.assertEqual(frozen["count"], 9)
        self.assertEqual(frozen["source"]["revision"], "fixture-revision")
        download.assert_called_once()

    def test_macro_mean_and_curve_do_not_weight_large_classes_more(self):
        rows = [{"category": category, "Score": 1} for category in CATEGORIES]
        rows += [{"category": CATEGORIES[0], "Score": 5}] * 3
        self.assertAlmostEqual(score_mean(rows, categories=CATEGORIES), (4 + 8) / 9)
        self.assertNotAlmostEqual(score_mean(rows), score_mean(rows, categories=CATEGORIES))
        curve = score_curve(rows, field="Score", categories=CATEGORIES)
        self.assertEqual(curve[:8], [None] * 8)
        self.assertEqual(curve[8], 1)
        self.assertAlmostEqual(curve[-1], 12 / 9)
        self.assertIsNone(score_mean(rows[:-4], categories=CATEGORIES))

    def fixture_reports(self, *, missing=False):
        root = self.root / "reports"
        cases = [*self.samples, *[replace(self.samples[0], sample_id=f"extra-{i}") for i in range(3)]]
        for method_index, method in enumerate(SUITE_MODES):
            experiment = root / method
            manifest = {"benchmark": "imgedit", "mode": method, "workflow": "", "cost_scope": "method_only",
                        "evaluation_context_id": "fixture", "judge_identity": {"model": "Fixture-not-real-results"},
                        "seeds": [0], "order": {"0": [s.sample_id for s in cases]},
                        "samples": [{"sample_id": s.sample_id, "category": s.evaluation_context["category"]} for s in cases],
                        "config_fingerprint": "fixed", "single_pass": False, "routing_cost_scale": .75,
                        "warm_start": {"snapshot_sha256": "same"}}
            if method.startswith("warm-online"):
                manifest["feedback"] = {"mode": "batched", "batch_size": 2}
            atomic_json(experiment / "manifest.json", manifest)
            for index, sample in enumerate(cases):
                run = experiment / "runs/seed-0" / sample.sample_id
                value = (5 if index >= 9 else 1) if method == "warm-frozen" else 2 + method_index * .25
                valid = not (missing and index == 8)
                atomic_json(run / "sample.json", {"status": "completed", "judge_valid": valid,
                    "method_cost": 9 if not valid else 1, "selected_workflow": "ReasonedPE",
                    "executed_workflow": "DirectPE", "feedback_round": index // 2 + 1})
                atomic_json(run / "judge.json", {"evaluation": {"valid": valid, "score": value * 20,
                            "metrics": {"score_origin": value}, "evaluation_context_id": "fixture"}})
        return root

    def table(self, root, name):
        with (root / "report" / f"{name}.csv").open() as handle:
            return list(csv.DictReader(handle))

    def test_reports_figures_share_native_macro_scores_and_decision_routes(self):
        from matplotlib.figure import Figure
        root = self.fixture_reports()
        report.aggregate(root)
        rows = {r["method"]: r for r in self.table(root, "overall")}
        self.assertAlmostEqual(float(rows["warm-frozen"]["Score"]), 12 / 9)
        paired = self.table(root, "warm_comparison")[0]
        self.assertAlmostEqual(float(paired["FrozenScore"]), 12 / 9)
        self.assertEqual(read_json(root / "report/protocol.json")["score_range"], [1, 5])
        captured, original = {}, Figure.savefig
        def save(figure, path, **kwargs):
            captured.setdefault(Path(path).stem, figure)
            return original(figure, path, **kwargs)
        with patch.object(Figure, "savefig", new=save):
            result = visualize.plot(root)
        self.assertEqual(len(result["figures"]), 8)
        self.assertTrue(all(Path(p).parent == root / "report/figures" for p in result["figures"]))
        axes = captured["overall_score"].axes[0]
        self.assertEqual(axes.get_ylabel(), "Overall Score (1–5)")
        self.assertAlmostEqual(axes.patches[2].get_height(), 12 / 9)
        comparison = captured["warm_comparison"].axes[0]
        self.assertAlmostEqual(comparison.patches[0].get_height(), axes.patches[2].get_height())
        self.assertAlmostEqual(comparison.patches[1].get_height(), 12 / 9)
        line = captured["warm_comparison"].axes[1].lines[0]
        self.assertTrue(all(value != value for value in line.get_ydata()[:8]))
        self.assertAlmostEqual(line.get_ydata()[-1], 3 - 12 / 9)
        audit = self.table(root, "routing_audit")
        self.assertTrue(all(row["selected_workflow"] == "ReasonedPE" and row["executed_workflow"] == "DirectPE" for row in audit))

    def test_missing_category_is_na_not_eight_category_average(self):
        root = self.fixture_reports(missing=True)
        report.aggregate(root)
        self.assertTrue(all(row["Score"] == "" for row in self.table(root, "overall")))
        self.assertEqual(self.table(root, "warm_comparison")[0]["Delta"], "")
        self.assertEqual(len(visualize.plot(root)["figures"]), 8)
