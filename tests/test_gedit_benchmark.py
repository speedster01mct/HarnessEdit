from __future__ import annotations

import base64
import copy
import csv
import importlib.util
import io
import json
import math
import subprocess
import tempfile
import threading
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
from PIL import Image

from harnessedit.config import load_mapping
import harnessedit.benchmarks.geditbench.dataset as dataset
import harnessedit.benchmarks.geditbench.report as report
import harnessedit.benchmarks.geditbench.visualize as visualize
from harnessedit.benchmarks.geditbench.judge import GEditBenchJudge, parse_scores
from harnessedit.benchmarks.geditbench.prompts import NAMES, load_prompts
from harnessedit.benchmarks.geditbench.scoring import CATEGORIES, score
from harnessedit.experiments.modes import SUITE_MODES
from harnessedit.common.paths import atomic_json, digest, inside, read_json
from harnessedit.experiments.engine.runner import run_experiment
from tests.helpers import ROOT, build_runtime, image_bytes

spec = importlib.util.spec_from_file_location("prepare_gedit", ROOT / "tools/prepare_gedit_bench.py")
prepare_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(prepare_module)


class StubJudge:
    def __init__(self, answers=None):
        self.answers = iter(answers) if answers else None
        self.calls, self.last_usage = [], {}

    def think_messages(self, messages):
        self.calls.append(messages)
        self.last_usage = {"prompt_tokens": 50, "completion_tokens": 10}
        return next(self.answers) if self.answers else '{"score":[8,9],"reasoning":""}'


class GEditTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / "data", prefix="test-gedit-")
        self.root = Path(self.temporary.name)
        self.source = self.root / "arrow"
        self.source.mkdir()
        values = []
        for index, category in enumerate(CATEGORIES):
            buffer = io.BytesIO()
            Image.new("RGB", (32, 16), (index * 20, 100, 200)).save(buffer, format="PNG")
            values.append({"key": f"key{index}", "task_type": category, "instruction": f"Original edit {index}",
                           "instruction_language": "en", "Intersection_exist": index % 2 == 0,
                           "input_image_raw": {"bytes": buffer.getvalue(), "path": None}})
        values.append({**values[0], "instruction_language": "cn", "instruction": "中文版本"})
        self.write_arrow(values)
        self.rubric = self.root / "vie_prompts.py"
        constants = ("Official context with JSON score and reasoning.", "Two ordered images.",
                     "Score editing success and preservation from 0 to 10: <instruction>",
                     "Score naturalness and absence of artifacts from 0 to 10.")
        self.rubric.write_text("\n".join(f"{name} = {value!r}" for name, value in zip(NAMES, constants))
                               + '\nraise RuntimeError("Upstream Python must never execute")\n')
        self.benchmark = self.root / "benchmarks/GEdit-Bench"
        prepare_module.prepare(self.benchmark, source=self.source, rubrics_source=self.rubric)
        self.settings = copy.deepcopy(load_mapping(ROOT / "configs/benchmarks/geditbench.yaml"))
        self.settings["test_subset"] = {"fraction": 1, "seed": 0}
        self.samples, self.identity, _ = dataset.load_dataset(self.settings, str(self.benchmark.parent))
        self.prompts, self.prompt_digest = load_prompts(self.benchmark / "evaluation/vie_prompts.py")
        self.output = self.root / "output.png"
        self.output.write_bytes(image_bytes())

    def tearDown(self):
        self.temporary.cleanup()

    def write_arrow(self, rows):
        table = pa.Table.from_pylist(rows)
        with pa.OSFile(str(self.source / "data.arrow"), "wb") as handle:
            with pa.ipc.new_stream(handle, table.schema) as writer:
                writer.write_table(table)
        atomic_json(self.source / "state.json", {"_data_files": [{"filename": "data.arrow"}]})
        atomic_json(self.source / "dataset_info.json", {"features": {}})

    def snapshot_contents(self):
        with pa.memory_map(str(self.source / "data.arrow"), "r") as handle:
            table = pa.ipc.open_stream(handle).read_all()
        names = [f"data-{index:05d}-of-00009.arrow" for index in range(9)]
        contents = {"state.json": json.dumps({"_data_files": [{"filename": name} for name in names]}).encode(),
                    "dataset_info.json": (self.source / "dataset_info.json").read_bytes()}
        for index, name in enumerate(names):
            buffer = pa.BufferOutputStream()
            with pa.ipc.new_stream(buffer, table.schema) as writer:
                writer.write_table(table.take(pa.array(list(range(index, len(table), 9)))))
            contents[name] = buffer.getvalue().to_pybytes()
        return contents

    def judge(self, backend, **config):
        return GEditBenchJudge(backend, self.prompts, self.prompt_digest,
            {"model": "fixture", "transport_retries": 0, "format_retries": 1, **config})

    def test_prepare_preserves_original_bytes_and_is_offline_idempotent(self):
        frozen = read_json(self.benchmark / "source_manifest.json")
        self.assertEqual(frozen["count"], 11)
        self.assertIsNone(frozen["source"]["revision"])
        with pa.memory_map(str(self.source / "data.arrow"), "r") as handle:
            originals = pa.ipc.open_stream(handle).read_all().to_pylist()
        for sample in self.samples:
            original = next(row for row in originals if row["key"] == sample.source_id)
            self.assertEqual(sample.images[0].read_bytes(), original["input_image_raw"]["bytes"])
        with patch.object(prepare_module, "download_snapshot") as download, \
             patch.object(prepare_module, "download_rubric") as rubric:
            self.assertEqual(prepare_module.prepare(self.benchmark, download=True), frozen)
        download.assert_not_called()
        rubric.assert_not_called()
        self.assertEqual(len(originals), 12)
        path = self.benchmark / "data/samples.jsonl"
        original = path.read_text()
        path.write_text(original.replace("Original edit", "Changed edit", 1))
        with self.assertRaisesRegex(ValueError, "Frozen GEdit"):
            prepare_module.prepare(self.benchmark)
        self.assertIn("Changed edit", path.read_text())

    def test_dataset_roles_balanced_subset_and_saved_order(self):
        self.assertEqual(set(self.identity["categories"]), set(CATEGORIES))
        self.assertTrue(all(s.evaluation_context["language"] == "en" for s in self.samples))
        self.assertNotIn("category", self.samples[0].request().metadata())
        larger = [*self.samples, *[replace(self.samples[0], sample_id=f"extra{i}") for i in range(15)]]
        options = {"test_subset": {"count": 15, "seed": 4}}
        selected, subset = dataset.select_test_subset(larger, options)
        self.assertEqual(selected, dataset.select_test_subset(larger, options)[0])
        self.assertEqual(subset["count"], 15)
        self.assertEqual(set(subset["categories"]), set(CATEGORIES))
        self.assertEqual(len(dataset.select_test_subset(larger, {})[0]), 26)
        with self.assertRaises(ValueError):
            dataset.select_test_subset(larger, {"test_subset": {"count": 10}})
        ordered = dataset.order_samples(larger, 2)
        self.assertEqual(ordered, dataset.order_samples(larger, 99, [s.sample_id for s in ordered]))

    def test_native_minima_geometric_score_zero_and_numeric_contract(self):
        result = score([8, 6], [9, 7])
        self.assertEqual((result["SC"], result["PQ"]), (6, 7))
        self.assertAlmostEqual(result["score_origin"], math.sqrt(42))
        self.assertAlmostEqual(result["learning_reward"], math.sqrt(42) / 10)
        self.assertEqual(score([0, 9], [10, 10])["learning_reward"], 0)
        self.assertEqual(score([10, 10], [10, 10])["learning_reward"], 1)
        self.assertEqual(parse_scores('<think>done</think>\n```json\n{"score":[8.0,7]}\n```')["score"], [8, 7])
        self.assertEqual(parse_scores('{"score":[0,0]}')["reasoning"], "")
        for value in ([True, 8], [8], [8, 9, 10], [-1, 4], [11, 8], [7.5, 8], [float('nan'), 1], ["8", 9]):
            with self.assertRaises(ValueError):
                score(value, [8, 8])
        for answer in ('{"score":[8,8],"score":[9,9]}', '<think>{"score":[9,9]}', '[9,9]'):
            with self.assertRaises(ValueError):
                parse_scores(answer)

    def test_sc_pq_inputs_are_independent_and_png_uses_official_area(self):
        backend = StubJudge()
        result = self.judge(backend).evaluate(self.samples[0], self.output, self.root / "judge.json")
        self.assertTrue(result.valid)
        sc, pq = [call[0]["content"] for call in backend.calls]
        self.assertEqual(sum(item["type"] == "image_url" for item in sc), 2)
        self.assertEqual(sum(item["type"] == "image_url" for item in pq), 1)
        self.assertIn(self.samples[0].instruction, sc[0]["text"])
        self.assertNotIn(self.samples[0].instruction, pq[0]["text"])
        encoded = next(item["image_url"]["url"] for item in sc if item["type"] == "image_url")
        self.assertTrue(encoded.startswith("data:image/png;base64,"))
        with Image.open(io.BytesIO(base64.b64decode(encoded.split(",", 1)[1]))) as image:
            self.assertEqual(image.size, (724, 362))
        self.assertEqual(read_json(self.root / "judge.json")["dimensions"]["PQ"]["attempts"][0]["image_roles"], ["Edited image:"])

    def test_resume_keeps_sc_retries_only_pq_and_binds_output_and_protocol(self):
        backend = StubJudge(['{"score":[8,9]}', 'bad', 'still bad'])
        judge = self.judge(backend)
        path = self.root / "judge.json"
        self.assertFalse(judge.evaluate(self.samples[0], self.output, path).valid)
        self.assertEqual(len(backend.calls), 3)
        self.assertIn("Correct the previous response", backend.calls[2][0]["content"][0]["text"])
        backend.answers = iter(['{"score":[9,7]}'])
        evaluation = judge.evaluate(self.samples[0], self.output, path)
        self.assertTrue(evaluation.valid)
        self.assertEqual(len(backend.calls), 4)
        self.assertEqual(sum(item["type"] == "image_url" for item in backend.calls[-1][0]["content"]), 1)
        judge.evaluate(self.samples[0], self.output, path)
        self.assertEqual(len(backend.calls), 4)
        with self.assertRaisesRegex(ValueError, "another output/protocol"):
            self.judge(backend, image_area=256**2).evaluate(self.samples[0], self.output, path)
        self.output.write_bytes(self.output.read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "another output/protocol"):
            judge.evaluate(self.samples[0], self.output, path)

    def test_training_reencoded_inputs_and_source_ids_cannot_overlap(self):
        package = self.root / "warmup"
        (package / "data").mkdir(parents=True)
        with Image.open(self.samples[0].images[0]) as image:
            image.save(package / "data/reference.bmp")
        row = {"sample_id": "private", "images": [], "reference_target": "data/reference.bmp"}
        (package / "data/train.jsonl").write_text(json.dumps(row) + "\n")
        (package / "data/dev.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "input overlaps Warm-up train"):
            dataset.validate_training_overlap(self.samples, package)
        row.update(reference_target=None, source={"dataset": "GEdit-Bench", "sample_id": self.samples[0].source_id})
        (package / "data/train.jsonl").write_text(json.dumps(row) + "\n")
        with self.assertRaisesRegex(ValueError, "task overlaps Warm-up train"):
            dataset.validate_training_overlap(self.samples, package)

    def test_prepare_rejects_duplicate_tasks_and_escaping_shards(self):
        with pa.memory_map(str(self.source / "data.arrow"), "r") as handle:
            rows = pa.ipc.open_stream(handle).read_all().to_pylist()
        self.write_arrow([*rows, rows[0]])
        with self.assertRaisesRegex(ValueError, "duplicate GEdit"):
            prepare_module.prepare(self.root / "bad", source=self.source, rubrics_source=self.rubric)
        self.assertFalse((self.root / "bad/source_manifest.json").exists())
        atomic_json(self.source / "state.json", {"_data_files": [{"filename": "../outside.arrow"}]})
        with self.assertRaisesRegex(ValueError, "contained relative"):
            prepare_module.export_arrow(self.source, self.root / "unused")

    def test_hf_download_cache_symlinks_export_with_logical_manifest_names(self):
        import huggingface_hub

        repository = self.root / "hf-cache/datasets--stepfun-ai--GEdit-Bench"
        revision = "a" * 40
        snapshot = repository / "snapshots" / revision
        snapshot.mkdir(parents=True)
        (repository / "blobs").mkdir()
        contents = self.snapshot_contents()
        for name, blob in contents.items():
            destination = repository / "blobs" / digest(blob)
            destination.write_bytes(blob)
            (snapshot / name).symlink_to(Path("../../blobs") / destination.name)
        with patch.object(huggingface_hub, "HfApi") as api, \
             patch.object(huggingface_hub, "hf_hub_download", side_effect=lambda repo, name, **kwargs: str(snapshot / name)):
            api.return_value.dataset_info.return_value.sha = revision
            cached, origin = prepare_module.download_snapshot()
        self.assertEqual(cached, {name: snapshot / name for name in contents})
        self.assertEqual(origin["revision"], revision)
        frozen = prepare_module.prepare(self.root / "cached-export", source=cached, rubrics_source=self.rubric)
        self.assertEqual(frozen["count"], 11)
        self.assertEqual(set(frozen["source"]["files"]), set(contents))
        self.assertTrue(all((snapshot / name).is_symlink() for name in contents))
        with self.assertRaisesRegex(ValueError, "path escapes configured root"):
            inside(snapshot, "data-00000-of-00009.arrow")

    def test_download_uses_returned_files_for_custom_links_direct_blobs_and_mixed_paths(self):
        import huggingface_hub

        revision, contents = "b" * 40, self.snapshot_contents()
        store = self.root / "shared-blob-store"
        store.mkdir()
        blobs = {}
        for name, content in contents.items():
            blobs[name] = store / digest(content)
            blobs[name].write_bytes(content)
        for layout in ("custom-links", "direct-blobs", "mixed"):
            with self.subTest(layout=layout):
                view = self.root / layout / "release"
                view.mkdir(parents=True)
                returned = {}
                for index, name in enumerate(contents):
                    link = view / name
                    link.symlink_to(blobs[name])
                    returned[name] = blobs[name] if layout == "direct-blobs" or (layout == "mixed" and index % 2) else link
                with self.assertRaisesRegex(ValueError, "path escapes configured root"):
                    prepare_module.source_file(view, "data-00000-of-00009.arrow")
                with patch.object(huggingface_hub, "HfApi") as api, \
                     patch.object(huggingface_hub, "hf_hub_download", side_effect=lambda repo, name, **kwargs: str(returned[name])) as fetch:
                    api.return_value.dataset_info.return_value.sha = revision
                    # The old local cache exists too; --download must use the explicit returned catalog.
                    with patch.object(prepare_module, "project_path", return_value=self.source):
                        frozen = prepare_module.prepare(self.root / f"export-{layout}",
                                                        rubrics_source=self.rubric, download=True)
                self.assertEqual(frozen["count"], 11)
                self.assertEqual(frozen["source"]["revision"], revision)
                self.assertEqual(set(frozen["source"]["files"]), set(contents))
                self.assertEqual(fetch.call_count, 11)
                self.assertTrue(all(call.kwargs["revision"] == revision for call in fetch.call_args_list))
                self.assertTrue(all(blob.is_file() for blob in blobs.values()))

    def test_source_symlinks_outside_local_root_or_hf_blobs_remain_rejected(self):
        outside = self.root / "outside.arrow"
        outside.write_bytes((self.source / "data.arrow").read_bytes())
        (self.source / "data.arrow").unlink()
        (self.source / "data.arrow").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "path escapes configured root"):
            prepare_module.export_arrow(self.source, self.root / "local-escape")
        snapshot = self.root / "cache/snapshots/revision"
        snapshot.mkdir(parents=True)
        for name in ("state.json", "dataset_info.json"):
            (snapshot / name).write_bytes((self.source / name).read_bytes())
        (snapshot / "data.arrow").symlink_to(outside)
        with self.assertRaisesRegex(ValueError, "path escapes configured root"):
            prepare_module.export_arrow(snapshot, self.root / "cache-escape")

    def test_explicit_rubric_download_is_pinned_and_never_downloads_local_data(self):
        revision = "a" * 40
        def fetch(url):
            return (f'{{"currentOid":"{revision}"}}'.encode() if "/blob/" in url else self.rubric.read_bytes())
        with patch.object(prepare_module, "fetch", side_effect=fetch) as network, \
             patch.object(prepare_module, "download_snapshot") as download:
            frozen = prepare_module.prepare(self.root / "downloaded", source=self.source, download=True)
        download.assert_not_called()
        self.assertEqual(frozen["rubric_source"]["revision"], revision)
        self.assertIn(f"/{revision}/", network.call_args_list[1].args[0])

    def test_resource_retries_stop_after_three(self):
        with patch("sys.stdout", new_callable=io.StringIO), \
             patch.object(prepare_module, "fetch", side_effect=TimeoutError("offline")) as network:
            with self.assertRaisesRegex(RuntimeError, "after three attempts"):
                prepare_module.download_rubric(self.root / "failed.py")
        self.assertEqual(network.call_count, 3)

    def fixture_reports(self, missing=False):
        root = self.root / "reports"
        cases = [*self.samples, *[replace(self.samples[0], sample_id=f"extra-{i}") for i in range(3)]]
        for mi, method in enumerate(SUITE_MODES):
            experiment = root / method
            manifest = {"benchmark": "geditbench", "mode": method, "workflow": "", "cost_scope": "method_only",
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
                value = (10 if index >= 11 else 2) if method == "warm-frozen" else 3 + mi * .25
                valid = not (missing and index == 10)
                atomic_json(run / "sample.json", {"status": "completed", "judge_valid": valid,
                    "method_cost": 9 if not valid else 1, "selected_workflow": "ReasonedPE",
                    "executed_workflow": "DirectPE", "feedback_round": index // 2 + 1})
                atomic_json(run / "judge.json", {"evaluation": {"valid": valid, "score": value * 10,
                    "metrics": {"score_origin": value}, "evaluation_context_id": "fixture"}})
        return root

    def table(self, root, name):
        with (root / "report" / f"{name}.csv").open() as handle:
            return list(csv.DictReader(handle))

    def test_reports_and_four_figures_use_identical_eleven_class_native_means(self):
        from matplotlib.figure import Figure
        root = self.fixture_reports()
        report.aggregate(root)
        rows = {r["method"]: r for r in self.table(root, "overall")}
        self.assertAlmostEqual(float(rows["warm-frozen"]["Score"]), 28 / 11)
        paired = self.table(root, "warm_comparison")[0]
        self.assertAlmostEqual(float(paired["FrozenScore"]), 28 / 11)
        captured, original = {}, Figure.savefig
        def save(figure, path, **kwargs):
            captured.setdefault(Path(path).stem, figure)
            return original(figure, path, **kwargs)
        with patch.object(Figure, "savefig", new=save):
            result = visualize.plot(root)
        self.assertEqual(len(result["figures"]), 8)
        self.assertEqual(set(captured), {"overall_score", "score_cost", "routing", "warm_comparison"})
        axes = captured["overall_score"].axes[0]
        self.assertEqual(axes.get_ylabel(), "Overall Score (0–10)")
        self.assertEqual(list(axes.get_yticks()), [0, 2, 4, 6, 8, 10])
        self.assertAlmostEqual(captured["warm_comparison"].axes[0].patches[0].get_height(), axes.patches[2].get_height())
        curve = captured["warm_comparison"].axes[1].lines[0].get_ydata()
        self.assertTrue(all(math.isnan(v) for v in curve[:10]))
        self.assertAlmostEqual(curve[-1], 4 - 28 / 11)
        self.assertEqual(read_json(root / "report/protocol.json")["score_categories"], list(CATEGORIES))
        self.assertTrue(all(r["selected_workflow"] == "ReasonedPE" and r["executed_workflow"] == "DirectPE"
                            for r in self.table(root, "routing_audit")))

    def test_missing_category_means_na_without_zero_imputation(self):
        root = self.fixture_reports(missing=True)
        report.aggregate(root)
        self.assertTrue(all(row["Score"] == "" for row in self.table(root, "overall")))
        self.assertEqual(self.table(root, "warm_comparison")[0]["Delta"], "")
        self.assertEqual(len(visualize.plot(root)["figures"]), 8)
