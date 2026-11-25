from __future__ import annotations

import copy
import csv
import io
import json
import subprocess
import tempfile
import unittest
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from harnessedit.benchmarks.krisbench.dataset import (
    load_dataset,
    order_samples,
    select_test_subset,
    split_dataset,
)
from harnessedit.benchmarks.krisbench.judge import KRISBenchJudge, dimension_inputs, parse_scores
from harnessedit.benchmarks.krisbench.prompts import NAMES, load_prompts
from harnessedit.benchmarks.krisbench.report import aggregate
from harnessedit.benchmarks.krisbench.scoring import CATEGORIES, TASKS, applicable, score
from harnessedit.common.paths import atomic_json, read_json
from harnessedit.experiments.engine.runner import main, run_experiment
from harnessedit.common.sampling import matches_task, sample_hashes
from tests.helpers import ROOT, build_runtime, image_bytes


class JudgeBackend:
    last_usage = {}

    def __init__(self, answers=None):
        self.answers = iter(answers) if answers is not None else None
        self.calls = []

    def think_messages(self, messages):
        self.calls.append(messages)
        if self.answers is not None:
            return next(self.answers)
        contract = messages[0]["content"][0]["text"].split("Use these fields: ")[-1].removesuffix(".")
        fields = json.loads(contract)
        return json.dumps({key: 4 for key in fields if key.endswith("_score")})


class KRISBenchTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / "data", prefix="test-krisbench-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.benchmark = self.root / "KRISBench"
        self.prompts = {name: f"{name}: {{instruct}} hint={{explanation}} frame={{N}}" for name in NAMES}
        prompts_file = self.benchmark / "utils/prompts.py"
        prompts_file.parent.mkdir(parents=True)
        prompts_file.write_text("raise RuntimeError('never execute upstream code')\n" +
                               "\n".join(f"{name} = {text!r}" for name, text in self.prompts.items()))
        for task in TASKS:
            task_root = self.benchmark / "KRIS_Bench" / task
            task_root.mkdir(parents=True)
            rows = {}
            for index in range(1, 4):
                names = [f"{index}.png"]
                if task == "temporal_prediction":
                    missing = (1, 2, 4)[index - 1]
                    names = [f"{index}-{frame}.png" for frame in (4, 2, 3, 1) if frame != missing]
                elif task == "multi-element_composition":
                    names = [f"{index}-{part}.png" for part in range(1, (2, 3, 5)[index - 1] + 1)]
                for name in names:
                    (task_root / name).write_bytes(image_bytes() + f"{task}/{name}".encode())
                gt = f"{index}_gt.png" if task in {"viewpoint_change", "temporal_prediction"} else ""
                if gt:
                    (task_root / gt).write_bytes(image_bytes() + f"GT/{task}/{index}".encode())
                rows[str(index)] = {"ori_img": names if len(names) > 1 else names[0], "gt_img": gt,
                                    "ins_en": f"Edit the image for example {index} of {task}",
                                    "explain_en": "" if task == "rule-based_reasoning" else "private-hint"}
            atomic_json(task_root / "annotation.json", rows)
        self.settings = {"benchmark": {"name": "krisbench", "prompts": "utils/prompts.py"},
                         "test_subset": {"count": 14, "seed": 0},
                         "judge": {"model": "fixture-local", "format_retries": 0, "transport_retries": 0},
                         "experiment": {"seeds": [0], "routing_cost_scale": .75}}
        self.samples, self.identity, _ = load_dataset(self.settings, str(self.root))
        self.output = self.root / "output.png"
        self.output.write_bytes(image_bytes())

    def sample(self, task, index=0):
        return [sample for sample in self.samples if sample.evaluation_context["source_task"] == task][index]

    def judge(self, backend):
        return KRISBenchJudge(backend, self.prompts, "fixture-prompts", self.settings["judge"])

    def test_dataset_maps_every_task_and_keeps_judge_material_private(self):
        self.assertEqual(len(self.samples), 60)
        self.assertEqual(set(self.identity["categories"]), set(CATEGORIES))
        self.assertEqual(len({s.sample_id for s in self.samples}), 60)
        for sample in self.samples:
            request = sample.request()
            self.assertTrue(matches_task(sample, request.metadata()))
            self.assertNotIn("private-hint", json.dumps(request.metadata()))
            self.assertNotIn("ground_truth", request.metadata())
            self.assertNotIn("source_task", request.metadata())
        temporal = self.sample("temporal_prediction")
        self.assertEqual(temporal.evaluation_context["frame_numbers"], [2, 3, 4])
        self.assertIn("img_0 is Frame 2", temporal.instruction)
        self.assertNotIn("Input image order", temporal.evaluation_context["original_instruction"])
        self.assertEqual(self.sample("rule-based_reasoning").evaluation_context["explanation"], "")

    def test_split_and_subset_are_balanced_disjoint_deterministic_and_interleaved(self):
        warmup, pool, split = split_dataset(self.samples, self.identity, self.settings)
        self.assertEqual((len(warmup), len(pool)), (0, 60))
        self.assertEqual(split["warmup_categories"], {})
        self.assertEqual(split_dataset(list(reversed(self.samples)), self.identity, self.settings)[2], split)
        self.assertFalse(set().union(*(sample_hashes(s) for s in warmup)) &
                         set().union(*(sample_hashes(s) for s in pool)))
        selected, subset = select_test_subset(pool, self.settings)
        self.assertEqual(set(subset["categories"].values()), {2})
        self.assertEqual(select_test_subset(list(reversed(pool)), self.settings), (selected, subset))
        order = order_samples(selected, 0)
        self.assertEqual([s.sample_id for s in order_samples(selected, 5, [s.sample_id for s in order])],
                         [s.sample_id for s in order])
        for start in (0, 7):
            self.assertEqual({s.evaluation_context["category"] for s in order[start:start + 7]}, set(CATEGORIES))
        selected, subset = select_test_subset(pool, {"test_subset": {"fraction": .25}})
        self.assertEqual(len(selected), 15)
        self.assertLessEqual(max(subset["categories"].values()) - min(subset["categories"].values()), 1)
        self.assertEqual(select_test_subset(pool, {"test_subset": {"fraction": 1}}), (pool, None))

    def test_sampling_spreads_sources_but_reports_only_reasoning_dimensions(self):
        selected, _ = select_test_subset(self.samples, {"test_subset": {"count": 42}})
        natural = [s for s in selected if s.evaluation_context["category"] == "natural_science"]
        self.assertEqual(len({s.evaluation_context["source_task"] for s in natural}), 6)
        counts = Counter(s.evaluation_context["category"] for s in selected)
        self.assertEqual(counts["temporal_prediction"], 3)  # This fixture has only three temporal cases.
        self.assertEqual(len(selected), 42)
        self.assertEqual(len({s.sample_id for s in selected}), 42)

    def test_shared_inputs_remain_test_only_and_every_reference_is_checked(self):
        left, right = self.sample("chemistry"), self.sample("multi-element_composition")
        shared = left.provenance["image_sha256"]
        altered = [replace(s, provenance={**s.provenance, "image_sha256s": [*s.provenance["image_sha256s"][:-1], shared]})
                   if s.sample_id == right.sample_id else s for s in self.samples]
        warmup, pool, split = split_dataset(altered, self.identity, self.settings)
        self.assertTrue({left.sample_id, right.sample_id} <= set(split["test_ids"]))
        self.assertFalse({left.sample_id, right.sample_id} & {s.sample_id for s in warmup})
        self.assertFalse(set().union(*(sample_hashes(s) for s in warmup)) &
                         set().union(*(sample_hashes(s) for s in pool)))
        metadata = right.request().metadata()
        metadata["images"][-1]["sha256"] = "changed-second-reference"
        self.assertFalse(matches_task(right, metadata))

    def test_invalid_splits_and_missing_task_directories_fail_clearly(self):
        for options in ({"fraction": .1, "count": 7}, {"fraction": True}, {"fraction": float("nan")},
                        {"fraction": 1}, {"count": 3}, {"count": 60}, {"seed": True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                split_dataset(self.samples, self.identity, {"warmup": options})
        path = self.benchmark / "KRIS_Bench/biology/annotation.json"
        path.rename(path.with_suffix(".saved"))
        with self.assertRaisesRegex(ValueError, "all 20 task directories"):
            load_dataset(self.settings, str(self.root))

    def test_official_prompt_literals_are_not_executed(self):
        prompts, fingerprint = load_prompts(self.benchmark / "utils/prompts.py")
        self.assertEqual(prompts, self.prompts)
        self.assertEqual(len(fingerprint), 64)

    def test_metric_mean_knowledge_gate_and_endpoints(self):
        common = self.sample("count_change").evaluation_context
        knowledge = self.sample("biology").evaluation_context
        for value, expected in ((1, 0), (3, 50), (5, 100)):
            self.assertEqual(score(common, dict.fromkeys(applicable(common), value))["score_percentage"], expected)
        values = score(knowledge, {"VC": 5, "IF": 2, "VQ": 5, "KP": 5})
        self.assertEqual(values["score_percentage"], 56.25)
        self.assertEqual(values["raw"]["KP"], 5)
        self.assertEqual(values["adjusted"]["KP"], 1)
        self.assertTrue(values["knowledge_gate_applied"])
        self.assertNotIn("KP", score(common, {"VC": 5, "IF": 4, "VQ": 3})["adjusted"])
        with self.assertRaises(ValueError):
            score(common, {"VC": 5, "IF": 4, "VQ": True})

    def test_parser_uses_explicit_json_fields_and_accepts_missing_reasons(self):
        self.assertEqual(parse_scores('```json\n{"instruction_score":4,"reasoning":""}\n```', ("IF",)), {"IF": 4})
        for text in ('1. Compare 2. Decide 5', '{"instruction_score":4.5}', '{"instruction_score":true}',
                     '{"instruction_score":0}', '{"instruction_score":"4"}', '{"quality_score":4}',
                     '{"instruction_score":4,"instruction_score":5}',
                     '{"instruction_score":4}\n{"instruction_score":5}', '<think>still reasoning'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                parse_scores(text, ("IF",))
        self.assertEqual(parse_scores('{"instruction_score":3,"knowledge_score":2}', ("IF", "KP")), {"IF": 3, "KP": 2})

    def test_all_five_protocols_and_ground_truth_roles(self):
        for task in ("count_change", "biology", "multi-element_composition", "temporal_prediction", "viewpoint_change"):
            sample = self.sample(task)
            jobs = dimension_inputs(sample, self.output, self.prompts)
            self.assertEqual(len(jobs), 3)
            self.assertEqual(jobs["VQ"]["images"], [self.output])
            if task == "biology":
                self.assertIn("IF_KP", jobs)
                self.assertIn("private-hint", jobs["IF_KP"]["prompt"])
                self.assertNotIn("private-hint", jobs["VC"]["prompt"])
            elif task == "viewpoint_change":
                gt = sample.evaluation_context["ground_truth"]
                self.assertIn(gt, jobs["IF"]["images"])
                self.assertNotIn(gt, jobs["VC"]["images"])
            elif task == "temporal_prediction":
                self.assertEqual(jobs["IF"]["labels"], ["Frame 1 (Generated):", "Frame 2 (Reference):",
                                                        "Frame 3 (Reference):", "Frame 4 (Reference):"])
                self.assertNotIn(sample.evaluation_context["ground_truth"], jobs["IF"]["images"])
        for index, count in enumerate((2, 3, 5)):
            sample = self.sample("multi-element_composition", index)
            self.assertEqual(len(dimension_inputs(sample, self.output, self.prompts)["IF"]["images"]), count + 1)
        anomaly = dimension_inputs(self.sample("anomaly_correction"), self.output, self.prompts)
        self.assertEqual(anomaly["IF"]["prompt_name"], "prompt_abnormal_instruction_following")

    def test_judge_resumes_only_missing_calls_and_preserves_every_image_label(self):
        path, sample = self.root / "judge.json", self.sample("temporal_prediction")
        failed = JudgeBackend(['{"consistency_score":5}', 'invalid'])
        self.assertFalse(self.judge(failed).evaluate(sample, self.output, path).valid)
        backend = JudgeBackend(['{"instruction_score":4}', '{"quality_score":5}'])
        evaluation = self.judge(backend).evaluate(sample, self.output, path)
        self.assertTrue(evaluation.valid)
        self.assertAlmostEqual(evaluation.score, 100 * (11 / 12))
        self.assertEqual(evaluation.benchmark, "krisbench")
        self.assertIsNone(evaluation.completion)
        self.judge(backend).evaluate(sample, self.output, path)
        self.assertEqual(len(backend.calls), 2)
        labels = [item["text"] for item in backend.calls[0][0]["content"][1:] if item["type"] == "text"]
        self.assertEqual(labels, ["Frame 1 (Generated):", "Frame 2 (Reference):", "Frame 3 (Reference):", "Frame 4 (Reference):"])
        sample.images[-1].write_bytes(sample.images[-1].read_bytes() + b"changed")
        with self.assertRaisesRegex(ValueError, "another output/protocol"):
            self.judge(backend).evaluate(sample, self.output, path)



    def test_validate_cli_dispatches_without_service_calls(self):
        output = io.StringIO()
        with patch("harnessedit.experiments.engine.runner.load_mapping", return_value=self.settings), \
             patch("harnessedit.experiments.engine.execution.check_services") as services, redirect_stdout(output):
            main(["validate", "--benchmark", "krisbench", "--benchmarks-root", str(self.root)])
        result = json.loads(output.getvalue())
        self.assertEqual(result["benchmark"], "krisbench")
        self.assertEqual(result["split"]["warmup_count"], 0)
        self.assertEqual(result["test_subset"]["count"], 14)
        services.assert_not_called()


if __name__ == "__main__":
    unittest.main()
