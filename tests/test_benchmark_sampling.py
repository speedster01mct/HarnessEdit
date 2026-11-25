from __future__ import annotations

import copy
import io
import re
import tempfile
import threading
import unittest
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from harnessedit.config import load_project_config
from harnessedit.common.paths import atomic_json, read_json
from harnessedit.benchmarks.risebench.dataset import (
    load_dataset,
    split_dataset,
    order_samples,
    select_test_subset,
)
from harnessedit.benchmarks.risebench.prompts import NAMES
from harnessedit.benchmarks.risebench.scoring import CATEGORIES
from harnessedit.experiments.engine.execution import configure_run
from harnessedit.experiments.engine.runner import run_experiment
from tests.helpers import ROOT, build_runtime, image_bytes


class BenchmarkSamplingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / "data", prefix="test-rise-holdout-")
        self.root = Path(self.temporary.name)
        benchmark = self.root / "RISEBench"
        (benchmark / "data").mkdir(parents=True)
        rows = []
        for category in CATEGORIES:
            for index in range(3):
                identifier = f"{category}-{index}"
                image = f"{identifier}.png"
                (benchmark / "data" / image).write_bytes(image_bytes() + identifier.encode())
                rows.append({"index": identifier, "image": image, "category": category,
                             "subtask": "fixture", "instruction": f"Edit {identifier}",
                             "reference": "private evaluation reference",
                             "reference_txt": "answer" if category == "logical_reasoning" else None})
        atomic_json(benchmark / "datav2_total_w_subtask.json", rows)
        (benchmark / "utils.py").write_text("\n".join(f"{name} = {name + ': {instruct} {reference}'!r}" for name in NAMES))
        self.settings = {"benchmark": {}, "judge": {"model": "local", "format_retries": 0, "transport_retries": 0},
                         "experiment": {"seeds": [0], "routing_cost_scale": .75}}
        self.samples, self.identity, _ = load_dataset(self.settings, str(self.root))


    def tearDown(self):
        self.temporary.cleanup()


    def test_order_shuffles_reproducibly_and_balances_equal_class_rounds(self):
        ordered = order_samples(self.samples, 0)
        self.assertEqual(ordered, order_samples(list(reversed(self.samples)), 0))
        self.assertNotEqual(ordered, order_samples(self.samples, 7))
        self.assertEqual({s.sample_id for s in ordered}, {s.sample_id for s in self.samples})
        for start in range(0, len(ordered), 4):
            self.assertEqual({s.evaluation_context["category"] for s in ordered[start:start + 4]}, set(CATEGORIES))


    def test_order_spreads_unequal_classes_across_the_whole_run(self):
        samples = []
        counts = dict(zip(CATEGORIES, (75, 80, 90, 75)))
        for category, count in counts.items():
            template = next(s for s in self.samples if s.evaluation_context["category"] == category)
            samples.extend(replace(template, sample_id=f"{category}-{i:03d}") for i in range(count))
        ordered = order_samples(samples, 0)
        for stop in (40, 80, 160, 240, 280):
            observed = Counter(s.evaluation_context["category"] for s in ordered[:stop])
            for category, count in counts.items():
                self.assertLessEqual(abs(observed[category] - stop * count / len(samples)), 1)
        self.assertEqual({s.evaluation_context["category"] for s in ordered[-8:]}, set(CATEGORIES))


    def test_quarter_subset_is_balanced_reproducible_disjoint_and_nested(self):
        pool = []
        for category, count in zip(CATEGORIES, (75, 80, 90, 75)):
            template = next(s for s in self.samples if s.evaluation_context["category"] == category)
            pool.extend(replace(template, sample_id=f"{category}-{i:03d}") for i in range(count))
        settings = {"test_subset": {"fraction": .25, "seed": 0}}
        selected, subset = select_test_subset(pool, settings)
        self.assertEqual((len(selected), subset["pool_count"]), (80, 320))
        self.assertEqual(set(subset["categories"].values()), {20})
        self.assertEqual(select_test_subset(list(reversed(pool)), settings), (selected, subset))
        self.assertEqual(select_test_subset(pool, {"test_subset": {"count": 80, "seed": 0}}), (selected, subset))
        self.assertNotEqual(select_test_subset(pool, {"test_subset": {"fraction": .25, "seed": 1}})[1], subset)
        small, _ = select_test_subset(pool, {"test_subset": {"fraction": .125, "seed": 0}})
        self.assertTrue({s.sample_id for s in small} < set(subset["sample_ids"]))
        self.assertEqual(len(set(subset["sample_ids"])), 80)
        uneven, _ = select_test_subset(pool, {"test_subset": {"count": 82}})
        counts = Counter(s.evaluation_context["category"] for s in uneven)
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        self.assertEqual(select_test_subset(pool, {"test_subset": {"fraction": 1.0}}), (pool, None))
        self.assertEqual(select_test_subset(pool, {}), (pool, None))
        almost_full, _ = select_test_subset(pool, {"test_subset": {"count": 304}})
        self.assertEqual(len(almost_full), 304)
        self.assertEqual(len({s.sample_id for s in almost_full}), 304)


    def test_subset_rejects_invalid_or_ambiguous_configuration(self):
        for options in ({"fraction": 0}, {"fraction": 1.1}, {"fraction": float("nan")}, {"fraction": True},
                        {"count": 0}, {"count": 13}, {"count": 3}, {"count": 4.5},
                        {"count": 4, "fraction": .5}, {"seed": True}, {"unknown": 1}, False):
            with self.subTest(options=options), self.assertRaises(ValueError):
                select_test_subset(self.samples, {"test_subset": options})


    def test_saved_order_is_preserved_and_missing_or_duplicate_tasks_are_rejected(self):
        saved = [s.sample_id for s in reversed(self.samples)]
        self.assertEqual([s.sample_id for s in order_samples(self.samples, 123, saved)], saved)
        for invalid in (saved[:-1], [saved[0]] * len(saved), saved[:-1] + ["unknown"]):
            with self.assertRaisesRegex(ValueError, "every current sample exactly once"):
                order_samples(self.samples, 0, invalid)


    def test_lower_routing_penalties_do_not_change_recorded_costs_or_base_config(self):
        from harnessedit.common.costs import method_cost
        base = load_project_config(ROOT / "configs")
        old = copy.deepcopy(base.default["routing"])
        with patch("harnessedit.experiments.engine.execution.with_service_group", return_value=base):
            config = configure_run(base, 0, self.root / "memory", "warm-frozen", False, .75)
            ablation = configure_run(base, 0, self.root / "memory", "warm-online-quality", False, .75)
        self.assertNotIn("complexity_weight", config.default["routing"]["prior"])
        self.assertEqual(config.default["routing"]["prior"]["redundancy_weight"], old["prior"]["redundancy_weight"])
        self.assertAlmostEqual(config.default["routing"]["utility"]["latency_weight"],
                               .75 * old["utility"]["latency_weight"])
        self.assertEqual(ablation.default["routing"]["utility"]["objective"], "quality")
        self.assertEqual(ablation.default["routing"]["utility"]["cost_weights"], config.default["routing"]["utility"]["cost_weights"])
        self.assertEqual(old["utility"]["cost_weights"], {})
        self.assertEqual(base.default["routing"], old)


    def test_report_refuses_mixing_cost_settings_under_one_method(self):
        from harnessedit.benchmarks.risebench.report import aggregate
        for seed, scale in ((0, 1.0), (1, .75)):
            atomic_json(self.root / f"results/{seed}/manifest.json", {
                "benchmark": "risebench", "mode": "warm-frozen", "workflow": "",
                "cost_scope": "method_only", "evaluation_context_id": "same-judge",
                "routing_cost_scale": scale, "seeds": [seed], "order": {str(seed): ["one"]},
                "samples": [{"sample_id": "one"}]})
        with self.assertRaisesRegex(ValueError, "cost scales"):
            aggregate(self.root / "results")


    def test_external_training_preserves_the_entire_pool(self):
        warmup, test, split = split_dataset(self.samples, self.identity, self.settings)
        self.assertEqual(warmup, [])
        self.assertEqual(len(test), 12)
        self.assertEqual(split["protocol"], "external_training")
        self.assertEqual(set(split["test_ids"]), {s.sample_id for s in test})
        with self.assertRaisesRegex(ValueError, "native benchmark Warm-up was removed"):
            split_dataset(self.samples, self.identity, {"warmup": {"per_category": 1}})
