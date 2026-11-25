from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harnessedit.common.paths import atomic_json, read_json
from harnessedit.benchmarks.risebench.report import aggregate
from harnessedit.benchmarks.risebench.visualize import plot
from harnessedit.reporting.plots import RETIRED_FIGURES, _averages
from harnessedit.registries import WORKFLOW_IDS
from tests.helpers import ROOT


class RISEBenchVisualizationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=ROOT / "data", prefix="test-rise-figures-")
        self.root = Path(self.temporary.name)
        categories = ("temporal_reasoning", "causal_reasoning", "spatial_reasoning", "logical_reasoning")
        self.methods = ("direct", "cold-frozen", "warm-frozen", "warm-online-quality", "warm-online-full", "fixed")
        self.online_order = [3, 0, 6, 1, 4, 7, 2, 5]
        self.frozen = [20, 40, 60, 80, 0, 90, None, 70]
        self.online = [40, 30, 70, None, 0, 80, 100, 90]
        workflow_names = list(WORKFLOW_IDS)
        for method_index, method in enumerate(self.methods):
            order = self.online_order if method == "warm-online-full" else list(range(8))
            manifest = {"benchmark": "risebench", "mode": method,
                        "workflow": "EvidencePE" if method == "fixed" else "",
                        "cost_scope": "method_only", "evaluation_context_id": "fixture-context",
                        "judge_identity": {"model": "FixtureJudge-not-real-results"},
                        "seeds": [0], "order": {"0": [f"fixture-{i}" for i in order]},
                        "split": {"protocol": "stratified_holdout", "sha256": "fixture-split",
                                  "warmup_ids": ["training-fixture"]},
                        "test_subset": {"strategy": "balanced_categories", "count": 8, "pool_count": 32,
                                        "seed": 0, "sha256": "fixture-subset",
                                        "sample_ids": [f"fixture-{i}" for i in range(8)]},
                        "config_fingerprint": "same-method-configuration", "single_pass": False,
                        "routing_cost_scale": .75, "warm_start": {"snapshot_sha256": "same-initial-memory"},
                        "samples": [{"sample_id": f"fixture-{i}", "category": categories[i % 4],
                                     "subtask": "Shared subtask name"} for i in range(8)]}
            if method in {"warm-online-full", "warm-online-quality"}:
                manifest["feedback"] = {"mode": "batched", "batch_size": 4}
            atomic_json(self.root / method / "manifest.json", manifest)
            for index, sample in enumerate(order):
                score = (self.frozen[sample] if method == "warm-frozen" else
                         self.online[sample] if method == "warm-online-full" else 25 + 8 * sample + method_index)
                failed = method == "warm-online-quality" and sample == 5
                run = self.root / method / "runs/seed-0" / f"fixture-{sample}"
                row = {"status": "failed" if failed else "completed", "judge_valid": score is not None and not failed,
                       "method_cost": 1 + method_index * .15,
                       "method_seconds": 10 + method_index, "queue_seconds": 0, "latency_clock": "editing_wall",
                       "selected_workflow": None if method == "direct" else workflow_names[(sample + method_index) % len(workflow_names)],
                       "executed_workflow": "DirectPE", "feedback_round": index // 4 + 1}
                atomic_json(run / "sample.json", row)
                if row["judge_valid"]:
                    atomic_json(run / "judge.json", {"evaluation": {"valid": True, "score": score,
                                "evaluation_context_id": "fixture-context", "completion": score >= 40, "metrics": {
                                    "AC": 4, "R": 3, "VP": None if categories[sample % 4] == "logical_reasoning" else 5}}})

    def tearDown(self):
        self.temporary.cleanup()

    def table(self, name):
        with (self.root / "report" / f"{name}.csv").open() as handle:
            return list(csv.DictReader(handle))

    def test_pairs_use_identity_and_online_order_not_position_or_zero_imputation(self):
        aggregate(self.root)
        audit = self.table("routing_audit")
        self.assertTrue(audit)
        self.assertEqual(audit[0]["needs"], "unknown")
        self.assertEqual(audit[0]["candidates"], "unknown")
        pairs = self.table("warm_comparison_samples")
        self.assertEqual([row["sample_id"] for row in pairs],
                         ["fixture-0", "fixture-1", "fixture-4", "fixture-7", "fixture-2", "fixture-5"])
        self.assertEqual([int(row["order_index"]) + 1 for row in pairs], [2, 4, 5, 6, 7, 8])
        self.assertEqual([float(row["Delta"]) for row in pairs], [100, -100, 0, 0, 0, 0])
        overall = next(row for row in self.table("warm_comparison") if row["category"] == "All")
        self.assertEqual((int(overall["Valid"]), float(overall["Delta"])), (6, 0))
        self.assertAlmostEqual(float(overall["FrozenScore"]), 400 / 6)
        self.assertEqual(self.table("overall")[0].keys(), {"method", "Score", "Valid", "N", "Cost", "LatencySeconds", "LatencyN", "TimingPairs", "DirectReferenceSeconds"})

    def test_all_figures_have_consistent_counts_routing_and_paired_trajectories(self):
        from matplotlib.figure import Figure
        aggregate(self.root)
        captured, original = {}, Figure.savefig
        def save(figure, path, **kwargs):
            if Path(path).suffix == ".png":
                captured[Path(path).stem] = figure
            return original(figure, path, **kwargs)
        with patch.object(Figure, "savefig", new=save):
            result = plot(self.root)
        self.assertEqual(len(result["figures"]), 8)
        self.assertEqual(set(captured), {"overall_score", "score_cost", "routing", "warm_comparison"})
        self.assertEqual(result["unavailable"], [])
        self.assertTrue(all(Path(path).is_file() for path in result["figures"]))
        self.assertIn("warm_comparison.png", Path(result["index"]).read_text())
        self.assertIn("Subset 8/32", captured["overall_score"]._suptitle.get_text())
        labels = [item.get_text() for item in captured["overall_score"].axes[0].get_xticklabels()]
        self.assertTrue(any("Warm-Frozen\nn=7/8" == label for label in labels))
        self.assertGreater(captured["score_cost"].axes[0].get_ylim()[0], 0)
        routing = captured["routing"].axes[0]
        labels = [item.get_text() for item in routing.get_yticklabels()]
        self.assertFalse(any(label.startswith(("Direct", "Fixed")) for label in labels))
        online_index = next(i for i, label in enumerate(labels) if label.startswith("Warm-Online-Full"))
        self.assertAlmostEqual(routing.patches[online_index].get_width(), 12.5)
        self.assertIn("n=8", labels[online_index])  # Includes a missing-Judge decision.
        comparison = captured["warm_comparison"].axes[0]
        overall = {row["method"]: row for row in self.table("overall")}
        paired = next(row for row in self.table("warm_comparison") if row["category"] == "All")
        self.assertEqual([text.get_text() for text in comparison.get_legend().get_texts()],
                         ["Warm-Frozen", "Warm-Online-Full"])
        self.assertEqual([text.get_text() for text in comparison.get_xticklabels()],
                         ["All valid\n(overall_score)", "Matched\n(same samples)"])
        for index, (method, field) in enumerate((("warm-frozen", "FrozenScore"),
                                                ("warm-online-full", "OnlineScore"))):
            all_valid, matched = comparison.patches[2 * index:2 * index + 2]
            self.assertAlmostEqual(all_valid.get_height(), float(overall[method]["Score"]))
            self.assertAlmostEqual(matched.get_height(), float(paired[field]))
            self.assertNotAlmostEqual(all_valid.get_height(), matched.get_height())
            overall_axes = captured["overall_score"].axes[0]
            overall_bar = next(bar for bar, tick in zip(overall_axes.patches, overall_axes.get_xticklabels())
                               if tick.get_text().split("\n")[0] == {"warm-frozen": "Warm-Frozen", "warm-online-full": "Warm-Online-Full"}[method])
            self.assertAlmostEqual(all_valid.get_height(), overall_bar.get_height())
        footer = " ".join(text.get_text() for text in captured["warm_comparison"].texts)
        self.assertIn("All-valid bars reproduce overall_score", footer)
        delta = captured["warm_comparison"].axes[1].lines[0]
        self.assertEqual(list(delta.get_xdata()), [2, 4, 5, 6, 7, 8])
        self.assertEqual(list(delta.get_ydata()), _averages([100, -100, 0, 0, 0, 0]))

    def test_different_initial_memory_blocks_only_the_paired_claim_and_clears_old_tables(self):
        aggregate(self.root)
        self.assertEqual(len(self.table("warm_comparison_samples")), 6)
        path = self.root / "warm-online-full/manifest.json"
        manifest = read_json(path)
        manifest["warm_start"]["snapshot_sha256"] = "another-start"
        atomic_json(path, manifest)
        result = aggregate(self.root)
        self.assertEqual(result["methods"], 6)
        self.assertEqual(self.table("warm_comparison_samples"), [])
        self.assertEqual(self.table("warm_comparison"), [])
        self.assertIn("different snapshot_sha256", read_json(self.root / "report/protocol.json")["warm_comparison"]["reason"])
        figures = plot(self.root)
        self.assertIn("warm_comparison", figures["unavailable"])
        self.assertEqual(len(figures["figures"]), 8)

    def test_visualize_cli_refreshes_statistics_without_running_models(self):
        from harnessedit.experiments.engine.runner import main
        with patch("harnessedit.experiments.engine.runner.run_experiment") as run, \
             patch("harnessedit.experiments.engine.execution.check_services") as services, \
             patch("sys.stdout", new_callable=io.StringIO) as output:
            main(["visualize", "--results-root", str(self.root)])
        run.assert_not_called()
        services.assert_not_called()
        result = json.loads(output.getvalue())
        self.assertEqual(result["methods"], 6)
        self.assertEqual(len(result["figures"]), 8)
        self.assertEqual(len(self.table("warm_comparison_samples")), 6)

    def test_running_means_retain_zero_and_negative_differences(self):
        self.assertEqual(_averages([0, 10, -10, 20]), [0, 5, 0, 5])

    def test_report_refuses_mixing_test_subsets(self):
        path = self.root / "direct/manifest.json"
        manifest = read_json(path)
        manifest.pop("test_subset")
        atomic_json(path, manifest)
        with self.assertRaisesRegex(ValueError, "different RISEBench test subsets"):
            aggregate(self.root)

    def test_retired_figures_are_removed_without_touching_other_artifacts(self):
        aggregate(self.root)
        output = self.root / "figures"
        output.mkdir()
        for name in RETIRED_FIGURES:
            for suffix in ("png", "pdf"):
                (output / f"{name}.{suffix}").write_text("stale figure")
        (output / "notes.txt").write_text("user notes")
        plot(self.root)
        self.assertEqual({p.stem for p in output.glob("*.png")},
                         {"overall_score", "score_cost", "routing", "warm_comparison"})
        self.assertEqual(len(list(output.glob("*.pdf"))), 4)
        self.assertEqual((output / "notes.txt").read_text(), "user notes")
