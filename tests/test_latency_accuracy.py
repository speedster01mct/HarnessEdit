"""Offline contracts for measured latency, official Accuracy and paired corrections."""
import csv
import tempfile
import unittest
from contextvars import ContextVar
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from harnessedit.backends.chat import ChatBackendSpec, ChatCompletionBackend
from harnessedit.common.paths import atomic_json, read_json
from harnessedit.benchmarks.risebench.report import aggregate
from harnessedit.benchmarks.risebench.scoring import score
from harnessedit.memory.preference import preference_table
from harnessedit.router.latency import LatencyModel
from harnessedit.timing import CLOCK, active_seconds, editing_latency
from harnessedit.serving.pool import record_server_queue
from tests.helpers import build_runtime, request
from tests.test_memory_retrieval import record


class LatencyAccuracyTests(unittest.TestCase):
    def test_active_time_excludes_only_queues_not_generation(self):
        timing = editing_latency(30, 20)
        self.assertEqual(timing, {"clock": CLOCK, "method_seconds": 10, "queue_seconds": 20})
        self.assertEqual(active_seconds(timing), 10)
        self.assertEqual(active_seconds({"clock": "editing_wall", "method_seconds": 30, "queue_seconds": 20}), 10)
        self.assertEqual(active_seconds({"latency_clock": CLOCK, "method_seconds": 10, "queue_seconds": 20}), 10)
        self.assertIsNone(active_seconds({"clock": "editing_wall", "method_seconds": 30}))

    def test_incomplete_full_mark_dimensions_are_not_accuracy(self):
        value = score({"category": "temporal_reasoning"}, {"AC": 4, "R": 5, "VP": 5})
        self.assertEqual(value["score_percentage"], 92.5)
        self.assertEqual(value["accuracy"], 0)
        self.assertEqual(score({"category": "logical_reasoning"}, {"AC": 1, "R": 1})["accuracy"], 1)
        self.assertEqual(score({"category": "spatial_reasoning", "consistency_free": True}, {"R": 5, "VP": 5})["accuracy"], 1)

    def test_report_normalizes_measured_time_and_reuses_old_completion(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for method, times in (("direct", (10, 30)), ("warm-frozen", (40, 60))):
                folder = root / method
                atomic_json(folder / "manifest.json", {"benchmark": "risebench", "mode": method,
                    "workflow": "", "cost_scope": "primary_method_only_learning_excluded", "seeds": [0],
                    "evaluation_context_id": "ctx", "order": {"0": ["a", "b"]},
                    "samples": [{"sample_id": name, "category": "temporal_reasoning"} for name in ("a", "b")]})
                for name, seconds in zip(("a", "b"), times):
                    run = folder / "runs/seed-0" / name
                    atomic_json(run / "sample.json", {"status": "completed", "judge_valid": True,
                        "method_seconds": seconds + 100, "queue_seconds": 100,
                        "latency_clock": "editing_wall", "method_cost": 999})
                    atomic_json(run / "judge.json", {"evaluation": {"valid": True, "evaluation_context_id": "ctx",
                        "score": 92.5, "completion": method != "direct" or name == "a", "metrics": {}}})
            aggregate(root)
            with (root / "report/overall.csv").open() as handle:
                rows = {row["method"]: row for row in csv.DictReader(handle)}
            self.assertEqual(float(rows["direct"]["Cost"]), 1)
            self.assertEqual(float(rows["warm-frozen"]["Cost"]), 2.5)
            self.assertEqual(float(rows["direct"]["Score"]), 50)
            self.assertEqual(float(rows["warm-frozen"]["Score"]), 100)
            self.assertEqual(read_json(root / "report/protocol.json")["direct_reference_seconds"], 20)
            self.assertFalse(read_json(root / "report/protocol.json")["queue_time_included"])
            # Aggregation is repeatable and never subtracts a saved queue twice.
            aggregate(root)
            self.assertEqual(read_json(root / "report/protocol.json")["direct_reference_seconds"], 20)

    def test_stage_budgets_do_not_mutate_shared_backend(self):
        backend = ChatCompletionBackend(ChatBackendSpec("test", "", "local",
            default_params={"max_tokens": 4096, "stage_max_tokens": {"Reason": 1536}}))
        short = backend.for_stage("Reason")
        self.assertEqual(short.spec.default_params["max_tokens"], 1536)
        self.assertEqual(backend.spec.default_params["max_tokens"], 4096)
        self.assertNotIn("stage_max_tokens", short.spec.default_params)

    def test_replay_folds_keep_shared_inputs_together(self):
        from harnessedit.training.calibration import source_folds
        cases = [{"case_id": str(i), "observations": [{"input_hashes": images}]}
                 for i, images in enumerate((["a", "b"], ["b", "c"], ["d", "c"]))]
        self.assertEqual(len(set(source_folds(cases).values())), 1)

    def test_unknown_times_are_not_converted_from_call_prices(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = LatencyModel({"latency": {"directory": temporary}})
            plan = SimpleNamespace(primitives=("Reason", "AssembleInput"), generation_calls=1)
            direct = SimpleNamespace(primitives=("AssembleInput",), generation_calls=1)
            penalty, info = model.incremental(plan, direct)
            self.assertGreater(penalty, 0)
            self.assertFalse(info["latency_calibrated"])
            self.assertEqual(info["timing_source"], "explicit_estimate")
            model.observe({"TaskAnalyzer": 2, "Reason": 3, "AssembleInput": 1}, direct_seconds=10)
            penalty, info = model.incremental(plan, direct)
            self.assertAlmostEqual(info["estimated_latency_ratio"], 1.4)
            self.assertGreater(penalty, 0)

    def test_method_clock_stops_before_outcome_judge(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = build_runtime(Path(temporary))
            clock = SimpleNamespace(now=1.)
            def tick():
                clock.now += 1
                return clock.now
            evaluate = runtime.evaluator.evaluate
            generate = runtime.generator_node.backend.generate
            def queued_generation(*args, **kwargs):
                record_server_queue(30)
                clock.now += 50  # 30 queued + 20 generating.
                return generate(*args, **kwargs)
            def slow_judge(*args, **kwargs):
                result = evaluate(*args, **kwargs)
                record_server_queue(500)
                clock.now = 1000
                return result
            with patch("harnessedit.runtime.orchestrator.time", SimpleNamespace(perf_counter=tick)), \
                    patch("harnessedit.serving.pool._QUEUE_SECONDS", ContextVar("test_queue", default=0.)), \
                    patch.object(runtime.generator_node.backend, "generate", side_effect=queued_generation), \
                    patch.object(runtime.evaluator, "evaluate", side_effect=slow_judge):
                result = runtime.run(request(), output_dir=temporary)
            self.assertEqual(result.payload["latency"]["clock"], CLOCK)
            self.assertLess(result.payload["latency"]["method_seconds"], 100)
            self.assertGreaterEqual(result.payload["latency"]["method_seconds"], 20)
            self.assertEqual(result.payload["latency"]["queue_seconds"], 30)
            self.assertGreater(result.payload["latency"]["end_to_end_seconds"], 900)

    def test_direct_clock_subtracts_queue_and_keeps_generation_time(self):
        from harnessedit.runtime.direct import execute
        from harnessedit.runtime.generator_node import GeneratorNode
        from harnessedit.testing.fakes import FakeGeneratorBackend
        with tempfile.TemporaryDirectory() as temporary:
            clock = SimpleNamespace(now=0.)
            backend = FakeGeneratorBackend()
            generate = backend.generate
            def queued_generation(*args, **kwargs):
                record_server_queue(30)
                clock.now += 50
                return generate(*args, **kwargs)
            with patch("harnessedit.runtime.direct.time", SimpleNamespace(perf_counter=lambda: clock.now)), \
                    patch("harnessedit.serving.pool._QUEUE_SECONDS", ContextVar("test_queue", default=0.)), \
                    patch.object(backend, "generate", side_effect=queued_generation):
                payload, _ = execute(request(), GeneratorNode(backend), temporary, generator="fake")
            self.assertEqual(payload["latency"]["method_seconds"], 20)
            self.assertEqual(payload["latency"]["queue_seconds"], 30)

    def test_timing_reference_is_frozen_and_import_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temporary:
            model = LatencyModel({"latency": {"directory": temporary}})
            run = Path(temporary) / "run"
            run.mkdir()
            (run / "trace.jsonl").write_text('{"stage":"generator","latency_seconds":10}\n')
            payload = {"latency": {"clock": "editing_wall", "method_seconds": 42, "queue_seconds": 30},
                       "route": {"selected_by": "direct_baseline"}}
            model.observe_run(payload, run)
            model.observe_run(payload, run)
            self.assertEqual(model.table()["stages"]["Direct"]["count"], 1)
            reference = {"stages": model.table()["stages"]}
            frozen = LatencyModel({"latency": {"directory": temporary, "reference": reference}})
            model.observe({"Reason": 200}, direct_seconds=100)
            plan = SimpleNamespace(primitives=("Verify",), generation_calls=2)
            baseline = SimpleNamespace(primitives=(), generation_calls=1)
            _, info = frozen.incremental(plan, baseline)
            self.assertEqual(info["latency_reference_seconds"], 12)

    def test_negative_and_repeated_task_evidence_are_not_positive_support(self):
        direct = record("d", "same task", "DirectPE", .8)
        reason = record("r", "same task", "ReasonedPE", .6)
        cases = [{"match_similarity": .9, "observations": [direct, reason]}]
        plans = {"DirectPE": {}, "ReasonedPE": {}}
        result = preference_table(cases, plans, "DirectPE", {})["ReasonedPE"]
        self.assertLess(result["correction"], 0)
        repeated = [{"match_similarity": .9, "observations": [direct, reason, {**reason, "trajectory_id": "r2"}]}]
        repeated_result = preference_table(repeated, plans, "DirectPE", {})["ReasonedPE"]
        self.assertEqual(result["correction"], repeated_result["correction"])
        self.assertEqual(repeated_result["comparisons"][0]["tasks"], 1)

    def test_victory_over_another_action_does_not_establish_anchor_advantage(self):
        rows = [record("d", "same task", "DirectPE", .3), record("g", "same task", "GroundedPE", .8)]
        result = preference_table([{"match_similarity": .9, "observations": rows}],
            {"DirectPE": {}, "GroundedPE": {}, "ReasonedPE": {}}, "ReasonedPE", {})
        self.assertEqual(result["GroundedPE"]["correction"], 0)

    def test_full_and_quality_share_experience_estimates(self):
        with tempfile.TemporaryDirectory() as temporary:
            runtime = build_runtime(Path(temporary))
            task = request()
            profiled, buckets = runtime.analyze(task)
            def context(*args, **kwargs):
                return {"prefix": "", "case_ids": [], "rule_ids": [],
                        "objective": runtime.router.routing["utility"]["objective"],
                        "preferences": {"GroundedPE": {"correction": .03}}}
            with patch.object(runtime.router.proposals, "context", side_effect=context):
                full = runtime.router.select(task, profiled.task_profile, profiled.task_analysis, profiled.signature_result, buckets)
                runtime.router.routing["utility"]["objective"] = "quality"
                quality = runtime.router.select(task, profiled.task_profile, profiled.task_analysis, profiled.signature_result, buckets)
            self.assertEqual({e.workflow: e.experience_correction for e in full.estimates},
                             {e.workflow: e.experience_correction for e in quality.estimates})
            self.assertEqual(quality.selected_estimate.selection_utility,
                max(e.selection_utility for e in quality.estimates))


if __name__ == "__main__":
    unittest.main()
