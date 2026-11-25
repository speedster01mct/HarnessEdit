"""Offline matrix, source isolation and native lifecycle regression coverage."""
import copy
import json
import tempfile
import threading
import unittest
from contextlib import ExitStack
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from harnessedit.config import load_mapping, load_project_config, with_router
from harnessedit.judging.contracts import BenchmarkEvaluation
from harnessedit.common.samples import BenchmarkSample
from harnessedit.experiments.modes import canonical_mode, routing_objective, method_label
from harnessedit.common.paths import atomic_json, atomic_text, digest, project_root, read_json
from harnessedit.experiments.recipes import run, ExperimentSpec
from harnessedit.memory.knowledge import write_snapshot
from harnessedit.training.publication import resolve_snapshot, SnapshotUnavailable
from tests.helpers import ROOT, build_runtime, image_bytes

GENERATORS = ("qwen_image2.1", "flux2_klein_9b", "bagel_7b_mot")
BENCHMARKS = ("risebench", "krisbench", "imgedit", "geditbench")


class SuiteTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / "data")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.options = load_mapping(ROOT / "configs/experiments/legacy.yaml")
        self.options["output_root"] = str(self.root / "results")
        self.options["memory"]["warmup_root"] = str(self.root / "warmup")
        self.options["router_checkpoints"] = {name: str(self.root / "routers" / name) for name in GENERATORS}
        self.settings = self.root / "settings.json"
        atomic_json(self.settings, self.options)
        self.samples = [SimpleNamespace(sample_id="sample", evaluation_context={"category": "category"})]
        self.dataset = SimpleNamespace(
            load_dataset=Mock(return_value=(self.samples, {"dataset_sha256": "data"}, self.root)),
            split_dataset=Mock(side_effect=lambda samples, *_: ([], samples, {"protocol": "full_test"})),
            select_test_subset=Mock(side_effect=lambda samples, _: (samples, None)))
        self.adapter = (self.dataset, Mock(return_value=SimpleNamespace(context_id="judge")),
            SimpleNamespace(load_prompts=Mock(return_value=({}, "prompts"))), None, None)
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch("harnessedit.experiments.recipes.adapter", return_value=self.adapter))
        self.stack.enter_context(patch("harnessedit.experiments.recipes.report_study", return_value={}))
        def bind(config, strategy="harness", **kwargs):
            if strategy != "mlp":
                return with_router(config, strategy, **kwargs)
            default = copy.deepcopy(config.default)
            default["routing"].update(strategy="mlp", baseline={"checkpoint": str(kwargs["checkpoint"])})
            return replace(config, default=default)
        self.bind_router = self.stack.enter_context(patch("harnessedit.experiments.recipes.with_router", side_effect=bind))
        self.calls = []
        def execute(**values):
            self.calls.append(values)
            return {"status": "completed", "records": 1}
        self.stack.enter_context(patch("harnessedit.experiments.engine.runner.run_experiment", side_effect=execute))

    def snapshot(self, name, suffix="one"):
        path = self.root / "warmup/memory" / name / "distilled" / suffix / "snapshot.json"
        atomic_json(path, {"fixture": suffix})
        config = load_project_config(ROOT / "configs")
        atomic_json(path.parent / "manifest.json", {"source_generator": {
            "id": name, "model": config.generators[name]["model"]}})
        atomic_json(self.root / "warmup/memory" / name / "knowledge_active.json",
            {"snapshot": str(path.relative_to(self.root / "warmup")), "snapshot_sha256": digest(path.read_bytes())})
        return path

    def run_suite(self, **kwargs):
        return run(settings_path=str(self.settings), **kwargs)

    def test_four_benchmarks_three_models_share_all_seven_settings(self):
        for generator in GENERATORS:
            self.snapshot(generator)
            result = self.run_suite(generator=generator)
            self.assertEqual(len(result["jobs"]), 28)
            for benchmark in BENCHMARKS:
                self.assertEqual([job["method"] for job in result["jobs"] if job["benchmark"] == benchmark],
                    ["direct", "cold-frozen", "llm-router", "mlp-router", "warm-frozen",
                     "warm-online-quality", "warm-online-full"])
            self.assertEqual({job["status"] for job in result["jobs"]}, {"completed"})
        self.assertEqual(len(self.calls), 84)
        for call in self.calls:
            warm = call["mode"] in {"warm-frozen", "warm-online"}
            self.assertEqual(call["memory_source_generator"], call["generator"] if warm else None)
            self.assertEqual(call["expected_sample_ids"], ["sample"])
            if call["mode"] != "warm-online":
                self.assertEqual(call["objective"], "full")
            if call.get("router_strategy") in {"llm", "mlp"}:
                self.assertEqual(call["mode"], "cold-frozen")
                self.assertEqual(call["experiment_label"], call["router_strategy"] + "-router")
                self.assertFalse(call["router_study"])
                self.assertEqual(call["router_checkpoint"], self.options["router_checkpoints"][call["generator"]])

    def test_transfer_needs_source_memory_but_not_target_local(self):
        source = self.snapshot(GENERATORS[0])
        for target in GENERATORS[1:]:
            result = self.run_suite(generator=target, benchmarks=["risebench"], study="transfer")
            self.assertEqual([job["status"] for job in result["jobs"]], ["completed"] * 3 + ["missing_memory"])
            transfer = next(v for v in self.calls if v["generator"] == target and v["mode"] == "warm-frozen")
            self.assertEqual(transfer["experience_snapshot"], source)
            self.assertEqual(transfer["memory_source_generator"], GENERATORS[0])
            self.assertEqual(transfer["objective"], "full")

    def test_only_direct_and_cold_never_resolve_memory(self):
        with patch("harnessedit.experiments.recipes.resolve_snapshot", side_effect=AssertionError("not needed")):
            result = self.run_suite(generator=GENERATORS[2], benchmarks=["imgedit"], methods=["direct", "cold-frozen"])
        self.assertEqual(len(result["jobs"]), 2)

    def test_framework_and_transfer_local_have_identical_job_paths(self):
        self.snapshot(GENERATORS[0])
        self.snapshot(GENERATORS[1])
        first = self.run_suite(generator=GENERATORS[1], benchmarks=["geditbench"])
        second = self.run_suite(generator=GENERATORS[1], benchmarks=["geditbench"], study="transfer")
        left = {j["method"]: j["experiment"] for j in first["jobs"]}
        right = {j["method"]: j["experiment"] for j in second["jobs"]}
        self.assertEqual(left["direct"], right["direct"])
        self.assertEqual(left["cold-frozen"], right["cold-frozen"])
        self.assertEqual(left["warm-frozen"], right["warm-frozen-local"])
        self.assertNotEqual(left["warm-frozen"], right["warm-frozen-transfer"])

    def test_source_binding_does_not_follow_new_active_pointer(self):
        source = self.snapshot(GENERATORS[0])
        self.run_suite(generator=GENERATORS[1], benchmarks=["risebench"], study="transfer",
                       methods=["warm-frozen-transfer"])
        self.snapshot(GENERATORS[0], "two")
        self.run_suite(generator=GENERATORS[1], benchmarks=["risebench"], study="transfer",
                       methods=["warm-frozen-transfer"])
        self.assertEqual(self.calls[-1]["experience_snapshot"], source)
        with self.assertRaisesRegex(ValueError, "snapshot changed"):
            self.run_suite(generator=GENERATORS[1], benchmarks=["risebench"], study="transfer",
                           methods=["warm-frozen-transfer"], source_snapshot=str(self.snapshot(GENERATORS[0], "three")))

    def test_dry_run_has_no_model_calls_or_output_files(self):
        self.snapshot(GENERATORS[0])
        result = self.run_suite(generator=GENERATORS[0], benchmarks=["risebench"], dry_run=True)
        self.assertEqual(len(result["jobs"]), 7)
        self.assertFalse(self.calls)
        self.assertFalse((self.root / "results").exists())

    def test_missing_mlp_checkpoint_is_reported_before_any_experiment(self):
        self.options["router_checkpoints"] = {}
        atomic_json(self.settings, self.options)
        with self.assertRaisesRegex(ValueError, "router_checkpoints.qwen_image2.1"):
            self.run_suite(benchmarks=["risebench"])
        self.assertFalse(self.calls)

    def test_explicit_checkpoint_overrides_generator_configuration(self):
        checkpoint = self.root / "explicit-router"
        result = self.run_suite(benchmarks=["risebench"], methods=["mlp-router"],
                                router_checkpoint=str(checkpoint))
        self.assertEqual(result["jobs"][0]["method"], "mlp-router")
        self.assertEqual(self.calls[0]["router_checkpoint"], str(checkpoint))
        self.assertIsNone(self.calls[0]["experience_snapshot"])

    def test_missing_snapshot_is_not_an_integrity_error(self):
        with self.assertRaises(SnapshotUnavailable):
            resolve_snapshot(warmup_root=self.root / "warmup", source_generator=GENERATORS[1])
        path = self.snapshot(GENERATORS[0])
        with self.assertRaisesRegex(ValueError, "originate"):
            resolve_snapshot(warmup_root=self.root / "warmup", source_generator=GENERATORS[1], path=path)


class NativeLifecycleTests(unittest.TestCase):
    def test_transfer_warm_frozen_uses_all_four_vlm_workers(self):
        from harnessedit.experiments.engine.runner import run_experiment
        from tests.test_model_pools import pool
        import os

        with tempfile.TemporaryDirectory(dir=ROOT / "data") as temp, ExitStack() as stack:
            folder = Path(temp)
            services = pool(4, 2)
            services['judge'] = [{'devices': str(i + 4), 'base_url': f'http://127.0.0.1:{8051 + 10*i}/v1'} for i in range(2)]
            stack.enter_context(patch.dict(os.environ, {"EDITROUTER_SERVICE_MANIFEST": str(folder / "pool.json")}, clear=True))
            stack.enter_context(patch("harnessedit.serving.pool._probe_services", side_effect=lambda role: list(enumerate(services[role]))))
            samples = [SimpleNamespace(sample_id=f"sample-{i}", evaluation_context={"category": "fixture", "subtask": "fixture"}) for i in range(4)]
            dataset = SimpleNamespace(load_dataset=lambda *_: (samples, {"dataset_sha256": "data"}, folder),
                split_dataset=lambda values, *_: ([], values, {"protocol": "full_test"}),
                select_test_subset=lambda values, _: (values, None), order_samples=lambda values, *_: values)
            def judge_class(backend, *_):
                return SimpleNamespace(context_id="judge", identity={"model": "fake"}, backend=backend)
            prompts = SimpleNamespace(load_prompts=lambda _: ({}, "prompt"))
            stack.enter_context(patch("harnessedit.experiments.engine.runner.adapter", return_value=(dataset, judge_class, prompts, None, None)))
            snapshot = folder / "source/snapshot.json"
            stack.enter_context(patch("harnessedit.experiments.engine.runner.resolve_snapshot", return_value=snapshot))
            stack.enter_context(patch("harnessedit.experiments.engine.runner.load_training_snapshot", return_value=([],
                {"source_generator": {"id": GENERATORS[0], "model": "Qwen-Image-2.1"}, "snapshot_sha256": "source"})))
            stack.enter_context(patch("harnessedit.experiments.engine.execution.check_services"))
            stack.enter_context(patch("harnessedit.experiments.engine.execution.judge_backend", side_effect=lambda base, worker, _: worker))
            barrier = threading.Barrier(4, timeout=5)

            def evaluate(sample, *, config, judge, **kwargs):
                barrier.wait()
                self.assertEqual(config.default["mllm"]["base_url"], services["vlm"][judge.backend]["base_url"])
                self.assertEqual(config.default["evaluator"]["base_url"], services["judge"][judge.backend % 2]["base_url"])
                self.assertEqual(config.default["routing"]["experience"]["snapshot"], str(snapshot))
                return {"seed": kwargs["seed"], "order_index": kwargs["order"], "sample_id": sample.sample_id,
                        "status": "completed", "judge_valid": True, "selected_workflow": "GroundedPE",
                        "category": "fixture", "result_path": f"runs/seed-0/{sample.sample_id}/result.json"}

            stack.enter_context(patch("harnessedit.experiments.engine.execution.evaluate_sample", side_effect=evaluate))
            for target in GENERATORS[1:]:
                with self.subTest(generator=target):
                    experiment = folder / target
                    result = run_experiment(mode="warm-frozen", generator=target, experience_snapshot=snapshot,
                        memory_source_generator=GENERATORS[0], experiment_root=experiment,
                        settings_override={"benchmark": {}, "judge": {}, "experiment": {"resume": True, "service_groups": "auto"}})
                    rows = [json.loads(line) for line in (experiment / "sample_results.jsonl").read_text().splitlines()]
                    self.assertEqual(result["valid_samples"], 4)
                    self.assertEqual({row["service_group"] for row in rows}, set(range(4)))
                    self.assertEqual(read_json(experiment / "manifest.json")["memory_origin"], "transfer")

    def test_cold_uses_no_memory_and_resumes_without_regeneration(self):
        from harnessedit.experiments.engine.runner import run_experiment
        with tempfile.TemporaryDirectory(dir=ROOT / "data") as temp, ExitStack() as stack:
            folder = Path(temp)
            stack.enter_context(patch("harnessedit.router.latency.project_path", return_value=folder / "timing"))
            image = folder / "source.png"
            image.write_bytes(image_bytes())
            sample = BenchmarkSample("fixture", "source", "Change the square to red", (image,), {"category": "category", "subtask": "fixture"}, {"image_sha256": digest(image.read_bytes())})
            settings = {"benchmark": {}, "judge": {}, "experiment": {"resume": True, "service_groups": "auto"}}
            data = {"dataset_sha256": "data"}
            dataset = SimpleNamespace(load_dataset=lambda *_: ([sample], data, folder),
                split_dataset=lambda values, *_: ([], values, {"protocol": "full_test", "warmup_ids": [], "sha256": "split"}),
                select_test_subset=lambda values, _: (values, None), order_samples=lambda values, *_: values)
            class Judge:
                context_id = "judge"
                identity = {"model": "fake"}
                def __init__(self, *args): pass
                def evaluate(self, sample, image, cache):
                    result = BenchmarkEvaluation("risebench", "fixture", "judge", True, {}, 80., .8, True, {})
                    atomic_json(cache, {"evaluation": result.__dict__})
                    return result
            prompts = SimpleNamespace(load_prompts=lambda _: ({}, "prompt"))
            stack.enter_context(patch("harnessedit.experiments.engine.runner.adapter", return_value=(dataset, Judge, prompts, None, None)))
            stack.enter_context(patch("harnessedit.experiments.engine.runner.resolve_groups", return_value=[0, 1]))
            stack.enter_context(patch("harnessedit.experiments.engine.execution.check_services"))
            stack.enter_context(patch("harnessedit.experiments.engine.execution.judge_backend", return_value=None))
            stack.enter_context(patch("harnessedit.experiments.engine.execution.with_service_group", side_effect=lambda config, _: config))
            runtime = build_runtime(folder)
            builds = stack.enter_context(patch("harnessedit.experiments.engine.execution.build_runtime", return_value=runtime))
            for mode in ("direct", "cold-frozen"):
                if mode == "direct":
                    stack.enter_context(patch("harnessedit.backends.generator.build_generator_backend", return_value=runtime.generator_node.backend))
                values = dict(mode=mode, benchmark="risebench", settings_override=settings,
                              experiment_root=folder / mode)
                first = run_experiment(**values)
                self.assertEqual(first["valid_samples"], 1, first)
                with patch.object(runtime.generator_node.backend, "generate", side_effect=AssertionError("must reuse image")):
                    self.assertEqual(run_experiment(**values)["valid_samples"], 1)
                self.assertFalse((folder / mode / "memory").exists())
            self.assertEqual(builds.call_count, 1)


class TransferReportTests(unittest.TestCase):
    def test_framework_report_keeps_seven_settings_and_online_comparison(self):
        import csv
        from harnessedit.benchmarks.risebench.report import aggregate
        from harnessedit.benchmarks.risebench.visualize import plot
        methods = ("direct", "cold-frozen", "llm-router", "mlp-router", "warm-frozen",
                   "warm-online-quality", "warm-online-full")
        with tempfile.TemporaryDirectory(dir=ROOT / "data") as temp:
            root, sources = Path(temp), {}
            for index, method in enumerate(methods):
                mode = "cold-frozen" if method.endswith("-router") else canonical_mode(method)
                folder = root / method
                manifest = {"benchmark": "risebench", "mode": mode, "experiment_label": method,
                    "router_study": False, "workflow": "", "seeds": [0], "objective": routing_objective(method),
                    "cost_scope": "primary_method_only_learning_excluded", "evaluation_context_id": "fixture",
                    "judge_identity": {"model": "fixture"}, "config_fingerprint": "fixture-harness",
                    "single_pass": False, "warm_start": {"snapshot_sha256": "fixture-memory"},
                    "samples": [{"sample_id": "s", "category": "temporal_reasoning"}], "order": {"0": ["s"]}}
                if mode == "warm-online":
                    manifest["feedback"] = {"mode": "batched", "batch_size": 1}
                atomic_json(folder / "manifest.json", manifest)
                run = folder / "runs/seed-0/s"
                atomic_json(run / "sample.json", {"status": "completed", "judge_valid": True,
                    "selected_workflow": "DirectPE", "method_seconds": 10 + index,
                    "queue_seconds": 0, "latency_clock": "editing_wall"})
                atomic_json(run / "judge.json", {"evaluation": {"valid": True,
                    "evaluation_context_id": "fixture", "score": 100, "metrics": {"accuracy": 1}}})
                sources[method] = folder
            aggregate(root / "view", experiments=sources)
            with (root / "view/report/overall.csv").open() as handle:
                rows = {row["method"]: row for row in csv.DictReader(handle)}
            self.assertEqual(set(rows), set(methods))
            self.assertEqual(float(rows["direct"]["Cost"]), 1)
            self.assertAlmostEqual(float(rows["mlp-router"]["Cost"]), 1.3)
            protocol = read_json(root / "view/report/protocol.json")
            self.assertEqual(protocol["study"], "framework")
            self.assertTrue(protocol["warm_comparison"]["available"])
            result = plot(root / "view")
            self.assertEqual({Path(path).stem for path in result["figures"]},
                {"overall_score", "score_cost", "routing", "warm_comparison"})

    def test_native_macro_scores_and_all_four_shared_figures(self):
        from harnessedit.benchmarks.geditbench.scoring import CATEGORIES
        from harnessedit.benchmarks.geditbench.report import aggregate
        from harnessedit.benchmarks.geditbench.visualize import plot
        with tempfile.TemporaryDirectory(dir=ROOT / "data") as temp:
            root = Path(temp)
            ids = list(CATEGORIES)
            experiments = {}
            expected = {"direct": 6.9, "cold-frozen": 7., "warm-frozen-transfer": 7.5, "warm-frozen-local": 7.7}
            for method, score in expected.items():
                folder = root / method
                manifest = {"benchmark": "geditbench", "generator_id": "flux2_klein_9b",
                    "mode": "warm-frozen" if method.startswith("warm-") else method,
                    "experiment_label": method, "objective": "full", "workflow": "", "seeds": [0],
                    "cost_scope": "primary_method_only_learning_excluded", "evaluation_context_id": "judge",
                    "judge_identity": {"model": "fixture"}, "config_fingerprint": "same-method", "single_pass": False,
                    "routing_cost_scale": .75, "warm_start": {"snapshot_sha256": method},
                    "memory_source_generator": "qwen_image2.1" if method.endswith("transfer") else "flux2_klein_9b",
                    "split": {"protocol": "full_test", "sha256": "same-split", "warmup_ids": []},
                    "samples": [{"sample_id": sid, "category": sid} for sid in ids], "order": {"0": ids}}
                atomic_json(folder / "manifest.json", manifest)
                for index, sid in enumerate(ids):
                    run_dir = folder / "runs/seed-0" / sid
                    atomic_json(run_dir / "sample.json", {"sample_id": sid, "seed": 0, "status": "completed",
                        "judge_valid": True, "score": 10 * score, "method_cost": .1, "selected_workflow": "ReasonedPE"})
                    atomic_json(run_dir / "judge.json", {"evaluation": {"evaluation_context_id": "judge", "valid": True,
                        "score": 10 * score, "metrics": {}}})
                experiments[method] = folder
            view = root / "view"
            aggregate(view, experiments=experiments)
            import csv
            with (view / "report/overall.csv").open() as file:
                rows = {r["method"]: r for r in csv.DictReader(file)}
            for method, score in expected.items():
                self.assertAlmostEqual(float(rows[method]["Score"]), score)
            figures = plot(view)
            self.assertEqual(len(figures["figures"]), 8)
            names = {Path(p).stem for p in figures["figures"]}
            self.assertEqual(names, {"overall_score", "score_cost", "routing", "transfer_comparison"})
            with (view / "report/transfer_comparison.csv").open() as file:
                values = list(csv.DictReader(file))
            summary = [r for r in values if r["category"] == "All"]
            self.assertEqual(len(summary), 2)
            self.assertAlmostEqual(float(summary[0]["Delta"]), .5)
            self.assertAlmostEqual(float(summary[1]["Delta"]), .2)


if __name__ == "__main__":
    unittest.main()
