"""Independent-training contracts using real runtime code and in-memory fake models."""
from __future__ import annotations

import copy
import io
import json
import shutil
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from harnessedit.config import load_project_config
from harnessedit.common.samples import BenchmarkSample
from harnessedit.common.identity import execution_configuration
from harnessedit.common.costs import method_cost
from harnessedit.judging.learning import (
    HarnessJudge,
    LearningEvaluation,
    compile_spec,
    learning_settings,
    mechanical_checks,
)
from harnessedit.common.paths import atomic_json, atomic_text, digest, read_json
import harnessedit.training.cache as cache
import harnessedit.training.dataset as dataset
import harnessedit.training.partition as partition
from harnessedit.training.runner import train
from tests.helpers import ROOT, build_runtime, image_bytes


class ScoreBackend:
    last_usage = {}
    def __init__(self, invalid=False):
        self.calls = []
        self.invalid = invalid
    def think_messages(self, messages):
        self.calls.append(messages)
        text = messages[0]["content"][0]["text"]
        spec = json.loads(text.split("\n")[-1])
        return json.dumps({"instruction_following": 4, "visual_consistency": 4, "visual_quality": 4,
            "score_reasons": {k: "Concrete fixture observation" for k in ("instruction_following", "visual_consistency", "visual_quality")},
            "checks": [] if self.invalid else [{"check_id": c["check_id"], "passed": True, "confidence": .9,
                        "reason": "Requested change visible"} for c in spec["checks"]]})


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "warm_up"
        self.settings = {"dataset_root": str(self.root), "seed": 0,
            "collection": {"dense_per_category": 1, "workflow_trials": 3, "include_direct": True},
            "dev": {"enabled": True, "collection": "selected_workflow", "objective": "full", "tune_policy": False},
            "judge": {"protocol": "strict-atomic-scorecard", "use_reference_targets": False, "format_retries": 0, "transport_retries": 0},
            "readiness": {"max_unscored_trials": 10, "min_valid_task_fraction": .9},
            "experiment": {"service_groups": "auto", "resume": True}}
        self.settings_path = Path(self.temp.name) / "warmup.yaml"
        atomic_json(self.settings_path, self.settings)
        files = {}
        for split, count in (("train", 16), ("dev", 8)):
            rows = []
            for index in range(count):
                sid = f"{split}-{index}"
                image = f"data/assets/{sid}.png"
                blob = image_bytes() + sid.encode()
                path = self.root / image
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(blob)
                files[image] = digest(blob)
                spec_path = f"data/judge_specs/{sid}.json"
                instruction = f"Change the left blue square to red; preserve everything else. {sid}"
                atomic_json(self.root / spec_path, {"instruction": instruction,
                    "independent_checks": [{"id": "edit", "requirement": "Change the left square to red"},
                                           {"id": "keep", "requirement": "Keep the background"}], "facts": []})
                files[spec_path] = digest((self.root / spec_path).read_bytes())
                rows.append({"sample_id": sid, "parent_group_id": sid, "primary_category": f"C{index % 8 + 1}",
                    "instruction": instruction, "images": [image], "image_roles": ["edit"],
                    "image_metadata": [{"sha256": digest(blob)}], "source": {"dataset": "fixture", "sample_id": sid},
                    "instruction_origin": {"kind": "original"}, "judge_spec": spec_path})
            path = self.root / f"data/{split}.jsonl"
            atomic_text(path, "".join(json.dumps(r) + "\n" for r in rows))
            files[f"data/{split}.jsonl"] = digest(path.read_bytes())
        atomic_json(self.root / "data/manifest.json", {"complete": True, "files": files})
        self.base = load_project_config(ROOT / "configs")
        self.backends = []

    def environment(self, groups=(0, 1), invalid=False):
        stack = ExitStack()
        self.addCleanup(stack.close)
        def factory(config, **kwargs):
            runtime = build_runtime(Path(self.temp.name) / "fake-runtime")
            name = config.default["generator"]["name"]
            runtime.router.fixed_generator = runtime.generator_node.backend.name = name
            runtime.router.routing["execution_context"] = {
                "generator": config.generators[name]["model"], "method": digest(execution_configuration(config))}
            return runtime
        def backend(*args):
            value = ScoreBackend(invalid)
            self.backends.append(value)
            return value
        stack.enter_context(patch("harnessedit.training.runner.resolve_groups", return_value=list(groups)))
        services = stack.enter_context(patch("harnessedit.experiments.engine.execution.check_services"))
        stack.enter_context(patch("harnessedit.experiments.engine.execution.with_service_group", side_effect=lambda base, group: replace(base, default=copy.deepcopy(base.default))))
        stack.enter_context(patch("harnessedit.experiments.engine.execution.judge_backend", side_effect=backend))
        builds = stack.enter_context(patch("harnessedit.experiments.engine.execution.build_runtime", side_effect=factory))
        stack.enter_context(redirect_stdout(io.StringIO()))
        return builds, services

    def test_target_reuses_input_plan_but_generates_its_own_training_outputs(self):
        self.environment()
        source = self.run_training(collect_dev=False)
        from harnessedit.testing import FakeGeneratorBackend
        original = FakeGeneratorBackend.generate
        for plan_root in (None, Path(source["history"]) / "plans/train"):
            with self.subTest(plan_root=plan_root), \
                 patch("harnessedit.training.runner.prepare_analysis", side_effect=AssertionError("shared plan must be reused")), \
                 patch.object(FakeGeneratorBackend, "generate", autospec=True, side_effect=original) as generator:
                target = self.run_training(generator="flux2_klein_9b", collect_dev=False, collection_plan=plan_root)
            self.assertNotEqual(source["history"], target["history"])
            self.assertTrue(generator.call_count)
            self.assertTrue(all(call.args[0].name == "flux2_klein_9b" for call in generator.call_args_list))
            self.assertEqual(read_json(self.root / "memory/qwen_image2.1/collection_active.json")["history"], str(Path(source["history"]).relative_to(self.root)))
            self.assertEqual(read_json(self.root / "memory/flux2_klein_9b/collection_active.json")["history"], str(Path(target["history"]).relative_to(self.root)))
            plans = list((Path(target["history"]) / "plans/train").glob("*.json"))
            self.assertTrue(plans)
            self.assertTrue(all(read_json(p)["route"]["fixed_generator"] == "flux2_klein_9b" for p in plans))

    def run_training(self, **kwargs):
        return train(settings_path=self.settings_path, **kwargs)

    def test_dry_run_validates_package_without_services_or_outputs(self):
        with patch("harnessedit.training.runner.resolve_groups") as groups:
            result = self.run_training(dry_run=True)
        self.assertEqual((result["dense_tasks"], result["train_trial_ceiling"], result["dev_trial_ceiling"]), (8, 96, 0))
        self.assertFalse((self.root / "history").exists())
        groups.assert_not_called()
        path = self.root / "data/train.jsonl"
        path.write_text(path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "frozen dataset file changed"):
            self.run_training(dry_run=True)

    def test_supplement_collects_only_new_workflow_and_imports_without_changing_old_history(self):
        from harnessedit.training.supplement import collect
        from harnessedit.memory.trajectory_store import import_history
        self.environment()
        _, data = dataset.load_dataset(self.root)
        history = self.root / "history/old"
        atomic_json(history / "manifest.json", {"dataset": data, "training_id": "old"})
        original = (history / "manifest.json").read_bytes()
        args = dict(workflow="VerifyPE", sample_ids=["train-0"], settings_path=str(self.settings_path),
                    source_history=str(history))
        with patch("harnessedit.training.supplement.resolve_groups", return_value=[0, 1]):
            result = collect(**args)
            images = {p: p.read_bytes() for p in Path(result["history"]).rglob("*.png")}
            repeated = collect(**args)
        self.assertEqual((history / "manifest.json").read_bytes(), original)
        self.assertEqual(result["history"], repeated["history"])
        self.assertEqual(images, {p: p.read_bytes() for p in images})
        records, audit = import_history(self.root, history)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["selected_workflow"], "VerifyPE")
        self.assertTrue(records[0]["valid"])
        self.assertEqual(len(records[0]["generation_stages"]), 2)
        self.assertTrue(records[0]["deliverables"]["initial_verification"]["edit_instruction"])
        self.assertEqual(len(audit["supplements"]), 1)

    def test_two_parts_balance_categories_density_and_preserve_global_order(self):
        samples = dataset.load_dataset(self.root)[0]["train"]
        dense = dataset.dense_samples(samples, 1, 0)
        plan = partition.assignments(samples, dense, 0)
        reversed_plan = partition.assignments(list(reversed(samples)), dense, 0)
        self.assertEqual({p: set(v) for p, v in plan.items()}, {p: set(v) for p, v in reversed_plan.items()})
        self.assertEqual(set(plan["part1"]) | set(plan["part2"]), {s.sample_id for s in samples})
        self.assertFalse(set(plan["part1"]) & set(plan["part2"]))
        self.assertEqual([len(plan[name]) for name in partition.PARTS], [8, 8])
        self.assertEqual([len(set(plan[name]) & dense) for name in partition.PARTS], [4, 4])
        for name in partition.PARTS:
            chosen = {s.evaluation_context["category"] for s in samples if s.sample_id in plan[name]}
            self.assertEqual(chosen, set(dataset.CATEGORIES))
        for name in partition.PARTS:
            result = self.run_training(part=name, dry_run=True)
            self.assertEqual(result["tasks"], 8)
            self.assertEqual(result["dev_trial_ceiling"], 0)
            self.assertEqual(result["model_calls"], 0)
        self.assertFalse((self.root / "history").exists())

    def test_two_machine_collection_and_single_machine_distillation(self):
        from harnessedit.memory.trajectory_store import import_history
        from harnessedit.training.distilled import prepare
        from harnessedit.training.planning import warmup_shortlist
        from tests.test_distilled_experience import CountingVLM
        self.environment()
        with patch("harnessedit.training.runner.warmup_shortlist", wraps=warmup_shortlist) as ordering:
            first = self.run_training(part="part1")
            first_positions = [call.kwargs['order_index'] for call in ordering.call_args_list]
        history = Path(first["history"])
        before = {p.relative_to(history): p.read_bytes() for p in (history / "parts/part1").rglob("*.json")}
        with self.assertRaisesRegex(ValueError, "part2 is not collected"):
            import_history(self.root, history)
        with self.assertRaisesRegex(ValueError, "combined parent"):
            import_history(self.root, Path(first["part_history"]))
        # Another machine has the same immutable dataset but a different absolute root.
        remote = Path(self.temp.name) / "other-machine/warm_up"
        shutil.copytree(self.root / "data", remote / "data")
        with patch("harnessedit.training.runner.warmup_shortlist", wraps=warmup_shortlist) as ordering:
            second = self.run_training(part="part2", dataset_root=str(remote))
            second_positions = [call.kwargs['order_index'] for call in ordering.call_args_list]
        manifest = read_json(history / 'manifest.json')
        expected = [index for index, sid in enumerate(manifest['order']['train']) if sid not in manifest['dense_ids']]
        self.assertEqual(sorted(first_positions + second_positions), expected)
        remote_history = Path(second["history"])
        self.assertEqual(first["training_id"], second["training_id"])
        self.assertEqual((history / "manifest.json").read_bytes(), (remote_history / "manifest.json").read_bytes())
        self.assertFalse((self.root / "memory/qwen_image2.1/active.json").exists())
        shutil.copytree(remote_history / "parts/part2", history / "parts/part2")
        self.assertEqual(before, {p.relative_to(history): p.read_bytes() for p in (history / "parts/part1").rglob("*.json")})
        rows = [json.loads(line) for part in partition.PARTS
                for line in (history / "parts" / part / "sample_results.jsonl").read_text().splitlines()]
        saved_order = read_json(history / "manifest.json")["order"]["train"]
        self.assertEqual({r["sample_id"] for r in rows}, set(saved_order))
        self.assertTrue(all(saved_order[r["order_index"]] == r["sample_id"] for r in rows))
        records, audit = import_history(self.root, history)
        self.assertEqual(audit["tasks"], 16)
        self.assertEqual(len(audit["parts"]), 2)
        self.assertEqual(len({r["trajectory_id"] for r in records}), len(records))
        self.assertTrue(all(r["source"].startswith("parts/") for r in records))
        index = history / "parts/part2/sample_results.jsonl"
        saved_index = index.read_bytes()
        index.write_text("")
        with self.assertRaisesRegex(ValueError, "completed trial index"):
            import_history(self.root, history)
        index.write_bytes(saved_index)
        judgement = next((history / "parts/part2").glob("runs/train/*/*/judge.json"))
        saved_judgement = judgement.read_bytes()
        changed = read_json(judgement)
        changed["evaluation"]["valid"] = False
        atomic_json(judgement, changed)
        with self.assertRaisesRegex(ValueError, "missing or inconsistent scored trajectories"):
            import_history(self.root, history)
        judgement.write_bytes(saved_judgement)
        calls = sum(len(b.calls) for b in self.backends)
        backend = CountingVLM()
        result = prepare(settings_path=str(self.settings_path), source_history=str(history), backend=backend)
        self.assertEqual(result["generator_calls"], 0)
        self.assertEqual(result["judge_calls"], 0)
        self.assertEqual(sum(len(b.calls) for b in self.backends), calls)
        self.assertEqual(len((Path(result["snapshot"]).parent / "trajectories.jsonl").read_text().splitlines()), len(records))
        before_calls = backend.calls
        self.assertEqual(prepare(settings_path=str(self.settings_path), backend=backend)["status"], "reused")
        self.assertEqual(backend.calls, before_calls)
        self.run_training(part="part1")
        self.assertEqual(sum(len(b.calls) for b in self.backends), calls)

    def test_supplement_can_be_balanced_across_two_machines(self):
        from harnessedit.training.supplement import collect
        from harnessedit.memory.trajectory_store import import_history
        self.environment()
        _, data = dataset.load_dataset(self.root)
        history = self.root / "history/old"
        atomic_json(history / "manifest.json", {"dataset": data, "training_id": "old"})
        original = (history / "manifest.json").read_bytes()
        options = dict(workflow="VerifyPE", limit=16, settings_path=str(self.settings_path), source_history=str(history))
        with patch("harnessedit.training.supplement.resolve_groups", return_value=[0, 1]):
            first = collect(part="part1", **options)
            with self.assertRaisesRegex(ValueError, "part2 is not collected"):
                import_history(self.root, history)
            second = collect(part="part2", **options)
        self.assertEqual(first["history"], second["history"])
        self.assertEqual(first["tasks"], second["tasks"])
        self.assertEqual((history / "manifest.json").read_bytes(), original)
        records, audit = import_history(self.root, history)
        self.assertEqual(audit["tasks"], 16)
        self.assertEqual(len(records), 16)
        self.assertTrue(all(r["selected_workflow"] == "VerifyPE" for r in records))
        self.assertEqual(len(audit["supplements"][0]["parts"]), 2)



    def test_unusable_training_does_not_publish_active(self):
        self.environment(invalid=True)
        with self.assertRaisesRegex(ValueError, "Training is not usable"):
            self.run_training()
        self.assertFalse((self.root / "memory/qwen_image2.1/active.json").exists())
        ready = read_json(next((self.root / "history/qwen_image2.1").glob("*/readiness.json")))
        self.assertFalse(ready["usable"])
        self.assertEqual(ready["train_records"], 0)

    def test_judge_change_reuses_generated_images_and_rebuilds_scores(self):
        self.environment()
        first = self.run_training()
        first_image = next(Path(first["history"]).glob("runs/train/*/*/final_image.png"))
        original = first_image.read_bytes()
        settings = read_json(self.settings_path)
        settings["judge"]["image_max_side"] = 512
        atomic_json(self.settings_path, settings)
        second = self.run_training()
        self.assertNotEqual(first["training_id"], second["training_id"])
        self.assertTrue(second["readiness"]["usable"])
        self.assertEqual(first_image.read_bytes(), original)
        self.assertEqual(read_json(self.root / "memory/qwen_image2.1/collection_active.json")["history"], str(Path(second["history"]).relative_to(self.root)))

    def test_plans_are_ordered_but_generation_does_not_wait_for_all_analysis(self):
        import threading
        from harnessedit.training.runner import _collect
        from harnessedit.common.sampling import order_samples
        builds, _ = self.environment()
        original_factory = builds.side_effect
        samples = order_samples(dataset.load_dataset(self.root)[0]["train"], 0)[:4]
        options = {**self.settings, "resolved_judge": learning_settings(self.base, self.settings["judge"]),
                   "execution_fingerprint": digest(execution_configuration(self.base))}
        context = HarnessJudge(None, options["resolved_judge"]).context_id
        plans = []
        for workers in ([0], [0, 1, 2]):
            generated = threading.Event()
            def factory(config, **kwargs):
                runtime = original_factory(config, **kwargs)
                analyze, run = runtime.analyze, runtime.run
                def delayed(request):
                    if len(workers) == 3 and request.task_id == samples[2].sample_id:
                        if not generated.wait(3):
                            raise AssertionError("generation was stalled behind all-task analysis")
                    return analyze(request)
                def execute(request, **kw):
                    generated.set()
                    return run(request, **kw)
                runtime.analyze, runtime.run = delayed, execute
                return runtime
            builds.side_effect = factory
            history = self.root / f"test-history-{len(workers)}"
            _collect(root=self.root, history=history, samples=samples, split="train", dense={samples[0].sample_id},
                settings=options, base=self.base, groups=workers, memory=history / "empty-memory",
                context_id=context, seed=0, single_pass=False, judge_only=False)
            raw = [read_json(history / "plans/train" / f"{s.sample_id}.json") for s in samples]
            self.assertTrue(all(p["status"] == "planned" for p in raw))
            plans.append([p["workflows"] for p in raw])
        self.assertEqual(plans[0], plans[1])

    def test_train_and_dev_refill_while_the_first_analysis_is_still_running(self):
        import threading
        import harnessedit.training.dev as dev
        from harnessedit.training.runner import _collect
        builds, _ = self.environment()
        original_factory = builds.side_effect
        splits, _ = dataset.load_dataset(self.root)
        options = {**self.settings, "resolved_judge": learning_settings(self.base, self.settings["judge"]),
                   "execution_fingerprint": digest(execution_configuration(self.base))}
        context = HarnessJudge(None, options["resolved_judge"]).context_id
        for split in ("train", "dev"):
            with self.subTest(split=split):
                samples = splits[split][:4]
                first_started, last_started = threading.Event(), threading.Event()
                def factory(config, **kwargs):
                    runtime = original_factory(config, **kwargs)
                    analyze, run = runtime.analyze, runtime.run
                    def delayed(request):
                        if request.task_id == samples[0].sample_id:
                            first_started.set()
                            if not last_started.wait(10):
                                raise AssertionError("fast entrance waited for the first analysis")
                        elif not first_started.wait(10):
                            raise AssertionError("first analysis never started")
                        return analyze(request)
                    def execute(request, **kw):
                        if request.task_id == samples[-1].sample_id:
                            last_started.set()
                        return run(request, **kw)
                    runtime.analyze, runtime.run = delayed, execute
                    return runtime
                builds.side_effect = factory
                history = self.root / f"refill-{split}"
                try:
                    if split == "train":
                        rows = _collect(root=self.root, history=history, samples=samples, split=split, dense=set(),
                            settings=options, base=self.base, groups=[0, 1], memory=history / "empty-memory",
                            context_id=context, seed=0, single_pass=False, judge_only=False)
                    else:
                        memory = history / "frozen-memory"
                        atomic_text(memory / "trajectories.jsonl", "")
                        atomic_json(memory / "knowledge.json", {"memory_kind": "distilled_experience", "identity": digest([]), "rules": []})
                        from harnessedit.memory.knowledge import write_snapshot
                        write_snapshot(memory / "snapshot.json", trajectories=memory / "trajectories.jsonl", knowledge=memory / "knowledge.json")
                        rows = dev.collect(root=self.root, history=history, samples=samples,
                            settings=options, base=self.base, groups=[0, 1], memory=memory,
                            context_id=context, seed=0, single_pass=False, judge_only=False)
                finally:
                    last_started.set()
                self.assertTrue(last_started.is_set())
                self.assertEqual({r["sample_id"] for r in rows}, {s.sample_id for s in samples})
                self.assertTrue(all(r["status"] == "completed" for r in rows))
                folder = "plans/train" if split == "train" else "plans/dev/cold-frozen"
                self.assertEqual(read_json(history / folder / f"{samples[0].sample_id}.json")["status"], "planned")


    def test_private_image_roles_and_facts_do_not_enter_editor_artifacts(self):
        from harnessedit.artifacts import expand_run_artifact
        from harnessedit.common.sampling import matches_task
        sample = dataset.load_dataset(self.root)[0]["train"][0]
        private = {**sample.evaluation_context, "image_roles": ["edit", "reference"],
                   "secret_fact": "private target answer"}
        sample = replace(sample, images=(sample.images[0], sample.images[0]), evaluation_context=private,
                         provenance={**sample.provenance, "image_sha256s": sample.provenance["image_sha256s"] * 2})
        request = sample.request()
        self.assertEqual(request.image_roles, ())
        self.assertNotIn("input_roles", request.metadata())
        self.assertNotIn("private target answer", json.dumps(request.metadata()))
        self.assertNotIn("category", request.metadata())
        runtime = build_runtime(Path(self.temp.name) / "multi-runtime")
        output = Path(self.temp.name) / "multi-runs"
        runtime.run(request, output_dir=str(output), workflow_name="DirectPE", evaluate_outcome=False)
        path = output / sample.sample_id / "result.json"
        payload = expand_run_artifact(read_json(path), path)
        self.assertNotIn("input_roles", payload["task"])
        self.assertTrue(matches_task(sample, payload["task"]))
        self.assertFalse(matches_task(sample, {**payload["task"], "input_roles": ["edit", "reference"]}))
        self.assertNotIn("private target answer", json.dumps(payload))

    def test_mixed_change_preservation_and_strict_score_ceiling(self):
        checks, _ = mechanical_checks({"independent_checks": [{"requirement": "Keep the village intact and make surfaces wet"}]}, "")
        self.assertEqual([c["dimension"] for c in checks], ["visual_consistency", "instruction_following"])
        judge = HarnessJudge(None, learning_settings(self.base))
        sample = dataset.load_dataset(self.root)[0]["train"][0]
        spec = {"checks": checks, "image_roles": ["edit", "reference"], "instruction": sample.instruction}
        sample = replace(sample, images=(sample.images[0], sample.images[0]), evaluation_context={"compiled_spec": spec})
        jobs = judge.inputs(sample, sample.images[0])
        self.assertEqual(len(jobs["scorecard"]["images"]), 3)
        payload = {k: 5 for k in ("instruction_following", "visual_consistency", "visual_quality")}
        payload.update(score_reasons={k: "Visible observations" for k in payload},
            checks=[{"check_id": c["check_id"], "passed": False, "confidence": .9, "reason": "Requirement absent"} for c in checks])
        card = judge.parse_answer(json.dumps(payload), sample, {})
        self.assertEqual(card["scores"]["instruction_following"], 2)
        self.assertEqual(card["scores"]["visual_consistency"], 2)
        self.assertEqual(card["quality"], 40)
        self.assertEqual(card["base_quality"], 52)
        for item in payload["checks"]:
            item.update(passed=True, confidence=.6)
        uncertain = judge.parse_answer(json.dumps(payload), sample, {})
        self.assertEqual(uncertain["core_ceiling"], 60)
        self.assertEqual(uncertain["quality"], 60)
        payload["unverifiable"] = [checks[0]["check_id"]]
        with self.assertRaisesRegex(ValueError, "lack independent evaluation evidence"):
            judge.parse_answer(json.dumps(payload), sample, {})
        with self.assertRaises(ValueError):
            LearningEvaluation("harness", "p", "c", True, {}, 0, 0, None, {})

    def test_curated_atomic_checks_are_frozen_without_model_compilation(self):
        sample = dataset.load_dataset(self.root)[0]["train"][0]
        checks = [{"check_id": "count", "description": "Exactly three geese are visible",
                   "core": True, "dimension": "instruction_following"}]
        source = {"instruction": sample.instruction, "checks": checks, "facts": []}
        sample = replace(sample, evaluation_context={**sample.evaluation_context, "judge_spec": source})
        judge = HarnessJudge(None, learning_settings(self.base))
        path = self.root / "compiled.json"
        spec = compile_spec(sample, path, judge)
        self.assertEqual(spec["checks"], checks)
        self.assertEqual(read_json(path)["preparation"]["compiler_calls"], 0)
        self.assertEqual(compile_spec(sample, path, judge), spec)

    def test_dense_subset_covers_subtypes_before_source_balance(self):
        sample = dataset.load_dataset(self.root)[0]["train"][0]
        pool = [replace(sample, sample_id=f"candidate-{i}",
                        provenance={**sample.provenance, "subtype": f"type-{i % 4}"}) for i in range(12)]
        chosen = dataset.dense_samples(pool, 4, 0)
        self.assertEqual(len({s.provenance["subtype"] for s in pool if s.sample_id in chosen}), 4)


if __name__ == "__main__":
    unittest.main()
