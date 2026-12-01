"""Collect frozen Train/Dev trials and publish independent reusable experience."""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from pathlib import Path
from collections import defaultdict
from dataclasses import replace

from harnessedit.config import load_mapping, load_project_config
import harnessedit.experiments.engine.execution as execution
from harnessedit.experiments.engine.analysis_cache import prepare_analysis
from harnessedit.judging.learning import HarnessJudge, compile_spec, learning_settings
from harnessedit.common.concurrency import parallel_samples
from harnessedit.common.paths import atomic_json, atomic_text, digest, project_path, read_json
from harnessedit.training.planning import WarmupPlan, warmup_shortlist, WARMUP_POLICY
from harnessedit.common.sampling import order_samples
from harnessedit.memory.snapshot import serialize_records
from harnessedit.registries import WORKFLOW_IDS
from harnessedit.serving.pool import file_lease, resolve_groups
import harnessedit.training.cache as cache
import harnessedit.training.dataset as dataset
import harnessedit.training.dev as dev
import harnessedit.training.partition as partition
from harnessedit.memory.layout import model_folder
from harnessedit.training.report import generate as report_dev


def portable(value, root, anchor):
    if isinstance(value, dict):
        return {k: portable(v, root, anchor) for k, v in value.items()}
    if isinstance(value, list):
        return [portable(v, root, anchor) for v in value]
    if isinstance(value, str) and value.startswith(str(root) + "/"):
        return os.path.relpath(value, anchor)
    return value


def _settings(path):
    values = load_mapping(project_path(path))
    if type(values["seed"]) is not int:
        raise ValueError("warmup seed must be an integer")
    collection, dev, ready = (values[k] for k in ("collection", "dev", "readiness"))
    if collection["workflow_trials"] != 3 or collection["include_direct"] is not True:
        raise ValueError("Train collection requires DirectPE plus up to two challengers")
    if (dev["collection"] != "selected_workflow" or dev["tune_policy"] is not False
            or dev.get("objective", "full") not in {"quality", "full"}):
        raise ValueError("Dev requires single selected Workflow comparisons without automatic policy tuning")
    if (type(ready["max_unscored_trials"]) is not int or ready["max_unscored_trials"] < 0
            or not 0 < ready["min_valid_task_fraction"] <= 1):
        raise ValueError("invalid training readiness thresholds")
    if values["judge"].get("protocol") != "strict-atomic-scorecard":
        raise ValueError("unsupported training Judge protocol")
    return values


def _collect(*, root, history, samples, split, dense, settings, base, groups, memory,
             context_id, seed, single_pass, judge_only, sample_indices=None):
    rows, lock = {}, threading.Lock()
    finished_trials, finished = defaultdict(set), set()
    weights = base.default["routing"]["utility"].get("cost_weights", {})
    phase = f"{split}/{history.name}" if sample_indices is not None else split
    print(f"[warmup/{phase}] tasks={len(samples)} workers={len(groups)} dispatch=shared_queue "
          f"seed={seed} order=shuffled_categories", flush=True)

    def process(sample, group, index):
        position = sample_indices[sample.sample_id] if sample_indices is not None else index
        path = history / f"plans/{split}" / f"{sample.sample_id}.json"
        config = execution.configure_run(base, group, memory, "warmup", single_pass)
        config.default["benchmark_seed"] = seed
        judge = HarnessJudge(execution.judge_backend(base, group, settings["resolved_judge"]), settings["resolved_judge"])
        runtime = execution.build_runtime(config, evaluation_context_id=context_id)
        if judge_only and not path.is_file():
            raise ValueError("judge-only requires an existing frozen plan; run normal training to collect missing tasks")
        # Spec compilation is input-only and completes before this task generates anything.
        spec_path = history / f"judge_specs/{split}" / f"{sample.sample_id}.json"
        shared = Path(settings.get("collection_plan_root", history / "collection_plans")) / f"{sample.sample_id}.json"
        with file_lease(shared.with_suffix(".lock"), label="shared input-only Train plan", blocking=True):
            try:
                spec = compile_spec(sample, spec_path, judge)
                if not path.is_file() and shared.is_file():
                    saved = read_json(shared)
                    saved["route"]["fixed_generator"] = config.default["generator"]["name"]
                    saved["route"]["execution_context"] = {
                        "generator": config.generators[config.default["generator"]["name"]]["model"],
                        "generator_revision": config.generators[config.default["generator"]["name"]].get("revision", "local"),
                        "method": settings["execution_fingerprint"]}
                    atomic_json(path, saved)
                if not path.is_file():
                    request = sample.request()
                    profiled, buckets = prepare_analysis(runtime, request, history / "analysis", settings["execution_fingerprint"])
                    started = time.perf_counter()
                    route = runtime.router.select(request, profiled.task_profile, profiled.task_analysis,
                        profiled.signature_result, buckets, seed=seed, allow_exploration=False, include_manual_only=True)
                    all_names = sorted((e.workflow for e in route.estimates), key=WORKFLOW_IDS.get)
                    if not profiled.task_analysis.unresolved_gaps:
                        all_names = [name for name in all_names if name != "EvidencePE"]
                    requirements = profiled.task_analysis.requirements
                    if not any(requirements.get(key) for key in ("counts", "relations", "text_changes")):
                        all_names = [name for name in all_names if name != "StructurePE"]
                    hybrid = next((e for e in route.estimates if e.workflow == "HybridPE"), None)
                    if hybrid and len(set(hybrid.plan.get("primitives", [])) & {"Reason", "Constrain", "SearchEvidence", "ConsultSkill", "ConstructStructure"}) < 2:
                        all_names = [name for name in all_names if name != "HybridPE"]
                    if hybrid and "ConstructStructure" in hybrid.plan.get("primitives", []) and "StructurePE" not in all_names:
                        all_names = [name for name in all_names if name != "HybridPE"]
                    collection = "dense" if sample.sample_id in dense else "coverage"
                    feasible_route = replace(route, estimates=[e for e in route.estimates if e.workflow in all_names])
                    names = all_names if collection == "dense" else warmup_shortlist(
                        feasible_route, seed=seed, order_index=position)
                    plan = WarmupPlan(request.metadata(), profiled, route, names, time.perf_counter() - started, collection)
                    atomic_json(path, {**plan.to_dict(), "status": "analyzed", "seed": seed,
                                       "sample_digest": sample.provenance["sample_digest"]})
                    atomic_json(shared, read_json(path))
            except Exception as exc:
                # Diagnostic plans are terminal; a source/config integrity error was checked before dispatch.
                if not path.is_file():
                    atomic_json(path, {"status": "failed", "seed": seed,
                        "sample_digest": sample.provenance["sample_digest"], "error": f"{type(exc).__name__}: {exc}"})
                else:
                    raise
        raw = read_json(path)
        if raw.get("sample_digest") != sample.provenance["sample_digest"] or raw["seed"] != seed:
            raise ValueError("frozen training plan task/seed changed")
        if raw["status"] == "analyzed":
            plan = WarmupPlan.from_dict(raw, sample.request())
            skipped = dict(plan.route.filtered_candidates)
            for estimate in plan.route.estimates:
                if estimate.workflow not in plan.workflows:
                    skipped[estimate.workflow] = ["not selected by the frozen coverage rule"]
            audit = []
            if sample.evaluation_context["category"] == "C7" and not plan.route.task_analysis.unresolved_gaps:
                audit.append("C7 without an identified information gap: review whether input references already supply the knowledge or analysis missed it; do not force Search.")
            atomic_json(path, {**plan.to_dict(), "status": "planned", "seed": seed,
                "sample_digest": sample.provenance["sample_digest"], "skipped_workflows": skipped,
                **({"input_review": audit} if audit else {})})
            raw = read_json(path)
        if raw["status"] == "failed":
            with lock:
                finished.add(sample.sample_id)
            print(f"[warmup/{phase} done={len(finished)}/{len(samples)}] order={index + 1}/{len(samples)} sample={sample.sample_id} "
                  f"status=failed stage=preparation error={raw['error']}", flush=True)
            return
        private = replace(sample, evaluation_context={**sample.evaluation_context, "compiled_spec": spec})
        plan = WarmupPlan.from_dict(raw, sample.request())
        for rank, workflow in enumerate(plan.workflows, 1):
            # Fresh clients isolate usage and mutable PE state across workflow trials.
            runtime = execution.build_runtime(config, evaluation_context_id=context_id)
            row = execution.evaluate_sample(private, experiment=history, seed=seed, order=position,
                mode="warmup", workflow=workflow, config=config, judge=judge, context_id=context_id,
                weights=weights, judge_only=judge_only, runtime=runtime,
                prepared=plan.trial(workflow, path.relative_to(root)), trial_rank=rank,
                run_directory=history / "runs" / split / sample.sample_id / workflow)
            run_dir = history / "runs" / split / sample.sample_id / workflow
            for artifact in run_dir.rglob("*.json"):
                atomic_json(artifact, portable(read_json(artifact), root, artifact.parent))
            row.update(split=split, service_group=group, requested_workflow=workflow, trial_rank=rank,
                       plan_sha256=digest(next(e.plan for e in plan.route.estimates if e.workflow == workflow)))
            with lock:
                rows[(sample.sample_id, workflow)] = row
                atomic_json((history / row["result_path"]).with_name("sample.json"), row)
                finished_trials[sample.sample_id].add(workflow)
                if len(finished_trials[sample.sample_id]) == len(plan.workflows):
                    finished.add(sample.sample_id)
                print(f"[warmup/{phase} done={len(finished)}/{len(samples)}] order={index + 1}/{len(samples)} "
                      f"trial={rank}/{len(plan.workflows)} worker={group} sample={sample.sample_id} "
                      f"workflow={workflow} status={row['status']} judge={execution.judge_state(row)}", flush=True)
    for _ in parallel_samples(samples, groups, process):
        pass
    for folder in (history / f"plans/{split}", history / "analysis"):
        for artifact in folder.glob("*.json"):
            atomic_json(artifact, portable(read_json(artifact), root, artifact.parent))
    return sorted(rows.values(), key=lambda r: (r["order_index"], r["trial_rank"]))


def train(*, settings_path="configs/training/warmup.yaml", config_dir="configs", dataset_root=None,
          service_groups=None, single_pass=False, dry_run=False, judge_only=False, collect_dev=True, part=None, generator=None, collection_plan=None):
    settings = _settings(settings_path)
    settings["dev"]["enabled"] = False
    root = cache.training_root(settings, dataset_root)
    splits, data = dataset.load_dataset(root)
    base = load_project_config(project_path(config_dir), generator=generator or settings.get("generator"))
    base.default["routing"].setdefault("experience", {})["snapshot"] = None
    judge_settings = learning_settings(base, settings["judge"])
    prototype = HarnessJudge(None, judge_settings)
    training_id, identity = cache.identities(data, base, settings, prototype, single_pass)
    if part:
        training_id = digest([training_id, "two_parts"])[:20]
    settings.update(resolved_judge=judge_settings, execution_fingerprint=identity["execution_fingerprint"])
    dense = dataset.dense_samples(splits["train"], settings["collection"]["dense_per_category"], settings["seed"])
    model_id = base.default["generator"]["name"]
    history = model_folder(root, "history", model_id) / training_id
    memory = model_folder(root, "memory", model_id) / training_id
    from harnessedit.common.identity import execution_configuration
    plan_config = execution_configuration(base, single_pass)
    for key in ("generators", "generator_implementation"):
        plan_config.pop(key, None)
    plan_config["default"].pop("generator", None)
    plan_id = digest({"data": data, "method": plan_config, "policy": WARMUP_POLICY,
                      "seed": settings["seed"], "collection": settings["collection"]})[:24]
    collection_plan = collection_plan or settings.get("collection_plan")
    settings["collection_plan_root"] = str(project_path(collection_plan) if collection_plan else root / "collection_plans" / plan_id)
    plan_reference = os.path.relpath(settings["collection_plan_root"], root)
    if collection_plan:
        identity["reuse_fingerprint"] = digest([identity["reuse_fingerprint"], plan_reference])
        training_id = digest([training_id, plan_reference])[:20]
        history = model_folder(root, "history", model_id) / training_id
        memory = model_folder(root, "memory", model_id) / training_id
    previous = read_json(history / "manifest.json") if (history / "manifest.json").is_file() else {}
    splits = {s: order_samples(a, settings["seed"], saved_ids=previous.get("order", {}).get(s))
              for s, a in splits.items()}
    summary = {"training_id": training_id, "dataset_root": str(root), "history": str(history),
               "snapshot": None, "dataset": data,
               "order_seed": settings["seed"], "order_preview": {s: [v.sample_id for v in a[:8]] for s, a in splits.items()},
               "dense_tasks": len(dense), "train_trial_ceiling": len(dense) * len(WORKFLOW_IDS) + (len(splits["train"]) - len(dense)) * 3,
               "dev_trial_ceiling": len(splits["dev"]) * len(dev.METHODS) if settings["dev"]["enabled"] else 0}
    manifest = {**identity, "training_id": training_id, "collection_plan_id": plan_id, "collection_plan": plan_reference, "judge_identity": prototype.identity,
                "dense_ids": sorted(dense), "order": {s: [v.sample_id for v in a] for s, a in splits.items()}}
    if part:
        folder, samples, child, subset = partition.prepare(history, manifest, splits["train"],
            part=part, seed=settings["seed"], dense=dense, dry_run=dry_run)
        summary.update(subset, snapshot=None, dev_trial_ceiling=0,
            order_preview={"train": [s.sample_id for s in samples[:8]]},
            train_trial_ceiling=subset["dense_tasks"] * len(WORKFLOW_IDS) + (len(samples) - subset["dense_tasks"]) * 3)
        if dry_run:
            return {**summary, "status": "dry_run", "model_calls": 0}
        with file_lease(folder / ".collection.lock", label=f"Warm-up {part}"):
            (folder / "collection.json").unlink(missing_ok=True)
            groups = resolve_groups(service_groups or settings["experiment"]["service_groups"])
            execution.check_services(base, groups, judge_model=judge_settings["model"])
            indices = {s.sample_id: i for i, s in enumerate(splits["train"])}
            print(f"[warmup/{part}] tasks={len(samples)}/{len(splits['train'])} history={history}", flush=True)
            rows = _collect(root=root, history=folder, samples=samples, split="train", dense=dense,
                settings=settings, base=base, groups=groups, memory=folder / "collection_memory",
                context_id=prototype.context_id, seed=settings["seed"], single_pass=single_pass,
                judge_only=judge_only, sample_indices=indices)
            status = partition.finish(folder, child, rows)
        return {**summary, "status": "collected", "collection": status,
                "next": "combine both parts under this history, then run scripts/run_warmup.sh --stage distill --source-history HISTORY"}
    if dry_run:
        return {**summary, "status": "dry_run", "model_calls": 0}
    with file_lease(model_folder(root, "history", model_id) / ".training.lock", label="independent Harness training"):
        if (history / "manifest.json").is_file():
            if read_json(history / "manifest.json") != manifest:
                raise ValueError("training identity changed; keep existing history intact")
            status = cache.inspect_history(root, history, splits, prototype.context_id, settings, memory)
            if status["usable"]:
                if settings["dev"]["enabled"]:
                    report_dev(history, splits["dev"])
                cache.publish(root, history, memory, manifest, status)
                return {**summary, "status": "reused", "readiness": status, "model_calls": 0}
            if not settings["experiment"]["resume"]:
                raise ValueError("training resume is disabled")
        cache.reuse_generations(root, history, identity)
        atomic_json(history / "manifest.json", manifest)
        groups = resolve_groups(service_groups or settings["experiment"]["service_groups"])
        execution.check_services(base, groups, judge_model=judge_settings["model"])
        train_rows = _collect(root=root, history=history, samples=splits["train"], split="train", dense=dense,
            settings=settings, base=base, groups=groups, memory=history / "collection_memory",
            context_id=prototype.context_id, seed=settings["seed"], single_pass=single_pass, judge_only=judge_only)
        records = cache.records_from_history(root, history, splits["train"], prototype.context_id)
        atomic_text(history / "trajectories.jsonl", serialize_records(records))
        dev_rows = []
        atomic_text(history / "sample_results.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows + dev_rows))
        status = cache.inspect_history(root, history, splits, prototype.context_id, settings, memory)
        cache.publish(root, history, memory, manifest, status)
        if not status["usable"]:
            raise ValueError(f"Training is not usable; inspect {history / 'readiness.json'}. Previous active snapshot is preserved.")
        return {**summary, "status": "completed" if status["complete"] else "usable_with_errors", "readiness": status}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--settings", default="configs/training/warmup.yaml")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--generator", help="Generator ID in generators.yaml")
    parser.add_argument("--collection-plan", help="shared frozen Train plan directory, copied unchanged between machines")
    parser.add_argument("--dataset-root")
    parser.add_argument("--service-groups")
    parser.add_argument("--single-pass", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="validate local data and preview budgets; no services or output writes")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--distill-only", action="store_true", help="summarize existing Train observations; no generation or Judge")
    modes.add_argument("--dev-only", action="store_true", help="explicitly evaluate rule/Cold/Warm policies on frozen Dev")
    modes.add_argument("--collect", action="store_true", help="explicitly collect new Train/Dev trials with the rule baseline")
    modes.add_argument("--judge-only", action="store_true", help="score existing images; never generate missing outputs")
    parser.add_argument("--source-history", help="existing Train history to distill without rerunning Warm-up")
    parser.add_argument("--part", choices=partition.PARTS, help="collect a balanced half of Train on this machine")
    parser.add_argument("--workflow", choices=tuple(WORKFLOW_IDS), help="collect only this workflow as a Train supplement")
    parser.add_argument("--sample-id", action="append", default=[], help="Train sample ID for targeted collection; repeatable")
    parser.add_argument("--limit", type=int, default=16, help="maximum interleaved Train tasks for targeted collection")
    parser.add_argument("--reuse-knowledge", help="package existing principles with Train cases without model calls")
    parser.add_argument("--reuse-extract", help="reuse a completed Extract directory and run parallel Merge only")
    parser.add_argument("--resume-distill", help="reuse validated calls from a partial distillation directory, including across code fixes")
    args = parser.parse_args(argv)
    if args.part and not (args.collect or args.judge_only):
        parser.error("--part requires --collect or --judge-only; distillation reads the combined parent history")
    if args.workflow:
        if not (args.collect or args.judge_only) or args.single_pass or args.reuse_extract or args.reuse_knowledge or args.resume_distill:
            parser.error("--workflow requires --collect or --judge-only without --single-pass or distillation reuse flags")
        from harnessedit.training.supplement import collect
        print(json.dumps(collect(workflow=args.workflow, sample_ids=args.sample_id, limit=args.limit,
            settings_path=args.settings, config_dir=args.config_dir, dataset_root=args.dataset_root, generator=args.generator,
            service_groups=args.service_groups, source_history=args.source_history, dry_run=args.dry_run,
            judge_only=args.judge_only, part=args.part), ensure_ascii=False, indent=2))
        return
    if args.sample_id:
        parser.error("--sample-id requires --workflow")
    if (args.source_history or args.reuse_knowledge or args.reuse_extract or args.resume_distill) and (args.collect or args.dev_only or args.judge_only):
        parser.error("--source-history, --reuse-knowledge, --reuse-extract and --resume-distill apply only to distillation")
    if sum(bool(value) for value in (args.reuse_knowledge, args.reuse_extract, args.resume_distill)) > 1:
        parser.error("--reuse-knowledge, --reuse-extract and --resume-distill are mutually exclusive")
    if not (args.collect or args.judge_only):
        from harnessedit.training.distilled import prepare, validate_dev
        function = validate_dev if args.dev_only else prepare
        extra = {"single_pass": args.single_pass} if args.dev_only else {
            "source_history": args.source_history, "reuse_knowledge": args.reuse_knowledge,
            "reuse_extract": args.reuse_extract, "resume_distill": args.resume_distill}
        print(json.dumps(function(settings_path=args.settings, config_dir=args.config_dir,
            dataset_root=args.dataset_root, service_groups=args.service_groups, dry_run=args.dry_run, generator=args.generator,
            **extra), ensure_ascii=False, indent=2))
        return
    print(json.dumps(train(settings_path=args.settings, config_dir=args.config_dir, dataset_root=args.dataset_root, generator=args.generator,
        service_groups=args.service_groups, single_pass=args.single_pass, dry_run=args.dry_run, judge_only=args.judge_only,
        collect_dev=not args.collect, part=args.part, collection_plan=args.collection_plan),
        ensure_ascii=False, indent=2))
