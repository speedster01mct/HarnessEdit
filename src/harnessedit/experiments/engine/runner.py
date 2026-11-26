"""Shared native generation, judgement and batch-feedback lifecycle."""
from __future__ import annotations

import argparse
import json
import os
import sys

from harnessedit.config import load_mapping, load_project_config, with_router
import harnessedit.experiments.engine.execution as execution
from harnessedit.common.identity import method_configuration, execution_configuration
from harnessedit.experiments.engine.online import feedback_policy
from harnessedit.common.concurrency import parallel_samples
from harnessedit.experiments.engine.online import run_batches
from harnessedit.common.paths import atomic_json, atomic_text
from harnessedit.experiments.paths import benchmark_output_root
from harnessedit.common.paths import (
    digest,
    inside,
    output_path,
    project_path,
    project_root,
    read_json,
)
from harnessedit.training.publication import load_training_snapshot
from harnessedit.memory.snapshot import serialize_records
from harnessedit.training.publication import resolve_snapshot
from harnessedit.benchmarks.adapters import adapter, BENCHMARKS
from harnessedit.memory.knowledge import load_snapshot as load_memory_snapshot, write_snapshot
from harnessedit.memory.layout import package_root
from harnessedit.registries import WORKFLOW_NAMES
from harnessedit.serving.pool import file_lease, resolve_groups, service_group_urls
from harnessedit.baselines import METHODS as EXTERNAL_METHODS, configure as with_external_baseline

from harnessedit.experiments.modes import (
    MODES,
    WARM_MODES,
    canonical_mode,
    is_online_mode,
    routing_objective,
    method_label,
)
from harnessedit.common.generators import generator_id


def run_experiment(*, mode, benchmark="risebench", workflow="", config_dir="configs",
                   benchmarks_override=None, experiment_root=None, seeds=None,
                   service_groups=None, single_pass=False, experience_snapshot=None,
                   judge_only=False, warmup_root=None, generator=None, objective=None, memory_source_generator=None,
                   settings_path=None, settings_override=None, expected_sample_ids=None, memory_origin=None, experiment_label=None,
                   router_strategy=None, router_checkpoint=None, router_settings="configs/training/router.yaml",
                   selection_only=False, router_study=False, external_settings="configs/runtime/external_baselines.yaml",
                   study_options=None, validated_data=None, progress=None, run_config=None):
    objective = objective or routing_objective(mode)
    mode = canonical_mode(mode)
    if (mode not in (*MODES, *EXTERNAL_METHODS, "fixed") or
            (mode == "fixed" and not workflow) or (workflow and workflow not in WORKFLOW_NAMES) or
            (workflow and mode not in {"fixed", "cold-frozen", "warm-frozen", "warm-online"})):
        raise ValueError("fixed workflows require a Harness mode and a registered workflow")
    dataset, judge_class, prompt_module, _, _ = adapter(benchmark)
    settings = settings_override or load_mapping(project_path(settings_path) if settings_path else project_root() / "configs/benchmarks" / f"{benchmark}.yaml")
    label_name = {"risebench": "RISEBench", "krisbench": "KRISBench", "imgedit": "ImgEdit-Bench", "geditbench": "GEdit-Bench-EN"}[benchmark]
    import copy
    base = copy.deepcopy(run_config) if run_config is not None else load_project_config(project_path(config_dir), generator=generator)
    if generator is not None and base.default["generator"]["name"] != generator:
        raise ValueError("resolved configuration Generator differs from the job")
    if study_options is not None:
        import copy
        settings = copy.deepcopy(settings)
        study_options.configure(base, settings)
        if study_options.read_only_audit and is_online_mode(mode):
            raise ValueError("audit requires frozen execution")
    if mode in EXTERNAL_METHODS:
        base = with_external_baseline(base, mode, external_settings)
    if router_strategy is not None:
        if router_strategy != "harness" and mode != "cold-frozen":
            raise ValueError("LLM/MLP baselines are frozen selectors; use cold-frozen execution mode")
        base = with_router(base, router_strategy, settings_path=router_settings,
                           checkpoint=router_checkpoint, selection_only=selection_only)
    prior_profile = settings["experiment"].get("prior_profile", base.default["routing"].get("prior_profile", "auto"))
    if prior_profile not in {"auto", *base.default["routing"].get("prior_profiles", {})}:
        raise ValueError("unknown experiment.prior_profile")
    base.default["routing"]["prior_profile"] = prior_profile
    if validated_data is not None:
        if study_options is None:
            raise ValueError("prevalidated data is reserved for frozen study plans")
        cached_samples, data_identity, benchmark_root = validated_data
        samples = list(cached_samples)
    else:
        samples, data_identity, benchmark_root = dataset.load_dataset(settings, benchmarks_override)
    warmup_samples, samples, split = dataset.split_dataset(samples, data_identity, settings)
    if router_strategy == "mlp":
        from harnessedit.router.mlp import load_manifest
        from harnessedit.common.sampling import sample_hashes
        _, router_metadata = load_manifest(router_checkpoint)
        ids, hashes = set(router_metadata["source_task_ids"]), set(router_metadata["source_input_hashes"])
        if any(s.sample_id in ids or sample_hashes(s) & hashes for s in samples):
            raise ValueError("MLP Train/Dev inputs overlap benchmark test inputs")
        source = router_metadata["source_generator"]
        selected_generator = base.default["generator"]["name"]
        if generator_id(source["id"]) == selected_generator and source["model"] != base.generators[selected_generator]["model"]:
            raise ValueError("Local MLP checkpoint belongs to a different Generator model")
    prompts, prompt_digest = prompt_module.load_prompts(inside(benchmark_root, settings["benchmark"].get("prompts", "utils.py")))
    seeds = list([0] if seeds is None else seeds)
    if len(seeds) != 1 or type(seeds[0]) is not int:
        raise ValueError("one integer seed is required")
    if (mode in WARM_MODES and experience_snapshot and not memory_source_generator
            and not (study_options and study_options.memory_kind == "deployment")):
        memory_source_generator = read_json(project_path(experience_snapshot).parent / "manifest.json")["source_generator"]["id"]
    memory_origin = "transfer" if memory_source_generator and memory_source_generator != base.default["generator"]["name"] else "local" if mode in WARM_MODES else None
    label = f"fixed-{workflow}" if mode == "fixed" else method_label(mode, objective, transfer=memory_origin == "transfer")
    label = experiment_label or label
    experiment = output_path(experiment_root or benchmark_output_root(benchmark, generator=base.default["generator"]["name"], settings=settings) / label)
    judge_settings = execution.judge_settings(settings, base, data_identity, split)
    prototype = judge_class(None, prompts, prompt_digest, judge_settings)
    context_id = prototype.context_id
    previous_manifest = read_json(experiment / "manifest.json") if (experiment / "manifest.json").is_file() else {}
    if mode in WARM_MODES:
        source_id = memory_source_generator or base.default["generator"]["name"]
        saved = None
        if previous_manifest.get("experience_snapshot"):
            saved = {"path": previous_manifest["experience_snapshot"],
                     "sha256": previous_manifest["warm_start"]["snapshot_sha256"]}
        if study_options and study_options.memory_kind == "deployment":
            from harnessedit.memory.snapshot import load_deployment_snapshot
            experience_snapshot = project_path(experience_snapshot)
            snapshot_rows, snapshot_identity = load_deployment_snapshot(
                experience_snapshot.parent, generator=base.default["generator"]["name"],
                forbidden_samples=study_options.select(samples) if study_options.read_only_audit else ())
            source_id = base.default["generator"]["name"]
        else:
            experience_snapshot = resolve_snapshot(warmup_root=warmup_root or "../edit_benchmarks/warm_up",
                source_generator=source_id, path=experience_snapshot, saved=saved)
            snapshot_rows, snapshot_identity = load_training_snapshot(experience_snapshot, samples,
                require_principles=base.default['routing'].get('experience', {}).get('use_principles', True))
            origin = snapshot_identity["source_generator"]
            target = base.default["generator"]["name"]
            memory_origin = "local" if source_id == target else "transfer"
            if source_id == target and origin.get("model") != base.generators[target]["model"]:
                raise ValueError("Local snapshot must originate from the selected Generator checkpoint")
            if benchmark in {"imgedit", "geditbench"}:
                dataset.validate_training_overlap(samples, package_root(experience_snapshot))
    else:
        if experience_snapshot:
            raise ValueError("Direct/Cold/fixed experiments cannot load a Train snapshot")
        snapshot_rows, snapshot_identity = [], None
        memory_source_generator = None
    groups = resolve_groups(service_groups or settings["experiment"].get("service_groups", "auto"))
    previous_manifest = read_json(experiment / "manifest.json") if (experiment / "manifest.json").is_file() else {}
    if judge_only and not previous_manifest:
        raise ValueError("judge-only requires an existing experiment manifest")
    selection_settings = settings
    if judge_only:
        saved = previous_manifest.get("test_subset")
        selection_settings = {"test_subset": {"count": saved["count"], "seed": saved["seed"]}} if saved else {}
    if study_options:
        samples = study_options.select(samples)
        subset = {"strategy": "study_manifest", "count": len(samples), "sha256": digest(study_options.sample_ids)}
    else:
        samples, subset = dataset.select_test_subset(samples, selection_settings)
    if expected_sample_ids is not None and [s.sample_id for s in samples] != list(expected_sample_ids):
        raise ValueError("generalization test sample list differs from the frozen common manifest")
    if previous_manifest and previous_manifest.get("test_subset") != subset:
        raise ValueError("benchmark test subset changed; choose a new --experiment-root / --results-root")
    feedback = previous_manifest.get("feedback")
    if is_online_mode(mode) and not judge_only:
        feedback = feedback_policy(groups, feedback, has_history=bool(previous_manifest), batch_size=settings["experiment"].get("feedback_batch_size"))
    probe_limit = settings["experiment"].get("online_probe_trials_per_batch", 1)
    if type(probe_limit) is not int or not 0 <= probe_limit <= 2:
        raise ValueError("online_probe_trials_per_batch must be 0, 1 or 2")
    order = {}
    for seed in seeds:
        ordered = dataset.order_samples(samples, study_options.order_seed if study_options else seed, previous_manifest.get("order", {}).get(str(seed)))
        order[str(seed)] = [sample.sample_id for sample in ordered]
    generator_values = base.generators[base.default["generator"]["name"]]
    method_fingerprint = digest(method_configuration(base))
    from harnessedit.router.latency import LatencyModel
    timing = LatencyModel(base.default["routing"], {
        "generator": generator_values.get("model"), "generator_revision": generator_values.get("revision", "local"),
        "vlm": base.default.get("mllm", {}).get("model"), "method": digest(execution_configuration(base))})
    reference = previous_manifest.get("latency_reference",
        study_options.latency_reference if study_options and study_options.latency_reference is not None
        else {"stages": timing.table()["stages"]})
    base.default["routing"].setdefault("latency", {})["reference"] = reference
    manifest = {"benchmark": benchmark, "generator_id": base.default["generator"]["name"],
                "generator": {key: generator_values.get(key) for key in ("model", "revision", "default_params")},
                "memory_origin": memory_origin, "memory_source_generator": snapshot_identity["source_generator"]["id"] if snapshot_identity else None, "experiment_label": experiment_label or label, "mode": mode, "workflow": workflow, "seeds": seeds,
                "dataset": data_identity, "evaluation_context_id": context_id,
                "judge_identity": prototype.identity, "cost_scope": "primary_method_only_learning_excluded", "order": order,
                "single_pass": single_pass, "config_dir": os.path.relpath(project_path(config_dir), project_root()),
                "benchmarks_root": os.path.relpath(benchmark_root.parent, project_root()),
                "samples": [{"sample_id": s.sample_id, "category": s.evaluation_context["category"],
                             **({"subtask": s.evaluation_context["subtask"]} if benchmark == "risebench" else {})} for s in samples],
                "config_fingerprint": method_fingerprint, "latency_reference": reference,
                "experience_snapshot": os.path.relpath(project_path(experience_snapshot), project_root()) if experience_snapshot else None}
    manifest.update(split=split, sample_split="test",
                    prior_profile=prior_profile, prior_strength=base.default["routing"].get("prior_strength", .01),
                    routing_cost_scale=settings["experiment"].get("routing_cost_scale", 1.0), objective=objective)
    base_lambda = float(base.default["routing"]["utility"].get("latency_weight", 0.))
    manifest["lambda_contract"] = {"base_lambda": base_lambda,
        "routing_cost_scale": manifest["routing_cost_scale"],
        "effective_lambda": base_lambda * manifest["routing_cost_scale"]}
    if study_options:
        manifest["study_options"] = study_options.metadata()
        manifest["cost_timing"] = {"final_judge_included": False, "queue_included": False,
                                   "learning_included": False, "internal_verify_included": True}
    if router_strategy is not None:
        manifest.update(router_strategy=router_strategy,
            router_checkpoint=os.path.relpath(project_path(router_checkpoint), project_root()) if router_checkpoint else None,
            router_settings=os.path.relpath(project_path(router_settings), project_root()),
            selection_only=selection_only, router_study=router_study)
    if mode in EXTERNAL_METHODS:
        values = method_configuration(base)["default"]["external_baseline"]
        manifest["external_baseline"] = values
        manifest["external_settings"] = os.path.relpath(project_path(external_settings), project_root())
    if subset is not None:
        manifest["test_subset"] = subset
    if snapshot_identity is not None:
        manifest["warm_start"] = snapshot_identity
    if feedback is not None:
        manifest["feedback"] = feedback
        manifest["online_probe_trials_per_batch"] = probe_limit
        manifest["learning_cost_included"] = False
    if experiment.is_dir() and not (experiment / "manifest.json").is_file() and any(
        path.name != ".experiment.lock" for path in experiment.iterdir()
    ):
        raise ValueError("output directory is nonempty without an experiment manifest; choose a new directory")
    if (experiment / "manifest.json").is_file() and not settings["experiment"].get("resume", True):
        raise ValueError("resume is disabled; choose a new --experiment-root")
    execution.check_services(base, groups, judge_model=judge_settings["model"])
    if mode in EXTERNAL_METHODS and not judge_only:
        from harnessedit.baselines import check_service
        check_service(base)
    weights = base.default["routing"]["utility"].get("cost_weights", {})
    with file_lease(experiment / ".experiment.lock", label="this benchmark experiment"):
        manifest_path = experiment / "manifest.json"
        if manifest_path.is_file() and read_json(manifest_path) != manifest:
            raise ValueError("experiment fingerprint changed; choose a new --experiment-root")
        atomic_json(manifest_path, manifest)
        if mode == "warm-online":
            for seed in seeds:
                memory = experiment / "memory" / f"seed-{seed}"
                initial = load_memory_snapshot(experience_snapshot)
                for name, content in (("trajectories.jsonl", serialize_records(snapshot_rows)),
                                      ("knowledge.json", json.dumps(initial.knowledge, ensure_ascii=False, indent=2) + "\n")):
                    path = memory / name
                    if path.is_file() and path.read_text() != content:
                        raise ValueError("initial Online experience changed")
                    if not path.is_file():
                        atomic_text(path, content)
                write_snapshot(memory / "snapshot.json", trajectories=memory / "trajectories.jsonl",
                               knowledge=memory / "knowledge.json")
        records = {}
        for path in experiment.glob("runs/seed-*/*/sample.json"):
            row = read_json(path)
            records[(row["seed"], row["sample_id"])] = row
        processed, total = set(), len(samples) * len(seeds)
        progress_stage = f"judge/{label}" if judge_only else label
        label_name += "/" + base.default["generator"]["name"]
        dispatch = "round_queue" if is_online_mode(mode) and not judge_only else "shared_queue"
        if progress:
            progress('resume', rows=list(records.values()))
            progress('stage', message=f'dispatch={dispatch}, workers={len(groups)}, total={total}')
        else:
            print(f"[{label_name}][{progress_stage}] total={total} workers={len(groups)} "
                  f"dispatch={dispatch}", flush=True)
            for group in groups:
                vlm_url, generator_url = service_group_urls(group)
                print(f"[{progress_stage}/worker] worker={group} vlm={vlm_url} generator_pool_entry={generator_url}", flush=True)
        def flush():
            ordered = sorted(records.values(), key=lambda item: (item["seed"], item["order_index"]))
            atomic_text(experiment / "sample_results.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered))
        def save(row):
            records[(row["seed"], row["sample_id"])] = row
            path = inside(experiment, row["result_path"]).with_name("sample.json")
            if row["status"] != "pending" or path.parent.exists():
                atomic_json(path, row)
            processed.add((row["seed"], row["order_index"]))
            if not study_options or len(processed) % study_options.max_in_flight == 0:
                flush()
            if progress:
                progress('sample-done', row=row)
                return
            print(f"[{label_name}][{progress_stage} {len(processed)}/{total}] "
                  f"order={row['order_index'] + 1}/{len(samples)} seed={row['seed']} "
                  f"worker={row.get('service_group')} sample={row['sample_id']} "
                  f"workflow={row.get('selected_workflow') or row.get('executed_workflow') or workflow or (mode if mode in EXTERNAL_METHODS else 'unavailable:' + str(row.get('failure_stage') or 'analysis_or_setup'))} "
                  f"dimension={row.get('category')} status={row['status']} judge={execution.judge_state(row)}", flush=True)
        by_id = {s.sample_id: s for s in samples}
        def process(job, group, _):
            seed, index = job
            if progress:
                progress('sample-start', sample_id=order[str(seed)][index], order=index + 1, worker=group)
            config = execution.configure_run(base, group, experiment / "memory" / f"seed-{seed}", mode, single_pass,
                                     settings["experiment"].get("routing_cost_scale", 1.0), objective=objective)
            config.default["benchmark_seed"] = study_options.generation_seed if study_options else seed
            from harnessedit.experiments.engine.learning import current_snapshot
            memory = experiment / "memory" / f"seed-{seed}"
            selected_snapshot = current_snapshot(memory) if mode == "warm-online" else experience_snapshot
            config.default["routing"].setdefault("experience", {}).update(
                snapshot=str(selected_snapshot) if selected_snapshot else None,
                snapshot_root=str(memory if mode == "warm-online" else selected_snapshot.parent) if selected_snapshot else None)
            judge = judge_class(execution.judge_backend(base, group, judge_settings), prompts, prompt_digest, judge_settings)
            row = execution.evaluate_sample(by_id[order[str(seed)][index]], experiment=experiment, seed=seed, order=index,
                       mode=mode, workflow=workflow, config=config, judge=judge, context_id=context_id,
                       weights=weights, judge_only=judge_only,
                       worker=groups.index(group),
                       analysis_cache=(experiment.parent / "analysis", manifest["config_fingerprint"]))
            row["service_group"] = group
            row["method"] = label
            if feedback:
                row["feedback_round"] = index // feedback["batch_size"] + 1
            return row
        if is_online_mode(mode) and not judge_only:
            for seed in seeds:
                memory_dir = experiment / "memory" / f"seed-{seed}"
                def verify_prefix(jobs):
                    for _, index in jobs:
                        row = records.get((seed, order[str(seed)][index]))
                        if row is None or row.get("phase") not in {"committed", "feedback_skipped"}:
                            raise ValueError("committed Online batch is missing its task history")
                    processed.update(jobs)
                def commit(rows):
                    batch = rows[0]['order_index'] // feedback['batch_size'] + 1
                    if progress:
                        progress('stage', message=f'batch={batch}: preparing Online Probe candidates')
                    from harnessedit.experiments.engine.learning import (
                        commit_batch,
                        probe_candidates,
                        prepare_probe,
                    )
                    final = max(r["order_index"] for r in rows) + 1 == len(samples)
                    from harnessedit.experiments.engine.learning import frozen_candidate
                    frozen_config = execution.configure_run(base, groups[0], memory_dir, "warm-frozen", single_pass,
                        settings["experiment"].get("routing_cost_scale", 1.0), objective=objective)
                    probe_base = project_path(study_options.global_m0) if study_options and study_options.global_m0 else experience_snapshot
                    frozen_config.default["routing"].setdefault("experience", {}).update(
                        snapshot=str(probe_base), snapshot_root=str(probe_base.parent))
                    frozen_runtime = execution.build_runtime(frozen_config, evaluation_context_id=context_id)
                    jobs = [] if final or not probe_limit else probe_candidates(rows, experiment, probe_limit,
                        frozen_choice=lambda row, payload: frozen_candidate(frozen_runtime, by_id[row["sample_id"]], payload))
                    def probe_process(job, worker, _):
                        row, candidate, payload = job
                        config = execution.configure_run(base, worker, memory_dir, mode, single_pass,
                            settings["experiment"].get("routing_cost_scale", 1.0), objective=objective)
                        config.default["benchmark_seed"] = study_options.generation_seed if study_options else seed
                        from harnessedit.experiments.engine.learning import current_snapshot
                        reference = (probe_base if candidate.get("memory_reference") == "frozen_m0"
                                     else current_snapshot(memory_dir))
                        config.default["routing"].setdefault("experience", {}).update(
                            snapshot=str(reference), snapshot_root=str(reference.parent if candidate.get("memory_reference") == "frozen_m0" else memory_dir))
                        sample = by_id[row["sample_id"]]
                        folder = experiment / "probes" / f"seed-{seed}" / sample.sample_id / candidate["plan"]["recipe_id"]
                        runtime, prepared = None, None
                        if not folder.exists():
                            runtime = execution.build_runtime(config, requested_workflow=candidate["workflow"], evaluation_context_id=context_id)
                            prepared = prepare_probe(runtime, sample, candidate, payload)
                        judge = judge_class(execution.judge_backend(base, worker, judge_settings), prompts, prompt_digest, judge_settings)
                        record = execution.evaluate_sample(sample, experiment=experiment, seed=seed,
                            order=row["order_index"], mode="fixed", workflow=candidate["workflow"], config=config,
                            judge=judge, context_id=context_id, weights=weights, runtime=runtime,
                            prepared=prepared, run_directory=folder)
                        if progress:
                            progress('stage', message=f'batch={batch}: Probe sample={sample.sample_id} '
                                f'workflow={candidate["workflow"]} status={record["status"]}')
                        else:
                            print(f"[{label_name}][online-probe] sample={sample.sample_id} workflow={candidate['workflow']} "
                                  f"status={record['status']} judge={execution.judge_state(record)}", flush=True)
                        return record
                    if progress:
                        progress('stage', message=f'batch={batch}: running {len(jobs)} Probe request(s), final_batch={final}')
                    probes = [r for _, r in parallel_samples(jobs, groups, probe_process,
                        max_in_flight=study_options.max_in_flight if study_options else None)] if jobs else []
                    if progress:
                        progress('stage', message=f'batch={batch}: committing cases and distilling principles')
                    checkpoint = commit_batch(rows, experiment=experiment, memory=memory_dir, base=base,
                        group=groups[0], groups=groups, objective=objective, weights=weights,
                        probes=probes, final=final,
                        flush_principles=bool(study_options and study_options.flush_principles))
                    flush()
                    return checkpoint
                run_batches(items=[(seed, index) for index in range(len(samples))], groups=groups, policy=feedback,
                            state_path=memory_dir / "online_state.json", process=process, save=save, commit=commit,
                            # Native benchmarks skip invalid feedback after bounded Judge retries.
                            resolved=lambda row: row["status"] in {"completed", "failed", "budget_exhausted", "unavailable"},
                            verify_prefix=verify_prefix, verify_wave=lambda jobs: None, stage=progress_stage,
                            max_in_flight=study_options.max_in_flight if study_options else None, progress=progress)
        else:
            for _, row in parallel_samples([(seed, index) for seed in seeds for index in range(len(samples))], groups, process,
                    max_in_flight=study_options.max_in_flight if study_options else None):
                save(row)
        flush()
    result = {"experiment": str(experiment), "records": len(records),
              "valid_samples": sum(row["status"] == "completed" and bool(row.get("judge_valid")) for row in records.values()),
              "judge_invalid": sum(row["status"] == "completed" and not row.get("judge_valid") for row in records.values()),
              "generation_pending": sum(row["status"] == "pending" for row in records.values()),
              "generation_failed": sum(row["status"] not in {"completed", "pending"} for row in records.values())}
    result["status"] = ("completed_with_errors" if any(result[key] for key in
                        ("judge_invalid", "generation_pending", "generation_failed")) else "completed")
    return result


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "suite":
        from harnessedit.experiments.recipes import main as suite_main
        return suite_main(argv[1:])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "validate", "judge", "report", "visualize"))
    parser.add_argument("--benchmark", default="risebench", choices=BENCHMARKS)
    parser.add_argument("--mode", choices=(*MODES, *EXTERNAL_METHODS, "warm-online-full", "warm-online-quality", "fixed"), default="direct")
    parser.add_argument("--external-settings", default="configs/runtime/external_baselines.yaml")
    parser.add_argument("--objective", choices=("full", "quality"))
    parser.add_argument("--workflow", default="", choices=sorted(WORKFLOW_NAMES))
    parser.add_argument("--benchmarks-root")
    parser.add_argument("--experiment-root")
    parser.add_argument("--experiment")
    parser.add_argument("--results-root")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--generator")
    parser.add_argument("--router-strategy", choices=("harness", "llm", "mlp"))
    parser.add_argument("--router-checkpoint")
    parser.add_argument("--router-settings", default="configs/training/router.yaml")
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--service-groups", default="auto")
    parser.add_argument("--single-pass", action="store_true")
    parser.add_argument("--experience-snapshot")
    parser.add_argument("--memory-source-generator")
    args = parser.parse_args(argv)
    dataset, _, _, report, visualize = adapter(args.benchmark)
    if args.command == "validate":
        settings = load_mapping(project_root() / "configs/benchmarks" / f"{args.benchmark}.yaml")
        samples, identity, _ = dataset.load_dataset(settings, args.benchmarks_root)
        _, samples, split = dataset.split_dataset(samples, identity, settings)
        samples, subset = dataset.select_test_subset(samples, settings)
        result = {"benchmark": args.benchmark, "dataset": identity, "split": {**split, "warmup_count": 0, "test_count": len(samples)}, "test_subset": subset, "samples": len(samples)}
        if args.experience_snapshot:
            _, result["memory"] = load_training_snapshot(project_path(args.experience_snapshot), samples)
    elif args.command in {"report", "visualize"}:
        root = output_path(args.results_root) if args.results_root else benchmark_output_root(args.benchmark, generator=args.generator)
        result = report.aggregate(root)
        if args.command == "visualize":
            result.update(visualize.plot(root))
    elif args.command == "judge":
        if not args.experiment:
            parser.error("judge requires --experiment")
        root = output_path(args.experiment)
        manifest = read_json(root / "manifest.json")
        result = run_experiment(mode=manifest["mode"], objective=manifest["objective"],
            workflow=manifest["workflow"], benchmark=manifest["benchmark"],
            config_dir=manifest["config_dir"], benchmarks_override=manifest["benchmarks_root"],
            experiment_root=root, seeds=manifest["seeds"], service_groups=args.service_groups,
            single_pass=manifest["single_pass"], experience_snapshot=manifest["experience_snapshot"],
            memory_source_generator=manifest.get("memory_source_generator"),
            experiment_label=manifest.get("experiment_label"), judge_only=True,
            generator=manifest["generator_id"], router_strategy=manifest.get("router_strategy"),
            router_checkpoint=manifest.get("router_checkpoint"), router_settings=manifest.get("router_settings", args.router_settings),
            selection_only=manifest.get("selection_only", False), router_study=manifest.get("router_study", False),
            external_settings=manifest.get("external_settings", args.external_settings))
    else:
        result = run_experiment(mode=args.mode, objective=args.objective, workflow=args.workflow,
            benchmark=args.benchmark, config_dir=args.config_dir, benchmarks_override=args.benchmarks_root,
            experiment_root=args.experiment_root, seeds=[args.seed], service_groups=args.service_groups,
            single_pass=args.single_pass, experience_snapshot=args.experience_snapshot,
            memory_source_generator=args.memory_source_generator, generator=args.generator,
            router_strategy=args.router_strategy, router_checkpoint=args.router_checkpoint,
            router_settings=args.router_settings, selection_only=args.selection_only, external_settings=args.external_settings)
    print(json.dumps(result, ensure_ascii=False, indent=2))
