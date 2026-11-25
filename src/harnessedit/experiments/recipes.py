"""Framework, external baseline and memory-transfer benchmark suites."""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import os
from dataclasses import asdict

from harnessedit.config import load_mapping, load_project_config, with_router
from harnessedit.benchmarks.adapters import BENCHMARKS, adapter
from harnessedit.experiments.specs import ExperimentSpec
from harnessedit.common.identity import method_configuration
from harnessedit.experiments.engine.execution import judge_settings
from harnessedit.experiments.modes import canonical_mode, routing_objective, method_label
from harnessedit.common.paths import (
    atomic_json,
    atomic_text,
    digest,
    inside,
    output_path,
    project_path,
    project_root,
    read_json,
)
from harnessedit.training.publication import resolve_snapshot, SnapshotUnavailable
from harnessedit.serving.pool import file_lease
from harnessedit.baselines import METHODS as EXTERNAL_METHODS, configure as with_external_baseline
from harnessedit.common.generators import generator_id


def methods_for(settings, study):
    if "methods" in settings:
        return list(settings["methods"])
    if study == "router":
        return settings["methods"]
    if study == "transfer":
        return list(settings["transfer"]["methods"])
    if study == "external":
        return list(settings["external"]["methods"])
    methods = []
    for mode in settings["framework"]["modes"]:
        if mode == "warm-online":
            methods.extend(method_label(mode, value) for value in settings["framework"]["online_objectives"])
        else:
            methods.append(mode)
    return list(dict.fromkeys([*methods, *settings["external"]["methods"]])) if study == "main" else methods


def _source(method, target, source):
    if method in {"direct", "cold-frozen", "llm-router", "mlp-router", *EXTERNAL_METHODS}:
        return None
    return source if method == "warm-frozen-transfer" else target


def _mode(method):
    return "warm-frozen" if method in {"warm-frozen-local", "warm-frozen-transfer"} else canonical_mode(method)


def _store_plan(path, job_key, value, snapshot_binding=None):
    with file_lease(path.with_suffix(".lock"), label="study plan", blocking=True):
        plan = read_json(path) if path.is_file() else {"jobs": {}, "snapshots": {}}
        if snapshot_binding:
            name, binding = snapshot_binding
            if name in plan["snapshots"] and plan["snapshots"][name] != binding:
                raise ValueError("study Train snapshot changed; use a new --results-root")
            plan["snapshots"][name] = binding
        plan["jobs"][job_key] = value
        atomic_json(path, plan)


def report_study(root, *, study, generator, benchmarks, figures=True):
    plan_path = root / "studies" / study / "plan.json"
    plan = read_json(plan_path)
    reports = {}
    for benchmark in benchmarks:
        sources = {job["method"] + ("--" + job["workflow"] if job.get("workflow", "auto") != "auto" else ""): project_path(job["experiment"]) for job in plan["jobs"].values()
                   if job["benchmark"] == benchmark and job["generator"] == generator
                   and job.get("experiment") and (project_path(job["experiment"]) / "manifest.json").is_file()}
        if not sources:
            continue
        _, _, _, report, visual = adapter(benchmark)
        folder = root / "studies" / study / generator / benchmark
        summary = report.aggregate(folder, experiments=sources)
        if figures:
            summary.update(visual.plot(folder))
        reports[benchmark] = summary
    export_main_table(root, study)
    return reports


def export_main_table(root, study):
    folder = root / "studies" / study
    with file_lease(folder / ".main-table.lock", label="main table", blocking=True):
        rows = {}
        for path in sorted(folder.glob("*/*/report/overall.csv")):
            generator, benchmark = path.parents[2].name, path.parents[1].name
            if benchmark not in BENCHMARKS:
                continue
            with path.open(encoding="utf-8", newline="") as handle:
                for row in csv.DictReader(handle):
                    item = rows.setdefault((generator, row["method"]), {"Generator": generator, "Method": row["method"]})
                    item.update({f"{benchmark}.Quality": row["Score"], f"{benchmark}.RelativeLatency": row["Cost"]})
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=["Generator", "Method",
            *(f"{benchmark}.{metric}" for benchmark in BENCHMARKS for metric in ("Quality", "RelativeLatency"))])
        writer.writeheader()
        writer.writerows(rows[key] for key in sorted(rows))
        atomic_text(folder / "main_table.csv", stream.getvalue())


def run(*, generator=None, benchmarks=None, study="framework", settings_path="configs/experiments/legacy.yaml",
        config_dir="configs", results_root=None, methods=None, source_generator=None,
        source_snapshot=None, local_snapshot=None, service_groups=None, seed=None,
        benchmarks_override=None, single_pass=False, dry_run=False, report_only=False,
        router_checkpoint=None, router_settings="configs/training/router.yaml", objective=None, selection_only=False,
        external_settings=None, memory_variant=None, settings_override=None, workflow="auto", readable_paths=False):
    from harnessedit.experiments.engine.runner import run_experiment
    options = copy.deepcopy(settings_override) if settings_override is not None else load_mapping(project_path(settings_path))
    options["generators"] = [generator_id(v) for v in options["generators"]]
    generator = generator_id(generator) if generator else None
    from harnessedit.registries import WORKFLOW_NAMES
    if workflow != "auto" and workflow not in WORKFLOW_NAMES:
        raise ValueError("unknown fixed workflow: " + workflow)
    if report_only:
        target = generator or options["generators"][0]
        selected = list(benchmarks or options["benchmarks"])
        if target not in options["generators"] or set(selected) - set(BENCHMARKS):
            raise ValueError("report selection differs from the experiment matrix")
        return {"reports": report_study(output_path(results_root or options["output_root"]),
                                         study=study, generator=target, benchmarks=selected)}
    base = load_project_config(project_path(config_dir), generator=generator)
    if memory_variant is not None:
        from harnessedit.experiments.ablations import configure_memory
        base = configure_memory(base, memory_variant)
    target = base.default["generator"]["name"]
    if target not in options["generators"]:
        raise ValueError("Generator is not part of the experiment matrix")
    if study not in {"framework", "transfer", "router", "external", "main"}:
        raise ValueError("unknown experiment study")
    router_options = load_mapping(project_path(router_settings)) if study == "router" else None
    source = generator_id(source_generator or options.get("transfer", {}).get("source_generator", target))
    if source not in base.generators:
        raise ValueError("unknown source Generator")
    if study in {"framework", "main", "external"} and (source_generator or source_snapshot):
        raise ValueError("source Generator/snapshot options require --study transfer; use --local-snapshot for Local")
    if study == "transfer" and (target not in options["transfer"]["target_generators"] or source == target):
        raise ValueError("Transfer requires a configured target different from its source")
    selected = list(benchmarks or options["benchmarks"])
    if not selected or len(set(selected)) != len(selected) or set(selected) - set(BENCHMARKS):
        raise ValueError("select distinct registered benchmarks")
    available = methods_for(options if "methods" in options else (router_options or options), study)
    external_settings = external_settings or options.get("external", {}).get("settings", "configs/runtime/external_baselines.yaml")
    requested = list(methods or available)
    if study in {"external", "main"}:
        available = list(dict.fromkeys(["direct", *available, *EXTERNAL_METHODS]))
    if not requested or len(set(requested)) != len(requested) or set(requested) - set(available):
        raise ValueError(f"select distinct study methods from {available}")
    if study == "external":
        requested = ["direct", *(method for method in requested if method != "direct")]
    router_checkpoint = router_checkpoint or options.get("router_checkpoints", {}).get(target)
    if "mlp-router" in requested and not report_only:
        if not router_checkpoint:
            raise ValueError(f"mlp-router requires --router-checkpoint or router_checkpoints.{target} in {settings_path}; "
                             f"train it with bash scripts/train_mlp.sh --generator {target}")
        # Validate the frozen head before starting the first benchmark stage.
        with_router(base, "mlp", settings_path=router_settings, checkpoint=router_checkpoint,
                    selection_only=selection_only)
    if study != "router" and (selection_only or objective):
        raise ValueError("objective and selection-only options require --study router")
    seed = options["seed"] if seed is None else seed
    if type(seed) is not int:
        raise ValueError("one integer seed is required")
    root = output_path(results_root or options["output_root"])
    plan_path = root / "studies" / study / "plan.json"
    saved_plan = read_json(plan_path) if plan_path.is_file() else {"snapshots": {}}
    bindings, jobs, reports = {}, [], {}
    warmup = router_options["root"] if study == "router" else options["memory"]["warmup_root"]
    for benchmark in selected:
        dataset, judge_class, prompt_module, _, _ = adapter(benchmark)
        settings = load_mapping(project_root() / "configs/benchmarks" / f"{benchmark}.yaml")
        settings["experiment"].update(resume=options.get("resume", True), service_groups=service_groups or options["service_groups"])
        samples, data, data_root = dataset.load_dataset(settings, benchmarks_override)
        _, samples, split = dataset.split_dataset(samples, data, settings)
        samples, subset = dataset.select_test_subset(samples, settings)
        ids = [sample.sample_id for sample in samples]
        selection = {"dataset": data, "subset": subset, "sample_ids": ids}
        selection_path = root / "selections" / f"{benchmark}.json"
        if selection_path.is_file() and read_json(selection_path) != selection:
            raise ValueError("shared benchmark selection changed; use a new --results-root")
        if not dry_run:
            with file_lease(selection_path.with_suffix(".lock"), label="benchmark selection", blocking=True):
                if selection_path.is_file() and read_json(selection_path) != selection:
                    raise ValueError("shared benchmark selection changed")
                atomic_json(selection_path, selection)
        effective = copy.deepcopy(base)
        effective.default["routing"]["prior_profile"] = "auto" if study == "router" else settings["experiment"].get("prior_profile", "auto")
        if study == "router":
            settings["experiment"]["prior_profile"] = "auto"
        prompts, prompt_digest = prompt_module.load_prompts(inside(data_root, settings["benchmark"].get("prompts", "utils.py")))
        judge = judge_class(None, prompts, prompt_digest, judge_settings(settings, effective, data, split))
        for index, method in enumerate(requested, 1):
            fixed = workflow if workflow != "auto" and method in {
                "cold-frozen", "warm-frozen", "warm-online-quality", "warm-online-full"} else ""
            display_control = method + ("--" + fixed if fixed else "")
            origin = ((source_generator or target) if method == "warm-frozen" else None) if study == "router" else _source(method, target, source)
            key = f"{benchmark}/{target}/{display_control}"
            job = {"benchmark": benchmark, "generator": target, "method": method, "workflow": fixed or "auto"}
            path, binding = None, None
            if origin:
                if origin not in bindings:
                    supplied = source_snapshot if origin != target else local_snapshot
                    supplied = supplied or options["memory"].get("snapshots", {}).get(origin)
                    try:
                        path = resolve_snapshot(warmup_root=warmup, source_generator=origin, path=supplied,
                                                saved=saved_plan["snapshots"].get(origin))
                    except SnapshotUnavailable as exc:
                        job.update(status="missing_memory", error=str(exc))
                        jobs.append(job)
                        if not dry_run:
                            _store_plan(plan_path, key, job)
                        print(f"[{benchmark}/{target}] {method} status=missing_memory source={origin}", flush=True)
                        continue
                    binding = {"path": os.path.relpath(path, project_root()), "sha256": digest(path.read_bytes())}
                    bindings[origin] = path, binding
                path, binding = bindings[origin]
            strategy = {"llm-router": "llm", "mlp-router": "mlp"}.get(method, "harness")
            routed_control = study == "router" or strategy != "harness"
            method_config = with_router(effective, strategy, settings_path=router_settings,
                checkpoint=router_checkpoint, selection_only=selection_only) if routed_control else effective
            if method in EXTERNAL_METHODS:
                method_config = with_external_baseline(method_config, method, external_settings)
            if fixed:
                method_config = copy.deepcopy(method_config)
                method_config.default["routing"]["fixed_workflow"] = fixed
            mode = "cold-frozen" if method in {"llm-router", "mlp-router"} else _mode(method)
            chosen_objective = (objective or router_options["objective"]) if study == "router" else routing_objective(method)
            spec = ExperimentSpec(benchmark, target, mode, chosen_objective, origin,
                binding["sha256"] if binding else None, seed, digest(data), tuple(ids),
                digest(method_configuration(method_config, single_pass)), judge.context_id,
                (settings["experiment"].get("feedback_batch_size", "auto"),
                 settings["experiment"].get("online_probe_trials_per_batch", 1),
                 settings["experiment"].get("routing_cost_scale", 1.0)) if mode == "warm-online"
                else (settings["experiment"].get("routing_cost_scale", 1.0),),
                (strategy, digest(method_configuration(method_config)), selection_only) if routed_control else ())
            display = method if routed_control else method_label(mode, chosen_objective, transfer=origin is not None and origin != target)
            if fixed:
                display += "--" + fixed
            experiment = root / target / benchmark / display if readable_paths else root / "runs" / benchmark / target / display / spec.identity
            job.update(spec=asdict(spec), experiment=os.path.relpath(experiment, project_root()), status="planned")
            jobs.append(job)
            if dry_run:
                continue
            _store_plan(plan_path, key, job, (origin, binding) if binding else None)
            print(f"[{benchmark}/{target} stage={index}/{len(requested)}] {method}", flush=True)
            # The same specification has one directory across framework/transfer studies.
            with file_lease(experiment.parent / f".{spec.identity}.suite.lock", label="experiment dispatch", blocking=True):
                result = run_experiment(benchmark=benchmark, mode=mode, objective=chosen_objective,
                    workflow=fixed,
                    generator=target, config_dir=config_dir, settings_override=settings, run_config=method_config,
                    benchmarks_override=benchmarks_override, expected_sample_ids=ids,
                    experiment_root=experiment, seeds=[seed], single_pass=single_pass,
                    service_groups=service_groups or options["service_groups"],
                    experience_snapshot=path, memory_source_generator=origin,
                    **({"experiment_label": display} if fixed else {}),
                    **({"external_settings": external_settings} if method in EXTERNAL_METHODS else {}),
                    **({"router_strategy": strategy, "router_checkpoint": router_checkpoint,
                        "router_settings": router_settings, "selection_only": selection_only,
                        "experiment_label": method, "router_study": study == "router"} if routed_control else {}))
            job.update(status=result["status"], result=result)
            _store_plan(plan_path, key, job)
        if not dry_run:
            reports.update(report_study(root, study=study, generator=target, benchmarks=[benchmark]))
    return {"study": study, "generator": target, "jobs": jobs, "reports": reports,
            **({"model_calls": 0} if dry_run else {}),
            "status": "dry_run" if dry_run else "completed_with_missing_memory" if any(j["status"] == "missing_memory" for j in jobs) else "completed"}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmarks", nargs="*", metavar="BENCHMARK")
    parser.add_argument("--generator")
    parser.add_argument("--study", choices=("framework", "transfer", "router", "external", "main"), default="framework")
    parser.add_argument("--external-settings", help="External baseline parameters and specialist service endpoints")
    parser.add_argument("--router-checkpoint", help="MLP checkpoint directory; overrides configs/experiments/legacy.yaml router_checkpoints")
    parser.add_argument("--router-settings", default="configs/training/router.yaml")
    parser.add_argument("--objective", choices=("full", "quality"))
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument("--settings", default="configs/experiments/legacy.yaml")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--results-root")
    parser.add_argument("--methods", help="Comma-separated display settings; external studies always include Direct first")
    parser.add_argument("--source-generator")
    parser.add_argument("--source-snapshot")
    parser.add_argument("--local-snapshot")
    parser.add_argument("--service-groups")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--benchmarks-root")
    parser.add_argument("--single-pass", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = vars(parser.parse_args(argv))
    args["settings_path"] = args.pop("settings")
    args["benchmarks_override"] = args.pop("benchmarks_root")
    args["methods"] = args["methods"].split(",") if args["methods"] else None
    print(json.dumps(run(**args), ensure_ascii=False, indent=2))
