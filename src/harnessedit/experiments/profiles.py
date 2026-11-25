"""Run isolated experiment recipes using the common native execution engine."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from harnessedit.common.identity import method_configuration
from harnessedit.common.code_identity import package_identity
from harnessedit.common.paths import atomic_json, digest, inside, output_path, project_path, read_json
from harnessedit.config import load_mapping, load_project_config
from harnessedit.experiments import recipes
from harnessedit.serving.pool import file_lease

PROFILES = {"main", "ablations/router", "ablations/memory", "ablations/objective",
            "ablations/online", "extensions/transfer"}


def distinct(values, label):
    if not values or len(values) != len(set(values)):
        raise ValueError(f"{label} must be nonempty and distinct")
    return values


def redact(value):
    if isinstance(value, dict):
        return {k: ("<redacted>" if k in {"api_key", "access_token", "password"} and v else redact(v))
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact(v) for v in value]
    return str(value) if isinstance(value, Path) else value


def recorded_jobs(folder, study, generator, benchmarks, methods):
    """Verify saved primary outputs before declaring report-only complete."""
    plan = read_json(folder / "studies" / study / "plan.json")
    jobs = []
    for benchmark in benchmarks:
        for method in methods:
            job = dict(plan["jobs"].get(f"{benchmark}/{generator}/{method}",
                       {"benchmark": benchmark, "generator": generator, "method": method, "status": "missing"}))
            if job.get("status") == "completed":
                try:
                    experiment = project_path(job["experiment"])
                    manifest = read_json(experiment / "manifest.json")
                    rows = [json.loads(line) for line in (experiment / "sample_results.jsonl").read_text().splitlines() if line.strip()]
                    expected = {(seed, sample["sample_id"]) for seed in manifest["seeds"] for sample in manifest["samples"]}
                    actual = {(row["seed"], row["sample_id"]) for row in rows}
                    if not expected or actual != expected or len(rows) != len(expected):
                        raise ValueError("missing or duplicate primary outputs")
                    for row in rows:
                        path = inside(experiment, row["result_path"])
                        if row["status"] != "completed" or not row.get("judge_valid") or not path.is_file() or not path.with_name("judge.json").is_file():
                            raise ValueError("missing or incomplete saved result")
                except (OSError, ValueError, KeyError) as exc:
                    job.update(status="incomplete", error=str(exc))
            jobs.append(job)
    return jobs


def run(profile, *, settings_path=None, config_dir="configs", generators=None,
        benchmarks=None, methods=None, seeds=None, memory_variants=None, results_root=None,
        dry_run=False, report_only=False, **overrides):
    if profile not in PROFILES:
        raise ValueError(f"unknown experiment profile: {profile}")
    settings_path = settings_path or f"configs/experiments/{profile}.yaml"
    settings = load_mapping(project_path(settings_path))
    if settings.get("schema_version") != 1:
        raise ValueError("experiment recipes require schema_version: 1")
    expected = "main" if profile == "main" else "ablation" if profile.startswith("ablations/") else "extension"
    if settings.get("category") != expected:
        raise ValueError("recipe category differs from the entrypoint")
    wanted_study = "main" if profile == "main" else "router" if profile == "ablations/router" else "transfer" if profile == "extensions/transfer" else "framework"
    if settings.get("study") != wanted_study:
        raise ValueError("recipe study differs from the entrypoint")
    generators = distinct(list(generators or settings["generators"]), "generators")
    benchmarks = distinct(list(benchmarks or settings["benchmarks"]), "benchmarks")
    methods = distinct(list(methods or settings["methods"]), "methods")
    if set(methods) - set(settings["methods"]):
        raise ValueError("methods must be selected from the recipe")
    seeds = distinct(list(seeds if seeds is not None else settings.get("seeds", [settings["seed"]])), "seeds")
    if any(type(seed) is not int for seed in seeds):
        raise ValueError("seeds must be integers")
    if memory_variants is not None and profile != "ablations/memory":
        raise ValueError("memory variants require the memory ablation entrypoint")
    variants = distinct(list(memory_variants or settings.get("memory_variants", ["default"])), "memory variants")
    if profile == "ablations/memory":
        if settings.get("memory_ablation_scope") != "retrieval":
            raise ValueError("memory ablation must explicitly declare retrieval scope")
        from harnessedit.experiments.ablations import MEMORY_VARIANTS
        if set(variants) - set(MEMORY_VARIANTS):
            raise ValueError("unknown memory variant")
    elif variants != ["default"]:
        raise ValueError("memory_variants belong only to the memory ablation recipe")
    # report-only uses the saved run definition; it never rebinds M0 or code.
    root = output_path(results_root) if results_root else None
    if report_only and root is not None:
        saved = read_json(root / "manifest.json")
        if saved.get("profile") != profile:
            raise ValueError("saved run profile differs from the entrypoint")
        settings, generators, benchmarks, methods, seeds, variants = (
            saved[k] for k in ("recipe", "generators", "benchmarks", "methods", "seeds", "variants"))
        overrides = saved["overrides"]
        config_dir = saved["config_dir"]
        definition = saved
        configs = None
    else:
        configs = {g: load_project_config(project_path(config_dir), generator=g) for g in generators}
        definition = {"schema_version": 1, "project": "harnessedit", "profile": profile,
            "recipe": settings, "generators": generators, "benchmarks": benchmarks,
            "methods": methods, "seeds": seeds, "variants": variants,
            "config_dir": str(project_path(config_dir)), "overrides": overrides,
            "runtime_identity": {g: digest(method_configuration(cfg)) for g, cfg in configs.items()},
            "implementation": package_identity(),
            "benchmark_settings": {b: load_mapping(project_path(f"configs/benchmarks/{b}.yaml")) for b in benchmarks},
            "external_settings": digest(load_mapping(project_path(overrides.get("external_settings") or "configs/runtime/external_baselines.yaml"))),
            "router_settings": digest(load_mapping(project_path(overrides.get("router_settings") or "configs/training/router.yaml")))}
        root = root or output_path(settings["output_root"]) / digest(definition)[:16]
    all_results = []

    def execute():
        for variant in variants:
            for seed in seeds:
                folder = root / variant / f"seed-{seed}"
                for generator in generators:
                    result = recipes.run(generator=generator, benchmarks=benchmarks,
                        study=settings["study"], settings_path=settings_path, settings_override=settings,
                        config_dir=config_dir, results_root=folder, methods=methods, seed=seed,
                        memory_variant=variant if profile == "ablations/memory" else None,
                        dry_run=dry_run, report_only=report_only, **overrides)
                    if report_only:
                        result["jobs"] = recorded_jobs(folder, settings["study"], generator, benchmarks, methods)
                    all_results.append({"variant": variant, "seed": seed, **result})
        missing = any(j.get("status") == "missing_memory" for result in all_results for j in result.get("jobs", []))
        acceptable = {"completed", "planned"} if dry_run else {"completed"}
        unfinished = any(j.get("status") not in acceptable
                         for result in all_results for j in result.get("jobs", []))
        state = "missing_prerequisites" if missing else "incomplete" if unfinished else "dry_run" if dry_run else "completed"
        return {"profile": profile, "root": str(root), "status": state, "runs": all_results,
                **({"paper_contract": settings["paper_contract"]} if "paper_contract" in settings else {}),
                **({"model_calls": 0} if dry_run or report_only else {})}

    if dry_run:
        return execute()
    with file_lease(root / ".run.lock", label="experiment recipe"):
        if not report_only:
            path = root / "manifest.json"
            if path.exists() and read_json(path) != definition:
                raise ValueError("run definition changed; choose a new --results-root")
            atomic_json(path, definition)
            atomic_json(root / "resolved_config.json", {"recipe": settings,
                "runtime": {g: redact(asdict(c)) for g, c in configs.items()}})
            atomic_json(root / "state.json", {"status": "running"})
        try:
            result = execute()
            if profile == "ablations/online":
                from harnessedit.reporting.curves import generate
                result["curves"] = generate(root, window=settings["curve"]["window"], stride=settings["curve"]["stride"])
                if result["curves"]["incomplete_sources"] or not result["curves"]["sources"]:
                    result["status"] = "incomplete"
            if not report_only:
                atomic_json(root / "state.json", {"status": result["status"]})
            elif read_json(root / "state.json").get("status") != "completed":
                result["status"] = "incomplete"
            return result
        except BaseException as exc:
            if not report_only:
                atomic_json(root / "state.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                                 "error": str(exc)})
            raise


def main(profile, argv=None):
    parser = argparse.ArgumentParser(prog=f"harnessedit experiment {profile.replace('/', ' ')}", description=__doc__)
    parser.add_argument("--settings")
    parser.add_argument("--config-dir", default="configs")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--generator")
    choice.add_argument("--generators", nargs="+")
    parser.add_argument("--benchmarks", nargs="+")
    parser.add_argument("--methods", help="Comma-separated subset of the recipe methods")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--memory-variants", nargs="+")
    parser.add_argument("--results-root")
    parser.add_argument("--benchmarks-root")
    parser.add_argument("--service-groups")
    parser.add_argument("--router-checkpoint")
    parser.add_argument("--router-settings")
    parser.add_argument("--source-generator")
    parser.add_argument("--source-snapshot")
    parser.add_argument("--local-snapshot")
    parser.add_argument("--external-settings")
    parser.add_argument("--objective", choices=("full", "quality"))
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument("--single-pass", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--report-only", action="store_true")
    args = vars(parser.parse_args(argv))
    args["settings_path"] = args.pop("settings")
    generator = args.pop("generator")
    args["generators"] = [generator] if generator else args["generators"]
    args["benchmarks_override"] = args.pop("benchmarks_root")
    args["methods"] = args["methods"].split(",") if args["methods"] else None
    args = {k: v for k, v in args.items() if v is not None}
    result = run(profile, **args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] in {"completed", "dry_run"} else 1
