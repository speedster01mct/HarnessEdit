"""Bash-first benchmark matrix: one shared executor for framework and baselines."""
from __future__ import annotations
import argparse
from contextlib import nullcontext
import copy
import json
import os
import sys
from pathlib import Path

from harnessedit.baselines import NATIVE_METHODS
from harnessedit.common.generators import generator_id, QWEN, FLUX
from harnessedit.common.paths import atomic_json, project_path, read_json
from harnessedit.common.run_paths import argument_path, published_asset, run_name
from harnessedit.common.code_identity import package_identity
from harnessedit.config import load_mapping, load_project_config
from harnessedit.experiments import recipes
from harnessedit.registries import WORKFLOW_NAMES
from harnessedit.serving.pool import file_lease

BENCHMARKS = ("risebench", "krisbench", "imgedit", "geditbench")
MODES = ("direct", "cold-frozen", "llm-router", "warm-frozen", "mlp-router",
         "warm-online-quality", "warm-online-full")
BASELINES = {"editthinker": "editthinker", "qwenpei2i": "qwen-edit-pe",
             "hunyuanpe": "hunyuan-promptenhancer-edit", "boogu": "boogu-edit-prompt"}


def parser(*, baselines=False):
    p = argparse.ArgumentParser(prog="run_baselines.sh" if baselines else "run_benchmarks.sh",
        description="Run Direct with selected external baselines." if baselines else "Run selected Harness benchmark settings.")
    p.add_argument("--baseline-suite", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--benchmark", "--benchmarks", nargs="+", choices=BENCHMARKS)
    p.add_argument("--mode", nargs="+", choices=MODES, help=argparse.SUPPRESS if baselines else "Settings to run; default: all seven")
    p.add_argument("--method", nargs="+", choices=BASELINES, help="Baselines to run; Direct is always included" if baselines else argparse.SUPPRESS)
    p.add_argument("--generator", nargs="+", type=generator_id, choices=(QWEN, FLUX), metavar="GENERATOR",
                   help="flux or qwen_image2.1; select one or both")
    p.add_argument("--workflow", default="auto", choices=("auto", *sorted(WORKFLOW_NAMES)),
                   help=argparse.SUPPRESS if baselines else "Fixed Harness workflow control; default: auto")
    p.add_argument("--config-dir")
    p.add_argument("--settings")
    p.add_argument("--benchmarks-root")
    p.add_argument("--memory", help=argparse.SUPPRESS if baselines else "M0 snapshot; only for a single selected generator")
    p.add_argument("--router-checkpoint", help=argparse.SUPPRESS if baselines else "MLP checkpoint; only for a single selected generator")
    p.add_argument("--router-settings", help=argparse.SUPPRESS if baselines else "MLP training/inference settings")
    p.add_argument("--external-settings", help="Dedicated baseline models and endpoints" if baselines else argparse.SUPPRESS)
    p.add_argument("--seed", type=int)
    p.add_argument("--service-groups")
    p.add_argument("--services", choices=("existing", "auto"))
    p.add_argument("--service-preset")
    p.add_argument("--output-dir", "--results-root")
    p.add_argument("--run-name")
    p.add_argument("--resume", type=Path, help="Resume the exact saved matrix")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--report-only", action="store_true")
    return p


def distinct(values):
    return list(dict.fromkeys(values))


def definition(args):
    if args.baseline_suite and (args.mode or args.workflow != "auto"):
        raise ValueError("run_baselines.sh uses --method; --mode/--workflow belong to run_benchmarks.sh")
    if not args.baseline_suite and args.method:
        raise ValueError("--method belongs to run_baselines.sh")
    cfg = argument_path(args.config_dir, "configs")
    base = load_project_config(cfg)
    generators = distinct(args.generator or [base.default["generator"]["name"]])
    if set(generators) - {QWEN, FLUX}:
        raise ValueError("Bash benchmark entrypoints support flux and qwen_image2.1")
    if len(generators) > 1 and (args.memory or args.router_checkpoint):
        raise ValueError("Use per-generator memory/checkpoint settings for multiple generators")
    settings = argument_path(args.settings, "configs/experiments/benchmarks.yaml")
    options = load_mapping(settings)
    options.setdefault("memory", {})["snapshots"] = {generator_id(k): v for k, v in options.get("memory", {}).get("snapshots", {}).items()}
    options["router_checkpoints"] = {generator_id(k): v for k, v in options.get("router_checkpoints", {}).items()}
    methods = (["direct", *[BASELINES[n] for n in distinct(args.method or list(BASELINES))]]
               if args.baseline_suite else distinct(args.mode or list(MODES)))
    snapshots, checkpoints = {}, {}
    for generator in generators:
        configured = options.get("memory", {}).get("snapshots", {}).get(generator)
        snapshot = (argument_path(args.memory, "") if args.memory else
                    project_path(configured) if configured else published_asset(generator)) if any(
                        m.startswith("warm-") for m in methods) else None
        configured = options.get("router_checkpoints", {}).get(generator)
        checkpoint = (argument_path(args.router_checkpoint, "") if args.router_checkpoint else
                      project_path(configured) if configured else published_asset(generator, "router")) if "mlp-router" in methods else None
        snapshots[generator] = str(snapshot) if snapshot else None
        checkpoints[generator] = str(checkpoint) if checkpoint else None
    services = args.services or ("auto" if args.baseline_suite or len(generators) > 1 else "existing")
    preset = argument_path(args.service_preset, "configs/serving/baselines.yaml" if args.baseline_suite else "configs/serving/default.yaml")
    return {"kind": "baselines" if args.baseline_suite else "benchmarks", "generators": generators,
        "benchmarks": distinct(args.benchmark or list(BENCHMARKS)), "methods": methods, "workflow": args.workflow,
        "seed": args.seed if args.seed is not None else options.get("seed", 0), "config_dir": str(cfg),
        "settings": str(settings), "benchmarks_root": str(argument_path(args.benchmarks_root,
            os.environ.get("EDITROUTER_BENCHMARKS_ROOT") or options.get("benchmarks_root", "../edit_benchmarks"))),
        "router_settings": str(argument_path(args.router_settings, "configs/training/router.yaml")),
        "external_settings": str(argument_path(args.external_settings, "configs/runtime/external_baselines.yaml")),
        "snapshots": snapshots, "checkpoints": checkpoints, "services": services, "service_preset": str(preset),
        "service_groups": args.service_groups or options.get("service_groups", "auto"),
        "options": options, "implementation": package_identity()}


def _run(config, root, generator, *, methods=None, dry_run=False):
    options = copy.deepcopy(config["options"])
    methods = methods or config["methods"]
    options.update(generators=config["generators"], benchmarks=config["benchmarks"], methods=methods)
    return recipes.run(generator=generator, benchmarks=config["benchmarks"],
        study="external" if config["kind"] == "baselines" else "framework",
        settings_path=config["settings"], settings_override=options, config_dir=config["config_dir"], results_root=root,
        methods=methods, local_snapshot=config["snapshots"][generator],
        router_checkpoint=config["checkpoints"][generator], router_settings=config["router_settings"],
        external_settings=config["external_settings"], benchmarks_override=config["benchmarks_root"],
        service_groups=config["service_groups"], seed=config["seed"], workflow=config["workflow"],
        dry_run=dry_run, readable_paths=True)


def run(args):
    if args.resume:
        if any((args.output_dir, args.run_name, args.benchmark, args.mode, args.method, args.generator,
                args.memory, args.router_checkpoint, args.settings, args.benchmarks_root, args.seed is not None,
                args.workflow != "auto", args.config_dir, args.router_settings, args.external_settings, args.service_preset)):
            raise ValueError("--resume reads saved selections and paths; do not supply new scientific arguments")
        root = args.resume.expanduser().resolve()
        config = read_json(root / "manifest.json")
        if config["kind"] != ("baselines" if args.baseline_suite else "benchmarks"):
            raise ValueError("resume directory belongs to a different entrypoint")
        if not args.report_only and config["implementation"] != package_identity():
            raise ValueError("implementation changed; use a new output directory")
        config = copy.deepcopy(config)
        if args.services:
            config["services"] = args.services
        if args.service_groups:
            config["service_groups"] = args.service_groups
    else:
        if args.report_only:
            raise ValueError("--report-only requires --resume RUN_DIRECTORY")
        config = definition(args)
        if args.output_dir and args.run_name:
            raise ValueError("choose --output-dir or --run-name")
        label = args.run_name or run_name()
        from harnessedit.schemas import validate_task_id
        validate_task_id(label)
        root = argument_path(args.output_dir, f"outputs/{config['kind']}/{label}")
    matrix = [{"generator": g, "benchmark": b, "mode": m,
               "workflow": config["workflow"] if m in {"cold-frozen", "warm-frozen", "warm-online-quality", "warm-online-full"} else "auto"}
              for g in config["generators"] for b in config["benchmarks"] for m in config["methods"]]
    print(json.dumps({"output_dir": str(root), "settings": matrix, "services": config["services"],
                      "memory": config["snapshots"], "mlp": config["checkpoints"]}, ensure_ascii=False, indent=2), flush=True)
    if args.report_only:
        study = "external" if config["kind"] == "baselines" else "framework"
        reports = {g: recipes.report_study(root, study=study, generator=g, benchmarks=config["benchmarks"])
                   for g in config["generators"]}
        return {"status": "reported", "reports": reports, "model_calls": 0}
    previews, errors = [], []
    for generator in config["generators"]:
        missing = []
        if any(m.startswith("warm-") for m in config["methods"]) and not config["snapshots"][generator]:
            missing.append(f"{generator}: no published M0; run bash scripts/run_warmup.sh --generator {generator}, or pass --memory")
        if "mlp-router" in config["methods"] and not config["checkpoints"][generator]:
            missing.append(f"{generator}: no published MLP checkpoint; run bash scripts/train_mlp.sh --generator {generator}, or pass --router-checkpoint")
        if missing:
            errors.extend(missing)
            continue
        try:
            preview = _run(config, root, generator, dry_run=True)
            previews.append(preview)
            errors.extend(j.get("error", "missing memory") for j in preview["jobs"] if j["status"] != "planned")
        except (ValueError, OSError) as exc:
            errors.append(f"{generator}: {exc}")
    if errors or args.dry_run:
        return {"status": "missing_prerequisites" if errors else "dry_run", "jobs": len(matrix),
                "preflight_errors": errors, "previews": previews, "model_calls": 0}
    if not args.resume and root.exists() and any(root.iterdir()):
        raise ValueError("output directory is not empty; use --resume or a new directory")
    results = []
    with file_lease(root / ".run.lock", label="Bash benchmark matrix"):
        if not args.resume:
            atomic_json(root / "manifest.json", config)
        try:
            from harnessedit.serving.studies import running
            for generator in config["generators"]:
                methods = config["methods"]
                groups = [[m] for m in methods if m != "direct"] if config["kind"] == "baselines" and config["services"] == "auto" else [methods]
                for selected in groups:
                    options = {**load_mapping(config["service_preset"]), "mode": "auto", "groups": config["service_groups"],
                               "strict_layout": False, "config_dir": config["config_dir"]}
                    if config["kind"] == "baselines":
                        options.pop("prompt_enhancer", None)
                        options["serve_args"] = []
                        if selected[0] in NATIVE_METHODS:
                            options["serve_args"] = ["--prompt-enhancer", selected[0], "--external-settings", config["external_settings"]]
                            if options.get("pe_gpus"):
                                options["serve_args"] += ["--pe-gpus", ",".join(map(str, options["pe_gpus"]))]
                    context = running(generator, root, options) if config["services"] == "auto" else nullcontext()
                    with context:
                        result = _run(config, root, generator, methods=selected)
                        results.append(result)
                        if any(j["status"] != "completed" for j in result["jobs"]):
                            raise RuntimeError("one or more jobs failed; inspect the saved plan")
            atomic_json(root / "state.json", {"status": "completed"})
        except BaseException as exc:
            atomic_json(root / "state.json", {"status": "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", "error": str(exc)})
            raise
    return {"status": "completed", "output_dir": str(root), "results": results}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser(baselines="--baseline-suite" in argv).parse_args(argv)
    try:
        result = run(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] in {"completed", "dry_run", "reported"} else 1
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Benchmark error: {exc}", flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
