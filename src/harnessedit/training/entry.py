"""Explicit collect/distill/dev lifecycle for the warm-up Bash script."""
import argparse
import json
from pathlib import Path

from harnessedit.common.generators import generator_id, QWEN, FLUX
from harnessedit.common.paths import atomic_json, read_json, digest, warmup_root
from harnessedit.common.run_paths import argument_path
from harnessedit.config import load_mapping, load_project_config
from harnessedit.memory.layout import dataset_source


def parser():
    p = argparse.ArgumentParser(prog="run_warmup.sh", description=__doc__)
    p.add_argument("--stage", choices=("build", "collect", "distill", "dev"), default="build")
    p.add_argument("--generator", type=generator_id, choices=(QWEN, FLUX), metavar="GENERATOR", help="flux or qwen_image2.1")
    p.add_argument("--settings")
    p.add_argument("--config-dir")
    p.add_argument("--dataset-root", help="Frozen input package; never written by this entrypoint")
    p.add_argument("--output-dir", help="Writable warm-up workspace")
    p.add_argument("--resume", type=Path)
    p.add_argument("--source-history")
    p.add_argument("--service-groups")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--part", choices=("part1", "part2"))
    p.add_argument("--workflow", choices=None, help="Targeted collection supplement; --stage collect only")
    p.add_argument("--sample-id", action="append", default=[])
    p.add_argument("--limit", type=int, default=16)
    p.add_argument("--reuse-extract")
    p.add_argument("--resume-distill")
    return p


def run(args):
    settings_path = argument_path(args.settings, "configs/training/warmup.yaml")
    config_dir = argument_path(args.config_dir, "configs")
    config = load_project_config(config_dir, generator=args.generator)
    generator = config.default["generator"]["name"]
    settings = load_mapping(settings_path)
    shared = warmup_root(settings)
    source = argument_path(args.dataset_root, str(shared))
    if not args.dataset_root and (shared / "dataset_source.json").is_file():
        source = dataset_source(shared)
    if args.output_dir and args.resume:
        raise ValueError("choose --output-dir or --resume")
    if args.resume:
        work = args.resume.expanduser().resolve()
        if not (work / "dataset_source.json").is_file() and not (work / "data/manifest.json").is_file():
            raise ValueError("--resume requires an existing warm-up workspace")
    elif args.output_dir:
        work = argument_path(args.output_dir, "")
    else:
        work = shared
    if args.part and args.stage != "collect":
        raise ValueError("partitioned collection requires --stage collect; combine parts before distilling")
    if args.workflow and args.stage != "collect":
        raise ValueError("--workflow requires --stage collect")
    reference = work / "dataset_source.json"
    if reference.is_file():
        stored_generator = generator_id(read_json(reference).get("generator"))
        if stored_generator:
            if args.generator and generator != stored_generator:
                raise ValueError("workspace belongs to a different generator")
            generator = stored_generator
        actual = dataset_source(work)
        if args.dataset_root and actual != source:
            raise ValueError("workspace dataset differs from --dataset-root")
        source = actual
    elif not (work / "data/manifest.json").is_file():
        from harnessedit.training.dataset import load_dataset
        load_dataset(source)
        if not args.dry_run:
            if work.exists() and any(work.iterdir()):
                raise ValueError("workspace is not empty; choose a new --output-dir")
            atomic_json(reference, {"path": str(source), "manifest_sha256": digest((source / "data/manifest.json").read_bytes()),
                                    "schema_version": 2})
    elif work.resolve() != source.resolve():
        if digest((work / "data/manifest.json").read_bytes()) != digest((source / "data/manifest.json").read_bytes()):
            raise ValueError("workspace dataset differs from --dataset-root")
    if source == work and reference.is_file():
        source = dataset_source(work)
    if args.dry_run and not reference.is_file() and source != work:
        # Preview original inputs directly; do not create a workspace for a preview.
        execution_root = source
    else:
        execution_root = work
    kwargs = {"settings_path": str(settings_path), "config_dir": str(config_dir), "generator": generator,
              "dataset_root": str(execution_root), "service_groups": args.service_groups, "dry_run": args.dry_run}
    results = {}
    if args.stage in {"build", "collect"}:
        if args.workflow:
            from harnessedit.training.supplement import collect
            results["collect"] = collect(workflow=args.workflow, sample_ids=args.sample_id, limit=args.limit,
                source_history=str(Path(args.source_history).resolve()) if args.source_history else None,
                part=args.part, **kwargs)
        else:
            from harnessedit.training.runner import train
            results["collect"] = train(collect_dev=False, part=args.part, **kwargs)
    if args.stage in {"build", "distill"}:
        from harnessedit.training.distilled import prepare
        history = args.source_history or results.get("collect", {}).get("history")
        if args.dry_run and args.stage == "build":
            results["distill"] = {"status": "planned_after_collection", "generator_calls": 0}
        else:
            results["distill"] = prepare(source_history=str(Path(history).expanduser().resolve()) if history else None,
                reuse_extract=str(Path(args.reuse_extract).resolve()) if args.reuse_extract else None,
                resume_distill=str(Path(args.resume_distill).resolve()) if args.resume_distill else None, **kwargs)
    if args.stage == "dev":
        from harnessedit.training.distilled import validate_dev
        results["dev"] = validate_dev(**kwargs)
    status = results.get("distill", {}).get("technical_status", "completed")
    return {"status": "dry_run" if args.dry_run else status, "workspace": str(work),
            "dataset_root": str(source), "generator": generator, "stages": results,
            **({"model_calls": 0} if args.dry_run else {})}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Warm-up error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
