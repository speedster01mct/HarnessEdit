"""Run selected README cases or a custom image through the shared runtime."""
import argparse
import json
from pathlib import Path

from harnessedit.common.generators import generator_id, QWEN, FLUX
from harnessedit.common.paths import atomic_json, digest
from harnessedit.common.run_paths import argument_path, default_cases, run_name
from harnessedit.config import load_project_config
from harnessedit.inputs import load_request
from harnessedit.registries import WORKFLOW_NAMES
from harnessedit.runtime.factory import build_runtime


def parser():
    p = argparse.ArgumentParser(prog="run_case.sh", description=__doc__)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument("--case", nargs="+", help="Case numbers or complete case IDs")
    choice.add_argument("--all", action="store_true", help="Run all README cases once")
    choice.add_argument("--image", action="append", help="Ordered custom images; repeat for references")
    p.add_argument("--instruction", "--prompt")
    p.add_argument("--prompt-file", type=Path)
    p.add_argument("--cases-dir")
    p.add_argument("--generator", type=generator_id, choices=(QWEN, FLUX), metavar="GENERATOR", help="flux or qwen_image2.1")
    p.add_argument("--workflow", choices=("auto", *sorted(WORKFLOW_NAMES)))
    p.add_argument("--config-dir")
    p.add_argument("--output-dir")
    p.add_argument("--run-name")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--evaluate", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p


def run(args):
    if args.instruction is not None and args.prompt_file:
        raise ValueError("choose --instruction or --prompt-file")
    config = load_project_config(argument_path(args.config_dir, "configs"), generator=args.generator)
    config.default["routing"].setdefault("experience", {})["snapshot"] = None
    if args.image:
        instruction = args.prompt_file.expanduser().resolve().read_text() if args.prompt_file else args.instruction
        if not instruction:
            raise ValueError("custom images require --instruction or --prompt-file")
        jobs = [{"id": Path(args.image[0]).stem, "images": [str(Path(i).expanduser().resolve()) for i in args.image],
                 "prompt": instruction, "workflow": args.workflow or "auto"}]
    else:
        if args.instruction or args.prompt_file:
            raise ValueError("README cases use their original request; use --image for custom instructions")
        from harnessedit.experiments.qualitative_batch import read_cases
        cases, _, _ = read_cases(argument_path(args.cases_dir, "") if args.cases_dir else default_cases())
        selected = [c for c in cases if args.all or c["number"] in (args.case or []) or c["id"] in (args.case or [])]
        if not selected or (args.case and any(not any(value in {c["number"], c["id"]} for c in cases) for value in args.case)):
            raise ValueError("unknown case; available numbers are " + ", ".join(c["number"] for c in cases))
        jobs = [{"id": c["id"], "images": [str(c["image"])], "prompt": c["prompt"],
                 "workflow": args.workflow or c["workflow"]} for c in selected]
    root = argument_path(args.output_dir, "outputs/cases")
    label = args.run_name or run_name()
    from harnessedit.schemas import validate_task_id
    validate_task_id(label)
    results = []
    for job in jobs:
        task = load_request(job["images"], job["prompt"], job["id"])
        folder = root / job["id"] / job["workflow"] / label
        plan = {**job, "generator": config.default["generator"]["name"], "seed": args.seed,
                "evaluate": args.evaluate, "input_hashes": [i.sha256 for i in task.images]}
        if args.dry_run:
            results.append({"status": "planned", "output_dir": str(folder), **plan})
            continue
        runtime = build_runtime(config, requested_workflow="" if job["workflow"] == "auto" else job["workflow"])
        result = runtime.run(task, output_dir=str(folder.parent), artifact_dir=str(folder), seed=args.seed,
            workflow_name=None if job["workflow"] == "auto" else job["workflow"], evaluate_outcome=args.evaluate)
        atomic_json(folder / "manifest.json", {**plan, "input_identity": digest(plan["input_hashes"])})
        results.append({"status": result.payload["execution"]["status"], "output_dir": str(folder),
                        "workflow": result.payload["workflow"], "final_image": result.payload["images"].get("final")})
    return {"status": "dry_run" if args.dry_run else "completed" if all(r["status"] == "completed" for r in results) else "incomplete",
            "cases": results, **({"model_calls": 0} if args.dry_run else {})}


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = run(args)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] in {"completed", "dry_run"} else 1
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Case error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
