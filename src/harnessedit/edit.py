from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any
from contextlib import nullcontext


from harnessedit.common.paths import project_root

ROOT = project_root()

from harnessedit.inputs import load_request
from harnessedit.config import load_project_config, with_router
from harnessedit.registries import WORKFLOW_NAMES
from harnessedit.runtime.factory import build_runtime
from harnessedit.runtime.orchestrator import EditRuntime, RunExecutionError
from harnessedit.schemas import TaskRequest
from harnessedit.serving.pool import group_lease, load_pool


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Edit one or more ordered images with automatic or fixed workflow routing"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    edit = commands.add_parser("edit", help="Run the complete image-editing pipeline")
    _config_arg(edit)
    edit.add_argument(
        "--image",
        action="append",
        required=True,
        help="Input image path; repeat in order for multi-image editing",
    )
    edit.add_argument("--instruction", required=True, help="Requested edit in natural language")
    edit.add_argument("--router-strategy", choices=("harness", "llm", "mlp"), default=None)
    edit.add_argument("--router-checkpoint", help="Published MLP checkpoint directory")
    edit.add_argument("--router-settings", default="configs/training/router.yaml")
    edit.add_argument(
        "--workflow",
        choices=sorted(WORKFLOW_NAMES),
        default="",
        help="Optional fixed workflow name; omit for automatic routing",
    )
    edit.add_argument(
        "--task-id",
        default="",
        help="Optional unique artifact-directory label; generated automatically when omitted",
    )
    edit.add_argument("--output-dir", default="", help="Artifact root; defaults to data/runs")
    edit.add_argument("--seed", type=int, default=None, help="Optional reproducibility seed")
    edit.add_argument("--evaluate", action="store_true", help="Score the finished edit with the Outcome Judge")
    edit.add_argument(
        "--preserve-image-bytes",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    edit.add_argument(
        "--defer-outcome-evaluation",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    return parser


def _config_arg(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--config-dir", default="configs", help="Configuration directory")
    parser.add_argument("--generator", help="Generator ID in configs/runtime/generators.yaml")


def _load_request(args: argparse.Namespace) -> TaskRequest:
    try:
        return load_request(args.image, args.instruction, args.task_id,
                            preserve_image_bytes=getattr(args, 'preserve_image_bytes', False))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc


def _build_runtime(args: argparse.Namespace) -> tuple[EditRuntime, Any]:
    config = load_project_config(_project_path(args.config_dir), generator=args.generator)
    if args.router_strategy is not None:
        if args.workflow:
            raise ValueError("choose a fixed --workflow or a --router-strategy")
        config = with_router(config, args.router_strategy, settings_path=args.router_settings,
                             checkpoint=args.router_checkpoint)
    return build_runtime(config, requested_workflow=args.workflow), config


def _edit_command(args: argparse.Namespace) -> dict[str, Any]:
    runtime, config = _build_runtime(args)
    request = _load_request(args)
    paths = dict(config.default.get("paths", {}))
    output_dir = _project_path(args.output_dir or paths.get("logs", "outputs/runtime"))
    configured_seed = int(dict(config.default.get("exploration", {})).get("seed", 0))
    seed = configured_seed if args.seed is None else int(args.seed)
    group = os.environ.get("EDITROUTER_SERVICE_GROUP", "") or (
        "0" if load_pool() else ""
    )
    generator_name = str(dict(config.default.get("generator", {})).get("name") or "")
    endpoints = (
        str(
            dict(
                config.default.get("signature_llm") or config.default.get("mllm") or {}
            ).get("base_url")
            or ""
        ),
        str(dict(config.generators.get(generator_name) or {}).get("base_url") or ""),
    )
    lease = (
        group_lease(int(group), endpoints if all(endpoints) else None)
        if group and os.environ.get("EDITROUTER_GROUP_LEASE_HELD") != group
        else nullcontext()
    )
    with lease:
        result = runtime.run(
            request,
            output_dir=str(output_dir),
            workflow_name=args.workflow or None,
            seed=seed,
            evaluate_outcome=args.evaluate and not args.defer_outcome_evaluation,
        )
    return {**result.payload, "artifact_paths": result.paths}




def _project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _print(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def _edit_summary(payload: dict[str, Any]) -> dict[str, Any]:
    route = dict(payload.get("route") or {})
    return {
        "status": payload.get("execution", {}).get("status"),
        "task_id": payload.get("task", {}).get("task_id"),
        "selected_workflow": route.get("selected_workflow"),
        "executed_workflow": payload.get("workflow"),
        "selected_by": route.get("selected_by"),
        "outcome": payload.get("outcome"),
        "artifact_paths": payload.get("artifact_paths"),
    }


def main(argv=None) -> None:
    args = _parser().parse_args(argv)
    if args.command == "edit":
        try:
            payload = _edit_command(args)
        except RunExecutionError as exc:
            print(f"Edit failed: {exc}", file=sys.stderr)
            raise SystemExit(1) from None
        _print(_edit_summary(payload))
        if payload.get("system_error") is not None or payload.get("execution", {}).get("status") != "completed":
            raise SystemExit(1)
        return
    raise SystemExit(f"unknown command: {args.command}")


if __name__ == "__main__":
    main()
