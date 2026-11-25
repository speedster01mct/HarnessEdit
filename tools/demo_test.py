#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.error
import urllib.request
import uuid
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from harnessedit.artifacts import artifact_contains_image_payload, expand_run_artifact
from harnessedit.backends.image_payloads import image_metadata, normalize_png
from harnessedit.config import load_project_config
from harnessedit.registries import WORKFLOW_IDS
from harnessedit.schemas import ImageItem, TaskRequest
from harnessedit.testing import (
    FakeGeneratorBackend,
    FakeSearchBackend,
    FakeStructureBackend,
    FakeVLMBackend,
)


DEFAULT_INSTRUCTION = (
    "把左侧蓝色方块改成红色，保持右侧绿色圆形、位置、尺寸和白色背景不变"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="EditRouter reproducible demo")
    parser.add_argument("--mode", choices=("offline", "live"), default="offline")
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        help="Ordered input image; repeat for multi-image demo. Omit to create a synthetic input.",
    )
    parser.add_argument("--instruction", default=DEFAULT_INSTRUCTION)
    parser.add_argument("--workflow", default="", help="Optional fixed workflow name")
    parser.add_argument("--output-dir", default="outputs/demo")
    parser.add_argument("--seed", type=int, default=0)
    return parser


def _demo_image(path: Path) -> None:
    from PIL import Image, ImageDraw

    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", (320, 200), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((32, 50, 128, 150), fill=(35, 90, 220))
    draw.ellipse((192, 50, 288, 150), fill=(40, 170, 70))
    image.save(path, format="PNG")


def _input_paths(args: argparse.Namespace, output_dir: Path) -> list[Path]:
    if args.image:
        paths = [Path(value).expanduser().resolve() for value in args.image]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise RuntimeError(f"demo input image not found: {missing}")
        return paths
    path = output_dir / f"demo_input_seed_{args.seed}.png"
    _demo_image(path)
    return [path]


def _request(paths: list[Path], instruction: str, task_id: str) -> TaskRequest:
    images: list[ImageItem] = []
    for index, path in enumerate(paths):
        data = normalize_png(path.read_bytes())
        metadata = image_metadata(data)
        images.append(
            ImageItem(
                image_id=f"img_{index}",
                data=data,
                source_path=str(path),
                sha256=hashlib.sha256(data).hexdigest(),
                width=int(metadata["width"]),
                height=int(metadata["height"]),
            )
        )
    return TaskRequest(task_id=task_id, text_instruction=instruction, images=images)


def _offline(
    args: argparse.Namespace,
    image_paths: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    config = load_project_config(ROOT / "configs")
    fake = FakeVLMBackend()
    task_id = f"offline-demo-{args.seed}-{uuid.uuid4().hex[:8]}"
    request = _request(image_paths, args.instruction, task_id)
    from harnessedit.runtime.factory import build_runtime
    with tempfile.TemporaryDirectory(prefix="harnessedit-demo-state-") as state:
        config.default["routing"].setdefault("latency", {})["directory"] = str(Path(state) / "latency")
        runtime = build_runtime(config, backends={"analyzer": fake, "mllm": fake, "evaluator": fake,
            "generator": FakeGeneratorBackend(), "search": FakeSearchBackend(),
            "structure": FakeStructureBackend()})
        result = runtime.run(
            request,
            output_dir=str(output_dir),
            workflow_name=args.workflow or None,
            seed=args.seed,
        )
        _assert_offline(result)
        return _summary("offline", result.payload, result.paths)


def _assert_offline(result: Any) -> None:
    payload = expand_run_artifact(result.payload, result.paths["result_path"])
    assert set(payload["task_profile"]) == {
        "task_family",
        "operation_group",
        "input_mode",
        "confidence",
        "open_set_reason",
    }
    assert set(payload["task_signature"]["needs"]) == {
        "target_grounding_need",
        "reasoning_need",
        "constraint_need",
        "external_evidence_need",
        "domain_guidance_need",
        "region_control_need",
        "structure_control_need",
        "verification_need",
    }
    assert list(payload["profile_buckets"]["keys"]) == [
        "family_operation",
        "family",
        "global",
    ]
    assert 1 <= len(payload["route"]["candidates"]) <= len(WORKFLOW_IDS)
    assert payload["route"]["fixed_generator"] == "qwen_image_edit_local"
    assert payload["route"]["selection_reason"]
    assert (
        result.workflow_result.requested_workflow
        == payload["route"]["selected_workflow"]
    )
    assert result.workflow_result.workflow == payload["workflow"]
    assert "vlm_calls" in payload["costs"]["pe"]
    assert "edit_calls" in payload["costs"]["generator"]
    assert "Repair" not in payload["execution"]["primitive_sequence"]
    assert payload["execution"]["steps"]
    assert 1 <= result.workflow_result.generator_cost.edit_calls <= 2
    assert Path(result.paths["result_path"]).is_file()
    assert Path(result.paths["trace_path"]).is_file()
    assert Path(result.paths["final_image_path"]).is_file()
    assert not artifact_contains_image_payload(result.paths["result_path"])
    assert not artifact_contains_image_payload(result.paths["trace_path"])


def _live(
    args: argparse.Namespace,
    image_paths: list[Path],
    output_dir: Path,
) -> dict[str, Any]:
    _health(
        _health_url(
            os.environ.get("EDITROUTER_VLM_BASE_URL", "http://127.0.0.1:8011/v1")
        ),
        "Qwen3-VL",
    )
    _health(
        _health_url(
            os.environ.get(
                "EDITROUTER_GENERATOR_BASE_URL", "http://127.0.0.1:8008/v1"
            )
        ),
        "Qwen-Image-Edit",
    )
    task_id = f"live-demo-{args.seed}-{uuid.uuid4().hex[:8]}"
    command = [
        "bash",
        str(ROOT / "scripts" / "run_harnessedit.sh"),
        "--instruction",
        args.instruction,
        "--task-id",
        task_id,
        "--output-dir",
        str(output_dir),
        "--config-dir",
        str(ROOT / "configs"),
        "--seed",
        str(args.seed),
    ]
    for path in image_paths:
        command.extend(["--image", str(path)])
    if args.workflow:
        command.extend(["--workflow", args.workflow])
    completed = subprocess.run(command, cwd=ROOT, check=False, text=True)
    if completed.returncode != 0:
        raise RuntimeError(f"live formal entry failed with exit code {completed.returncode}")
    result_path = output_dir / task_id / "result.json"
    if not result_path.is_file():
        raise RuntimeError(f"live result missing: {result_path}")
    payload = json.loads(result_path.read_text(encoding="utf-8"))
    assert len(payload["images"]["inputs"]) == len(image_paths)
    assert payload["route"]["selected_workflow"]
    assert payload["images"]["final"]
    return _summary(
        "live",
        payload,
        {
            "result_path": str(result_path),
            "final_image_path": str(output_dir / task_id / "final_image.png"),
        },
    )


def _health(url: str, name: str) -> None:
    try:
        with urllib.request.urlopen(url, timeout=3) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except (OSError, urllib.error.URLError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"environment not ready: {name} unavailable at {url}; start scripts/serve.sh ({exc})"
        ) from exc
    if payload.get("status") != "ok":
        raise RuntimeError(f"environment not ready: {name} health response is not ok: {payload!r}")


def _health_url(base_url: str) -> str:
    value = base_url.rstrip("/")
    if value.endswith("/v1"):
        value = value[:-3]
    return f"{value}/health"


def _summary(mode: str, payload: dict[str, Any], paths: dict[str, str]) -> dict[str, Any]:
    route = dict(payload["route"])
    return {
        "mode": mode,
        "task_id": payload["task"]["task_id"],
        "image_count": len(payload["images"]["inputs"]),
        "selected_workflow": route["selected_workflow"],
        "executed_workflow": payload["workflow"],
        "outcome": payload["outcome"],
        "pe_cost": payload["costs"]["pe"],
        "generator_cost": payload["costs"]["generator"],
        "result_json": paths["result_path"],
        "final_image": paths["final_image_path"],
    }


def _print_summary(summary: dict[str, Any]) -> None:
    outcome = summary["outcome"]
    print("DEMO PASS")
    print(f"mode: {summary['mode']}")
    print(f"task_id: {summary['task_id']}")
    print(f"image_count: {summary['image_count']}")
    print(f"selected_workflow: {summary['selected_workflow']}")
    print(f"executed_workflow: {summary['executed_workflow']}")
    print(
        f"outcome: edit={outcome['edit_success']:.3f} preserve={outcome['preservation']:.3f} "
        f"visual={outcome['visual_quality']:.3f}"
    )
    print(f"pe_cost: {json.dumps(summary['pe_cost'], sort_keys=True)}")
    print(f"generator_cost: {json.dumps(summary['generator_cost'], sort_keys=True)}")
    print(f"result_json: {summary['result_json']}")
    print(f"final_image: {summary['final_image']}")
    if summary["mode"] == "live":
        print("manual_review: inspect semantic edit quality in final_image")


def main() -> int:
    args = _parser().parse_args()
    os.chdir(ROOT)
    output_dir = Path(args.output_dir).expanduser()
    if not output_dir.is_absolute():
        output_dir = ROOT / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        image_paths = _input_paths(args, output_dir)
        summary = (
            _offline(args, image_paths, output_dir)
            if args.mode == "offline"
            else _live(args, image_paths, output_dir)
        )
        _print_summary(summary)
        return 0
    except Exception as exc:
        print(
            f"DEMO FAIL\nmode: {args.mode}\nstage: orchestration\nerror: {exc}\nartifacts: {output_dir}",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
