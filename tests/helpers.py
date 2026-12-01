from __future__ import annotations

import hashlib
import io
from pathlib import Path

from harnessedit.config import load_project_config
from harnessedit.runtime.orchestrator import EditRuntime
from harnessedit.schemas import ImageItem, TaskRequest
from harnessedit.testing import (
    FakeGeneratorBackend,
    FakeSearchBackend,
    FakeStructureBackend,
    FakeVLMBackend,
)


ROOT = Path(__file__).resolve().parents[1]


def principle_response(payload, method, text, *, evidence_keys=None):
    evidence_keys = payload['method_evidence'][method] if evidence_keys is None else evidence_keys
    return {'method': method, **text, 'required_methods': [method],
        'evidence_keys': evidence_keys, 'counterexample_keys': [],
        'comparison_keys': [pair['comparison_key'] for case in payload['evidence'] for pair in case['comparisons']
                            if {pair['left'], pair['right']} & set(evidence_keys)]}


def inference_analysis(analysis):
    from dataclasses import replace
    from harnessedit.schemas import ReasoningRequirement
    return replace(analysis, reasoning_requirements=[ReasoningRequirement(
        "g1", "causal_effect", "derive the target state and its visible consequences",
        "controlled inference fixture", ["requested consequences"])])


def image_bytes() -> bytes:
    from PIL import Image, ImageDraw

    image = Image.new("RGB", (160, 100), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((16, 25, 64, 75), fill=(35, 90, 220))
    draw.ellipse((96, 25, 144, 75), fill=(40, 170, 70))
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def request(task_id: str = "test-task", *, image_count: int = 1) -> TaskRequest:
    images: list[ImageItem] = []
    for index in range(image_count):
        image = image_bytes()
        images.append(
            ImageItem(
                image_id=f"img_{index}",
                data=image,
                source_path="",
                sha256=hashlib.sha256(image).hexdigest(),
                width=160,
                height=100,
            )
        )
    return TaskRequest(
        task_id=task_id,
        text_instruction="Change the left blue square to red; preserve everything else.",
        images=images,
    )


def build_runtime(
    state_dir: Path,
    *,
    verify_pass: bool = True,
    repairs: bool = False,
) -> EditRuntime:
    config = load_project_config(ROOT / "configs")
    if repairs:
        for name, spec in config.workflows.items():
            if name != "VerifyPE":
                spec.update(max_pe_calls=6, max_generator_calls=2, max_repairs=1, verify_policy="required")
    config.default["routing"].setdefault("latency", {})["directory"] = str(state_dir / "latency")
    fake = FakeVLMBackend(verify_pass=verify_pass)
    from harnessedit.runtime.factory import build_runtime as factory
    return factory(config, backends={"analyzer": fake, "mllm": fake, "evaluator": fake,
        "generator": FakeGeneratorBackend(), "search": FakeSearchBackend(),
        "structure": FakeStructureBackend()})
