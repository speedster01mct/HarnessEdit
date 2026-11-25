from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any
from harnessedit.serving.generator_adapters.common import (
    GenerationNumericsError,
    _parse_max_memory,
    _release_version,
    _resolved_load_mode,
    _source_images,
    _validated_pil_image,
    canvas_size,
)

MIN_DIFFUSERS_VERSION = (0, 41, 0)

def load(args: argparse.Namespace):
    # CUDA_VISIBLE_DEVICES is set in main() before this function imports torch.
    import diffusers
    import torch

    installed_version = str(diffusers.__version__)
    if _release_version(installed_version) < MIN_DIFFUSERS_VERSION:
        required = ".".join(str(part) for part in MIN_DIFFUSERS_VERSION)
        raise RuntimeError(
            f"diffusers>={required} is required for Qwen image pipelines; found {installed_version}. "
            "Update the EditRouter environment from environment.yml before starting the service."
        )
    model_path = Path(args.model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"model path does not exist: {model_path}")
    # Select the native pipeline from the checkpoint, never from its folder name.
    pipeline_name = json.loads((model_path / "model_index.json").read_text(encoding="utf-8"))["_class_name"]
    if pipeline_name not in {"QwenImage21Pipeline", "QwenImageEditPlusPipeline"}:
        raise ValueError(f"unsupported image editing pipeline: {pipeline_name}")
    pipeline_class = getattr(diffusers, pipeline_name, None)
    if pipeline_class is None:
        raise RuntimeError(f"installed diffusers lacks {pipeline_name}; update from environment.yml")
    cuda_device_count = int(torch.cuda.device_count())
    resolved_load_mode = _resolved_load_mode(args.load_mode, cuda_device_count)
    dtype = getattr(torch, args.dtype)
    max_memory = _parse_max_memory(args.max_memory)
    common = {"dtype": dtype, "local_files_only": True}

    if resolved_load_mode == "single":
        pipe = pipeline_class.from_pretrained(
            str(model_path),
            **common,
            device_map="cuda",
        )
    elif resolved_load_mode == "cpu_offload":
        pipe = pipeline_class.from_pretrained(str(model_path), **common)
        pipe.enable_model_cpu_offload(gpu_id=0)
    else:
        load_kwargs: dict[str, Any] = {**common, "device_map": "balanced"}
        if max_memory:
            load_kwargs["max_memory"] = max_memory
        pipe = pipeline_class.from_pretrained(str(model_path), **load_kwargs)

    pipe.set_progress_bar_config(disable=None)
    return pipe, torch, resolved_load_mode, installed_version


def edit(pipe: Any, torch: Any, payload: dict[str, Any]) -> str:
    prompt = str(payload.get("prompt") or "").strip()
    if not prompt:
        raise ValueError("prompt must not be empty")
    sources = _source_images(payload)
    image21 = type(pipe).__name__ == "QwenImage21Pipeline"
    if image21 and len(sources) > 10:
        raise ValueError("Qwen-Image-2.1 supports at most 10 input images")
    steps = int(payload.get("steps", payload.get("num_inference_steps", 40)))
    width, height = canvas_size(sources[0], payload.get("output_resolution", 1024))

    def validate_latents(_pipe: Any, step_index: int, _timestep: Any, values: dict[str, Any]):
        latents = values["latents"]
        finite = torch.isfinite(latents)
        if not bool(finite.all().item()):
            count = int((~finite).sum().item())
            total = int(latents.numel())
            shape = tuple(int(size) for size in latents.shape)
            raise GenerationNumericsError(
                f"denoised latents first detected with {count}/{total} non-finite value(s) "
                f"after step {step_index + 1}/{steps}; shape={shape}"
            )
        return values

    inputs: dict[str, Any] = {
        "image": sources,
        "prompt": prompt,
        "true_cfg_scale": float(payload.get("true_cfg_scale", 1.0 if image21 else 4.0)),
        "num_inference_steps": steps,
        "num_images_per_prompt": 1,
        "width": int(payload.get("width", width)),
        "height": int(payload.get("height", height)),
        "output_type": "np",
        "callback_on_step_end": validate_latents,
        "callback_on_step_end_tensor_inputs": ["latents"],
    }
    negative = payload.get("negative_prompt", None if image21 else " ")
    if negative is not None:
        inputs["negative_prompt"] = str(negative)
    if inputs["true_cfg_scale"] > 1 and negative is None:
        raise ValueError("true_cfg_scale > 1 requires a negative_prompt")
    if image21:
        for key in ("use_kv_cache", "output_resolution", "height", "width"):
            if key in payload:
                inputs[key] = payload[key]
    transformer_config = getattr(getattr(pipe, "transformer", None), "config", None)
    if not image21 and bool(getattr(transformer_config, "guidance_embeds", False)):
        inputs["guidance_scale"] = float(payload.get("guidance_scale", 1.0))
    if payload.get("seed") is not None:
        inputs["generator"] = torch.Generator(device="cpu").manual_seed(int(payload["seed"]))
    with torch.inference_mode():
        output = pipe(**inputs).images[0]
    image = _validated_pil_image(output)
    return image, {"steps": steps, "seed": payload.get("seed"),
                   "width": image.width, "height": image.height,
                   "parameters": {key: value for key, value in inputs.items()
                                  if key not in {"image", "generator", "callback_on_step_end"}}}


