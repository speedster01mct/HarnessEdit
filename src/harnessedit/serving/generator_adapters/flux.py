from __future__ import annotations

from harnessedit.serving.generator_adapters.common import (
    _parse_max_memory,
    _resolved_load_mode,
    _source_images,
    _validated_pil_image,
    canvas_size,
)


def load(args):
    import diffusers
    import torch
    mode = _resolved_load_mode(args.load_mode, torch.cuda.device_count())
    options = {"torch_dtype": getattr(torch, args.dtype), "local_files_only": True}
    if mode != "cpu_offload":
        options["device_map"] = "cuda" if mode == "single" else "balanced"
        if mode == "balanced" and args.max_memory:
            options["max_memory"] = _parse_max_memory(args.max_memory)
    pipe = diffusers.Flux2KleinPipeline.from_pretrained(args.model_path, **options)
    if mode == "cpu_offload":
        pipe.enable_model_cpu_offload(gpu_id=0)
    return pipe, torch, mode, diffusers.__version__


def edit(pipe, torch, payload):
    sources = _source_images(payload)
    width, height = canvas_size(sources[0], payload.get("output_resolution", 1024))
    steps = int(payload.get("steps", 4))
    params = {"num_inference_steps": steps, "guidance_scale": float(payload.get("guidance_scale", 1.0)),
              "width": int(payload.get("width", width)), "height": int(payload.get("height", height)),
              "num_images_per_prompt": 1, "output_type": "np"}
    rng = torch.Generator(device="cpu").manual_seed(int(payload["seed"])) if payload.get("seed") is not None else None
    with torch.inference_mode():
        output = pipe(prompt=payload["prompt"], image=sources, generator=rng, **params).images[0]
    image = _validated_pil_image(output)
    return image, {"steps": steps, "seed": payload.get("seed"), "width": image.width,
                   "height": image.height, "parameters": params}
