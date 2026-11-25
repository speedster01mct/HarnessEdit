#!/usr/bin/env python3
"""Local editing HTTP service; model dependencies are imported after GPU selection."""
from __future__ import annotations

import argparse
import base64
import hashlib
import importlib
import io
import os
import time
from pathlib import Path
from threading import Lock


from harnessedit.config import load_project_config
from harnessedit.common.paths import project_path
from harnessedit.schemas import GeneratorSpec
from harnessedit.serving.generator_adapters.common import (
    GenerationNumericsError,
    _actual_device_maps,
)

ADAPTERS = {"qwen_image_edit": "qwen", "flux2_klein": "flux", "bagel": "bagel"}


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generator")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--model-path")
    parser.add_argument("--model-name", default="")
    parser.add_argument("--code-root")
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8008)
    parser.add_argument("--visible-devices", default="0")
    parser.add_argument("--load-mode", choices=("auto", "single", "balanced", "cpu_offload"), default="auto")
    parser.add_argument("--max-memory", default="")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    return parser


def resolve(args):
    config = load_project_config(project_path(args.config_dir), generator=args.generator)
    name = config.default["generator"]["name"]
    spec = GeneratorSpec.from_config(name, config.generators[name])
    args.model_path = str(project_path(args.model_path or spec.model_path))
    args.code_root = str(project_path(args.code_root or spec.code_root)) if args.code_root or spec.code_root else ""
    args.model_name = args.model_name or spec.model
    return spec


def create_app(adapter, pipe, torch, args, spec, mode, library_version):
    from fastapi import FastAPI, HTTPException
    app, lock = FastAPI(title="EditRouter image editing service"), Lock()
    revision = spec.revision
    identity = hashlib.sha256((Path(adapter.__file__).read_bytes()
        + (Path(adapter.__file__).parent / "common.py").read_bytes())).hexdigest()[:20]

    @app.get("/health")
    def health():
        return {"status": "ok", "generator_id": spec.name, "provider": spec.provider,
                "model": args.model_name, "revision": revision, "adapter": identity,
                "model_path": args.model_path, "pipeline": type(pipe).__name__,
                "visible_devices": args.visible_devices, "load_mode": mode, "dtype": args.dtype,
                "library_version": library_version, "torch_version": str(torch.__version__),
                "hf_device_map": _actual_device_maps(pipe), "finite_output_validation": True}

    @app.post("/v1/images/edits")
    def edit(payload: dict):
        try:
            if payload.get("model") and Path(payload["model"]).name != Path(args.model_name).name:
                raise ValueError(f"requested model {payload['model']!r}; service serves {args.model_name!r}")
            if int(payload.get("n", 1)) != 1 or not isinstance(payload.get("prompt"), str) or not payload["prompt"].strip():
                raise ValueError("editing requires a non-empty prompt and n=1")
            params = {**spec.default_params, **payload}
            if len(params.get("images") or []) > int(params.get("max_input_images", 10)):
                raise ValueError("request exceeds max_input_images")
            queued = time.perf_counter()
            with lock:
                started = time.perf_counter()
                image, actual = adapter.edit(pipe, torch, params)
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            actual.update(queue_seconds=started - queued, service_seconds=time.perf_counter() - started)
        except GenerationNumericsError as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"model": args.model_name, "data": [{"b64_json": base64.b64encode(buffer.getvalue()).decode()}],
                "execution": {"provider": spec.provider, "generator_id": spec.name, "model": args.model_name,
                              "revision": revision, "adapter": identity, **actual}}
    return app


def main():
    args = _parser().parse_args()
    spec = resolve(args)
    if args.describe:
        print(args.model_path)
        print(args.model_name)
        print(spec.name)
        return
    if not Path(args.model_path).is_dir():
        raise FileNotFoundError(f"Generator weights not found: {args.model_path}")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.visible_devices
    module = importlib.import_module("harnessedit.serving.generator_adapters." + ADAPTERS[spec.provider])
    pipe, torch, mode, version = module.load(args)
    import uvicorn
    uvicorn.run(create_app(module, pipe, torch, args, spec, mode, version),
                host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
