from __future__ import annotations

import base64
import io
from typing import Any

def _parse_max_memory(value: str) -> dict[int | str, str]:
    result: dict[int | str, str] = {}
    for item in (part.strip() for part in value.split(",")):
        if not item:
            continue
        if ":" not in item:
            raise ValueError("max-memory entries must look like 0:22GiB")
        device, limit = (part.strip() for part in item.split(":", 1))
        result[int(device) if device.isdigit() else device] = limit
    return result



def _release_version(value: str) -> tuple[int, int, int]:
    parts = value.split("+", 1)[0].split(".")
    numbers = []
    for part in parts[:3]:
        digits = ""
        for character in part:
            if not character.isdigit():
                break
            digits += character
        numbers.append(int(digits or 0))
    return tuple((numbers + [0, 0, 0])[:3])



def _resolved_load_mode(requested: str, cuda_device_count: int) -> str:
    if cuda_device_count < 1:
        raise RuntimeError("Qwen image service requires at least one visible CUDA device")
    if requested == "auto":
        return "single" if cuda_device_count == 1 else "balanced"
    if requested == "balanced" and cuda_device_count == 1:
        return "single"
    return requested



def _jsonable_map(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable_map(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable_map(item) for item in value]
    return str(value)



def _actual_device_maps(pipe: Any) -> dict[str, Any]:
    maps: dict[str, Any] = {}
    pipeline_map = getattr(pipe, "hf_device_map", None)
    if pipeline_map:
        maps["pipeline"] = _jsonable_map(pipeline_map)
    for name in ("transformer", "text_encoder", "vae", "model", "vae_model"):
        component = getattr(pipe, name, None)
        component_map = getattr(component, "hf_device_map", None)
        if component_map:
            maps[name] = _jsonable_map(component_map)
        elif component is not None:
            try:
                maps[name] = {"": str(next(component.parameters()).device)}
            except (StopIteration, AttributeError):
                pass
    return maps



def _source_images(payload: dict[str, Any]):
    from PIL import Image

    raw_values: Any = None
    for key in ("images", "image_urls", "image", "image_url"):
        if payload.get(key) is not None:
            raw_values = payload[key]
            break
    values = raw_values if isinstance(raw_values, list) else [raw_values]
    if not values or values[0] is None:
        raise ValueError("at least one source image is required")

    images = []
    for index, value in enumerate(values):
        if isinstance(value, dict):
            value = value.get("url") or value.get("image_url")
        if not isinstance(value, str) or not value.startswith("data:image/") or "," not in value:
            raise ValueError(f"image {index} must be a base64 data URL")
        try:
            raw = base64.b64decode(value.split(",", 1)[1], validate=True)
            with Image.open(io.BytesIO(raw)) as opened:
                images.append(opened.convert("RGB").copy())
        except (OSError, ValueError) as exc:
            raise ValueError(f"invalid image {index} data URL: {exc}") from exc
    return images



def _validated_pil_image(value: Any):
    import numpy as np
    from PIL import Image

    image = np.asarray(value)
    finite = np.isfinite(image)
    if not bool(finite.all()):
        count = int(image.size - int(finite.sum()))
        raise GenerationNumericsError(
            f"VAE decoded image contains {count} non-finite value(s); refusing to encode a damaged image"
        )
    if image.ndim != 3 or image.shape[-1] not in {1, 3, 4}:
        raise GenerationNumericsError(f"unexpected decoded image shape: {image.shape!r}")
    clipped = np.clip(image, 0.0, 1.0)
    if float(clipped.max()) <= (1.0 / 255.0):
        raise GenerationNumericsError(
            "VAE decoded image collapsed to a uniform black output; refusing to return a generator artifact"
        )
    encoded = (clipped * 255.0).round().astype("uint8")
    if encoded.shape[-1] == 1:
        encoded = encoded[..., 0]
    return Image.fromarray(encoded)



class GenerationNumericsError(RuntimeError):
    """Non-finite or collapsed generator output."""

def canvas_size(image, resolution=1024, multiple=16):
    width, height = image.size
    scale = float(resolution) / (width * height) ** .5
    return tuple(max(multiple, round(side * scale / multiple) * multiple) for side in (width, height))
