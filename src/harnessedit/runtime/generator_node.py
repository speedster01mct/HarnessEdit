from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from harnessedit.backends.image_payloads import (
    decode_base64_image,
    generator_artifact_reason,
    image_metadata,
)
from harnessedit.schemas import (
    GeneratorCost,
    GeneratorInput,
    GeneratorInvocationResult,
    GeneratorTrace,
)
from harnessedit.serving.pool import model_queue_seconds


class GeneratorNode:
    """Fixed image-edit runtime node; intentionally not a PE primitive."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend

    @property
    def name(self) -> str:
        return str(getattr(self.backend, "name", "unknown_generator"))

    def run(
        self,
        value: GeneratorInput,
        *,
        attempt_index: int = 0,
        run_dir: str | Path | None = None,
    ) -> GeneratorInvocationResult:
        references = list(value.reference_paths)
        params = dict(value.generation_parameters)
        if value.negative_prompt and "negative_prompt" not in params:
            params["negative_prompt"] = value.negative_prompt
        source_meta = image_metadata(value.source_image)
        effective = dict(getattr(getattr(self.backend, "spec", None), "default_params", {}) or {})
        effective.update(params)
        steps = int(effective.get("steps", effective.get("num_inference_steps", 40)))
        samples = int(effective.get("n", 1))
        recorded_request: dict[str, Any] = {}

        def record_request(payload: dict[str, Any]) -> None:
            recorded_request.update(
                self._record_request(value, payload, run_dir, attempt_index)
            )

        start = time.perf_counter()
        queued = model_queue_seconds()
        try:
            observer_args: dict[str, Any] = {}
            if getattr(self.backend, "supports_request_observer", False):
                observer_args["request_observer"] = record_request
            else:
                # In-process/fake backends have no HTTP payload or upload resizing.
                recorded_request.update(
                    self._record_request(value, effective, run_dir, attempt_index)
                )
            image = self.backend.generate(
                prompt=value.prompt,
                source_image=value.source_image,
                references=references,
                seed=params.pop("seed", None),
                params=params,
                **observer_args,
            )
            artifact = generator_artifact_reason(value.source_image, image)
            if artifact:
                raise ValueError(f"generator_artifact: {artifact}")
        except Exception as exc:
            latency = time.perf_counter() - start
            trace = GeneratorTrace(
                backend=self.name,
                input_summary=value.prompt[:160],
                output_summary="failed",
                parameters=dict(recorded_request.get("parameters") or effective),
                image_count=len(value.images),
                latency=latency,
                status="failed",
                error=str(exc),
                attempt_index=attempt_index,
                request=recorded_request,
                timing={"queue_seconds": model_queue_seconds() - queued},
            )
            raise GeneratorNodeError(
                str(exc),
                trace,
                self._cost(source_meta, steps=steps, samples=samples),
            ) from exc
        latency = time.perf_counter() - start
        actual = dict(getattr(self.backend, "last_execution", {}) or {})
        if actual:
            recorded_request["execution"] = actual
            steps = int(actual.get("steps", steps))
            source_meta = {**source_meta, **{key: actual[key] for key in ("width", "height") if key in actual}}
        trace = GeneratorTrace(
            backend=self.name,
            input_summary=value.prompt[:160],
            output_summary=f"{len(image)} image bytes",
            parameters=dict(recorded_request.get("parameters") or effective),
            image_count=len(value.images),
            latency=latency,
            attempt_index=attempt_index,
            request=recorded_request,
            timing={"queue_seconds": model_queue_seconds() - queued,
                    **({"service_seconds": actual["service_seconds"]} if "service_seconds" in actual else {})},
        )
        return GeneratorInvocationResult(
            image,
            trace,
            self._cost(source_meta, steps=steps, samples=samples),
        )

    @staticmethod
    def _record_request(
        value: GeneratorInput,
        payload: dict[str, Any],
        run_dir: str | Path | None,
        attempt_index: int,
    ) -> dict[str, Any]:
        """Snapshot upload bytes, not the possibly larger pre-resize references."""
        uploads = payload.get("images")
        if uploads is not None and len(uploads) != len(value.images):
            raise ValueError("Generator upload image count differs from assembled input")
        images: list[dict[str, Any]] = []
        for index, item in enumerate(value.images):
            if uploads is not None:
                data = decode_base64_image(uploads[index])
            else:
                data = item.data or Path(item.path).read_bytes()
            metadata = image_metadata(data)
            path = Path(item.path) if item.path else None
            if run_dir is not None:
                root = Path(run_dir)
                reusable = (
                    path is not None
                    and path.is_file()
                    and path.resolve().is_relative_to((root / "generator_inputs").resolve())
                    and path.read_bytes() == data
                )
                if not reusable:
                    suffix = {
                        "image/jpeg": ".jpg", "image/png": ".png",
                        "image/webp": ".webp", "image/gif": ".gif",
                    }.get(str(metadata["mime"]), ".img")
                    path = root / "generator_inputs" / f"attempt_{attempt_index + 1}" / f"image_{index + 1}{suffix}"
                    first = root / "generator_inputs" / "attempt_1" / path.name
                    if first.is_file() and first.read_bytes() == data:
                        path = first
                    path.parent.mkdir(parents=True, exist_ok=True)
                    if path.is_file() and path.read_bytes() != data:
                        raise FileExistsError(f"Generator input snapshot already differs: {path}")
                    if not path.exists():
                        path.write_bytes(data)
            images.append({
                "index": index + 1,
                "image_id": item.image_id,
                "role": item.role,
                "producer": item.producer,
                "path": str(path) if path is not None else "",
                "width": metadata["width"],
                "height": metadata["height"],
            })
        excluded = {
            "model", "prompt", "images", "negative_prompt", "response_format",
            "max_reference_size", "max_retries", "timeout",
        }
        record: dict[str, Any] = {
            "prompt": str(payload.get("prompt", value.prompt)),
            "negative_prompt": str(payload.get("negative_prompt", value.negative_prompt)),
            "images": images,
            "parameters": {
                key: item for key, item in payload.items()
                if key not in excluded and item is not None
            },
        }
        if payload.get("model"):
            record["model"] = payload["model"]
        return record

    def _cost(self, source_meta: dict[str, Any], *, steps: int, samples: int) -> GeneratorCost:
        return GeneratorCost(
            edit_calls=1,
            samples=max(1, samples),
            steps=max(0, steps),
            pixels=int(source_meta["width"]) * int(source_meta["height"]),
            retries=max(0, int(getattr(self.backend, "last_retry_count", 0))),
        )


class GeneratorNodeError(RuntimeError):
    def __init__(self, message: str, trace: GeneratorTrace, cost: GeneratorCost) -> None:
        super().__init__(message)
        self.trace = trace
        self.cost = cost
