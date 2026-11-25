from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable

from harnessedit.backends.http_client import urlopen_with_retry
from harnessedit.backends.image_payloads import (
    first_json_image,
    image_data_url,
    normalize_png,
    reference_image_urls,
)
from harnessedit.schemas import GeneratorSpec
from harnessedit.serving.pool import model_lease, record_server_queue


class GeneratorRequestError(RuntimeError):
    """Raised when the fixed image-edit generator request fails."""


@dataclass
class ImageEditGeneratorBackend:
    """Client shared by the local image editing services."""

    spec: GeneratorSpec
    timeout: float = 900.0
    max_retries: int = 1
    last_retry_count: int = 0
    last_execution: dict[str, Any] = field(default_factory=dict)
    supports_request_observer = True

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def supports_reference(self) -> bool:
        return self.spec.supports_reference

    def generate(
        self,
        prompt: str,
        source_image: bytes,
        references: list[str] | None = None,
        seed: int | None = None,
        params: dict[str, Any] | None = None,
        request_observer: Callable[[dict[str, Any]], None] | None = None,
    ) -> bytes:
        self.last_retry_count = 0
        self.last_execution = {}
        if not isinstance(source_image, bytes) or not source_image:
            raise ValueError(f"Generator '{self.name}' requires non-empty source_image bytes")
        if references and not self.supports_reference:
            raise ValueError(f"Generator '{self.name}' does not support reference images")

        merged_params = dict(self.spec.default_params)
        if params:
            merged_params.update(params)
        max_images = int(merged_params.get("max_input_images", 10))
        if 1 + len(references or []) > max_images:
            raise ValueError(f"Generator '{self.name}' accepts at most {max_images} images; got {1 + len(references or [])}")
        reference_urls = reference_image_urls(
            references or [],
            int(merged_params.get("max_reference_size", 2048)),
            resize_error_cls=GeneratorRequestError,
        )
        if len(reference_urls) != len(references or []):
            raise ValueError(
                f"Generator '{self.name}' requires every reference to resolve to a local image file"
            )

        payload: dict[str, Any] = {
            "model": self.spec.model,
            "prompt": prompt,
            "images": [image_data_url(source_image), *reference_urls],
            "n": 1,
            "response_format": "b64_json",
        }
        internal_keys = {"max_reference_size", "max_input_images", "max_retries", "timeout"}
        for key, value in merged_params.items():
            if key not in internal_keys and value is not None:
                payload[key] = value
        if seed is not None:
            payload["seed"] = int(seed)

        if request_observer is not None:
            request_observer(payload)
        if not self.spec.base_url:
            raise ValueError(f"Generator '{self.name}' has no base_url configured")
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        with model_lease(self.spec.base_url, generator=self.spec.name) as base_url:
            request = urllib.request.Request(
                f"{base_url.rstrip('/')}/images/edits",
                data=body,
                headers={"Content-Type": "application/json"}, method="POST")
            raw, content_type = urlopen_with_retry(
                request,
                timeout=self.timeout,
                max_retries=self.max_retries + 1,
                label=self.name,
                error_cls=GeneratorRequestError,
                opener=urllib.request.urlopen,
                attempt_observer=self._observe_attempt,
                retry_on_timeout=False,
            )
        if content_type.startswith("image/"):
            return normalize_png(raw)
        try:
            response = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise GeneratorRequestError(f"{self.name} returned invalid JSON") from exc
        if not isinstance(response, dict):
            raise GeneratorRequestError(f"{self.name} response must be a JSON object")
        self.last_execution = dict(response.get("execution") or {})
        record_server_queue(self.last_execution.get("queue_seconds", 0))
        output = first_json_image(response, opener=urllib.request.urlopen)
        if output is None:
            raise GeneratorRequestError(f"{self.name} response did not contain an image")
        return normalize_png(output)

    def _observe_attempt(self, attempt_index: int) -> None:
        self.last_retry_count = max(0, int(attempt_index))


def build_generator_backend(spec: GeneratorSpec) -> ImageEditGeneratorBackend:
    if spec.provider not in {"qwen_image_edit", "flux2_klein", "bagel"}:
        raise ValueError(
            f"Unknown image editing generator provider: {spec.provider!r}"
        )
    return ImageEditGeneratorBackend(
        spec=spec,
        timeout=float(spec.default_params.get("timeout", 900.0)),
        max_retries=int(spec.default_params.get("max_retries", 1)),
    )
