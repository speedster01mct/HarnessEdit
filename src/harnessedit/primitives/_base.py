from __future__ import annotations

from harnessedit.common.usage import usage as _usage

import time
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, is_dataclass, replace
from typing import Any

from harnessedit.backends.image_payloads import image_data_url
from harnessedit.schemas import PECost, PrimitiveTrace

_ATTEMPT_COSTS: ContextVar[list[PECost] | None] = ContextVar(
    "primitive_attempt_costs", default=None
)


def record_attempt_cost(cost: PECost) -> None:
    values = _ATTEMPT_COSTS.get()
    if values is not None:
        values.append(cost)


def analysis_fields(analysis, *keys):
    def project(value):
        if is_dataclass(value):
            return asdict(value)
        if isinstance(value, list):
            return [project(item) for item in value]
        return value
    return {key: project(value) for key in keys if (value := getattr(analysis, key, None))}


@contextmanager
def capture_attempt_costs():
    values: list[PECost] = []
    token = _ATTEMPT_COSTS.set(values)
    try:
        yield values
    finally:
        _ATTEMPT_COSTS.reset(token)


def invoke_json(
    backend: Any,
    *,
    primitive: str,
    system: str,
    prompt: str,
    images: list[bytes] | None = None,
    attempt_index: int = 0,
    validator: Any = None,
    max_tokens: int | None = None,
    generation_stage: str | None = None,
) -> tuple[dict[str, Any], PrimitiveTrace, PECost]:
    if hasattr(backend, "for_stage"):
        backend = backend.for_stage(generation_stage or primitive, max_tokens=max_tokens)
    total, error = PECost(), ""
    started = time.perf_counter()
    for attempt in range(2 if validator else 1):
        payload, trace, cost = _invoke_json_once(backend, primitive=primitive, system=system +
            ("\nCorrect the JSON response: " + error if error else ""), prompt=prompt,
            images=images, attempt_index=attempt_index)
        total = total + cost
        try:
            if validator:
                validator(payload)
        except (ValueError, TypeError) as exc:
            if attempt == 1:
                raise
            error = str(exc)
            continue
        if validator:
            trace = replace(trace, latency=time.perf_counter() - started,
                            token_usage={"input_tokens": total.input_tokens, "output_tokens": total.output_tokens})
        return payload, trace, total


def _invoke_json_once(backend, *, primitive, system, prompt, images, attempt_index):
    start = time.perf_counter()
    content: str | list[dict[str, Any]] = prompt
    if images:
        items: list[dict[str, Any]] = [
            {"type": "image_url", "image_url": {"url": image_data_url(image)}} for image in images
        ]
        items.append({"type": "text", "text": prompt})
        content = items
    try:
        payload = backend.think_json_messages(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ]
        )
    except Exception:
        record_attempt_cost(
            PECost(vlm_calls=1 if images else 0, llm_calls=0 if images else 1)
        )
        raise
    usage = _usage(backend)
    cost = PECost(
        vlm_calls=1 if images else 0,
        llm_calls=0 if images else 1,
        input_tokens=usage.get("prompt_tokens", usage.get("input_tokens", 0)),
        output_tokens=usage.get("completion_tokens", usage.get("output_tokens", 0)),
    )
    record_attempt_cost(cost)
    if not isinstance(payload, dict):
        raise ValueError(f"{primitive} backend response must be a JSON object")
    trace = PrimitiveTrace(
        primitive=primitive,
        backend=str(getattr(backend, "name", "unknown_backend")),
        input_summary=prompt[:160],
        output_summary=f"JSON fields: {','.join(sorted(str(key) for key in payload)[:8])}"[:160],
        details={"output": payload, "timing": dict(getattr(backend, "last_timing", {})),
                 "finish_reason": getattr(backend, "last_finish_reason", None)},
        token_usage=usage,
        latency=time.perf_counter() - start,
        attempt_index=attempt_index,
    )
    return payload, trace, cost


def passive_trace(
    primitive: str,
    *,
    input_summary: str,
    output_summary: str,
    details: dict[str, Any] | None = None,
    vision_tool_calls: int = 0,
) -> tuple[PrimitiveTrace, PECost]:
    trace = PrimitiveTrace(
        primitive=primitive,
        backend="deterministic",
        input_summary=input_summary[:160],
        output_summary=output_summary,
        details=details or {},
        tool_calls=vision_tool_calls,
    )
    return trace, PECost(vision_tool_calls=vision_tool_calls)


