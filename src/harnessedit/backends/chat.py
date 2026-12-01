from __future__ import annotations

import base64
import json
import math
import os
import re
import time
import urllib.request
from dataclasses import dataclass, field, replace
from typing import Any
from urllib.parse import urlparse

from harnessedit.backends.http_client import urlopen_with_retry
from harnessedit.backends.image_payloads import image_media_type
from harnessedit.serving.pool import model_lease, model_queue_seconds, record_server_queue


class ChatRequestError(RuntimeError):
    """Raised when a chat or vision backend request fails."""


def _reject_json_constant(value):
    raise ValueError(f"{value} is not valid JSON")


def _finite_json_float(value):
    number = float(value)
    if not math.isfinite(number):
        _reject_json_constant(value)
    return number


def _is_local_http_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and parsed.hostname in {
        "127.0.0.1",
        "localhost",
        "::1",
        "0.0.0.0",
    }


@dataclass(frozen=True)
class ChatBackendSpec:
    name: str
    base_url: str
    model: str
    api_key_env: str = ""
    default_params: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, name: str, data: dict[str, Any]) -> "ChatBackendSpec":
        return cls(
            name=name,
            base_url=str(data.get("base_url") or ""),
            model=str(data.get("model", "")),
            api_key_env=str(data.get("api_key_env", "")),
            default_params=dict(data.get("default_params", {}) or {}),
        )


@dataclass
class ChatCompletionBackend:
    """OpenAI-compatible text and multimodal chat client."""

    spec: ChatBackendSpec
    timeout: float = 120.0
    max_retries: int = 1
    last_usage: dict[str, int] = field(default_factory=dict)
    last_base_url: str | None = None
    last_timing: dict = field(default_factory=dict)
    last_finish_reason: str | None = None

    def for_stage(self, stage: str, *, max_tokens: int | None = None):
        params = dict(self.spec.default_params)
        budgets = params.pop("stage_max_tokens", {})
        params["max_tokens"] = max_tokens or int(budgets.get(stage, params.get("max_tokens", 4096)))
        return replace(self, spec=replace(self.spec, default_params=params), last_usage={}, last_timing={})

    @property
    def name(self) -> str:
        return self.spec.name

    def think(self, prompt: str, images: list[bytes] | None = None) -> str:
        return self._message_text(self._chat_messages(self._messages(prompt, images)))

    def think_json(
        self,
        prompt: str,
        images: list[bytes] | None = None,
    ) -> dict[str, Any]:
        return _json_payload(self.think(prompt, images))

    def think_messages(self, messages: list[dict[str, Any]]) -> str:
        return self._message_text(self._chat_messages(messages))

    def think_json_messages(
        self,
        messages: list[dict[str, Any]],
    ) -> dict[str, Any]:
        return _json_payload(self.think_messages(messages))

    def think_json_schema_messages(
        self, messages: list[dict[str, Any]], schema: dict[str, Any], *, name: str,
    ) -> dict[str, Any]:
        response_format = {"type": "json_schema", "json_schema": {
            "name": name, "strict": True, "schema": schema}}
        response = self._chat_messages(messages, response_format=response_format)
        content = self._message_text(response)
        fenced = re.fullmatch(r"\s*```(?:json)?\s*\n(.*?)\n```\s*", content, re.I | re.S)
        if fenced:
            content = fenced.group(1)
        try:
            return json.loads(content, parse_constant=_reject_json_constant, parse_float=_finite_json_float)
        except ValueError:
            return {"invalid_json_response": content}

    def count_json_schema_tokens(self, messages, schema, *, name):
        """Measure the full request using the serving model's actual chat template."""
        response_format = {"type": "json_schema", "json_schema": {
            "name": name, "strict": True, "schema": schema}}
        return self._chat_messages(messages, response_format=response_format, tokenize=True)

    def _chat_messages(self, messages: list[dict[str, Any]], *, response_format=None, tokenize=False) -> dict[str, Any]:
        started, queued = time.perf_counter(), model_queue_seconds()
        self.last_usage = {}
        self.last_base_url = None
        self.last_finish_reason = None
        if not self.spec.model:
            raise ValueError(f"Chat backend '{self.name}' has no model configured")
        payload: dict[str, Any] = {"model": self.spec.model, "messages": messages}
        if response_format is not None:
            payload["response_format"] = response_format
        for key, value in self.spec.default_params.items():
            if key not in _RESERVED_CHAT_PARAM_KEYS and key != "stage_max_tokens" and value is not None:
                payload[key] = value
        thinking = payload.pop("enable_thinking", None)
        if thinking is not None:
            payload["chat_template_kwargs"] = {
                "enable_thinking": thinking, **payload.get("chat_template_kwargs", {})}
        if not self.spec.base_url:
            raise ValueError(f"Chat backend '{self.name}' has no base_url configured")
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        with model_lease(self.spec.base_url) as base_url:
            self.last_base_url = base_url
            endpoint = "tokenize" if tokenize else "chat/completions"
            request = urllib.request.Request(
                f"{base_url.rstrip('/')}/{endpoint}",
                data=body,
                headers=self._headers(base_url), method="POST")
            raw, _ = urlopen_with_retry(
                request, timeout=self.timeout, max_retries=self.max_retries,
                label=self.name, error_cls=ChatRequestError,
                opener=urllib.request.build_opener(urllib.request.ProxyHandler({})).open
                if _is_local_http_url(base_url) else urllib.request.urlopen)
        try:
            response = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ChatRequestError(
                f"{self.name} returned non-JSON response: {raw[:120]!r}"
            ) from exc
        if not isinstance(response, dict):
            raise ChatRequestError(f"{self.name} response must be a JSON object")
        if tokenize:
            return response
        self.last_usage = _parse_usage(response.get("usage"))
        timing = dict(response.get("timing") or {})
        record_server_queue(timing.get("queue_seconds", 0))
        self.last_timing = {**timing, "request_seconds": time.perf_counter() - started,
                            "queue_seconds": model_queue_seconds() - queued}
        choices = response.get("choices") or []
        self.last_finish_reason = choices[0].get("finish_reason") if choices else None
        return response

    def _messages(
        self,
        prompt: str,
        images: list[bytes] | None,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        system_prompt = str(self.spec.default_params.get("system_prompt") or "").strip()
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": self._content(prompt, images)})
        return messages

    def _headers(self, base_url: str | None = None) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if not _is_local_http_url(base_url or self.spec.base_url):
            headers["Authorization"] = f"Bearer {self._api_key()}"
        return headers

    def _content(
        self,
        prompt: str,
        images: list[bytes] | None,
    ) -> str | list[dict[str, Any]]:
        if not images:
            return prompt
        content: list[dict[str, Any]] = []
        for image in images:
            encoded = base64.b64encode(image).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{image_media_type(image)};base64,{encoded}"
                    },
                }
            )
        content.append({"type": "text", "text": prompt})
        return content

    def _api_key(self) -> str:
        env_name = self.spec.api_key_env
        api_key = os.environ.get(env_name) if env_name else ""
        if not api_key:
            label = env_name or "the configured API key environment variable"
            raise ValueError(f"Set {label} before using chat backend '{self.name}'")
        return api_key

    def _message_text(self, response: dict[str, Any]) -> str:
        choices = response.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ChatRequestError(f"{self.name} response did not contain choices")
        first = choices[0]
        if not isinstance(first, dict):
            raise ChatRequestError(f"{self.name} response choice must be an object")
        message = first.get("message")
        if not isinstance(message, dict):
            raise ChatRequestError(
                f"{self.name} response choice did not contain a message"
            )
        content = message.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(
                str(item["text"])
                for item in content
                if isinstance(item, dict) and isinstance(item.get("text"), str)
            )
        return str(content)


def _json_payload(text: str) -> dict[str, Any]:
    parsed = _parse_json_text(text)
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list):
        return {"items": parsed}
    return {"response": text}


def _parse_json_text(text: str) -> Any:
    stripped = text.strip()
    # Reasoning can contain example JSON. Never mistake it for the final answer,
    # and never salvage a verdict from an unfinished reasoning block.
    if stripped.casefold().startswith("<think>"):
        end = stripped.casefold().find("</think>")
        if end < 0:
            return None
        stripped = stripped[end + len("</think>") :].strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```(?:json)?\s*", "", stripped, flags=re.IGNORECASE)
        stripped = re.sub(r"\s*```$", "", stripped)
    try:
        return json.loads(stripped)
    except json.JSONDecodeError:
        pass
    # Decode the outermost value, not a row inside an array. In particular,
    # explanatory prose followed by [ {...} ] must remain an array. Do not
    # salvage nested objects from an incomplete outer response.
    starts = [index for token in ("{", "[") if (index := stripped.find(token)) >= 0]
    if starts:
        try:
            parsed, _ = json.JSONDecoder().raw_decode(stripped[min(starts) :])
            return parsed
        except json.JSONDecodeError:
            pass
    return None


def _parse_usage(raw: Any) -> dict[str, int]:
    if not isinstance(raw, dict):
        return {}
    usage: dict[str, int] = {}
    for key in (
        "prompt_tokens",
        "completion_tokens",
        "total_tokens",
        "input_tokens",
        "output_tokens",
    ):
        try:
            value = max(0, int(raw.get(key, 0)))
        except (TypeError, ValueError):
            value = 0
        if value:
            usage[key] = value
    return usage


_RESERVED_CHAT_PARAM_KEYS = {
    "max_retries",
    "response_format",
    "system_prompt",
    "timeout",
    "input_token_price",
    "output_token_price",
}


def _build_chat_backend(
    config: dict[str, Any],
    default_name: str,
) -> ChatCompletionBackend:
    spec = ChatBackendSpec.from_config(
        str(config.get("default", default_name)),
        dict(config),
    )
    return ChatCompletionBackend(
        spec=spec,
        timeout=float(spec.default_params.get("timeout", 120.0)),
        max_retries=int(spec.default_params.get("max_retries", 1)),
    )


def build_signature_llm_backend(config: dict[str, Any]) -> ChatCompletionBackend:
    if "signature_llm" in config:
        return _build_chat_backend(
            dict(config.get("signature_llm", {})),
            "signature_llm",
        )
    if "llm" in config:
        return _build_chat_backend(dict(config.get("llm", {})), "llm")
    return _build_chat_backend(config, "signature_llm")


def build_mllm_backend(config: dict[str, Any]) -> ChatCompletionBackend:
    return _build_chat_backend(config, "mllm")
