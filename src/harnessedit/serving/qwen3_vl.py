#!/usr/bin/env python3
from __future__ import annotations
from harnessedit.serving.generator_adapters.common import _parse_max_memory, _jsonable_map

import argparse
import base64
import io
import json
import os
import time
import urllib.request
from pathlib import Path
from threading import Lock
from functools import lru_cache
from typing import Any

DEFAULT_PORT = 8011


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve Qwen vision-language models through an OpenAI-compatible API")
    from harnessedit.serving.models import model_path
    parser.add_argument("--model-path", default=str(model_path("Qwen3.5-9B")))
    parser.add_argument("--model-name", default="", help="Served identity; defaults to the model directory name")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--visible-devices", default="0")
    parser.add_argument("--device-map", choices=("auto", "balanced"), default="auto")
    parser.add_argument("--max-memory", default="")
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--attn-implementation", default="sdpa")
    parser.add_argument("--max-new-tokens", type=int, default=768)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--enable-thinking", action=argparse.BooleanOptionalAction, default=False,
                        help="Enable reasoning output; disabled by default for bounded structured responses")
    return parser




def _load_model(args: argparse.Namespace):
    # CUDA_VISIBLE_DEVICES is set in main() before this function imports torch.
    import torch
    import transformers
    from importlib import import_module
    import_module("lmformatenforcer")  # Check serving dependencies before loading weights.

    # New Transformers versions expose the multimodal Auto class; older supported
    # deployments use ImageTextToText. Neither path enables remote code/downloads.
    auto_model = getattr(transformers, "AutoModelForMultimodalLM", None)
    if auto_model is None:
        auto_model = getattr(transformers, "AutoModelForImageTextToText", None)
    if auto_model is None:
        raise RuntimeError("Installed Transformers lacks a multimodal Auto model loader; use a Qwen3.5-compatible serving environment")

    dtype: Any = "auto" if args.dtype == "auto" else getattr(torch, args.dtype)
    load_kwargs: dict[str, Any] = {
        "dtype": dtype,
        "device_map": args.device_map,
        "local_files_only": True,
        "attn_implementation": args.attn_implementation,
    }
    max_memory = _parse_max_memory(args.max_memory)
    if max_memory:
        load_kwargs["max_memory"] = max_memory
    # Resolve the architecture from each checkpoint's local config.json.
    processor = transformers.AutoProcessor.from_pretrained(args.model_path, local_files_only=True)
    model = auto_model.from_pretrained(args.model_path, **load_kwargs)
    model.eval()
    return processor, model, torch




def _decode_image_url(value: Any):
    from PIL import Image

    if isinstance(value, dict):
        value = value.get("url")
    if not isinstance(value, str) or not value.strip():
        raise ValueError("image_url must contain a non-empty url")
    url = value.strip()
    try:
        if url.startswith("data:image/"):
            if "," not in url:
                raise ValueError("invalid image data URL")
            raw = base64.b64decode(url.split(",", 1)[1], validate=True)
        elif url.startswith(("http://", "https://")):
            with urllib.request.urlopen(url, timeout=60) as response:  # noqa: S310 - caller-supplied local VLM input.
                raw = response.read()
        elif url.startswith("file://"):
            raw = Path(url[7:]).read_bytes()
        else:
            raw = Path(url).read_bytes()
        with Image.open(io.BytesIO(raw)) as opened:
            return opened.convert("RGB").copy()
    except (OSError, ValueError) as exc:
        raise ValueError(f"invalid image_url: {exc}") from exc


def _normalize_content(content: Any) -> str | list[dict[str, Any]]:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content or "")
    normalized: list[dict[str, Any]] = []
    for item in content:
        if isinstance(item, str):
            normalized.append({"type": "text", "text": item})
            continue
        if not isinstance(item, dict):
            continue
        item_type = str(item.get("type") or "")
        if item_type in {"text", "input_text"}:
            normalized.append({"type": "text", "text": str(item.get("text") or "")})
        elif item_type in {"image_url", "input_image", "image"}:
            source = item.get("image_url") or item.get("image") or item.get("url")
            normalized.append({"type": "image", "image": _decode_image_url(source)})
    return normalized


def _request_messages(payload: dict[str, Any]) -> list[dict[str, Any]]:
    raw_messages = payload.get("messages")
    if not isinstance(raw_messages, list) or not raw_messages:
        raise ValueError("messages must be a non-empty list")
    messages: list[dict[str, Any]] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            raise ValueError("each message must be an object")
        messages.append(
            {
                "role": str(item.get("role") or "user"),
                "content": _normalize_content(item.get("content")),
            }
        )
    return messages


def _cap_image_pixels(messages, max_pixels):
    from PIL import Image
    for message in messages:
        if not isinstance(message["content"], list):
            continue
        for item in message["content"]:
            if item.get("type") == "image":
                image = item["image"]
                if image.width * image.height > max_pixels:
                    scale = (max_pixels / (image.width * image.height)) ** .5
                    item["image"] = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))), Image.Resampling.LANCZOS)


def _structured_output_messages(messages, response_format):
    if response_format is None:
        return messages
    kind = response_format.get("type") if isinstance(response_format, dict) else None
    if kind == "json_object":
        instruction = "Return exactly one valid JSON object. Do not add markdown or text outside the JSON object."
    elif kind == "json_schema":
        spec = response_format.get("json_schema")
        if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
            raise ValueError("json_schema response_format requires a schema object")
        instruction = ("Return exactly one JSON object matching this schema. Follow required fields, types, "
                       "enums, array limits, and additionalProperties exactly. Do not add markdown or text outside it.\n"
                       "JSON Schema: " + json.dumps(spec["schema"], ensure_ascii=False, separators=(",", ":")))
    else:
        raise ValueError("response_format type must be json_object or json_schema")
    messages = list(messages)
    if messages and messages[0]["role"] == "system":
        messages[0] = {**messages[0], "content": f"{messages[0]['content']}\n\n{instruction}"}
    else:
        messages.insert(0, {"role": "system", "content": instruction})
    return messages


@lru_cache(maxsize=2)
def _enforcer_tokenizer(tokenizer):
    from lmformatenforcer import TokenEnforcerTokenizerData
    # Use the tokenizer interface directly: the library's Transformers adapter
    # imports a tokenizer class whose location changed in Transformers 5.
    zero = tokenizer.encode("0", add_special_tokens=False)[-1]
    special = set(tokenizer.all_special_ids)
    tokens = []
    for index in range(len(tokenizer)):
        if index not in special:
            single = tokenizer.decode([index], clean_up_tokenization_spaces=False)
            after_zero = tokenizer.decode([zero, index], clean_up_tokenization_spaces=False)[1:]
            tokens.append((index, after_zero, len(after_zero) > len(single)))
    def decode(ids):
        return tokenizer.decode(ids, clean_up_tokenization_spaces=False).rstrip('\ufffd')
    return TokenEnforcerTokenizerData(tokens, decode, tokenizer.eos_token_id, False, len(tokenizer))


def _structured_prefix(tokenizer, response_format):
    from lmformatenforcer import JsonSchemaParser, TokenEnforcer
    schema = response_format.get("json_schema", {}).get("schema") if response_format["type"] == "json_schema" else {"type": "object"}
    enforcer = TokenEnforcer(_enforcer_tokenizer(tokenizer), JsonSchemaParser(schema))
    return lambda batch_id, tokens: enforcer.get_allowed_tokens(tokens.tolist()).allowed_tokens


def _generate(processor: Any, model: Any, torch: Any, payload: dict[str, Any], defaults: argparse.Namespace):
    served_model = defaults.model_name or Path(defaults.model_path).name
    if payload.get("model") and Path(str(payload["model"])).name != Path(served_model).name:
        raise ValueError(f"requested model {payload['model']!r}, loaded service serves {served_model!r}")
    messages = _structured_output_messages(_request_messages(payload), payload.get("response_format"))
    official_pe = getattr(defaults, "method", None) == "qwen-edit-pe"
    if official_pe:
        _cap_image_pixels(messages, defaults.image_max_pixels)
    template = payload.get("chat_template_kwargs", {})
    if not isinstance(template, dict):
        raise ValueError("chat_template_kwargs must be an object")
    thinking = template.get("enable_thinking", payload.get("enable_thinking", defaults.enable_thinking))
    preserve = template.get("preserve_thinking", False)
    if type(thinking) is not bool or type(preserve) is not bool:
        raise ValueError("enable_thinking and preserve_thinking must be booleans")
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
        enable_thinking=thinking,
        preserve_thinking=preserve,
    )
    inputs = inputs.to(model.device)
    if official_pe and "mm_token_type_ids" not in inputs and hasattr(processor, "create_mm_token_type_ids"):
        inputs["mm_token_type_ids"] = processor.create_mm_token_type_ids(inputs["input_ids"])
    input_length = int(inputs["input_ids"].shape[-1])
    temperature = float(payload.get("temperature", defaults.temperature))
    generate_kwargs: dict[str, Any] = {
        "max_new_tokens": int(payload.get("max_tokens", defaults.max_new_tokens)),
        "do_sample": temperature > 0,
    }
    if payload.get("response_format"):
        generate_kwargs["prefix_allowed_tokens_fn"] = _structured_prefix(processor.tokenizer, payload["response_format"])
    model_config = getattr(model, "config", None)
    config = getattr(model_config, "text_config", model_config)
    context_limit = getattr(config, "max_position_embeddings", None)
    input_budget = payload.get("max_input_tokens")
    if input_budget is not None and input_length > int(input_budget):
        raise ValueError(f"structured input has {input_length} tokens; max_input_tokens={input_budget}; reduce evidence summary size")
    if context_limit and input_length + generate_kwargs["max_new_tokens"] > context_limit:
        raise ValueError(f"input plus output budget exceeds model context ({context_limit} tokens)")
    if temperature > 0:
        generate_kwargs["temperature"] = temperature
        for key in ("top_p", "top_k"):
            if payload.get(key) is not None:
                generate_kwargs[key] = payload[key]
    if official_pe:
        generate_kwargs["pad_token_id"] = processor.tokenizer.eos_token_id
    if getattr(defaults, "method", None) == "editthinker":
        # The released training checkpoint disables caching in config.json.
        generate_kwargs["use_cache"] = True
    with torch.inference_mode():
        if payload.get("seed") is not None:
            torch.manual_seed(int(payload["seed"]))
        output = model.generate(**inputs, **generate_kwargs)
    generated = output[:, input_length:]
    content = processor.batch_decode(
        generated,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0].strip()
    completion_tokens = int(generated.shape[-1])
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, (list, tuple)) else [eos]
    finish = "length" if completion_tokens >= generate_kwargs["max_new_tokens"] and int(generated[0, -1]) not in eos else "stop"
    return content, {
        "prompt_tokens": input_length,
        "completion_tokens": completion_tokens,
        "total_tokens": input_length + completion_tokens,
    }, finish


def _create_app(processor: Any, model: Any, torch: Any, args: argparse.Namespace) -> Any:
    from fastapi import FastAPI, HTTPException

    app = FastAPI(title="Qwen vision-language OpenAI-compatible service")
    inference_lock = Lock()
    served_model = args.model_name or Path(args.model_path).name

    @app.get("/health")
    def health() -> dict[str, Any]:
        device_map = _jsonable_map(getattr(model, "hf_device_map", {"": model.device}))
        return {
            "status": "ok",
            "model_path": args.model_path,
            "model": served_model,
            "visible_devices": args.visible_devices,
            "device_map": device_map,
            "hf_device_map": device_map,
            "dtype": args.dtype,
            "model_type": getattr(model.config, "model_type", ""),
            "enable_thinking": args.enable_thinking,
            **({"prompt_enhancer_method": args.method} if getattr(args, 'method', None) else {}),
            **({"system_prompt_sha256": args.system_prompt_sha256,
                "image_max_pixels": args.image_max_pixels} if getattr(args, "method", None) == "qwen-edit-pe" else {}),
        }

    def completions_impl(payload: dict[str, Any]) -> dict[str, Any]:
        queued = time.perf_counter()
        try:
            with inference_lock:
                started = time.perf_counter()
                content, usage, finish = _generate(processor, model, torch, payload, args)
                service_seconds = time.perf_counter() - started
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {
            "id": "harnessedit-chat",
            "object": "chat.completion",
            "model": served_model,
            "timing": {"queue_seconds": started - queued, "service_seconds": service_seconds},
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": finish,
                }
            ],
            "usage": usage,
        }

    @app.post("/v1/chat/completions")
    def completions(payload: dict[str, Any]) -> dict[str, Any]:
        return completions_impl(payload)

    @app.post("/chat/completions")
    def completions_alias(payload: dict[str, Any]) -> dict[str, Any]:
        return completions_impl(payload)

    return app


def main(args=None) -> None:
    args = args or _parser().parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = args.visible_devices
    model_path = Path(args.model_path).expanduser()
    if not model_path.is_absolute():
        model_path = Path(__file__).resolve().parents[2] / model_path
    if not model_path.is_dir():
        raise FileNotFoundError(f"model directory does not exist: {model_path}")
    args.model_path = str(model_path.resolve())
    processor, model, torch = _load_model(args)
    import uvicorn

    uvicorn.run(_create_app(processor, model, torch, args), host=args.host, port=args.port, workers=1)


if __name__ == "__main__":
    main()
