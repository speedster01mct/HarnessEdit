"""Official prompt rewriting followed by one shared Generator edit."""
from __future__ import annotations

import copy
import json
import re
import time
from dataclasses import replace
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from harnessedit.backends.chat import ChatBackendSpec, ChatCompletionBackend, _parse_json_text
from harnessedit.backends.image_payloads import image_data_url
from harnessedit.config import load_mapping
from harnessedit.common.paths import atomic_json, digest, project_path, read_json
from harnessedit.serving.pool import load_pool
from harnessedit.execution_progress import report_progress

METHODS = ("qwen-edit-pe", "qwen-edit-prompt", "hunyuan-promptenhancer-edit", "boogu-edit-prompt")
NATIVE_METHODS = ("qwen-edit-pe", "hunyuan-promptenhancer-edit")
LABELS = {"qwen-edit-pe": "Qwen-Image-2.1-PE-I2I", "qwen-edit-prompt": "Qwen-Edit-Prompt", "hunyuan-promptenhancer-edit": "Hunyuan PromptEnhancer-Edit",
          "boogu-edit-prompt": "Boogu-Edit-Prompt (EN)"}
PROMPTS = Path(__file__).with_name("prompts")
HUNYUAN_SYSTEM = "请根据用户的输入图片和编辑指令，参考图片对编辑指令进行改写，要求非编辑区域保持不变。"


def configure(config, method, settings_path="configs/runtime/external_baselines.yaml"):
    if method not in METHODS:
        raise ValueError(f"unknown external baseline: {method}")
    settings = load_mapping(project_path(settings_path))[method]
    values = copy.deepcopy(settings)
    if method == "hunyuan-promptenhancer-edit":
        values["source"] = {"source": "https://huggingface.co/PromptEnhancer/PromptEnhancer-Img2img-Edit",
            "inference": "https://github.com/Hunyuan-PromptEnhancer/PromptEnhancer/blob/main/inference/prompt_enhancer_img2img.py",
            "revision": values["revision"], "sha256": digest(HUNYUAN_SYSTEM.encode())}
        if not values.get("base_urls"):
            raise ValueError("Hunyuan requires dedicated base_urls in external_baselines.yaml")
    else:
        values["source"] = read_json(PROMPTS / "sources.json")["qwen-edit-prompt" if method == "qwen-edit-pe" else method]
        if method != "qwen-edit-pe":
            values["model"] = config.default["mllm"]["model"]
        else:
            values["source"] = {**values["source"], "adaptation": "Official PE-I2I weights, system prompt and thinking-enabled inference."}
        if digest((PROMPTS / values["source"]["file"]).read_bytes()) != values["source"]["sha256"]:
            raise ValueError(f"vendored {method} prompt differs from sources.json")
    default = copy.deepcopy(config.default)
    default["external_baseline"] = {"method": method, "implementation": digest(Path(__file__).read_bytes()), **values}
    return replace(config, default=default)


def backend(config, worker=0):
    from harnessedit.baselines import NATIVE_METHODS
    values = config.default["external_baseline"]
    native = values["method"] in NATIVE_METHODS
    vlm = config.default["mllm"]
    urls = service_urls(values) if native else [vlm["base_url"]]
    url = urls[worker % len(urls)]
    params = {key: values[key] for key in ("max_tokens", "temperature", "top_p", "top_k", "seed") if key in values}
    params["enable_thinking"] = values.get("enable_thinking", False)
    return ChatCompletionBackend(ChatBackendSpec(values["method"], url, values["model"],
        api_key_env=values.get("api_key_env", "") if native else vlm.get("api_key_env", ""), default_params=params),
        timeout=float(values["timeout_seconds"]), max_retries=1)


def service_urls(values):
    replicas = (load_pool() or {}).get("prompt_enhancer", [])
    matches = [item["base_url"] for item in replicas if item["method"] == values["method"] and item["model"] == values["model"]]
    return matches or values["base_urls"]


def check_service(config):
    """Verify the specialized enhancer identity without loading weights or inferring."""
    from harnessedit.baselines import NATIVE_METHODS
    values = config.default["external_baseline"]
    if values["method"] not in NATIVE_METHODS:
        return
    opener = build_opener(ProxyHandler({}))
    for url in dict.fromkeys(service_urls(values)):
        with opener.open(url.rstrip("/").removesuffix("/v1") + "/health", timeout=5) as response:
            health = json.loads(response.read())
            actual = health.get("model")
        if actual != values["model"]:
            raise ValueError(f"prompt enhancer serves {actual!r}; expected {values['model']!r}")
        if values["method"] == "qwen-edit-pe" and health.get("system_prompt_sha256") != values["source"]["sha256"]:
            raise ValueError("Qwen PE checkpoint's system_prompt.txt differs from the configured official prompt")
        if values["method"] == "qwen-edit-pe" and health.get("image_max_pixels") != values["image_max_pixels"]:
            raise ValueError("Qwen PE image_max_pixels differs between configuration and running service")


def messages(request, method):
    if method == "hunyuan-promptenhancer-edit":
        system = HUNYUAN_SYSTEM
        instruction = f"输入图片为:<image>,编辑指令为:{request.text_instruction}"
    else:
        source = read_json(PROMPTS / "sources.json")["qwen-edit-prompt" if method == "qwen-edit-pe" else method]
        system = (PROMPTS / source["file"]).read_text(encoding="utf-8")
        if method == "qwen-edit-pe":
            system = system.strip()
        instruction = request.text_instruction
    content = [{"type": "image_url", "image_url": {"url": image_data_url(image.data)}}
        for image in request.images]
    content.append({"type": "text", "text": instruction})
    if method == "hunyuan-promptenhancer-edit":
        content = [content[-1], *content[:-1]]  # Official input order: text, image.
    system = [{"type": "text", "text": system}] if method == "qwen-edit-pe" else system
    return [{"role": "system", "content": system}, {"role": "user", "content": content}]


def parse_answer(answer, method):
    text = answer.strip()
    if "</think>" in text:
        text = text.partition("</think>")[2].strip()
    elif text.startswith("<think>"):
        raise ValueError("rewrite ended inside a reasoning block")
    metadata = {}
    if method in {"qwen-edit-pe", "qwen-edit-prompt"}:
        parsed = _parse_json_text(text)
        if method == "qwen-edit-pe" and isinstance(parsed, dict) and "rewritten_prompt" not in parsed:
            parsed["rewritten_prompt"] = parsed.get("rewrited_prompt")
        if not isinstance(parsed, dict) or not isinstance(parsed.get("rewritten_prompt"), str):
            raise ValueError("Qwen rewrite must contain a string rewritten_prompt")
        text = parsed["rewritten_prompt"].strip()
        metadata = {key: parsed[key] for key in ("wh_ratio", "ratio_follow") if key in parsed}
    else:
        text = re.sub(r"^```(?:text)?\s*\n(.*?)\n```$", r"\1", text, flags=re.DOTALL).strip()
    if not text:
        raise ValueError("rewritten editing instruction is empty")
    return text, metadata


def rewrite(request, config, run_dir, *, worker=0):
    report_progress('Qwen PE-I2I: rewriting prompt' if config.default['external_baseline']['method'] == 'qwen-edit-pe'
                    else 'Rewriting prompt')
    values = config.default["external_baseline"]
    client = backend(config, worker)
    started = time.perf_counter()
    record = {"method": values["method"], "model": values["model"], "source": values["source"],
              "instruction": request.text_instruction, "image_ids": [image.image_id for image in request.images],
              "parameters": client.spec.default_params, "status": "failed"}
    try:
        record["answer"] = client.think_messages(messages(request, values["method"]))
        if client.last_finish_reason == "length":
            raise ValueError("rewrite reached max_tokens; increase the method's token budget")
        prompt, metadata = parse_answer(record["answer"], values["method"])
        record.update(status="completed", prompt=prompt, output_metadata=metadata)
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        atomic_json(Path(run_dir) / "failure.json", {"failure_stage": "prompt_rewrite", "error": record["error"]})
        raise
    finally:
        record.update(seconds=time.perf_counter() - started, usage=client.last_usage,
                      timing=client.last_timing, finish_reason=client.last_finish_reason,
                      base_url=client.last_base_url)
        atomic_json(Path(run_dir) / "rewrite.json", record)
    return prompt, {"method": values["method"], "model": values["model"], "seconds": record["seconds"],
        "cost": {"vlm_calls": 1, "input_tokens": record["usage"].get("prompt_tokens", 0),
                 "output_tokens": record["usage"].get("completion_tokens", 0)}, "artifact": "rewrite.json"}
