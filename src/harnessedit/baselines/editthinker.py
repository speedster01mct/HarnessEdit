"""Official EditThinker feedback/rewrite loop over a shared editing Generator."""
from __future__ import annotations

import copy
import math
import re
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

from harnessedit.artifacts import compact_trace_event
from harnessedit.backends.chat import _parse_json_text
from harnessedit.backends.image_payloads import image_data_url
import harnessedit.baselines.prompt_edit as prompt_edit
from harnessedit.config import load_mapping
from harnessedit.common.paths import atomic_json, digest, project_path
from harnessedit.runtime.direct import generator_input, save_result
from harnessedit.runtime.generator_node import GeneratorNodeError
from harnessedit.schemas import GeneratorCost
from harnessedit.serving.pool import model_queue_seconds
from harnessedit.timing import editing_latency
from harnessedit.execution_progress import report_progress

CODE_REVISION = "803d1a7980de11db8f39c84cd27f954bd9745d5a"
PROMPT_URL = f"https://raw.githubusercontent.com/appletea233/EditThinker/{CODE_REVISION}/inference/prompt_template.txt"
PROMPT_SHA256 = "b9f979b53c475963765f65a01312ebe2cb273077499cacd019ed1a0d19ab52c4"


def configure(config, settings_path):
    values = copy.deepcopy(load_mapping(project_path(settings_path))["editthinker"])
    prompt = project_path(values.pop("prompt_path"))
    if not prompt.is_file():
        raise FileNotFoundError(f"EditThinker official prompt not found: {prompt}; restore the bundled file described in EDITTHINKER.md")
    template = prompt.read_text(encoding="utf-8")
    if digest(prompt.read_bytes()) != PROMPT_SHA256:
        raise ValueError("EditThinker prompt differs from the pinned official prompt; see EDITTHINKER.md")
    for field in ("max_edit_turns", "feedback_attempts", "max_tokens"):
        if type(values[field]) is not int or values[field] < 1:
            raise ValueError(f"editthinker.{field} must be a positive integer")
    default = copy.deepcopy(config.default)
    default["external_baseline"] = {"method": "editthinker", **values, "prompt_template": template,
        "implementation": digest([Path(__file__).read_text(), Path(prompt_edit.__file__).read_text()]),
        "source": {"repository": "https://github.com/appletea233/EditThinker", "code_revision": CODE_REVISION,
                   "prompt_url": PROMPT_URL, "sha256": PROMPT_SHA256}}
    return replace(config, default=default)


def messages(request, edited_image, prompt, template):
    text = template.replace("<image>", "").replace("{original_instruction}", request.text_instruction)
    text = text.replace("{rewritten_prompt}", prompt)
    return [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": image_data_url(request.images[0].data)}},
        {"type": "image_url", "image_url": {"url": image_data_url(edited_image)}},
        {"type": "text", "text": text}]}]


def parse_answer(answer, previous_prompt):
    # The native checkpoint emits reasoning, two 0–10 scores, then the next prompt.
    content = answer.rpartition("</think>")[2] if "</think>" in answer else answer
    scores = re.search(r"<score>(.*?)</score>", content, re.DOTALL)
    rewritten = re.search(r"<answer>(.*?)</answer>", content, re.DOTALL)
    if not scores or not rewritten:
        raise ValueError("EditThinker must return <score> and <answer> blocks")
    values = _parse_json_text(scores.group(1))
    score = {}
    for key in ("semantic", "quality"):
        value = values.get(key) if isinstance(values, dict) else None
        if isinstance(value, list) and len(value) == 1:
            value = value[0]
        if isinstance(value, str):
            value = float(value)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 10:
            raise ValueError(f"EditThinker {key} must be a score between 0 and 10")
        score[key] = float(value)
    prompt = rewritten.group(1).strip()
    # Match upstream's score/unchanged-prompt stopping rule, including an empty answer.
    satisfied = not prompt or prompt == previous_prompt.strip() or min(score.values()) >= 8
    return {"scores": score, "is_satisfied": satisfied,
            "next_prompt": previous_prompt if satisfied else prompt}


def feedback(request, image, prompt, config, client, costs, record):
    values = config.default["external_baseline"]
    record["attempts"] = []
    for _ in range(values["feedback_attempts"]):
        attempt = {"status": "failed"}
        started = time.perf_counter()
        try:
            attempt["answer"] = client.think_messages(messages(request, image, prompt, values["prompt_template"]))
            if client.last_finish_reason == "length":
                raise ValueError("EditThinker reached max_tokens before finishing its feedback")
            decision = parse_answer(attempt["answer"], prompt)
            attempt["status"] = "completed"
            record.update(decision)
            return decision
        except Exception as exc:
            attempt["error"] = f"{type(exc).__name__}: {exc}"
        finally:
            attempt.update(seconds=time.perf_counter() - started, usage=dict(client.last_usage),
                timing=dict(client.last_timing), finish_reason=client.last_finish_reason, base_url=client.last_base_url)
            record["attempts"].append(attempt)
            costs.update(vlm_calls=1, input_tokens=client.last_usage.get("prompt_tokens", 0),
                         output_tokens=client.last_usage.get("completion_tokens", 0))
    raise ValueError("EditThinker feedback failed: " + record["attempts"][-1]["error"])


def execute(request, config, node, run_dir, *, worker=0, started_at=None, queued_at=None):
    start = time.perf_counter() if started_at is None else started_at
    queued = model_queue_seconds() if queued_at is None else queued_at
    values = config.default["external_baseline"]
    if len(request.images) != 1:
        raise ValueError("Official EditThinker evaluates one source image per editing task")
    client = prompt_edit.backend(config, worker)
    costs, generation_cost = Counter(), GeneratorCost()
    turns, events = [], []
    image, final, last_request = None, None, {}
    prompt, error, stop_reason = request.text_instruction, "", "max_edit_turns"
    history = {"method": "editthinker", "model": values["model"], "source": values["source"],
        "parameters": client.spec.default_params, "max_edit_turns": values["max_edit_turns"],
        "instruction": request.text_instruction, "stop_reason": "running", "turns": turns}
    def save_history():
        atomic_json(run_dir / "editthinker.json", history)
    save_history()
    stage = "editthinker_feedback"
    try:
        for turn in range(values["max_edit_turns"]):
            if turn:
                stage = "editthinker_feedback"
                report_progress(f'EditThinker: feedback after generation {turn}')
                check = turns[-1]["feedback"] = {}
                decision = feedback(request, image, prompt, config, client, costs, check)
                save_history()
                events.append({"stage": "pe", "action": "EditThinkerFeedback", "turn": turn,
                               "is_satisfied": decision["is_satisfied"], "scores": decision["scores"],
                               "artifact": "editthinker.json"})
                if decision["is_satisfied"]:
                    stop_reason = "satisfied"
                    break
                prompt = decision["next_prompt"]
            stage = "generator_execution"
            report_progress(f'EditThinker: generation {turn + 1}/{values["max_edit_turns"]}')
            current = {"turn": turn + 1, "status": "failed"}
            turns.append(current)
            result = node.run(generator_input(request, prompt, config.default["benchmark_seed"]),
                              run_dir=run_dir, attempt_index=turn)
            generation_cost += result.cost
            image, last_request = result.image, result.trace.request
            output = run_dir / "turns" / f"turn_{turn + 1}.png"
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(image)
            current.update(status="completed", generator=last_request, image=str(output.relative_to(run_dir)),
                           seconds=result.trace.latency)
            events.append(compact_trace_event(result.trace.to_dict()))
            save_history()
        output = run_dir / "final_image.png"
        output.write_bytes(image)
        final = output
    except Exception as exc:
        error, stop_reason = f"{type(exc).__name__}: {exc}", "failed"
        if isinstance(exc, GeneratorNodeError):
            generation_cost += exc.cost
            last_request = exc.trace.request
            turns[-1].update(generator=last_request, error=str(exc), seconds=exc.trace.latency)
            events.append(compact_trace_event(exc.trace.to_dict()))
        atomic_json(run_dir / "failure.json", {"failure_stage": stage, "error": error})
    generator_seconds = sum(turn.get("seconds", 0) for turn in turns)
    feedback_seconds = sum(attempt["seconds"] for turn in turns
                           for attempt in turn.get("feedback", {}).get("attempts", []))
    history["stop_reason"] = stop_reason
    save_history()
    payload = {"task": request.metadata(), "workflow": "editthinker",
        "route": {"selected_workflow": None, "selected_by": "external_baseline", "method": "editthinker"},
        "execution": {"status": "completed" if final else "failed", "error": error},
        "generator": {"backend": config.default["generator"]["name"], **last_request},
        "images": {"final": {"path": final.name} if final else None},
        "costs": {"routing": {}, "pe": dict(costs), "generator": generation_cost.to_dict()},
        "latency": {**editing_latency(time.perf_counter() - start, model_queue_seconds() - queued),
                    "generator_seconds": generator_seconds, "feedback_seconds": feedback_seconds},
        "preparation": {"method": "editthinker", "artifact": "editthinker.json", "stop_reason": stop_reason,
                        "generation_turns": generation_cost.edit_calls, "feedback_calls": costs["vlm_calls"]},
        "outcome": {"valid": False}}
    return save_result(run_dir, payload, events)
