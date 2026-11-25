"""The shared pass-through edit for Direct and raw-router DirectPE."""
from __future__ import annotations

import json
import time
from pathlib import Path

from harnessedit.artifacts import compact_trace_event
from harnessedit.common.paths import atomic_json, atomic_text
from harnessedit.runtime.generator_node import GeneratorNodeError
from harnessedit.schemas import GeneratorInput, InputItem
from harnessedit.serving.pool import model_queue_seconds
from harnessedit.timing import editing_latency
from harnessedit.execution_progress import report_progress


def generator_input(request, prompt, seed):
    return GeneratorInput(prompt, [InputItem(
        image.image_id, "edit_base" if index == 0 else "user_reference", image.data,
        path=image.source_path, producer="user") for index, image in enumerate(request.images)],
        generation_parameters={"seed": seed})


def execute(request, node, run_dir, *, generator, seed=0, choice=None, objective="full", evaluator=None,
            started_at=None, queued_at=None, prompt=None, preparation=None):
    run_dir = Path(run_dir)
    start = time.perf_counter() if started_at is None else started_at
    queued_at = model_queue_seconds() if queued_at is None else queued_at
    inputs = generator_input(request, request.text_instruction if prompt is None else prompt, seed)
    report_progress('Generating image with Qwen-Image-2.1' if generator == 'qwen_image_edit_local'
                    else f'Generating image with {generator}')
    final, error = None, ""
    try:
        invocation = node.run(inputs, run_dir=run_dir)
        trace, cost = invocation.trace, invocation.cost
        final = run_dir / "final_image.png"
        final.write_bytes(invocation.image)
    except GeneratorNodeError as exc:
        trace, cost, error = exc.trace, exc.cost, str(exc)
    route = ({"selected_workflow": "DirectPE", "selected_by": choice.strategy,
              "router_strategy": choice.strategy, "router_id": choice.router_id,
              "selection_reason": choice.reason, "objective": objective} if choice else
             {"selected_workflow": None, "selected_by": "direct_baseline"})
    if preparation:
        route.update(selected_by="external_baseline", method=preparation["method"])
    payload = {"task": request.metadata(), "workflow": "DirectPE" if choice else "Direct Edit",
        "route": route, "execution": {"status": "completed" if final else "failed", "error": error},
        "generator": {"backend": generator, **trace.request},
        "images": {"final": {"path": final.name} if final else None},
        "costs": {"routing": choice.cost.to_dict() if choice else {}, "pe": preparation["cost"] if preparation else {}, "generator": cost.to_dict()},
        "latency": {**editing_latency(time.perf_counter() - start, model_queue_seconds() - queued_at),
                    "generator_seconds": trace.latency, "router_seconds": choice.seconds if choice else 0},
        "outcome": {"valid": False}}
    if preparation:
        payload.update(workflow=preparation["method"], preparation=preparation)
        payload["latency"]["rewrite_seconds"] = preparation["seconds"]
    if final and evaluator:
        from harnessedit.profile.task_profiler import minimal_payload
        from harnessedit.schemas import TaskAnalysis
        analysis = TaskAnalysis.from_dict(minimal_payload(request)["task_analysis"], [i.image_id for i in request.images])
        evaluation = evaluator.evaluate(request.images[0].data, request.text_instruction, final.read_bytes(), analysis, [])
        payload["outcome"] = evaluation.outcome.to_dict()
        payload["costs"]["evaluation"] = evaluation.cost.to_dict()
    events = ([{"stage": "routing", "action": "LLMRouter", **route,
                "cost": choice.cost.to_dict(), "latency": choice.seconds}] if choice else [])
    if preparation:
        events.append({"stage": "pe", "action": preparation["method"], "status": "completed",
                       "artifact": preparation["artifact"], "latency": preparation["seconds"],
                       "cost": preparation["cost"]})
    events.append(compact_trace_event(trace.to_dict()))
    return save_result(run_dir, payload, events)


def save_result(run_dir, payload, events):
    paths = {"run_dir": str(run_dir), "result_path": str(run_dir / "result.json"),
             "trace_path": str(run_dir / "trace.jsonl")}
    if payload["images"]["final"]:
        paths["final_image_path"] = str(run_dir / payload["images"]["final"]["path"])
    atomic_json(run_dir / "result.json", payload)
    atomic_text(run_dir / "trace.jsonl", "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events))
    return payload, paths
