"""Shared edit execution, benchmark judgement and atomic feedback for trials."""
from __future__ import annotations
from harnessedit.serving.health import check_services as check_services

__all__ = ["check_services", "judge_state", "judge_backend", "judge_settings",
           "set_routing_objective", "configure_run", "final_image", "evaluate_sample"]

import copy
import math
import time
from dataclasses import replace
from pathlib import Path

from harnessedit.artifacts import expand_run_artifact, finalize_benchmark_result
from harnessedit.backends.chat import ChatBackendSpec, ChatCompletionBackend
from harnessedit.config import with_service_group
from harnessedit.common.costs import method_calls
from harnessedit.common.identity import execution_configuration
from harnessedit.experiments.modes import routing_objective
from harnessedit.common.paths import atomic_json, digest, inside, read_json
from harnessedit.common.sampling import matches_task
from harnessedit.runtime.factory import build_runtime
from harnessedit.serving.pool import model_queue_seconds
from harnessedit.timing import CLOCK, active_seconds, editing_latency




def judge_state(row: dict) -> str:
    if row.get("judge_valid"):
        return "valid"
    return "invalid" if row.get("status") == "completed" else "not_run"


def judge_backend(base, group, settings):
    """Use the dedicated scoring pool for benchmark and warm-up judgments."""
    values = with_service_group(base, group).default["evaluator"]
    spec = ChatBackendSpec("benchmark_judge", values["base_url"], values["model"],
                           api_key_env=values.get("api_key_env", ""),
                           default_params={"temperature": settings.get("temperature", 0),
                                           "max_tokens": settings.get("max_tokens", 4096),
                                           "enable_thinking": settings.get("enable_thinking", False)})
    # Retry ownership is in the Judge; the chat transport makes one attempt.
    return ChatCompletionBackend(spec, timeout=float(settings.get("timeout_seconds", 180)), max_retries=1)


def judge_settings(settings, base, data_identity, split=None):
    """Build the scoring identity, independent of endpoints and test subsets."""
    values = dict(settings["judge"])
    values["model"] = base.default["evaluator"]["model"]
    values["checkpoint_id"] = values["model"]
    values["evaluation_environment"] = {"dataset": data_identity["dataset_sha256"]}
    if split and split["protocol"] == "stratified_holdout":
        values["evaluation_environment"]["split"] = split["sha256"]
    return values


def set_routing_objective(default, objective):
    if objective not in {"quality", "full"}:
        raise ValueError("routing objective must be quality or full")
    default["routing"].setdefault("utility", {})["objective"] = objective


def configure_run(base, group, memory_dir, mode, single_pass, cost_scale=1.0, *, objective=None):
    """Isolate worker configuration, Memory paths and routing ablations."""
    if type(cost_scale) not in (int, float) or not math.isfinite(cost_scale) or cost_scale < 0:
        raise ValueError("routing_cost_scale must be finite and nonnegative")
    config = with_service_group(base, group)
    default, workflows = copy.deepcopy(config.default), copy.deepcopy(config.workflows)
    utility = default["routing"].setdefault("utility", {})
    utility["cost_weights"] = {key: float(value) * cost_scale
                               for key, value in utility.get("cost_weights", {}).items()}
    base_lambda = float(utility.get("latency_weight", 0.0))
    utility["latency_weight"] = base_lambda * cost_scale
    utility["lambda_contract"] = {"base_lambda": base_lambda, "routing_cost_scale": cost_scale,
                                  "effective_lambda": utility["latency_weight"]}
    set_routing_objective(default, objective or routing_objective(mode))
    if single_pass:
        for name, values in workflows.items():
            if name == "VerifyPE":
                values["enabled"] = False
            else:
                values.update(max_generator_calls=1, max_repairs=0, verify_policy="never")
    return replace(config, default=default, workflows=workflows)


def _direct(request, config, run_dir, *, started_at=None, queued_at=None, external_method=None, worker=0):
    from harnessedit.backends.generator import build_generator_backend
    from harnessedit.registries import (
        build_generator_registry,
        build_workflow_registry,
        validate_fixed_generator,
    )
    from harnessedit.runtime.generator_node import GeneratorNode
    from harnessedit.runtime.direct import execute

    run_dir.mkdir(parents=True, exist_ok=False)
    name = config.default["generator"]["name"]
    spec = validate_fixed_generator(build_generator_registry(config.generators), name,
                                    build_workflow_registry(config.workflows))
    node = GeneratorNode(build_generator_backend(spec))
    if external_method == "editthinker":
        from harnessedit.baselines.editthinker import execute as execute_thinker
        return execute_thinker(request, config, node, run_dir, worker=worker,
                               started_at=started_at, queued_at=queued_at)
    prompt, preparation = None, None
    if external_method:
        from harnessedit.baselines.prompt_edit import rewrite
        prompt, preparation = rewrite(request, config, run_dir, worker=worker)
    execute(request, node, run_dir, generator=name, seed=config.default["benchmark_seed"],
            started_at=started_at, queued_at=queued_at, prompt=prompt, preparation=preparation)


def final_image(payload, run_dir):
    """Resolve the final image within its current task directory."""
    value = payload.get("images", {}).get("final")
    value = value.get("path") if isinstance(value, dict) else value
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        # Runtime-created final images live in the task directory, including after relocation.
        path = run_dir / path.name
    else:
        path = inside(run_dir, path)
    return path if path.is_file() else None


def evaluate_sample(sample, *, experiment, seed, order, mode, workflow, config, judge,
         context_id, weights, judge_only=False, runtime=None, prepared=None, trial_rank=None, analysis_cache=None,
         run_directory=None, started_at=None, queued_at=None, worker=0):
    """Resume or execute one edit, judge its output and save the sample index."""
    folder = experiment / "runs" / f"seed-{seed}"
    if mode == "warmup":
        folder /= workflow
    run_dir = run_directory if run_directory is not None else folder / sample.sample_id
    result_path = run_dir / "result.json"
    record_path = run_dir / "sample.json"
    previous = read_json(record_path) if record_path.is_file() else {}
    record = {"benchmark": getattr(judge, "benchmark", "risebench"), "method": f"Fixed-{workflow}" if mode == "fixed" else mode,
              "sample_id": sample.sample_id, "category": sample.evaluation_context["category"],
              **({"subtask": sample.evaluation_context["subtask"]} if "subtask" in sample.evaluation_context else {}),
              "seed": seed, "order_index": order,
              "selected_workflow": workflow or None,
              "result_path": str(result_path.relative_to(experiment)), "cost_scope": "primary_method_only_learning_excluded"}
    if mode == "warmup":
        record.update(requested_workflow=workflow, trial_rank=trial_rank)
    if not result_path.exists():
        if judge_only:
            failed = previous.get("status") in {"failed", "budget_exhausted", "unavailable"}
            return {**record, **previous, "status": previous["status"] if failed else "pending",
                    "phase": "feedback_skipped" if previous.get("phase") == "feedback_skipped" else "pending",
                    "judge_valid": False, "score": None,
                    "error": previous.get("error") or "no saved Generator result to judge"}
        if run_dir.exists():
            failure = run_dir / "failure.json"
            diagnostic = read_json(failure) if failure.is_file() else {}
            return {**record, **previous, "status": "failed",
                    "selected_workflow": diagnostic.get("selected_workflow")
                    or previous.get("selected_workflow") or record["selected_workflow"],
                    "failure_stage": diagnostic.get("failure_stage") or previous.get("failure_stage"),
                    "phase": "feedback_skipped" if previous.get("phase") == "feedback_skipped" else "generated",
                    "judge_valid": False, "score": None,
                    "error": diagnostic.get("error")
                    or previous.get("error") or "interrupted generation or missing result; restore history or use a new experiment"}
        started_at = time.perf_counter() if started_at is None else started_at
        queued_at = model_queue_seconds() if queued_at is None else queued_at
        try:
            request = sample.request()
            from harnessedit.baselines import METHODS as EXTERNAL_METHODS
            if mode == "direct" or mode in EXTERNAL_METHODS:
                _direct(request, config, run_dir, started_at=started_at, queued_at=queued_at,
                        external_method=mode if mode in EXTERNAL_METHODS else None, worker=worker)
            else:
                runtime = runtime or build_runtime(config, requested_workflow=workflow, evaluation_context_id=context_id)
                if (prepared is None and analysis_cache is not None and runtime.router.strategy != "llm"
                        and config.default.get("routing", {}).get("latency", {}).get("reuse_analysis", False)):
                    from harnessedit.experiments.engine.analysis_cache import prepare_analysis
                    prepared = prepare_analysis(runtime, request, *analysis_cache)
                runtime.run(request, output_dir=str(run_dir.parent), artifact_dir=str(run_dir), workflow_name=workflow or None,
                            seed=config.default.get("benchmark_seed", seed) if config is not None else seed,
                            evaluate_outcome=False, prepared=prepared,
                            started_at=started_at, queued_at=queued_at)
        except Exception as exc:
            timing = editing_latency(time.perf_counter() - started_at, model_queue_seconds() - queued_at)
            record.update(status="failed", phase="generated", error=f"{type(exc).__name__}: {exc}",
                          method_seconds=timing["method_seconds"],
                          queue_seconds=timing["queue_seconds"], latency_clock=CLOCK)
            failure = run_dir / "failure.json"
            if failure.is_file():
                diagnostic = read_json(failure)
                record.update(selected_workflow=diagnostic.get("selected_workflow") or record["selected_workflow"],
                              failure_stage=diagnostic.get("failure_stage"))
            if not failure.is_file():
                atomic_json(failure, {"failure_stage": record.get("failure_stage") or "execution_setup",
                                      "selected_workflow": record["selected_workflow"], "error": record["error"]})
            atomic_json(record_path, record)
            return record
    payload = expand_run_artifact(read_json(result_path), result_path)
    task = payload.get("task", {})
    if not matches_task(sample, task):
        raise ValueError("saved edit belongs to a different task/input")
    costs = payload.get("costs", {})
    latency = payload.get("latency", {})
    record.update(status=payload["execution"]["status"], phase="generated",
                  selected_workflow=payload.get("route", {}).get("selected_workflow"),
                  executed_workflow=payload.get("workflow"),
                  fallback_reasons=payload.get("execution", {}).get("fallback_reasons", []),
                  method_cost=None, method_calls=method_calls(costs),
                  method_seconds=active_seconds(latency),
                  queue_seconds=latency.get("queue_seconds"), latency_clock=CLOCK,
                  analysis_reused=latency.get("analysis_reused", False))
    if not previous:
        from harnessedit.router.latency import LatencyModel
        if runtime is not None:
            model = runtime.router.latency
        else:
            name = config.default["generator"]["name"]
            context = {"generator": config.generators[name].get("model"),
                       "generator_revision": config.generators[name].get("revision", "local"),
                       "vlm": config.default.get("mllm", {}).get("model"),
                       "method": digest(execution_configuration(config))}
            model = LatencyModel(config.default["routing"], context)
        model.observe_run(payload, run_dir)
    if payload.get("route", {}).get("retrieval_summary"):
        record["retrieval_summary"] = payload["route"]["retrieval_summary"]
    image = final_image(payload, run_dir)
    if image is not None and record["status"] == "completed":
        record["final_image_path"] = str(image.relative_to(experiment))
        judge_started, judge_queued = time.perf_counter(), model_queue_seconds()
        evaluation = judge.evaluate(sample, image, run_dir / "judge.json")
        # Editing latency was finalized by the runtime before this independent Judge.
        # Keep evaluation and its queue separately; never add them to method_seconds.
        judge_wait = max(0., model_queue_seconds() - judge_queued)
        record.update(judge_seconds=previous.get("judge_seconds",
                          max(0., time.perf_counter() - judge_started - judge_wait)),
                      judge_queue_seconds=previous.get("judge_queue_seconds", judge_wait))
        finalize_benchmark_result(result_path, evaluation, cost=record["method_cost"], calls=record["method_calls"])
        record.update(judge_valid=evaluation.valid, score=evaluation.score,
                      judge_error=evaluation.error or None, phase="judged" if evaluation.valid else "generated")
    else:
        if record["status"] == "completed":
            record["status"] = "failed"
        record.update(judge_valid=False, score=None)
        record["error"] = payload["execution"].get("error") or "no usable final image"
    if previous.get("phase") in {"committed", "feedback_skipped"}:
        # Supplementary judgement changes reports, never past Online feedback.
        record["phase"] = previous["phase"]
    atomic_json(record_path, record)
    return record
