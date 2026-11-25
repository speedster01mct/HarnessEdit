from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from harnessedit.timing import CLOCK

from harnessedit.backends.image_payloads import image_media_type
from harnessedit.schemas import (
    EvaluationTrace,
    OutcomeEvaluation,
    PECost,
    ProfilerOutput,
    TaskRequest,
    WorkflowResult,
    validate_task_id,
)


def write_failure_artifact(
    *,
    request: TaskRequest,
    run_dir: Path,
    stage: str,
    error: Exception,
    requested_workflow: str | None,
    selected_workflow: str | None,
) -> Path:
    """Save a small diagnostic when execution fails before normal artifacts exist."""
    path = run_dir / "failure.json"
    path.write_text(
        json.dumps(
            {
                "task": request.metadata(),
                "status": "failed",
                "failure_stage": stage,
                "error": f"{type(error).__name__}: {error}",
                "requested_workflow": requested_workflow,
                "selected_workflow": selected_workflow,
                "routing_cost": error.routing_cost.to_dict()
                if getattr(error, "routing_cost", None) is not None
                else {},
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def write_run_artifacts(
    *,
    request: TaskRequest,
    profiler_output: ProfilerOutput,
    profile_buckets: Any,
    route_decision: Any,
    workflow_result: WorkflowResult,
    outcome: OutcomeEvaluation,
    evaluation_cost: PECost,
    evaluation_trace: EvaluationTrace,
    output_dir: str | Path,
    end_to_end_seconds: float,
    exploration: dict[str, Any] | None = None,
    system_error: dict[str, Any] | None = None,
    artifact_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    validate_task_id(request.task_id)
    run_dir = Path(artifact_dir) if artifact_dir is not None else Path(output_dir) / request.task_id
    run_dir.mkdir(parents=True, exist_ok=True)
    result_path = run_dir / "result.json"
    details_path = run_dir / "details.json"
    trace_path = run_dir / "trace.jsonl"
    input_records: list[dict[str, Any]] = []
    paths = {
        "run_dir": str(run_dir),
        "result_path": str(result_path),
        "details_path": str(details_path),
        "trace_path": str(trace_path),
    }
    for index, image in enumerate(request.images):
        suffix = {
            "image/jpeg": ".jpg",
            "image/png": ".png",
            "image/webp": ".webp",
            "image/gif": ".gif",
        }.get(image_media_type(image.data), ".img")
        input_path = next(
            (
                Path(item["path"])
                for trace in workflow_result.generator_traces
                for item in trace.request.get("images", [])
                if item.get("image_id") == image.image_id
                and item.get("path")
                and Path(item["path"]).is_file()
                and Path(item["path"]).read_bytes() == image.data
            ),
            run_dir / f"input_{index}{suffix}",
        )
        if not input_path.is_file():
            input_path.write_bytes(image.data)
        input_records.append(
            {
                "image_id": image.image_id,
                "path": str(input_path),
            }
        )
        paths[f"input_{index}_path"] = str(input_path)
    final_record: dict[str, Any] | None = None
    final_path = run_dir / "final_image.png"
    if workflow_result.final_image:
        final_path.write_bytes(workflow_result.final_image)
        final_record = {
            "path": str(final_path),
        }
        paths["final_image_path"] = str(final_path)
    route = route_decision.to_dict()
    compact_route = _compact_route(route)
    compact_route["recipe_id"] = route_decision.selected_estimate.plan.get("recipe_id")
    compact_route["execution_context"] = route.get("execution_context", {})
    factors = route_decision.selected_estimate.prior_breakdown
    if route_decision.selected_by not in {"llm", "mlp"}:
        compact_route["prior_profile"] = next((reason.split("=", 1)[1] for reason in route_decision.selected_estimate.reasons
                                               if reason.startswith("prior_profile=")), "generic")
        compact_route["domain_adjustment"] = factors.get("domain_adjustment", 0)
    pe_images: list[dict[str, Any]] = []
    if workflow_result.structure_condition:
        pe_images.append(
            _compact_pe_image(workflow_result.structure_condition.image.to_dict())
        )
    evidence_items = [item.to_dict() for item in workflow_result.evidence_items]
    evidence_manifest = run_dir / "evidence" / "search_evidence.json"
    if evidence_manifest.is_file():
        paths["search_evidence_path"] = str(evidence_manifest)
    workflow_steps = [
        {
            **_selected_fields(
                compact_trace_event(item.to_dict()),
                ("stage", "action", "status", "attempt"),
            ),
            "trace_line": index + 3,
        }
        for index, item in enumerate(workflow_result.trace)
        if getattr(item, "stage", "") in {"primitive", "workflow_control"}
    ]
    payload = {
        "task": request.metadata(),
        "task_profile": profiler_output.task_profile.to_dict(),
        "task_analysis": profiler_output.task_analysis.to_dict(),
        "profile_buckets": profile_buckets.to_dict(),
        "task_signature": {
            "needs": profiler_output.signature_result.to_dict()["needs"],
            "verification_focus": profiler_output.signature_result.to_dict()[
                "verification_focus"
            ],
        },
        "route": compact_route,
        "workflow": workflow_result.workflow,
        "workflow_outputs": _workflow_outputs(
            workflow_result,
            evidence_items,
            evidence_manifest if evidence_manifest.is_file() else None,
        ),
        "generator": _compact_generator(workflow_result),
        "outcome": outcome.to_dict(),
        "costs": {
            "routing": profiler_output.routing_cost.to_dict(),
            "pe": workflow_result.pe_cost.to_dict(),
            "generator": workflow_result.generator_cost.to_dict(),
            "evaluation": evaluation_cost.to_dict(),
        },
        "latency": {
            "clock": CLOCK,
            "method_seconds": workflow_result.latency_record.method_seconds,
            "queue_seconds": workflow_result.latency_record.queue_seconds,
            "analysis_reused": profiler_output.trace.status == "reused",
            "profiling_seconds": workflow_result.latency_record.profiling_seconds,
            "router_seconds": workflow_result.latency_record.router_seconds,
            "workflow_pe_seconds": workflow_result.latency_record.workflow_pe_seconds,
            "generator_seconds": workflow_result.latency_record.generator_seconds,
            "evaluation_seconds": evaluation_trace.latency,
            "end_to_end_seconds": end_to_end_seconds,
        },
        "execution": {
            "status": workflow_result.status,
            "error": workflow_result.error,
            "repair_count": workflow_result.repair_count,
            "primitive_sequence": [
                item.primitive
                for item in workflow_result.trace
                if getattr(item, "stage", "") == "primitive"
            ],
            "applied_primitives": [
                item.primitive
                for item in workflow_result.trace
                if getattr(item, "stage", "") == "primitive"
                and getattr(item, "status", "") in {"completed", "partial"}
            ],
            "steps": workflow_steps,
            "enhancements": _enhancement_summary(workflow_result),
        },
        "images": {
            "inputs": input_records,
            "evidence": [
                _selected_fields(item, ("kind", "role", "local_path"))
                for item in evidence_items
                if item.get("kind") == "image"
            ],
            "pe": pe_images,
            "final": final_record,
        },
        "system_error": system_error,
    }
    if exploration:
        payload["exploration"] = exploration
    payload, details = _split_run_record(payload)
    details["analysis_adjustments"] = {key: profiler_output.trace.details[key]
        for key in ("signature_calibration", "profile_normalization", "analysis_recovery")
        if profiler_output.trace.details.get(key)}
    if len(workflow_result.generator_traces) > 1:
        details["generator_attempts"] = [
            {
                "attempt": item.attempt_index + 1,
                "status": item.status,
                "error": item.error,
                **item.request,
            }
            for item in workflow_result.generator_traces
        ]
    initial = run_dir / "initial_image.png"
    if initial.is_file():
        payload["images"]["initial"] = {"path": str(initial)}
    if not workflow_result.generator_traces and workflow_result.generator_input:
        details["prepared_generator_input"] = workflow_result.generator_input.to_dict()
    payload["details_path"] = details_path.name
    details_path.write_text(
        json.dumps(details, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    events: list[dict[str, Any]] = [
        compact_trace_event(profiler_output.trace.to_dict())
    ]
    events.append(
        {
            "stage": "router",
            "action": "SelectWorkflow",
            "status": "completed",
            "selected_workflow": compact_route["selected_workflow"],
            "selected_by": compact_route["selected_by"],
            "summary": compact_route["selection_reason"],
            "result_field": "route",
            "guidance_timing": route_decision.decision_evidence.get("guidance_timing"),
        }
    )
    events.extend(
        compact_trace_event(item.to_dict() if hasattr(item, "to_dict") else dict(item))
        for item in workflow_result.trace
    )
    events.append(compact_trace_event(evaluation_trace.to_dict()))
    with trace_path.open("w", encoding="utf-8") as handle:
        for event in events:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")
    return payload, paths


def finalize_benchmark_result(result_path: Path, evaluation: Any, *, cost: float, calls: int) -> None:
    """Replace the deferred outcome, without copying Judge answers into run traces."""
    from harnessedit.common.paths import atomic_json

    payload = json.loads(result_path.read_text(encoding="utf-8"))
    payload["outcome"] = {
        "benchmark": evaluation.benchmark, "valid": evaluation.valid,
        "score": evaluation.score, "learning_reward": evaluation.learning_reward,
        "evaluation_context_id": evaluation.evaluation_context_id,
        "judge_path": "judge.json",
        **({"error": evaluation.error} if evaluation.error else {}),
    }
    payload["cost_scope"] = "primary_method_only_learning_excluded"
    payload["method_cost"] = cost
    payload["method_calls"] = calls
    payload.get("costs", {}).pop("evaluation", None)
    atomic_json(result_path, payload)
    trace_path = result_path.with_name("trace.jsonl")
    if trace_path.is_file():
        from harnessedit.common.paths import atomic_text
        events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        events = [event for event in events if event.get("stage") not in {"evaluator", "evaluation", "benchmark_judge"}]
        events.append({"stage": "benchmark_judge", "status": "completed" if evaluation.valid else "invalid",
                       "score": evaluation.score, "details_path": "judge.json"})
        atomic_text(trace_path, "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events))


def expand_run_artifact(
    payload: dict[str, Any], result_path: str | Path
) -> dict[str, Any]:
    """Read optional diagnostics for learning; legacy standalone results still work."""
    if not payload.get("details_path") or "task_signature" in payload:
        return payload
    path = Path(result_path).parent / payload["details_path"]
    details = json.loads(path.read_text(encoding="utf-8"))
    expanded = {**details, **payload}
    for key in ("task", "route", "execution", "images"):
        expanded[key] = {**details.get(key, {}), **payload.get(key, {})}
    return expanded


def _split_run_record(payload: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """Keep the reader's overview small without discarding routing/PE diagnostics."""
    overview = dict(payload)
    details = {
        key: overview.pop(key)
        for key in (
            "task_profile", "task_analysis", "profile_buckets", "task_signature",
            "workflow_outputs",
        )
    }
    details["task"] = _selected_fields(payload["task"], ("images", "input_roles"))
    overview["task"] = _selected_fields(payload["task"], ("task_id", "text_instruction"))
    route_keys = (
        "selected_workflow", "selected_by", "selection_reason", "resolved_bucket",
        "primary_workflow", "explored", "exploration_probability", "exploration_reason",
        "snapshot_id", "knowledge_id", "prefix_sha256", "matched_rule_ids", "matched_case_ids", "objective", "recipe_id",
        "prior_recommendation", "decision_basis", "memory_category", "retrieval_summary",
        "prior_profile", "domain_adjustment", "router_strategy", "router_id",
    )
    overview["route"] = _selected_fields(payload["route"], route_keys)
    details["route"] = {
        key: value for key, value in payload["route"].items() if key not in route_keys
    }
    details["execution"] = {
        key: payload["execution"][key] for key in ("steps", "applied_primitives")
    }
    overview["execution"] = _selected_fields(
        payload["execution"],
        ("status", "error", "primitive_sequence", "repair_count", "fallback_reasons", "enhancements"),
    )
    details["images"] = {
        key: payload["images"][key] for key in ("evidence", "pe")
        if payload["images"][key]
    }
    overview["images"] = {
        "inputs": [
            _selected_fields(item, ("image_id", "path"))
            for item in payload["images"]["inputs"]
        ],
        "final": _selected_fields(payload["images"]["final"], ("path",))
        if payload["images"]["final"] else None,
    }
    if overview.get("system_error") is None:
        overview.pop("system_error", None)
    return {
        key: overview[key]
        for key in (
            "task", "route", "workflow", "execution", "generator", "images",
            "outcome", "costs", "latency", "exploration", "system_error",
        )
        if key in overview
    }, details


def artifact_contains_image_payload(path: str | Path) -> bool:
    text = Path(path).read_text(encoding="utf-8").casefold()
    return "data:image" in text or "b64_json" in text or ";base64," in text


def _compact_route(route: dict[str, Any]) -> dict[str, Any]:
    if route.get("selected_by") in {"llm", "mlp"}:
        evidence = route["decision_evidence"]
        return {"selected_workflow": route["selected_workflow"], "selected_by": route["selected_by"],
                "router_strategy": evidence["router_strategy"], "router_id": evidence["router_id"],
                "selection_reason": evidence["decision_reason"], "objective": route["objective"],
                "candidates": route["candidates"], "filtered_candidates": route["filtered_candidates"],
                "selected_estimate": route["selected_estimate"], "execution_context": route["execution_context"]}
    if route.get("decision_evidence"):
        evidence = route["decision_evidence"]
        return {"selected_workflow": route["selected_workflow"], "selected_by": route["selected_by"],
            "prior_recommendation": evidence.get("prior_recommendation") or evidence.get("anchor_workflow") or route["primary_workflow"],
            "decision_basis": evidence.get("decision_basis", "mixed" if evidence.get("matched_rule_ids") or evidence.get("matched_case_ids") else "task"),
            "selection_reason": evidence["decision_reason"], "objective": route["objective"],
            "knowledge_id": evidence["knowledge_id"], "prefix_sha256": evidence["prefix_sha256"],
            "snapshot_id": evidence.get("snapshot_id"), "matched_case_ids": evidence.get("matched_case_ids", []),
            "memory_category": evidence.get("memory_category"),
            "retrieval_summary": evidence.get("retrieval_summary"),
            "execution_context": evidence["execution_context"], "matched_rule_ids": evidence["matched_rule_ids"],
            "recipe_id": evidence["plan"].get("recipe_id"), "execution_guidance": evidence.get("execution_guidance", ""),
            **{key: evidence[key] for key in ("composition_status", "composition_context", "guidance_error", "guidance_timing") if key in evidence},
            "selected_estimate": {"workflow": route["selected_workflow"], **evidence["plan"]},
            "candidates": route["candidates"], "filtered_candidates": route["filtered_candidates"],
            "fixed_generator": route["fixed_generator"]}
    selected = str(route.get("selected_workflow") or "")
    selected_by = str(route.get("selected_by") or "router")
    primary = str(route.get("primary_workflow") or selected)
    explored = bool(route.get("explored", False))
    raw_candidates = list(route.get("candidates") or [])
    candidates = [
        _compact_candidate(item, selected=selected) for item in raw_candidates
    ]
    raw_selected = next(
        (item for item in raw_candidates if item.get("workflow") == selected),
        dict(route.get("selected_estimate") or {}),
    )
    selected_estimate = _compact_selected_estimate(raw_selected)
    if selected_by == "manual":
        reason = "explicit workflow requested by the user"
    elif selected_by == "warmup_top3":
        reason = f"pre-generation Warm-up Top-3 shortlist selected {selected}"
    elif explored:
        reason = f"exploration selected {selected} instead of primary {primary}"
    elif selected == primary:
        reason = "highest task-prior utility among executable workflows"
    else:
        reason = f"router selected {selected}; primary candidate was {primary}"
    return {
        "selected_workflow": selected,
        "selected_by": selected_by,
        "selection_reason": reason,
        "primary_workflow": primary,
        "explored": explored,
        "exploration_probability": float(
            route.get("exploration_probability", 0.0) or 0.0
        ),
        "exploration_reason": route.get("exploration_reason") or "",
        "selected_estimate": selected_estimate,
        "candidates": candidates,
        "filtered_candidates": route.get("filtered_candidates", {}),
        "capability_warnings": route.get("capability_warnings", []),
        "fixed_generator": route.get("fixed_generator"),
        "random_seed": route.get("random_seed"),
        "objective": route.get("objective", "full"),
    }


def _compact_candidate(value: dict[str, Any], *, selected: str) -> dict[str, Any]:
    return {"workflow": value["workflow"], "selected": value["workflow"] == selected,
            "utility": value.get("prior_utility"), "factors": value.get("prior_breakdown", {}),
            "plan": value.get("plan", {}), "reasons": value.get("reasons", [])}


def _compact_selected_estimate(value: dict[str, Any]) -> dict[str, Any]:
    return {"workflow": value.get("workflow"), **value.get("plan", {}),
            "prior": value.get("prior_utility"), "selection_factors": value.get("reasons", [])}


def _enhancement_summary(result: WorkflowResult) -> dict[str, Any]:
    """Coverage and actual reference use; detailed attempts stay in their existing files."""
    summary: dict[str, Any] = {}
    for primitive in ("SearchEvidence", "ConstructStructure"):
        trace = next((item for item in reversed(result.trace) if getattr(item, "primitive", "") == primitive), None)
        if trace is None:
            continue
        if primitive == "SearchEvidence":
            coverage = dict(trace.details.get("coverage") or {})
            summary[primitive] = {"status": coverage.get("status", trace.status),
                                  "covered": coverage.get("covered_conditions", []),
                                  "missing": [item["condition_id"] for item in coverage.get("missing_conditions", [])]}
        else:
            condition = result.structure_condition
            uploads = result.generator_traces[-1].request.get("images", []) if result.generator_traces else []
            used = condition is not None and any(item.get("producer") == primitive for item in uploads)
            generated = bool(result.generator_traces and result.generator_traces[-1].status == "completed")
            summary[primitive] = {"status": ("applied" if used and generated else "prepared") if condition else trace.status,
                                  "goals": condition.spec.get("target_goal_ids", []) if condition else []}
            if not condition:
                summary[primitive].update(_selected_fields(trace.details, ("failure_stage", "validation_path")))
                if trace.error:
                    summary[primitive]["error"] = trace.error
    return summary


def _compact_generator(workflow_result: WorkflowResult) -> dict[str, Any]:
    traces = workflow_result.generator_traces
    trace = traces[-1] if traces else None
    return {
        "backend": workflow_result.generator,
        "status": trace.status if trace else "not_called",
        "call_count": len(traces),
        "attempt": trace.attempt_index + 1 if trace else None,
        "final_image_attempt": next(
            (item.attempt_index + 1 for item in reversed(traces) if item.status == "completed"),
            None,
        ) if workflow_result.final_image else None,
        "prompt": None,
        "images": [],
        "parameters": {},
        **(trace.request if trace else {}),
    }


def _workflow_outputs(
    workflow_result: WorkflowResult,
    evidence_items: list[dict[str, Any]],
    evidence_manifest: Path | None,
) -> dict[str, Any]:
    outputs: dict[str, Any] = {}
    assembly = _last_primitive_details(workflow_result, "AssembleInput")
    if assembly:
        outputs["assembly"] = _selected_fields(assembly, ("assembly_mode", "guard_count"))
    if workflow_result.hybrid_plan:
        outputs["hybrid_plan"] = workflow_result.hybrid_plan.to_dict()
    if workflow_result.target_bindings:
        outputs["target_bindings"] = workflow_result.target_bindings.to_dict()
    reason_details = _last_primitive_details(workflow_result, "Reason")
    reason = next(
        (
            reason_details[key]
            for key in ("result", "normalized", "output")
            if key in reason_details
        ),
        None,
    )
    if reason is not None:
        outputs["reason"] = reason
    if workflow_result.constraint_set:
        constraints = workflow_result.constraint_set.to_dict()
        normalization = _last_primitive_details(
            workflow_result, "Constrain"
        ).get("normalization")
        if normalization:
            constraints["normalization"] = normalization
        outputs["constraints"] = constraints
    if evidence_items:
        outputs["evidence"] = {
            "manifest_path": str(evidence_manifest) if evidence_manifest else None,
            "items": [_compact_evidence(item) for item in evidence_items],
        }
    skill_details = _last_primitive_details(workflow_result, "ConsultSkill")
    if skill_details:
        outputs["skill_selection"] = _selected_fields(
            skill_details, ("selection_mode", "rationale", "selection_path")
        )
    skills = list(skill_details.get("selected") or [])
    if skills:
        outputs["skills"] = [_compact_skill(item) for item in skills]
    if workflow_result.structure_condition:
        condition = workflow_result.structure_condition
        outputs["structure"] = {
            "sketch_type": condition.sketch_type,
            "backend": condition.backend,
            "code_path": condition.code_path,
            "plan_path": condition.image.provenance.get("plan_path"),
            "record_count": len(condition.records),
            "render_prompt": condition.render_prompt,
            "raw_render_path": condition.image.provenance.get("raw_render_path"),
            "guide_path": condition.image.path,
            "guide_mode": condition.image.provenance.get("guide_mode"),
            "repair_count": condition.repair_count,
            "validation": _selected_fields(
                condition.validation, ("valid", "construction", "renderer", "checks")
            ),
            "validation_path": condition.image.provenance.get("validation_path"),
        }
    if workflow_result.verification:
        outputs["verification"] = workflow_result.verification.to_dict()
    initial = next((item.details["initial_verification"] for item in workflow_result.trace
                    if getattr(item, "details", {}).get("initial_verification")), None)
    if initial:
        outputs["initial_verification"] = initial
    return outputs


def _last_primitive_details(
    workflow_result: WorkflowResult,
    primitive: str,
) -> dict[str, Any]:
    for item in reversed(workflow_result.trace):
        if getattr(item, "primitive", "") == primitive:
            return dict(getattr(item, "details", {}) or {})
    return {}


def _compact_skill(item: Any) -> dict[str, Any]:
    return _selected_fields(
        dict(item or {}),
        (
            "skill_id",
            "version",
            "selection_reason",
            "risk_reduced",
            "source_path",
        ),
    )


def _compact_evidence(item: dict[str, Any]) -> dict[str, Any]:
    return _selected_fields(
        item,
        (
            "kind",
            "role",
            "content",
            "source",
            "source_url",
            "local_path",
            "confidence",
        ),
    )


def _compact_pe_image(item: dict[str, Any]) -> dict[str, Any]:
    return _selected_fields(
        item,
        ("image_id", "role", "producer", "path", "sha256", "width", "height"),
    )


def _selected_fields(
    value: dict[str, Any],
    fields: tuple[str, ...],
) -> dict[str, Any]:
    return {
        key: value.get(key)
        for key in fields
        if value.get(key) not in (None, "")
    }


def compact_trace_event(event: dict[str, Any]) -> dict[str, Any]:
    stage = str(event.get("stage") or "")
    default_actions = {
        "generator": "GenerateImage",
        "evaluator": "EvaluateOutcome",
        "router": "SelectWorkflow",
    }
    action = str(
        event.get("primitive")
        or event.get("action")
        or default_actions.get(stage, stage)
    )
    compact: dict[str, Any] = {
        "stage": stage,
        "action": action,
        "status": str(event.get("status") or "completed"),
    }
    for source, target in (
        ("backend", "backend"),
        ("output_summary", "summary"),
        ("attempt_index", "attempt"),
        ("latency", "latency_seconds"),
    ):
        value = event.get(source)
        if value not in (None, "", 0, 0.0, {}):
            compact[target] = value
    token_usage = dict(event.get("token_usage") or {})
    if any(int(value) for value in token_usage.values()):
        compact["token_usage"] = token_usage
    if int(event.get("tool_calls", 0) or 0):
        compact["tool_calls"] = int(event["tool_calls"])
    error = str(event.get("error") or "")
    if error:
        compact["error"] = error
    details = dict(event.get("details") or {})
    if event.get("timing") or details.get("timing"):
        compact["timing"] = event.get("timing") or details["timing"]
    if details.get("finish_reason"):
        compact["finish_reason"] = details["finish_reason"]
    if action == "AssembleInput" and details.get("assembly_mode"):
        compact["assembly_mode"] = details["assembly_mode"]
    if action == "ConstructStructure" and details.get("validation_path"):
        compact["validation_path"] = details["validation_path"]
    if action == "ConsultSkill" and details.get("selection_path"):
        compact["selection_path"] = details["selection_path"]
    if action == "TaskAnalyzer" and details.get("profile_normalization"):
        compact["normalization"] = details["profile_normalization"]
    if action == "TaskAnalyzer" and details.get("signature_calibration"):
        compact["calibration"] = details["signature_calibration"]
    if action == "TaskAnalyzer" and details.get("shared_plan_path"):
        compact["shared_plan_path"] = details["shared_plan_path"]
    if stage == "workflow_control" and details:
        compact["decision"] = {
            key: value for key, value in details.items() if key != "plan"
        }
    return compact
