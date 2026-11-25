from __future__ import annotations

from harnessedit.common.usage import usage as _usage

import time
from dataclasses import replace
from typing import Any

from harnessedit.backends.image_payloads import image_data_url
from harnessedit.requirements import infer_requirements, merge_requirements
from harnessedit.profile.calibration import calibrate_needs
from harnessedit.profile.response import minimal_payload, normalize_payload
from harnessedit.schemas import (
    ProfilerOutput,
    ImageRoleBinding,
    PrimitiveTrace,
    RoutingCost,
    SignatureResult,
    TaskAnalysis,
    TaskProfile,
    TaskRequest,
    SIGNATURE_AXES,
    VERIFICATION_FOCUS,
)


class ProfileValidationError(ValueError):
    """Raised after the bounded one-shot analyzer retries are exhausted."""

    def __init__(
        self,
        message: str,
        *,
        routing_cost: RoutingCost | None = None,
        latency: float = 0.0,
    ):
        super().__init__(message)
        self.routing_cost = routing_cost or RoutingCost()
        self.latency = latency


PROFILER_SYSTEM_PROMPT = """You are the one-shot task analyzer for an image-editing workflow router.
Use ordered user images and instruction only; never benchmark labels, answers or remembered facts.
Return JSON with task_profile, task_analysis, task_signature. Classify needs without solving them.
task_profile: {"task_family":"object_edit|portrait_edit|text_graphics|layout_structure|scene_environment|appearance_style|restoration_enhancement|open_set",
"operation_group":"add_remove|replace_modify|rearrange|global_transform|restore_extend|mixed|open_set",
"input_mode":"single_image|multi_image_reference|multi_image_composition|open_set",
"confidence":{"task_family":0.8,"operation_group":0.8,"input_mode":0.8},"open_set_reason":null}.
Choose the main editing family. Local recolor is object_edit; global restyle is appearance_style.
Preservation is not a separate family. open_set_reason: unknown_task_family, unknown_operation_group,
unknown_multi_image_relation or insufficient_visual_evidence. Atomic verbs belong in goals.
task_analysis: {"atomic_goals":[{"goal_id":"g1","operation":"modify","target":"target",
"desired_change":"exact outcome","depends_on":[]}],"target_mentions":[],"explicit_constraints":[],
"preserve_mentions":[],"ambiguities":[],"risk_notes":[],"unresolved_gaps":[],
"reasoning_requirements":[],"image_roles":[],"requirements":{"text_changes":[],"counts":[],"relations":[]}}.
Split independent goals. Keep exact strings, count scopes and relationships. Bind each image once:
one edit_base; others identity_reference/appearance_reference/style_reference/content_source/composition_source.
Image role items: {"image_id":"img_0","role":"edit_base","description":"source","confidence":0.9}.
Ambiguity items: {"kind":"target","description":"specific uncertainty","affected_goal_ids":["g1"]}.
Requirements: text_changes [{goal_id,operation,old_text,new_text,layout}], counts
[{goal_id,value:integer,scope:final/add/remove,target}], relations [{goal_id,target,relation,reference}].
Audit independently:
- Ground: ambiguous instance/attribute/reference binding; named objects alone are insufficient.
- Reason: derive state/causal/viewpoint/assembly/relation/rule conclusions; explicit final states need none.
  reasoning_requirements: [{"goal_id":"g1","kind":"state_prediction|causal_effect|view_transform|part_assembly|relation_arrangement|rule_solution",
  "required_conclusion":"what to derive","evidence":"input observation","allowed_changes":[]}].
  Requested visibility/viewpoint changes override generic preservation. Do not guess the answer.
- Evidence: checkable external facts, specialist principles, cultural conventions or unfamiliar entity
  appearance absent from inputs. Model recollection is not evidence, including science and commonsense.
  unresolved_gaps: [{"kind":"fact|current_fact|domain_principle|cultural_convention|entity_reference|visual_reference",
  "description":"specific missing question","required_for":"g1","entity":"entity","modality":"text|image|mixed"}].
  No gaps for ordinary recolors/common shapes, missing coordinates or image-internal puzzles.
- Constraint: conflicts or sensitive preservation boundaries, not generic 'keep everything'.
- Guidance: concrete reusable method/risk in the skill manifest, not a domain word or inference alone.
- Locality: small/adjacent targets; do not assume native masks or segmentation.
- Structure: complex multi-object layout, multi-block lettering, alignment or explicit paths.
  Single captions, simple counts/locations, ordinary additions and pure reasoning do not require a guide.
- Verify: observable fragile text/count/identity/boundary risks with known target state; checkability alone is low.
task_signature has exactly target_grounding_need, reasoning_need, constraint_need,
external_evidence_need, domain_guidance_need, region_control_need, structure_control_need, verification_need.
Each: {"level":"none|low|medium|high","rationale":"specific missing capability and intervention","confidence":0.8}.
verification_need also has focus from the allowed list. none=no gap, low=ordinary instructions suffice,
medium=specific useful intervention, high=critical missing capability. Confidence is separate from need.
High external need must name its actionable gap. Do not raise all axes for difficulty.
Use empty arrays for absent fields; return no SVG, inferred answer or commentary.
"""
PROFILER_SYSTEM_PROMPT += "\nAllowed verification focus: " + repr(sorted(VERIFICATION_FOCUS))


class TaskProfiler:
    def __init__(self, backend: Any, max_retries: int = 2, *, recover_on_failure: bool = True,
                 skill_manifest: list[dict] | None = None) -> None:
        self.backend = backend.for_stage("TaskProfiler") if hasattr(backend, "for_stage") else backend
        self.max_retries = max(0, int(max_retries))
        self.recover_on_failure = recover_on_failure
        self.skill_manifest = skill_manifest

    def profile(self, request: TaskRequest) -> ProfilerOutput:
        start, last_error, usage_total = time.perf_counter(), "", {}
        recovered = False
        normalizations = {}
        for attempt in range(self.max_retries + 1):
            if hasattr(self.backend, "last_usage"):
                self.backend.last_usage = {}
            try:
                raw = self.backend.think_json_messages(self._messages(request, last_error))
                normalizations = {}
                payload = normalize_payload(raw, request, normalizations=normalizations)
                profile, analysis, signature = _parse(payload, request)
                break
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
            finally:
                for key, value in _usage(self.backend).items():
                    usage_total[key] = usage_total.get(key, 0) + value
        else:
            if not self.recover_on_failure:
                raise ProfileValidationError(last_error, routing_cost=RoutingCost(
                    vlm_calls=self.max_retries + 1, input_tokens=usage_total.get("prompt_tokens", 0),
                    output_tokens=usage_total.get("completion_tokens", 0)),
                    latency=time.perf_counter() - start)
            payload = minimal_payload(request)
            profile, analysis, signature = _parse(payload, request)
            analysis = replace(analysis, risk_notes=analysis.risk_notes + [
                "Input-only analysis recovery: visual facts were not inferred; " + last_error[:240]])
            recovered = True
        latency = time.perf_counter() - start
        cost = RoutingCost(vlm_calls=attempt + 1, input_tokens=usage_total.get("prompt_tokens", 0),
                           output_tokens=usage_total.get("completion_tokens", 0))
        details = {
            "task_profile": profile.to_dict(), "task_analysis": analysis.to_dict(),
            "task_signature": signature.to_dict(), "image_ids": [item.image_id for item in request.images],
            "profile_normalization": {**normalizations, **{key: {"from": value, "to": getattr(profile, key)}
                for key, value in payload["task_profile"].items()
                if key in {"operation_group", "input_mode"} and value != getattr(profile, key)}},
            "signature_calibration": {axis: {"from": payload["task_signature"][axis]["level"],
                "to": getattr(signature.signature, axis).level,
                "reason": getattr(signature.signature, axis).rationale} for axis in SIGNATURE_AXES
                if payload["task_signature"][axis]["level"] != getattr(signature.signature, axis).level}}
        if recovered:
            details["analysis_recovery"] = {"mode": "input_only", "error": last_error[:600]}
        trace = PrimitiveTrace(primitive="TaskAnalyzer", backend=str(getattr(self.backend, "name", "unknown_vlm")),
            stage="routing", input_summary=request.text_instruction[:160],
            output_summary=f"{profile.task_family}/{profile.operation_group}; {len(analysis.atomic_goals)} goals; 8D needs",
            details=details, token_usage=usage_total, latency=latency, attempt_index=attempt,
            status="recovered" if recovered else "completed", error=last_error if recovered else "")
        return ProfilerOutput(profile, analysis, signature, trace, cost, latency)

    def _messages(
        self, request: TaskRequest, validation_error: str
    ) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = []
        for image in request.images:
            content.append({"type": "text", "text": f"IMAGE_ID: {image.image_id}"})
            content.append(
                {"type": "image_url", "image_url": {"url": image_data_url(image.data)}}
            )
        retry = (
            f"\nThe previous response was invalid: {validation_error}. Return a fresh valid JSON object."
            if validation_error
            else ""
        )
        content.append(
            {
                "type": "text",
                "text": (
                    f"TEXT INSTRUCTION: {request.text_instruction}\n"
                    f"ORDERED IMAGE IDS: {[image.image_id for image in request.images]!r}\n"
                    f"USER-DECLARED ROLES (when provided): {list(request.image_roles)!r}{retry}"
                    + (f"\nAVAILABLE SKILL MANIFEST: {self.skill_manifest!r}" if self.skill_manifest is not None else "")
                ),
            }
        )
        system = PROFILER_SYSTEM_PROMPT + "\nKeep each rationale to one short clause; do not repeat the instruction or source observations. Return every required goal and field."
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": content},
        ]


def _parse(
    payload: Any, request: TaskRequest, *, calibrate=True
) -> tuple[TaskProfile, TaskAnalysis, SignatureResult]:
    payload = normalize_payload(payload, request)
    profile_raw = payload.get("task_profile")
    analysis_raw = payload.get("task_analysis")
    signature_raw = payload.get("task_signature")
    if not isinstance(profile_raw, dict):
        raise ValueError("task analyzer requires task_profile")
    if not isinstance(analysis_raw, dict):
        raise ValueError("task analyzer requires task_analysis")
    if not isinstance(signature_raw, dict):
        raise ValueError("task analyzer requires task_signature")
    image_ids = [image.image_id for image in request.images]
    profile = TaskProfile.from_dict(profile_raw, len(request.images))
    analysis = TaskAnalysis.from_dict(analysis_raw, image_ids)
    if request.image_roles:
        bindings = {binding.image_id: binding for binding in analysis.image_roles}
        roles = []
        for image, declared in zip(request.images, request.image_roles):
            binding = bindings[image.image_id]
            if declared in {"edit", "edit_base"}:
                binding = ImageRoleBinding(image.image_id, "edit_base", "user-declared editing base", 1.0)
            elif declared == "reference" and binding.role == "edit_base":
                binding = ImageRoleBinding(image.image_id, "appearance_reference", "user-declared reference", 1.0)
            roles.append(binding)
        analysis = replace(analysis, image_roles=roles)
    analysis = replace(
        analysis,
        requirements=merge_requirements(
            analysis.requirements,
            infer_requirements(request.text_instruction, analysis.atomic_goals),
        ),
    )
    operations = {goal.operation.casefold() for goal in analysis.atomic_goals}
    if operations and operations <= {"add", "remove", "delete", "insert"}:
        profile = replace(profile, operation_group="add_remove")
    signature = SignatureResult.from_profiler_dict(signature_raw)
    if calibrate:
        analysis, signature = calibrate_needs(request, profile, analysis, signature)
    return profile, analysis, signature


