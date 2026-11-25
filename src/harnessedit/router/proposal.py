"""Numerical route selection; the VLM interprets experience for execution only."""
import json
import time
from dataclasses import asdict

from harnessedit.backends.image_payloads import image_data_url
from harnessedit.common.paths import digest
from harnessedit.memory.knowledge import load_snapshot
from harnessedit.memory.context import render_context
from harnessedit.memory.retrieval import retrieve
from harnessedit.memory.preference import preference_table
from harnessedit.memory.applicability import task_scope
from harnessedit.registries import WORKFLOW_IDS
from harnessedit.serving.pool import model_queue_seconds
from harnessedit.router.workflow_plan import AXES, PRIMARY, compose_plan

SYSTEM = """Explain how applicable experience helps execute the selected image-edit recipe.
The selected_workflow is fixed by task needs and measured comparisons. Do not change it, add
primitives, solve a different task, or copy a previous answer. Read the supplied images and
conditions; ignore unrelated principles and respect reference-image roles. A single high score
is not a comparison. General principles guide execution only. Return one JSON object:
{"decision_reason":"one brief task-specific sentence","matched_case_ids":[],
 "matched_rule_ids":[],"execution_guidance":"at most two concise sentences"}.
Cite only supplied IDs you actually use. Describe the selected intervention's concrete action;
do not repeat the task, the candidate table or historical prompts. Empty guidance is valid.
"""


def _comparison_summary(preferences, anchor):
    return {"anchor": anchor,
        "anchor_supported_actions": sum(bool(v["comparisons"]) for v in preferences.values()),
        "anchor_supported_workflows": sorted(k for k, v in preferences.items() if v["comparisons"]),
        "routing_actions": sorted(k for k, v in preferences.items() if v["correction"])}


class ProposalPolicy:
    def __init__(self, routing, backend=None):
        self.routing, self.backend = routing, backend

    def context(self, request, analysis=None, profile=None, signature=None, *, candidates=None, anchor=None):
        settings = self.routing.get("experience", {})
        path = settings.get("snapshot")
        enabled = settings.get("use_cases", True) or settings.get("use_principles", True)
        snapshot = load_snapshot(path, settings.get("snapshot_root")) if path and enabled else None
        query = {"profile": profile.to_dict() if profile else None,
                 "analysis": analysis.to_dict() if analysis else None,
                 "signature": signature.to_dict() if signature else None, "candidates": candidates}
        retrieved = retrieve(snapshot, request.text_instruction, settings, **query) if snapshot else None
        preferences = preference_table(retrieved.get("comparison_cases", []), candidates or {}, anchor,
            settings.get("calibration", {})) if retrieved and anchor else {}
        memory = {"prefix": "", "case_ids": [], "rule_ids": [], "preferences": preferences, "omitted_items": 0,
            "retrieval_summary": {"candidate_cases": 0, "candidate_rules": 0, "matched_cases": 0, "matched_rules": 0,
                "context_bytes": 0, "budget_omitted": 0, "covered_workflows": [],
                **(retrieved.get("diagnostics", {}) if retrieved else {}),
                **_comparison_summary(preferences, anchor)},
            "_execution_memory": (snapshot, retrieved, query) if snapshot else None}
        return {"objective": self.routing.get("utility", {}).get("objective", "full"),
            "snapshot_id": snapshot.identity if snapshot else None,
            "knowledge_id": snapshot.knowledge["identity"] if snapshot else None,
            "memory_category": task_scope(profile.to_dict()) if profile else None,
            "execution_context": self.routing.get("execution_context", {}),
            **memory, "prefix_sha256": digest(memory["prefix"])}

    def execution_context(self, request, context, selected):
        pending = context.get("_execution_memory")
        if not pending:
            return
        snapshot, retrieved, query = pending
        memory = render_context(snapshot, request.text_instruction, self.routing.get("experience", {}),
            **query, execution_context=self.routing.get("execution_context"), retrieved=retrieved, selected=selected)
        summary = {**context.get("retrieval_summary", {}), **memory.get("retrieval_summary", {})}
        summary.update(_comparison_summary(context.get("preferences", {}), summary.get("anchor")))
        context.update({k: v for k, v in memory.items() if k != "preferences"})
        context["retrieval_summary"] = summary
        context["prefix_sha256"] = digest(context["prefix"])

    def needs_guidance(self, context, selected):
        if self.backend is None or selected in {"DirectPE", "VerifyPE"}:
            return False
        if selected == "HybridPE":
            return True
        pending = context.get("_execution_memory")
        return bool(pending and any(selected in r["workflows"] for kind in ("comparison_cases", "ranked_rules")
                                   for r in pending[1].get(kind, [])))

    def rebind(self, context, candidates, anchor):
        """Recipe changes reuse the same retrieval; only comparison compatibility changes."""
        pending = context.get("_execution_memory")
        if pending:
            snapshot, retrieved, query = pending
            context["_execution_memory"] = snapshot, retrieved, {**query, "candidates": candidates}
            context["preferences"] = preference_table(retrieved.get("comparison_cases", []), candidates, anchor,
                self.routing.get("experience", {}).get("calibration", {}))
        context.setdefault("retrieval_summary", {}).update(_comparison_summary(context.get("preferences", {}), anchor))
        context.update(prefix="", case_ids=[], rule_ids=[], prefix_sha256=digest(""))

    def compose(self, request, analysis, signature, fixed, fallback, context, *, verify_policy="never"):
        """Reuse the guidance call for a competitive Hybrid; final routing remains numeric."""
        if self.backend is None:
            return fallback, {}
        self.execution_context(request, context, "HybridPE")
        backend = self.backend.for_stage("RouteGuidance") if hasattr(self.backend, "for_stage") else self.backend
        prompt = {"instruction": request.text_instruction, "selected_workflow": "HybridPE",
            "goals": [asdict(g) for g in analysis.atomic_goals],
            "requirements": analysis.requirements, "reasoning_requirements": [asdict(r) for r in analysis.reasoning_requirements],
            "unresolved_gaps": [asdict(g) for g in analysis.unresolved_gaps],
            "recipe": fallback.to_dict(), "memory": context["prefix"],
            "permitted_primitives": [PRIMARY[name] for name in fixed if name in PRIMARY]}
        content = [{"type": "image_url", "image_url": {"url": image_data_url(i.data)}} for i in request.images]
        content.append({"type": "text", "text": json.dumps(prompt, ensure_ascii=False)})
        result = {"matched_case_ids": [], "matched_rule_ids": [], "execution_guidance": ""}
        result["composition_context"] = {key: context.get(key) for key in
            ("snapshot_id", "prefix_sha256", "case_ids", "rule_ids", "retrieval_summary")}
        backend.last_usage = {}
        started, queued = time.perf_counter(), model_queue_seconds()
        try:
            raw = backend.think_json_messages([{"role": "system", "content": SYSTEM +
                "\nFor HybridPE only, also return hybrid_primitives: 2–3 distinct permitted cores in order "
                "GroundTarget, SearchEvidence, ConsultSkill, Reason, Constrain, ConstructStructure. "
                "Respect task relevance. Structure needs Search for missing facts and Reason for inferred states. "
                "No Verify, repeated steps or extra editor calls. Use the fallback recipe if it suffices."},
                {"role": "user", "content": content}])
            result.update(self.validate(raw, [], context))
            cores = raw.get("hybrid_primitives", [p for p in fallback.primitives if p in AXES])
            plan = compose_plan(cores, fixed, signature, analysis, verify_policy=verify_policy)
            result["composition_status"] = "validated" if "hybrid_primitives" in raw else "fallback_retained"
        except Exception as exc:
            plan = fallback
            result.update(composition_status="fallback", guidance_error=f"{type(exc).__name__}: {exc}",
                          matched_case_ids=[], matched_rule_ids=[], execution_guidance="")
        result["guidance_timing"] = {"latency": time.perf_counter() - started,
            "queue_seconds": model_queue_seconds() - queued}
        usage = backend.last_usage
        result["routing_cost"] = {"vlm_calls": 1,
            "input_tokens": usage.get("prompt_tokens", usage.get("input_tokens", 0)),
            "output_tokens": usage.get("completion_tokens", usage.get("output_tokens", 0))}
        return plan, result

    def choose(self, request, analysis, signature, estimates, recommendation, context, *, allow_empty=False, explain=True):
        chosen = max(estimates, key=lambda e: (e.selection_utility if e.selection_utility is not None
                    else e.prior_utility if e.prior_utility is not None else 0, e.workflow == recommendation,
                    -int(WORKFLOW_IDS[e.workflow][1:])))
        selected = chosen.workflow
        if explain and selected not in {"DirectPE", "VerifyPE"}:
            self.execution_context(request, context, selected)
        correction = context.get("preferences", {}).get(selected, {}).get("correction", 0)
        result = {"selected_workflow": selected, "decision_basis": "mixed" if selected != recommendation or correction else "task",
            "decision_reason": "task prior with supported relative-quality correction" if correction else "input-only task prior",
            "matched_case_ids": [], "matched_rule_ids": [], "execution_guidance": "", "routing_cost": {}}
        if not explain or self.backend is None or (not context["prefix"] and not allow_empty) or selected in {"DirectPE", "VerifyPE"}:
            return result
        backend = self.backend.for_stage("RouteGuidance") if hasattr(self.backend, "for_stage") else self.backend
        prompt = {"instruction": request.text_instruction, "selected_workflow": selected,
                  "knowledge_id": context.get("knowledge_id"),
                  "recipe": chosen.plan, "goals": [asdict(g) for g in analysis.atomic_goals],
                  "memory": context["prefix"]}
        content = [{"type": "image_url", "image_url": {"url": image_data_url(i.data)}} for i in request.images]
        content.append({"type": "text", "text": json.dumps(prompt, ensure_ascii=False)})
        started, queued = time.perf_counter(), model_queue_seconds()
        usage, error = {}, ""
        for attempt in range(2):
            backend.last_usage = {}
            try:
                raw = backend.think_json_messages([{"role": "system", "content": SYSTEM +
                    ("\nCorrect the response: " + error if error else "")}, {"role": "user", "content": content}])
                result.update(self.validate(raw, estimates, context))
                break
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"
                if attempt == 1:
                    result["guidance_error"] = error
            finally:
                for key, value in backend.last_usage.items():
                    usage[key] = usage.get(key, 0) + value
        result["guidance_timing"] = {"latency": time.perf_counter() - started,
            "queue_seconds": model_queue_seconds() - queued}
        result["routing_cost"] = {"vlm_calls": attempt + 1,
            "input_tokens": usage.get("prompt_tokens", usage.get("input_tokens", 0)),
            "output_tokens": usage.get("completion_tokens", usage.get("output_tokens", 0))}
        return result

    def validate(self, raw, estimates, context):
        if not isinstance(raw, dict):
            raise ValueError("execution guidance must be an object")
        result = {}
        for key, permitted in (("matched_case_ids", context["case_ids"]), ("matched_rule_ids", context["rule_ids"])):
            refs = raw.get(key, [])
            if not isinstance(refs, list) or any(ref not in permitted for ref in refs):
                raise ValueError("reference is not supplied: " + key)
            result[key] = list(dict.fromkeys(refs))
        for key, limit in (("decision_reason", 300), ("execution_guidance", 900)):
            if not isinstance(raw.get(key, ""), str):
                raise ValueError(key + " must be text")
            if raw.get(key):
                result[key] = raw[key].strip()[:limit]
        return result
