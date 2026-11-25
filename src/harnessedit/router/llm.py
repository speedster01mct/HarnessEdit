"""Raw-task routing: one multimodal choice, without analysis or experience."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field

from harnessedit.common.paths import digest
from harnessedit.registries import WORKFLOW_IDS
from harnessedit.schemas import RoutingCost


DESCRIPTIONS = {
    "DirectPE": "Send the original instruction and images directly to the generator; one generation.",
    "GroundedPE": "Locate and bind the editing targets, then assemble the editing input; one generation.",
    "ReasonedPE": "Infer the required visible state or relations, then assemble the editing input; one generation.",
    "ConstrainedPE": "Organize changes, preservation and constraints, then assemble the editing input; one generation.",
    "EvidencePE": "Retrieve necessary external text or images, then assemble evidence-grounded input; one generation.",
    "SkillGuidedPE": "Consult an applicable reusable editing skill, then assemble the editing input; one generation.",
    "StructurePE": "Generate and render a structural sketch, then use it as an editing condition; one generation.",
    "HybridPE": "Combine two complementary preparation steps, then assemble the editing input; one generation.",
    "VerifyPE": "Generate an edit, inspect it and write a short correction, then edit again; two generations.",
}
SYSTEM = """Choose exactly one workflow for the supplied image-editing task. Use the
instruction, ordered images and workflow descriptions. Select the intervention
that addresses the task's actual difficulty; additional steps need a purpose.
DirectPE is appropriate when the original request supplies sufficient conditions.
Do not rewrite the instruction or invent a new workflow. Return only JSON with
selected_workflow (one supplied name) and decision_reason (one short sentence).
The first image is the editing base; subsequent images are user references.
"""


@dataclass(frozen=True)
class RouterChoice:
    workflow: str
    reason: str
    router_id: str
    strategy: str
    cost: RoutingCost = field(default_factory=RoutingCost)
    seconds: float = 0.0
    qualities: dict[str, float] = field(default_factory=dict)

    def evidence(self):
        return {"router_strategy": self.strategy, "router_id": self.router_id,
                "decision_reason": self.reason, "routing_cost": self.cost.to_dict(),
                "decision_seconds": self.seconds}


class RouterSelectionError(ValueError):
    def __init__(self, message, cost):
        super().__init__(message)
        self.routing_cost = cost


def select(backend, request, candidates, *, objective="full", max_retries=1):
    names = sorted(candidates, key=WORKFLOW_IDS.get)
    if not names:
        raise ValueError("no executable workflows for raw LLM routing")
    goal = ("Maximize expected editing quality." if objective == "quality" else
            "Balance expected editing improvement against additional preparation and generation calls.")
    catalog = [{"workflow": name, "description": DESCRIPTIONS[name]} for name in names]
    prompt = SYSTEM + goal + "\nWorkflows: " + json.dumps(catalog) + "\nInstruction: " + request.text_instruction
    identity = digest({"system": SYSTEM, "catalog": catalog, "goal": goal,
                       "backend": {k: getattr(getattr(backend, "spec", None), k, None)
                                   for k in ("model", "default_params")}})[:24]
    start, cost, error = time.perf_counter(), RoutingCost(), ""
    for _ in range(max_retries + 1):
        try:
            if hasattr(backend, "last_usage"):
                backend.last_usage = {}
            raw = backend.think_json(prompt + ("\nCorrect the JSON selection: " + error if error else ""),
                                     [image.data for image in request.images])
            name, reason = raw.get("selected_workflow"), raw.get("decision_reason")
            if name not in names or not isinstance(reason, str) or not reason.strip():
                raise ValueError("return a supplied workflow name and one nonempty decision_reason")
        except Exception as exc:
            error = str(exc)
        else:
            error = ""
        finally:
            usage = getattr(backend, "last_usage", {}) or {}
            cost += RoutingCost(vlm_calls=1, input_tokens=usage.get("prompt_tokens", 0),
                                output_tokens=usage.get("completion_tokens", 0))
        if not error:
            return RouterChoice(name, reason.strip(), identity, "llm", cost, time.perf_counter() - start)
    raise RouterSelectionError("LLM router selection failed: " + error, cost)
