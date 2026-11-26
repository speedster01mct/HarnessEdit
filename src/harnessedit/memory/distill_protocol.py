"""Evidence-owned references and the three-text-field distillation protocol."""
from collections import defaultdict
import json
import re

from harnessedit.common.paths import digest
from harnessedit.memory.applicability import case_descriptions, record_scope, record_features
from harnessedit.memory.trajectory_store import comparable_pairs
from harnessedit.registries import WORKFLOW_IDS

PROTOCOL = "family_methods_v2"
CONTRACTS = {
    "GroundTarget": "Bind targets and image roles; reliable optional geometry, never segmentation or guessed locations.",
    "Reason": "Derive a requested target state from supplied facts, not unknown external knowledge.",
    "Constrain": "State requested changes and preservation boundaries without adding goals.",
    "SearchEvidence": "Retrieve external evidence for an identified gap; preserve source and image roles.",
    "ConsultSkill": "Read a relevant editing method; this operation does not inspect images or produce bounding boxes.",
    "ConstructStructure": "Express an already resolved target state as sparse layout, never solve unknown goals or supply appearance.",
    "AssembleInput": "Use established image roles and delivered artifacts to construct inputs within the selected recipe.",
    "Verify": "Check a known desired state and repair within the existing budget, never force a second edit.",
}
DELIVERABLES = {"target_bindings": "GroundTarget", "reason": "Reason", "constraints": "Constrain",
                "evidence": "SearchEvidence", "skills": "ConsultSkill", "structure": "ConstructStructure",
                "initial_verification": "Verify"}


def observed_methods(row):
    applied = row.get("applied_primitives") or row.get("execution", {}).get("applied_primitives") or []
    methods = {name for name in applied if isinstance(name, str) and name in CONTRACTS}
    for key, name in DELIVERABLES.items():
        artifact = row.get("deliverables", {}).get(key)
        if artifact and not (isinstance(artifact, dict) and artifact.get("status") in {"failed", "blocked", "no_op"}):
            methods.add(name)
    # A saved rewritten prompt is an input artifact, not an inference from a plan.
    if row.get("selected_workflow") != "DirectPE" and row.get("prompt"):
        methods.add("AssembleInput")
    return sorted(methods)


def source_scope(row):
    generation = row.get("generation_context", {})
    parameters = {key: value for key, value in generation.get("parameters", {}).items() if key != "seed"}
    return {"generator": generation.get("generator_model") or generation.get("generator"),
            "revision": generation.get("revision"), "adapter": generation.get("adapter"),
            "parameters": parameters,
            "implementation": generation.get("source_execution"),
            "judge": row.get("evaluation_context_id"), "protocol": row.get("protocol_id")}


def evidence_groups(records, packets, case_index, budget):
    """Each request summarizes one observed method across related Case subclasses."""
    descriptions = case_descriptions(records)
    by_id = {row["trajectory_id"]: row for row in records}
    methods = defaultdict(set)
    for row in records:
        canonical = descriptions[row["trajectory_id"]]
        family = record_scope(canonical)["task_family"]
        # Unknown tasks remain local to coherent observable features.
        local = record_features(canonical) if family == "open_set" else None
        for method in observed_methods(row):
            key = family, method, json.dumps(source_scope(row), sort_keys=True), digest(local)
            methods[key].add(row["trajectory_id"])
    groups = []
    for (family, method, scope, _), method_ids in sorted(methods.items()):
        matching = []
        for packet in packets:
            rows = packet["observations"]
            if not any(row["trajectory_id"] in method_ids for row in rows):
                continue
            rows = [row for row in rows if json.dumps(source_scope(by_id[row["trajectory_id"]]), sort_keys=True) == scope]
            if not rows:
                continue
            packet = {**packet, "observations": rows, "comparisons": comparable_pairs([by_id[r["trajectory_id"]] for r in rows])}
            case_id = digest([packet["instruction"], by_id[rows[0]["trajectory_id"]]["input_hashes"]])[:24]
            packet["subclass_id"] = case_index["cases"][case_id]["subclass_id"]
            matching.append(packet)
        # Interleave subclass packets; no score/winner is used to define branches.
        branches = defaultdict(list)
        for packet in matching:
            branches[packet["subclass_id"] or digest(packet["task_features"])].append(packet)
        ordered = []
        for index in range(max((len(v) for v in branches.values()), default=0)):
            ordered.extend(branches[key][index] for key in sorted(branches) if index < len(branches[key]))
        batches, batch, size = [], [], 0
        for packet in ordered:
            weight = len(json.dumps(packet, ensure_ascii=False).encode())
            if batch and size + weight > budget:
                batches.append(batch)
                batch, size = [], 0
            batch.append(packet)
            size += weight
        if batch:
            batches.append(batch)
        for batch in batches:
            refs = sorted({r["trajectory_id"] for p in batch for r in p["observations"]})
            pairs = comparable_pairs([by_id[ref] for ref in refs])
            counter = set()
            for pair in pairs:
                if pair["reward_delta"] < -.02 and pair["right"] in method_ids:
                    counter.add(pair["right"])
                if pair["reward_delta"] > .02 and pair["left"] in method_ids:
                    counter.add(pair["left"])
            payload = {"task_family": family, "method": method, "method_contract": CONTRACTS[method],
                       "scope": json.loads(scope), "evidence": batch,
                       "method_trajectory_ids": sorted(set(refs) & method_ids),
                       "has_compatible_comparisons": bool(pairs)}
            groups.append({"group_id": digest(payload)[:24], "payload": payload,
                           "support_ids": refs, "counterexample_ids": sorted(counter)})
    return groups


def text_response(raw, method):
    if not isinstance(raw, dict) or "guidance" not in raw:
        raise ValueError('response requires text fields conditions, guidance, exceptions; use guidance="" for no principle')
    value = {}
    for key in ("conditions", "guidance", "exceptions"):
        text = raw.get(key, "" if key == "exceptions" else None)
        if isinstance(text, list) and all(isinstance(v, str) for v in text):
            text = "; ".join(v.strip() for v in text if v.strip())
        if not isinstance(text, str):
            raise ValueError(f"{key} must be text, got {type(text).__name__}: {str(text)[:180]}")
        value[key] = text.strip()
    if not value["guidance"]:
        return None
    if not value["conditions"]:
        raise ValueError("conditions must be nonempty when guidance is nonempty")
    validate_method_text(value, method)
    return value


def validate_method_text(value, method):
    text = " ".join(value.get(key, "") for key in ("conditions", "guidance", "exceptions"))
    unknown = set(re.findall(r"\b[A-Z][A-Za-z]+PE\b", text)) - set(WORKFLOW_IDS)
    selects_known = re.search(r"\b(?:use|execute|run|select|choose)\s+(?:the\s+)?(?:" + "|".join(WORKFLOW_IDS) + r")\b", text, re.I)
    if unknown or selects_known or re.search(r"\b(?:switch|select|choose)\b[^.!?]{0,70}\bworkflow\b", text, re.I):
        raise ValueError("guidance must not choose or invent a workflow; describe only the supplied method")
    if re.search(r"\b(?:seed|steps|guidance_scale)\s*(?:=|to|of)?\s*\d|\b(?:change|adjust|reduce|increase)\b[^.!?]{0,40}\b(?:seed|steps|generator|guidance_scale)\b", text, re.I):
        raise ValueError("fixed generator parameters cannot be changed by a principle")
    if method == "ConsultSkill" and re.search(r"\b(?:bbox|bounding box(?:es)?|visual localization|precise coordinates)\b", value["guidance"], re.I):
        raise ValueError("ConsultSkill reads methods; it does not inspect images or produce bounding boxes")


def make_rule(text, group):
    family, method = group["payload"]["task_family"], group["payload"]["method"]
    scope = json.dumps(group["payload"]["scope"], sort_keys=True)
    return {"rule_id": "rule-" + digest([family, method, scope, text])[:16],
            "conditions": text["conditions"], "recommendation": method,
            "execution_guidance": text["guidance"], "exceptions": text["exceptions"],
            "scope": scope, "target_primitives": [method], "method_scope": method,
            "support_ids": list(group["support_ids"]), "counterexample_ids": list(group["counterexample_ids"])}
