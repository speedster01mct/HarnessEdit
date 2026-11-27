"""Joint, family-level principle extraction with Python-owned evidence."""
from collections import defaultdict
import json
import re

from harnessedit.common.paths import digest
from harnessedit.memory.applicability import record_scope, record_features
from harnessedit.memory.trajectory_store import comparable_pairs
from harnessedit.registries import WORKFLOW_IDS

PROTOCOL = "family_joint_v3"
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


def _text_fields_schema(required):
    return {"type": "object", "additionalProperties": False, "required": required,
            "properties": {key: ({"type": "string", "minLength": 1}
                                  if key in {"method", "conditions", "guidance"}
                                  else {"type": "string"}) for key in required}}


def extraction_schema(group, max_rules):
    principle = _text_fields_schema(["method", "conditions", "guidance", "exceptions"])
    principle["properties"]["method"]["enum"] = group["payload"]["method_catalog"]
    return {"type": "object", "additionalProperties": False, "required": ["principles"],
            "properties": {"principles": {"type": "array", "maxItems": max_rules, "items": principle}}}


def merge_schema(job):
    principle = _text_fields_schema(["source_candidates", "conditions", "guidance", "exceptions"])
    principle["properties"]["source_candidates"] = {
        "type": "array", "minItems": 1, "maxItems": len(job["candidate_rows"]), "uniqueItems": True,
        "items": {"type": "string", "enum": [row["candidate_key"] for row in job["candidate_rows"]]}}
    return {"type": "object", "additionalProperties": False, "required": ["principles"],
            "properties": {"principles": {"type": "array", "maxItems": len(job["candidate_rows"]),
                                            "items": principle}}}


def observed_methods(row):
    applied = row.get("applied_primitives") or row.get("execution", {}).get("applied_primitives") or []
    methods = {name for name in applied if isinstance(name, str) and name in CONTRACTS}
    workflow = row.get("selected_workflow")
    if workflow in WORKFLOW_IDS:
        methods.add(workflow)
    for key, name in DELIVERABLES.items():
        artifact = row.get("deliverables", {}).get(key)
        if artifact and not (isinstance(artifact, dict) and artifact.get("status") in {"failed", "blocked", "no_op"}):
            methods.add(name)
    if row.get("selected_workflow") != "DirectPE" and row.get("prompt"):
        methods.add("AssembleInput")
    return sorted(methods)


def source_scope(row):
    generation = row.get("generation_context", {})
    parameters = {key: value for key, value in generation.get("parameters", {}).items() if key != "seed"}
    return {"generator": generation.get("generator_model") or generation.get("generator"),
            "revision": generation.get("revision"), "adapter": generation.get("adapter"),
            "parameters": parameters, "implementation": generation.get("source_execution"),
            "judge": row.get("evaluation_context_id"), "protocol": row.get("protocol_id")}


def evidence_groups(records, packets, case_index, budget):
    """Batch complete multi-workflow cases within each family and compatible source scope."""
    by_id = {row["trajectory_id"]: row for row in records}
    cases = defaultdict(list)
    for packet in packets:
        family = record_scope(packet)["task_family"]
        scoped = defaultdict(list)
        for row in packet["observations"]:
            scoped[json.dumps(source_scope(by_id[row["trajectory_id"]]), sort_keys=True)].append(row)
        first = packet["observations"][0]
        case_id = digest([packet["instruction"], by_id[first["trajectory_id"]]["input_hashes"]])[:24]
        for scope, rows in sorted(scoped.items()):
            scoped_packet = {**packet, "observations": rows,
                             "comparisons": comparable_pairs([by_id[row["trajectory_id"]] for row in rows]),
                             "subclass_id": case_index["cases"][case_id]["subclass_id"]}
            local = record_features(scoped_packet) if family == "open_set" else None
            cases[(family, scope, digest(local))].append(scoped_packet)

    groups = []
    for (family, scope, _), family_cases in sorted(cases.items()):
        branches = defaultdict(list)
        for packet in family_cases:
            branches[packet["subclass_id"] or digest(packet["task_features"])].append(packet)
        ordered = []
        for index in range(max(map(len, branches.values()), default=0)):
            ordered.extend(branches[key][index] for key in sorted(branches) if index < len(branches[key]))
        batches, batch, size = [], [], 0
        for packet in ordered:
            weight = len(json.dumps(packet, ensure_ascii=False).encode())
            if weight > budget:
                if batch:
                    batches.append(batch)
                    batch, size = [], 0
                batches.append([packet])
                continue
            if batch and size + weight > budget:
                batches.append(batch)
                batch, size = [], 0
            batch.append(packet)
            size += weight
        if batch:
            batches.append(batch)
        for batch in batches:
            refs = sorted({row["trajectory_id"] for packet in batch for row in packet["observations"]})
            rows = [by_id[ref] for ref in refs]
            methods = sorted({row["selected_workflow"] for row in rows} |
                             {method for row in rows for method in observed_methods(row)})
            payload = {"task_family": family, "scope": json.loads(scope),
                       "method_catalog": methods,
                       "method_contracts": {method: CONTRACTS[method] for method in methods if method in CONTRACTS},
                       "evidence": batch}
            groups.append({"group_id": digest(payload)[:24], "payload": payload,
                           "trajectory_ids": refs})
    return groups


def text_fields(raw, method):
    if not isinstance(raw, dict):
        raise ValueError("principle must be an object")
    value = {}
    for key in ("conditions", "guidance", "exceptions"):
        text = raw.get(key, "" if key == "exceptions" else None)
        if isinstance(text, list) and all(isinstance(item, str) for item in text):
            text = "; ".join(item.strip() for item in text if item.strip())
        if not isinstance(text, str):
            raise ValueError(f"{key} must be text, got {type(text).__name__}: {str(text)[:180]}")
        value[key] = text.strip()
    if value["guidance"]:
        if not value["conditions"]:
            raise ValueError("conditions must be nonempty when guidance is nonempty")
        validate_method_text(value, method)
    elif value["conditions"]:
        raise ValueError("conditions must be empty when guidance is empty")
    return value


def text_response(raw, method):
    """Read a legacy single-principle response without using it in the v3 pipeline."""
    value = text_fields(raw, method)
    return value if value["guidance"] else None


def candidate_response(raw, group, *, max_rules):
    if not isinstance(raw, dict) or not isinstance(raw.get("principles"), list):
        raise ValueError('response must contain a "principles" array')
    if len(raw["principles"]) > max_rules:
        raise ValueError(f"response has more than {max_rules} principles")
    methods = set(group["payload"]["method_catalog"])
    result = []
    for index, item in enumerate(raw["principles"]):
        if not isinstance(item, dict):
            raise ValueError(f"principles[{index}] must be an object")
        method = item.get("method")
        if not isinstance(method, str) or method not in methods:
            raise ValueError(f"principles[{index}].method must name an observed method")
        value = text_fields(item, method)
        if value["guidance"]:
            result.append({"method": method, **value})
    return result


def candidate_support(method, group, records):
    index = {row["trajectory_id"]: row for row in records}
    rows = [index[ref] for ref in group["trajectory_ids"]]
    matches = {row["trajectory_id"] for row in rows
               if row["selected_workflow"] == method or method in observed_methods(row)}
    if not matches:
        raise ValueError(f"method {method} has no executed evidence in its Case bundle")
    support, counter = set(matches), set()
    for pair in comparable_pairs(rows):
        left_method, right_method = pair["left"] in matches, pair["right"] in matches
        if left_method == right_method:
            continue
        if left_method:
            support.add(pair["right"])
            if pair["reward_delta"] > .02:
                counter.add(pair["left"])
        else:
            support.add(pair["left"])
            if pair["reward_delta"] < -.02:
                counter.add(pair["right"])
    return sorted(support), sorted(counter)


def make_rule(text, group, records):
    family = group["payload"]["task_family"]
    method = text["method"]
    support, counter = candidate_support(method, group, records)
    scope = json.dumps(group["payload"]["scope"], sort_keys=True)
    return {"rule_id": "rule-" + digest([family, method, scope, text])[:16],
            "conditions": text["conditions"], "recommendation": method,
            "execution_guidance": text["guidance"], "exceptions": text["exceptions"],
            "scope": scope, "target_primitives": [method] if method in CONTRACTS else [],
            "method_scope": method, "support_ids": support, "counterexample_ids": counter}


def merge_response(raw, candidates, method):
    if not isinstance(raw, dict) or not isinstance(raw.get("principles"), list):
        raise ValueError('merge response must contain a "principles" array')
    expected = {candidate["candidate_key"] for candidate in candidates}
    seen, merged = set(), []
    for index, item in enumerate(raw["principles"]):
        if not isinstance(item, dict):
            raise ValueError(f"principles[{index}] must be an object")
        sources = item.get("source_candidates")
        if (not isinstance(sources, list) or not sources or
                any(not isinstance(value, str) or value not in expected for value in sources) or
                len(set(sources)) != len(sources) or seen.intersection(sources)):
            raise ValueError(f"principles[{index}].source_candidates must partition the supplied candidates")
        seen.update(sources)
        text = text_fields(item, method)
        if not text["guidance"]:
            raise ValueError("merge cannot discard a source candidate")
        merged.append({"source_candidates": sources, **text})
    if seen != expected:
        raise ValueError("merge must retain every supplied candidate exactly once")
    return merged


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
