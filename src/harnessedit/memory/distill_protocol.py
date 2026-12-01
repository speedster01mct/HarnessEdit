"""Joint, family-level principle extraction with Python-owned evidence."""
from collections import defaultdict
import json
import re

from harnessedit.common.paths import digest
from harnessedit.registries import WORKFLOW_IDS

PROTOCOL = "family_joint_v4"


class DistillContractError(ValueError):
    """A model response violates the supplied schema or evidence contract."""


def validate_response(raw, schema, path="response"):
    """Validate the object/string/array contracts generated below, using stdlib only."""
    kind = schema["type"]
    expected = {"object": dict, "array": list, "string": str}[kind]
    if not isinstance(raw, expected):
        raise DistillContractError(f"{path} must be {kind}, got {type(raw).__name__}")
    if "enum" in schema and raw not in schema["enum"]:
        raise DistillContractError(f"{path} must name a supplied value")
    if kind == "object":
        missing = set(schema.get("required", [])) - raw.keys()
        if missing:
            raise DistillContractError(f"{path} requires {', '.join(sorted(missing))}")
        fields = schema.get("properties", {})
        if schema.get("additionalProperties") is False and raw.keys() - fields.keys():
            raise DistillContractError(f"{path} contains unexpected fields: {sorted(raw.keys() - fields.keys())}")
        for key, value in raw.items():
            if key in fields:
                validate_response(value, fields[key], f"{path}.{key}")
    elif kind == "array":
        if len(raw) < schema.get("minItems", 0) or len(raw) > schema.get("maxItems", len(raw)):
            raise DistillContractError(f"{path} has an invalid number of items")
        for index, value in enumerate(raw):
            validate_response(value, schema["items"], f"{path}[{index}]")
        if schema.get("uniqueItems") and len({json.dumps(value, sort_keys=True) for value in raw}) != len(raw):
            raise DistillContractError(f"{path} must contain unique items")
    elif len(raw) < schema.get("minLength", 0):
        raise DistillContractError(f"{path} must be nonempty")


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
    principle = _text_fields_schema(["method", "conditions", "guidance", "exceptions",
                                     "required_methods", "evidence_keys", "counterexample_keys", "comparison_keys"])
    principle["properties"]["method"]["enum"] = group["payload"]["method_catalog"]
    for field, values, minimum in (
            ("required_methods", group["payload"]["method_catalog"], 1),
            ("evidence_keys", list(group["evidence_map"]), 1),
            ("counterexample_keys", list(group["evidence_map"]), 0),
            ("comparison_keys", list(group["comparison_map"]), 0)):
        principle["properties"][field] = {"type": "array", "minItems": minimum,
            "uniqueItems": True, "items": {"type": "string", "enum": values} if values else {"type": "string"},
            "maxItems": len(values)}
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
    for key, name in DELIVERABLES.items():
        artifact = row.get("deliverables", {}).get(key)
        if artifact and not (isinstance(artifact, dict) and artifact.get("status") in {"failed", "blocked", "no_op"}):
            methods.add(name)
    if row.get("selected_workflow") != "DirectPE" and row.get("prompt"):
        methods.add("AssembleInput")
    has_execution_evidence = bool(methods or row.get("prompt") or row.get("input_strategy", {}).get("image_roles"))
    # Enhanced workflows are represented by their delivered capabilities; listing
    # both ReasonedPE and Reason would invite duplicate principles for one method.
    if workflow == "DirectPE" and has_execution_evidence:
        methods.add(workflow)
    return sorted(methods)


def source_scope(row):
    generation = row.get("generation_context", {})
    parameters = {key: value for key, value in generation.get("parameters", {}).items() if key != "seed"}
    return {"generator": generation.get("generator_model") or generation.get("generator"),
            "revision": generation.get("revision"), "adapter": generation.get("adapter"),
            "parameters": parameters, "implementation": generation.get("source_execution"),
            "judge": row.get("evaluation_context_id"), "protocol": row.get("protocol_id")}


def evidence_groups(records, packets, case_index, budget):
    """Keep complete Cases together; compatibility belongs to individual comparisons."""
    by_id = {row["trajectory_id"]: row for row in records}
    cases = defaultdict(list)
    for packet in packets:
        family = packet["applicability"]["task_family"]
        case_id = packet["case_id"]
        local = packet["task_features"] if family == "open_set" else None
        cases[(family, digest(local))].append({**packet, "case_id": case_id,
            "subclass_id": case_index["cases"][case_id]["subclass_id"]})

    groups = []
    for (family, _), family_cases in sorted(cases.items()):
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
            methods = sorted({method for row in rows for method in observed_methods(row)})
            if not methods:
                continue
            evidence_map = {f"e{index:04d}": ref for index, ref in enumerate(refs, 1)}
            reverse = {ref: key for key, ref in evidence_map.items()}
            comparison_map = {}
            evidence = []
            for packet in batch:
                comparisons = []
                for pair in packet["comparisons"]:
                    key = f"p{len(comparison_map) + 1:04d}"
                    comparison_map[key] = pair
                    comparisons.append({**pair, "comparison_key": key,
                        "left": reverse[pair["left"]], "right": reverse[pair["right"]]})
                evidence.append({**packet, "comparisons": comparisons, "observations": [
                    {**{k: v for k, v in row.items() if k != "trajectory_id"},
                     "evidence_key": reverse[row["trajectory_id"]],
                     "observed_methods": observed_methods(by_id[row["trajectory_id"]])}
                    for row in packet["observations"]]})
            payload = {"task_family": family,
                       "method_catalog": methods,
                       "method_evidence": {method: [key for key, ref in evidence_map.items()
                            if method in observed_methods(by_id[ref])] for method in methods},
                       "method_contracts": {method: CONTRACTS[method] for method in methods if method in CONTRACTS},
                       "evidence": evidence}
            groups.append({"group_id": digest(payload)[:24], "payload": payload,
                           "trajectory_ids": refs, "evidence_map": evidence_map, "comparison_map": comparison_map})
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
    """Read a legacy single-principle response for explicit migration checks."""
    value = text_fields(raw, method)
    return value if value["guidance"] else None


def candidate_response(raw, group, *, max_rules):
    if isinstance(raw, dict) and isinstance(raw.get("principles"), list):
        raw = {**raw, "principles": [dict(item) if isinstance(item, dict) else item for item in raw["principles"]]}
        for item in raw["principles"]:
            if not isinstance(item, dict):
                continue
            for field, default in (("exceptions", ""), ("counterexample_keys", []), ("comparison_keys", [])):
                if item.get(field) is None or item.get(field) == "":
                    item[field] = default
    validate_response(raw, extraction_schema(group, max_rules))
    result = []
    for item in raw["principles"]:
        if item["method"] not in item["required_methods"]:
            raise DistillContractError("required_methods must include the primary method")
        try:
            value = text_fields(item, item["method"])
        except ValueError as exc:
            raise DistillContractError(str(exc)) from exc
        if not value["guidance"]:
            raise DistillContractError("return an empty principles array for no experience")
        result.append({**item, **value})
    return result


def candidate_results(raw, group, records, *, max_rules, known_rule_ids=()):
    """Check each principle independently; a bad sibling cannot discard evidence."""
    if not isinstance(raw, dict) or not isinstance(raw.get("principles"), list):
        raise DistillContractError("response requires principles as an array")
    accepted, rejected, known = [], [], set(known_rule_ids)
    for index, item in enumerate(raw["principles"]):
        try:
            candidate = candidate_response({"principles": [item]}, group, max_rules=1)[0]
            rule = make_rule(candidate, group, records)
            if rule["rule_id"] not in known and len(known) >= max_rules:
                raise DistillContractError("response exceeds the remaining principle capacity")
            accepted.append((candidate, rule))
            known.add(rule["rule_id"])
        except DistillContractError as exc:
            rejected.append({"index": index, "error": str(exc).replace("response.principles[0]", "principle")})
    return accepted, rejected


def candidate_support(text, group, records):
    index = {row["trajectory_id"]: row for row in records}
    required = set(text["required_methods"])
    support = {group["evidence_map"][key] for key in text["evidence_keys"]}
    counter = {group["evidence_map"][key] for key in text["counterexample_keys"]}
    for ref in support | counter:
        if not required <= set(observed_methods(index[ref])):
            raise DistillContractError("cited execution must contain all required_methods")
    comparisons = set()
    for key in text["comparison_keys"]:
        pair = group["comparison_map"][key]
        if not {pair["left"], pair["right"]} & (support | counter):
            raise DistillContractError("comparison must involve a cited execution")
        comparisons.update((pair["left"], pair["right"]))
        left_method = required <= set(observed_methods(index[pair["left"]]))
        right_method = required <= set(observed_methods(index[pair["right"]]))
        if left_method == right_method:
            continue
        if left_method:
            if pair["reward_delta"] > .02:
                counter.add(pair["left"])
        else:
            if pair["reward_delta"] < -.02:
                counter.add(pair["right"])
    return sorted(support), sorted(counter), sorted(comparisons)


def make_rule(text, group, records):
    family = group["payload"]["task_family"]
    method = text["method"]
    support, counter, comparisons = candidate_support(text, group, records)
    index = {row["trajectory_id"]: row for row in records}
    sources = {json.dumps(source_scope(index[ref]), sort_keys=True) for ref in support + counter + comparisons}
    scope = json.dumps({"sources": [json.loads(value) for value in sorted(sources)]}, sort_keys=True)
    identity_text = {key: text[key] for key in ("method", "conditions", "guidance", "exceptions", "required_methods")}
    identity_text["required_methods"] = sorted(text["required_methods"])
    return {"rule_id": "rule-" + digest([family, method, scope, identity_text])[:16],
            "conditions": text["conditions"], "recommendation": method,
            "execution_guidance": text["guidance"], "exceptions": text["exceptions"],
            "scope": scope, "target_primitives": sorted(m for m in text["required_methods"] if m in CONTRACTS),
            "required_methods": sorted(text["required_methods"]), "method_scope": method,
            "support_ids": support, "counterexample_ids": counter, "comparison_ids": comparisons,
            "source_rule_ids": []}


def merge_response(raw, candidates, method):
    validate_response(raw, merge_schema({"candidate_rows": candidates}))
    expected = {candidate["candidate_key"] for candidate in candidates}
    seen, merged = set(), []
    for index, item in enumerate(raw["principles"]):
        if not isinstance(item, dict):
            raise ValueError(f"principles[{index}] must be an object")
        sources = item.get("source_candidates")
        if (not isinstance(sources, list) or not sources or
                any(not isinstance(value, str) or value not in expected for value in sources) or
                len(set(sources)) != len(sources) or seen.intersection(sources)):
            raise DistillContractError(f"principles[{index}].source_candidates must partition the supplied candidates")
        seen.update(sources)
        try:
            text = text_fields(item, method)
        except ValueError as exc:
            raise DistillContractError(str(exc)) from exc
        if not text["guidance"]:
            raise DistillContractError("merge cannot discard a source candidate")
        merged.append({"source_candidates": sources, **text})
    if seen != expected:
        raise DistillContractError("merge must retain every supplied candidate exactly once")
    return merged


def validate_method_text(value, method):
    text = " ".join(value.get(key, "") for key in ("conditions", "guidance", "exceptions"))
    # Boundaries such as "do not switch workflows" are valid guidance, not
    # instructions to select a workflow or alter fixed generator settings.
    text = re.sub(r"\b(?:do not|don't|must not|should not|never|avoid)\s+"
                  r"(?:us(?:e|ing)|execut(?:e|ing)|run(?:ning)?|select(?:ing)?|choos(?:e|ing)|"
                  r"switch(?:ing)?|chang(?:e|ing)|adjust(?:ing)?|reduc(?:e|ing)|increas(?:e|ing))\b[^,.;!?\n]*",
                  "", text, flags=re.I)
    unknown = set(re.findall(r"\b[A-Z][A-Za-z]+PE\b", text)) - set(WORKFLOW_IDS)
    selects_known = re.search(r"\b(?:use|execute|run|select|choose)\s+(?:the\s+)?(?:" + "|".join(WORKFLOW_IDS) + r")\b", text, re.I)
    if unknown or selects_known or re.search(r"\b(?:switch|select|choose)\b[^.!?]{0,70}\bworkflow\b", text, re.I):
        raise ValueError("guidance must not choose or invent a workflow; describe only the supplied method")
    if re.search(r"\b(?:seed|steps|guidance_scale)\s*(?:=|to|of)?\s*\d|\b(?:change|adjust|reduce|increase)\b[^.!?]{0,40}\b(?:seed|steps|generator|guidance_scale)\b", text, re.I):
        raise ValueError("fixed generator parameters cannot be changed by a principle")
    if method == "ConsultSkill":
        # Reject an explicit attribution, not every mention of geometry. Skills
        # can explain how to use bindings supplied by a different primitive.
        claim = re.compile(
            r"\bConsultSkill\s+(?:(?:to|can|should|must|will|directly)\s+)*"
            r"(?:inspect(?:s)?|analy[sz]e(?:s)?|detect(?:s)?|locali[sz]e(?:s)?|locate(?:s)?|ground(?:s)?|"
            r"produce(?:s)?|generate(?:s)?|compute(?:s)?|infer(?:s)?|establish(?:es)?|extract(?:s)?|output(?:s)?)\b"
            r"(?:(?!\b(?:instructions?|methods?|guidance|GroundTarget)\b)[^.!?;\n]){0,60}"
            r"\b(?:images?|pixels?|bbox(?:es)?|bounding box(?:es)?|coordinates?|objects?|targets?|masks?)\b", re.I)
        for match in claim.finditer(value["guidance"]):
            prefix = value["guidance"][:match.start()]
            if re.search(r"\b(?:do not|don't|never|avoid)\s+(?:use|ask|invoke|run)\s*$", prefix, re.I):
                continue
            raise ValueError("ConsultSkill only retrieves instructions; it cannot inspect images or compute boxes. "
                             "Use existing GroundTarget bindings and list GroundTarget in required_methods when needed")
