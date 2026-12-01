"""Seven task families, with soft task features shared by memory consumers."""
from __future__ import annotations

from collections import defaultdict
from harnessedit.schemas import TASK_FAMILIES, normalize_operation_group


def task_scope(profile):
    family = (profile or {}).get("task_family", "open_set")
    return {"task_family": family if family in TASK_FAMILIES else "open_set"}


def task_features(profile, analysis=None, input_count=1):
    profile, analysis = profile or {}, analysis or {}
    demands = {"reasoning:" + row["kind"] for row in analysis.get("reasoning_requirements", [])}
    if len(analysis.get("atomic_goals", [])) > 1:
        demands.add("multi_goal")
    for row in analysis.get("unresolved_gaps", []):
        demands.add("evidence:" + (row.get("modality") or "text"))
    for key in ("text_changes", "counts", "relations"):
        if analysis.get("requirements", {}).get(key):
            demands.add(key)
    if any(row.get("kind") in {"target", "instance", "attribute_binding", "reference", "region", "locality", "small_target"}
           for row in analysis.get("ambiguities", [])):
        demands.add("target_binding")
    return {"operation_groups": [normalize_operation_group(profile.get("operation_group") or "open_set")],
            "input_modes": [profile.get("input_mode", "single_image" if input_count == 1 else "open_set")],
            "demands": sorted(demands)}


def record_scope(record):
    return task_scope(record.get("profile"))


def record_features(record):
    return task_features(record.get("profile"), record.get("analysis"), len(record.get("input_hashes", [])) or 1)


def case_key(record):
    return record["instruction"], tuple(record["input_hashes"])


def case_descriptions(records):
    canonical = {}
    for row in sorted(records, key=lambda row: row["trajectory_id"]):
        canonical.setdefault(case_key(row), row)
    return {row["trajectory_id"]: canonical[case_key(row)] for row in records}


def scope_key(scope):
    return scope["task_family"]


def scope_match(current, historical):
    return int(current["task_family"] == historical["task_family"])


def rule_scope(rule, records, descriptions=None):
    descriptions = descriptions if descriptions is not None else case_descriptions(list(records.values()))
    scopes = {scope_key(record_scope(descriptions[ref])) for ref in
              dict.fromkeys(rule["support_ids"] + rule.get("counterexample_ids", []) + rule.get("comparison_ids", []))}
    if len(scopes) != 1:
        return None
    return {"task_family": scopes.pop()}


def rule_metadata(rule, records, descriptions=None):
    refs = list(dict.fromkeys(rule["support_ids"]))
    features = [record_features(records[ref]) for ref in refs]
    return {"applicability": rule_scope(rule, records, descriptions),
            "task_features": {key: sorted({value for row in features for value in row[key]})
                              for key in ("operation_groups", "input_modes", "demands")},
            "workflows": sorted({records[ref]["selected_workflow"] for ref in refs})}


def rule_applies(rule, workflow, plan):
    """Execution applicability follows required capabilities, never comparison baselines."""
    from harnessedit.registries import WORKFLOW_IDS
    required = rule.get("required_methods")
    if required is None:
        return workflow in rule["workflows"]
    capabilities = set(plan.get("primitives", [])) | {workflow}
    return set(required) <= capabilities and all(name not in WORKFLOW_IDS or name == workflow for name in required)


def match_level(current, features):
    shared = set(current["operation_groups"]) & set(features["operation_groups"]) - {"open_set"}
    return "family_operation" if shared else "family"


def category_groups(values, scope):
    grouped = defaultdict(list)
    for value in values:
        grouped[scope_key(scope(value))].append(value)
    return [grouped[key] for key in sorted(grouped)]
