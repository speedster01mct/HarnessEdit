"""Input-only Case subclasses within the fixed task families."""
from collections import defaultdict

from harnessedit.common.paths import digest
from harnessedit.memory.applicability import case_descriptions, record_features, record_scope
from harnessedit.memory.trajectory_store import group_cases
from harnessedit.schemas import TASK_FAMILIES


def subclass_key(family, features):
    return "sub-" + digest({"family": family, "features": features})[:16]


def build_case_index(records, *, min_sources=2):
    """Rebuild reproducibly; repeated outcomes/seeds cannot create a subclass."""
    min_sources = max(2, int(min_sources))
    descriptions = case_descriptions(records)
    families = {name: {"case_ids": [], "subclasses": {}, "unassigned_case_ids": []}
                for name in sorted(TASK_FAMILIES)}
    cases, groups = {}, defaultdict(list)
    for case in group_cases(records):
        row = descriptions[case["trajectory_ids"][0]]
        family, features = record_scope(row)["task_family"], record_features(row)
        source = row.get("source_group_id") or row.get("source_identity", {}).get("parent_group_id")
        # Source image identity is the conservative fallback for old histories.
        source = str(source) if source is not None else digest(row["input_hashes"][:1])
        key = subclass_key(family, features)
        cases[case["case_id"]] = {"family": family, "features": features,
            "source_group": source, "trajectory_ids": case["trajectory_ids"], "subclass_id": None}
        families[family]["case_ids"].append(case["case_id"])
        groups[family, key].append(case["case_id"])
    for (family, key), members in sorted(groups.items()):
        sources = {cases[member]["source_group"] for member in members}
        if len(sources) < min_sources:
            families[family]["unassigned_case_ids"].extend(members)
            continue
        features = cases[members[0]]["features"]
        families[family]["subclasses"][key] = {"features": features, "case_ids": members,
            "independent_sources": len(sources), "label": " / ".join(
                features["operation_groups"] + features["input_modes"] + features["demands"])}
        for member in members:
            cases[member]["subclass_id"] = key
    body = {"schema_version": 1, "min_sources": min_sources, "families": families, "cases": cases}
    return {**body, "identity": digest(body)}
