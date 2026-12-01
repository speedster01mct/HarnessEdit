"""Local case/principle retrieval; no model, labels or outcome-based ranking."""
from __future__ import annotations

import math
from collections import Counter
from functools import lru_cache

from harnessedit.memory.similarity import analysis_similarity, signature_similarity, text_tokens
from harnessedit.memory.applicability import (
    scope_match,
    task_scope,
    task_features,
    match_level,
    record_features,
    rule_applies,
)
from harnessedit.schemas import SIGNATURE_AXES, NEED_LEVEL_VALUE, TaskSignature


class TextIndex:
    def __init__(self, documents):
        vectors = {key: text_tokens(text) for key, text in documents.items()}
        frequency = Counter(word for vector in vectors.values() for word in vector)
        self.idf = {word: math.log((1 + len(vectors)) / (1 + count)) + 1
                    for word, count in frequency.items()}
        self.vectors = {key: self._vector(vector) for key, vector in vectors.items()}

    def _vector(self, counts):
        weights = {word: count * self.idf[word] for word, count in counts.items() if word in self.idf}
        norm = math.sqrt(sum(value * value for value in weights.values()))
        return {word: value / norm for word, value in weights.items()} if norm else {}

    def scores(self, query):
        vector = self._vector(text_tokens(query))
        return {key: sum(value * other.get(word, 0) for word, value in vector.items())
                for key, other in self.vectors.items()}

    def rank(self, query):
        return [key for key, score in sorted(self.scores(query).items(), key=lambda pair: (-pair[1], pair[0])) if score > 0]


def _text(value):
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return " ".join(_text(v) for v in value.values())
    if isinstance(value, list):
        return " ".join(_text(v) for v in value)
    return ""


def task_text(case):
    analysis = case["analysis"]
    fields = ("atomic_goals", "preserve_mentions", "explicit_constraints", "image_roles",
              "reasoning_requirements", "unresolved_gaps", "requirements")
    return case["instruction"] + " " + " ".join(_text(analysis.get(key, "")) for key in fields)


def rule_text(rule):
    return " ".join(rule.get(key, "") for key in
                    ("conditions", "recommendation", "execution_guidance", "exceptions"))


@lru_cache(maxsize=4)
def _indexes(identity, case_documents, rule_documents):
    return TextIndex(dict(case_documents)), TextIndex(dict(rule_documents))


def workflow_coverage(rows, limit, candidates=None, covered=()):
    """Keep relevant representatives without copying a multi-workflow case."""
    remaining, chosen, seen = list(rows), [], set(covered)
    names = set(candidates) if candidates is not None else {name for row in rows for name in row["workflows"]}
    while remaining and len(chosen) < limit:
        row = max(remaining, key=lambda row: (row.get("match_similarity", 0) + (.02 if row.get("subclass_match") else 0),
                      len((set(row["workflows"]) & names) - seen)))
        remaining.remove(row)
        chosen.append(row)
        seen.update(row["workflows"])
    return chosen


def _general_method(rule, records, signature, features, candidates):
    from harnessedit.router.candidate_policy import WORKFLOW_NEEDS
    related = set(rule["workflows"]) & set(candidates or {}) - {"DirectPE"}
    if not related:
        return False
    current = (signature or {}).get("needs", signature or {})
    for name in related:
        axis = WORKFLOW_NEEDS.get(name)
        axes = [axis] if axis else list(SIGNATURE_AXES) if name == "HybridPE" else []
        for axis in axes:
            if NEED_LEVEL_VALUE.get(current.get(axis, {}).get("level"), 0) >= 2:
                if any(NEED_LEVEL_VALUE.get(row.get("signature", {}).get("needs", row.get("signature", {}))
                       .get(axis, {}).get("level"), 0) >= 2 for row in
                       (records[ref] for ref in rule["support_ids"])):
                    return True
    shared = set(features["demands"]) & set(rule["task_features"]["demands"]) - {"multi_goal"}
    return bool(shared)


def retrieve(snapshot, instruction, settings, *, profile=None, analysis=None, signature=None, candidates=None):
    if not profile:
        return {"cases": [], "rules": []}
    scope = task_scope(profile)
    features = task_features(profile, analysis)
    from harnessedit.memory.categories import subclass_key
    query_subclass = subclass_key(scope["task_family"], features)
    view = snapshot.retrieval_view
    records, descriptions = view["records"], view["descriptions"]
    cases = [{**case, "match_level": match_level(features, case["task_features"])}
             for case in view["cases"] if scope_match(scope, task_scope(case["profile"]))] if settings.get("use_cases", True) else []
    rules = []
    for stored in view["rules"] if settings.get("use_principles", True) else []:
        rule = dict(stored)
        if candidates is not None and rule.get("required_methods"):
            rule["workflows"] = sorted(name for name, plan in candidates.items() if rule_applies(rule, name, plan))
            if not rule["workflows"]:
                continue
        applicable = rule["applicability"]
        if not applicable:
            continue
        if scope_match(scope, applicable):
            if scope['task_family'] == 'open_set' and features != rule['task_features']:
                continue
            rule["match_level"] = match_level(features, rule["task_features"])
        elif (scope["task_family"] != "open_set" and applicable["task_family"] != "open_set"
              and _general_method(rule, records, signature, features, candidates)):
            rule["match_level"] = "general"
        else:
            continue
        rules.append(rule)
    case_index, rule_index = _indexes(snapshot.identity,
        tuple((row["case_id"], task_text(row)) for row in cases),
        tuple((row["rule_id"], rule_text(row)) for row in rules))
    query = task_text({"instruction": instruction, "analysis": analysis or {}})
    case_text_scores, rule_text_scores = case_index.scores(query), rule_index.scores(query)
    def similarity(row, lexical):
        structural = analysis_similarity(analysis or {}, row.get("analysis", {}))
        historical = record_features(row)
        overlap = lambda key: len(set(features[key]) & set(historical[key])) / max(1, len(set(features[key]) | set(historical[key])))
        structural = .8 * structural + .1 * overlap("operation_groups") + .1 * overlap("input_modes")
        stored = row.get("signature", {})
        left, right = (signature or {}).get("needs", signature or {}), stored.get("needs", stored)
        need = (signature_similarity(TaskSignature.from_dict(left), TaskSignature.from_dict(right))
                if all(axis in left and axis in right for axis in SIGNATURE_AXES) else structural)
        return .6 * need + .3 * structural + .1 * lexical
    for case in cases:
        case["match_similarity"] = similarity(case, case_text_scores[case["case_id"]])
        case["subclass_match"] = case.get("subclass_id") == query_subclass
    for rule in rules:
        supported = [similarity(descriptions[ref], rule_text_scores[rule["rule_id"]]) for ref in rule["support_ids"]]
        rule["match_similarity"] = sum(supported) / len(supported) if supported else 0
    def ranked(rows, key):
        return sorted((row for row in rows if row["match_similarity"] >= float(settings.get("min_similarity", .45))),
                      key=lambda row: (-row["match_similarity"], row["match_level"] != "family_operation", row[key]))
    case_rank, rule_rank = ranked(cases, "case_id"), ranked(rules, "rule_id")
    # Keep similarity eligibility and parent fallback; prefer a known local branch.
    case_rank.sort(key=lambda row: row.get("subclass_id") != query_subclass)
    max_cases = max(0, int(settings.get("max_cases", 3)))
    max_rules = max(0, int(settings.get("max_context_rules", 4)))
    chosen_cases = workflow_coverage(case_rank, max_cases, candidates)
    chosen_rules = workflow_coverage([row for row in rule_rank if row["match_level"] != "general"],
                                    max_rules, candidates)
    general = [row for row in rule_rank if row["match_level"] == "general"]
    chosen_rules += general[:max(0, min(int(settings.get("max_general_rules", 1)), max_rules - len(chosen_rules)))]
    return {"cases": chosen_cases, "rules": chosen_rules, "comparison_cases": case_rank, "ranked_rules": rule_rank, "diagnostics": {
        "candidate_cases": len(cases), "candidate_rules": len(rules),
        "matched_cases": len(case_rank), "matched_rules": len(rule_rank)}}
