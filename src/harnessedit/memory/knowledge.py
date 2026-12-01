"""Evidence-linked principles, immutable case snapshots and bounded contexts."""
from __future__ import annotations

import json
import os
import copy
import warnings
from collections import defaultdict, OrderedDict
from dataclasses import dataclass
from functools import lru_cache, cached_property
from threading import RLock

from harnessedit.memory.readonly import freeze
from harnessedit.memory.context import render_context

__all__ = ["MemorySnapshot", "load_snapshot", "write_snapshot", "load_knowledge", "active_knowledge",
           "render_context", "validate_rules", "memory_coverage", "distillation_settings", "normalize_distillation_settings"]
from pathlib import Path

from harnessedit.common.paths import atomic_json, digest, inside, read_json
from harnessedit.memory.trajectory_store import comparable_pairs
from harnessedit.memory.applicability import (
    case_descriptions,
    rule_metadata,
    task_scope,
    record_features,
)


@dataclass(frozen=True)
class MemorySnapshot:
    identity: str
    records: list
    knowledge: dict
    case_index: dict | None = None

    def __post_init__(self):
        object.__setattr__(self, "records", freeze(self.records))
        object.__setattr__(self, "knowledge", freeze(self.knowledge))
        if self.case_index is not None:
            object.__setattr__(self, "case_index", freeze(self.case_index))

    @cached_property
    def retrieval_view(self):
        from harnessedit.memory.trajectory_store import group_cases
        from harnessedit.memory.categories import build_case_index
        index = self.case_index or build_case_index(self.records)
        records = {row["trajectory_id"]: row for row in self.records}
        descriptions = case_descriptions(self.records)
        cases = group_cases(self.records)
        indexed = {ref for case in index['cases'].values() for ref in case['trajectory_ids']}
        if set(index["cases"]) != {case["case_id"] for case in cases} or indexed != set(records):
            index = build_case_index(self.records, min_sources=index.get('min_sources', 2))
        for case in cases:
            case["subclass_id"] = index["cases"][case["case_id"]]["subclass_id"]
            case["workflows"] = sorted({r["selected_workflow"] for r in case["observations"]})
            case["task_features"] = record_features(case["observations"][0])
        rules = [{**rule, **rule_metadata(rule, records, descriptions)} for rule in self.knowledge["rules"]]
        return freeze({"records": records, "descriptions": descriptions, "cases": cases, "rules": rules,
                       "case_index": index})


def active_knowledge(root: Path, generator="qwen_image2.1") -> Path:
    from harnessedit.memory.layout import active_pointer
    pointer = read_json(active_pointer(root, "knowledge_active.json", generator))
    path = inside(root, pointer["snapshot"])
    if digest(path.read_bytes()) != pointer["snapshot_sha256"]:
        raise ValueError("published experience changed")
    return path


@lru_cache(maxsize=256)
def _read(path, expected, modified, size, changed):
    raw = Path(path).read_bytes()
    if expected is not None and digest(raw) != expected:
        raise ValueError("memory asset changed: " + str(path))
    return ([json.loads(line) for line in raw.splitlines() if line.strip()]
            if str(path).endswith(".jsonl") else json.loads(raw))


def _asset(path, expected=None):
    path = Path(path)
    stat = path.stat()
    return _read(str(path.resolve()), expected, stat.st_mtime_ns, stat.st_size, stat.st_ctime_ns)


_SNAPSHOTS = OrderedDict()
_SNAPSHOT_LOCK = RLock()


def _stamp(path):
    try:
        stat = Path(path).stat()
    except FileNotFoundError:
        return None
    return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size, stat.st_ino


def load_snapshot(path, root=None):
    path = Path(path).resolve()
    root = Path(root).resolve() if root else path.parent
    key = (str(path), str(root))
    with _SNAPSHOT_LOCK:
        cached = _SNAPSHOTS.get(key)
        if cached and all(_stamp(p) == stamp for p, stamp in cached[1].items()):
            _SNAPSHOTS.move_to_end(key)
            return cached[0]
        dependencies = {}
        result = _load_snapshot(path, root, dependencies)
        _SNAPSHOTS[key] = result, dependencies
        _SNAPSHOTS.move_to_end(key)
        while len(_SNAPSHOTS) > 8:
            _SNAPSHOTS.popitem(last=False)
        return result


def _load_snapshot(path, root, dependencies):
    def asset(source, expected=None):
        source = Path(source)
        before = _stamp(source)
        value = _asset(source, expected)
        if _stamp(source) != before:
            raise ValueError("memory asset changed while loading: " + str(source))
        dependencies[str(source)] = before
        return value

    path = Path(path).resolve()
    root = Path(root).resolve() if root else path.parent
    first, visited, deltas, knowledge, case_index = None, set(), [], None, None
    while path is not None:
        if path in visited:
            raise ValueError("cyclic memory snapshot")
        visited.add(path)
        value = asset(path)
        if value.get("memory_kind") == "distilled_experience":
            knowledge = knowledge or value
            source = path.with_name("trajectories.jsonl")
            if source.is_file():
                deltas.append(asset(source))
            else:
                dependencies[str(source)] = None
            first = first or digest({"knowledge": value["identity"], "records": deltas})
            break
        if value.get("memory_kind") != "dual_experience":
            raise ValueError("expected dual_experience snapshot or distilled_experience knowledge")
        body = {key: item for key, item in value.items() if key != "snapshot_id"}
        if digest(body) != value["snapshot_id"]:
            raise ValueError("memory snapshot identity mismatch")
        first = first or value["snapshot_id"]
        def reference(ref):
            target = inside(root, os.path.relpath(path.parent / ref["path"], root))
            asset(target, ref["sha256"])
            return target
        if value.get("trajectory_delta"):
            deltas.append(asset(reference(value["trajectory_delta"])))
        if value.get("case_index"):
            index = asset(reference(value["case_index"]))
            case_index = case_index or index
        if knowledge is None and value.get("knowledge"):
            knowledge = asset(reference(value["knowledge"]))
        path = reference(value["parent"]) if value.get("parent") else None
    if knowledge is None or knowledge.get("memory_kind") != "distilled_experience":
        raise ValueError("memory snapshot lacks valid principles")
    records = {}
    for delta in reversed(deltas):
        for record in delta:
            key = record["trajectory_id"]
            if key in records and records[key] != record:
                raise ValueError("conflicting observations share a trajectory ID")
            records[key] = record
    knowledge = copy.deepcopy(knowledge)
    validate_rules(knowledge["rules"], list(records.values()))
    return MemorySnapshot(first, list(records.values()), knowledge, case_index)


def write_snapshot(path, *, trajectories, knowledge=None, parent=None, root=None, case_index=None):
    path = Path(path)
    root = Path(root).resolve() if root else path.parent.resolve()
    def reference(source):
        if source is None:
            return None
        source = Path(source).resolve()
        inside(root, os.path.relpath(source, root))
        return {"path": os.path.relpath(source, path.parent), "sha256": digest(source.read_bytes())}
    body = {"memory_kind": "dual_experience", "parent": reference(parent),
            "trajectory_delta": reference(trajectories), "knowledge": reference(knowledge)}
    if case_index is not None:
        body["case_index"] = reference(case_index)
    value = {**body, "snapshot_id": digest(body)}
    if path.is_file() and read_json(path) != value:
        raise ValueError("immutable memory snapshot changed")
    atomic_json(path, value)
    return value["snapshot_id"]


def load_knowledge(path: Path, root=None):
    return load_snapshot(path, root).knowledge


def distillation_settings(default):
    return normalize_distillation_settings(default.get("routing", {}).get("experience", {}).get("distillation", {}))


def normalize_distillation_settings(settings):
    settings = dict(settings)
    for old, new in (("max_rules_per_category", "family_soft_limit"),
                     ("max_rules_per_family", "family_soft_limit"), ("max_rules", "max_rules_total")):
        if old in settings:
            value = settings.pop(old)
            settings.setdefault(new, value)
            warnings.warn(f"{old} is replaced by {new}", FutureWarning, stacklevel=2)
    return settings


def memory_coverage(records, rules):
    from harnessedit.memory.trajectory_store import group_cases
    families = {}
    for case in group_cases(records):
        family = task_scope(case["profile"])["task_family"]
        item = families.setdefault(family, {"applicability": {"task_family": family},
            "tasks": 0, "rules": 0, "workflows": {}})
        item["tasks"] += 1
        for name in sorted({row["selected_workflow"] for row in case["observations"]}):
            item["workflows"][name] = item["workflows"].get(name, 0) + 1
    for rule in rules:
        family = rule["applicability"]["task_family"]
        families[family]["rules"] += 1
    return [families[key] for key in sorted(families)]


def validate_rules(rules, records, *, max_rules=None):
    if not isinstance(rules, list):
        raise ValueError("distillation rules must be an array")
    if max_rules is not None and len(rules) > max_rules:
        raise ValueError(f"distillation requires at most {max_rules} rules")
    index = {r["trajectory_id"]: r for r in records}
    descriptions = case_descriptions(records)
    seen = set()
    for rule in rules:
        if not isinstance(rule, dict):
            raise ValueError("experience rule must be an object")
        for key in ("rule_id", "conditions", "recommendation", "scope"):
            if not isinstance(rule.get(key), str) or not rule[key].strip():
                raise ValueError(f"experience rule requires {key}")
        if not isinstance(rule.get("execution_guidance", ""), str):
            raise ValueError("execution_guidance must be a string")
        if rule["rule_id"] in seen:
            raise ValueError("duplicate rule ID")
        seen.add(rule["rule_id"])
        if rule.get("evidence_kind") not in {"paired_comparison", "single_path_observation", "execution_observation"}:
            raise ValueError("invalid evidence_kind")
        support, counter = rule.get("support_ids"), rule.get("counterexample_ids", [])
        comparisons = rule.get("comparison_ids", [])
        if (not isinstance(support, list) or not support or not isinstance(counter, list) or not isinstance(comparisons, list)
                or any(not isinstance(ref, str) or ref not in index for ref in support + counter + comparisons)):
            raise ValueError("rules require existing trajectory references")
        cited = [index[ref] for ref in dict.fromkeys(support + counter + comparisons)]
        if rule["evidence_kind"] != "execution_observation" and any(not row["valid"] for row in cited):
            raise ValueError("quality rules cannot cite invalid scores")
        pairs = comparable_pairs(cited)
        if rule["evidence_kind"] == "paired_comparison" and not pairs:
            raise ValueError("paired rule requires comparable same-task workflows")
        if "required_methods" in rule:
            from harnessedit.memory.distill_protocol import observed_methods
            required = rule["required_methods"]
            if (not isinstance(required, list) or not required or
                    any(not isinstance(method, str) for method in required) or
                    rule.get("method_scope") not in required or
                    any(not set(required) <= set(observed_methods(index[ref])) for ref in support)):
                raise ValueError("principle capabilities must be grounded in its supporting executions")
        derived = rule_metadata(rule, index, descriptions)
        applicable = derived["applicability"]
        if applicable is None:
            raise ValueError("a principle must cite one known task family")
        stored = rule.get("applicability")
        if stored and set(stored) == {"task_family"} and stored != applicable:
            raise ValueError("rule applicability differs from its cited task categories")
        rule.update(derived)
        rule["purpose"] = "execution"
        rule["comparison_count"] = len(pairs)
        grouped = defaultdict(list)
        for ref in dict.fromkeys(support + counter + comparisons):
            item = index[ref]
            generation = item.get("generation_context", {})
            grouped[(item["evaluation_context_id"], item["selected_workflow"],
                     generation.get("generator_model"), generation.get("source_execution"), item.get("recipe_id"))].append(item)
        summaries = []
        for (context, workflow, generator, implementation, recipe), observations in sorted(grouped.items(), key=lambda pair: str(pair[0])):
            scored = [r for r in observations if r["valid"]]
            counts = defaultdict(float)
            for item in observations:
                for section in ("routing", "pe", "generator"):
                    for key, value in item["costs"].get(section, {}).items():
                        if type(value) in (int, float):
                            counts[key] += value
            summaries.append({"context": context, "workflow": workflow, "generator": generator,
                "implementation": implementation, "recipe_id": recipe,
                "tasks": len({digest([r["instruction"], r["input_hashes"]]) for r in observations}), "observations": len(observations),
                "mean_reward": round(sum(r["reward"] for r in scored) / len(scored), 4) if scored else None,
                "mean_method_usage": {key: round(value / len(observations), 4) for key, value in sorted(counts.items())},
                "execution_failures": sum(r["status"] != "completed" for r in observations)})
        rule["evidence_summary"] = summaries
    return rules


