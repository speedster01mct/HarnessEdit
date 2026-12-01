"""Budgeted Case/Principle projections; numerical evidence stays outside VLM guidance."""
import json
from collections import defaultdict
from harnessedit.memory.trajectory_store import comparable_pairs
from harnessedit.memory.applicability import task_scope, record_features, rule_applies

def render_context(snapshot, instruction, settings, *, profile=None, analysis=None, signature=None,
                   execution_context=None, candidates=None, anchor=None, retrieved=None, selected=None):
    from harnessedit.memory.retrieval import retrieve, workflow_coverage
    retrieved = retrieved if retrieved is not None else retrieve(snapshot, instruction, settings, profile=profile, analysis=analysis,
                         signature=signature, candidates=candidates)
    from harnessedit.memory.preference import preference_table
    preferences = preference_table(retrieved.get("comparison_cases", []), candidates or {}, anchor,
                                   settings.get("calibration", {})) if anchor else {}
    result = {"cases": [], "principles": [], "workflow_evidence": {},
              "candidate_comparisons": [{"workflow": name, "anchor": anchor,
                  "quality_correction": value["correction"],
                  "tasks": sum(row["tasks"] for row in value["comparisons"])}
                  for name, value in preferences.items() if value["comparisons"]]}
    def applicable_observation(row):
        if row["selected_workflow"] != selected:
            return False
        recipe = row.get("recipe_id")
        return (not candidates or recipe == candidates.get(selected, {}).get("recipe_id") or
                (recipe is None and selected != "HybridPE"))
    if selected:
        cases = [c for c in retrieved.get("comparison_cases", retrieved["cases"]) if any(
            applicable_observation(r) for r in c["observations"])]
        rules = [r for r in retrieved.get("ranked_rules", retrieved["rules"])
                 if rule_applies(r, selected, (candidates or {}).get(selected, {}))]
        family = [r for r in rules if r["match_level"] != "general"]
        limit = max(0, int(settings.get("max_context_rules", 4)))
        rules = family[:limit] + [r for r in rules if r["match_level"] == "general"][:max(
            0, min(int(settings.get("max_general_rules", 1)), limit - len(family)))]
        retrieved = {**retrieved,
            "cases": cases[:max(0, int(settings.get("max_cases", 3)))], "rules": rules}
        result.pop("candidate_comparisons")
    shown_cases, shown_rules = [], []
    omitted = 0
    execution_context = execution_context or {}
    records = {row["trajectory_id"]: row for row in snapshot.records}
    def short(value, limit=240):
        return (value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))[:limit]
    def comparisons_view(rows):
        pairs = comparable_pairs(rows)
        ranked = [{**pair, "workflows": [pair["left_workflow"], pair["right_workflow"]]} for pair in pairs]
        shown = workflow_coverage(ranked, max(4, len(candidates or {})), candidates)
        return [{key: value for key, value in pair.items() if key != "workflows"} for pair in shown], len(pairs) - len(shown)
    def case_view(case):
        if selected:
            observations = [r for r in case["observations"] if applicable_observation(r)]
            return {"case_id": case["case_id"], "instruction": short(case["instruction"]),
                "match_level": case["match_level"], "workflows": [selected],
                "observations": [{"selected_workflow": selected, "recipe_id": r.get("recipe_id"),
                    "status": r["status"], "input_method": short(r.get("input_strategy", {}), 350),
                    "deliverables": short(r.get("deliverables", {}), 500)} for r in observations[:2]]}
        groups = defaultdict(list)
        for row in case["observations"]:
            groups[(row["selected_workflow"], row.get("recipe_id"), row.get("evaluation_context_id"),
                    row.get("generation_context", {}).get("source_execution"),
                    row.get("generation_context", {}).get("generator_model"))].append(row)
        views = []
        def priority(item):
            (_, _, _, implementation, generator), rows = item
            return (bool(candidates) and item[0][0] not in candidates,
                    bool(candidates) and item[0][1] != candidates.get(item[0][0], {}).get("recipe_id"),
                    generator != execution_context.get("generator"),
                    implementation != execution_context.get("method"), str(item[0]))
        for _, rows in sorted(groups.items(), key=priority):
            row = sorted(rows, key=lambda r: (not r["valid"], r["trajectory_id"]))[0]
            view = {key: row.get(key) for key in ("trajectory_id", "selected_workflow", "executed_workflow",
                "status", "score", "reward", "protocol_id", "recipe_id", "planned_primitives", "applied_primitives")}
            view["context"] = str(row.get("evaluation_context_id") or "unscored")[:12]
            view["generation_context"] = row.get("generation_context", {})
            if row.get("generation_stages"):
                view["generation_stages"] = [{"attempt": stage["attempt"], "images": stage["images"]}
                                             for stage in row["generation_stages"]]
            view["observations"] = len(rows)
            view["failures"] = sum(r["status"] != "completed" for r in rows)
            view["input_method"] = short(row.get("input_strategy") or {"prompt_excerpt": row.get("prompt", "")})
            view["deliverables"] = short(row.get("deliverables", {}))
            views.append(view)
        primary, extra = {}, []
        for view in views:
            action = view["recipe_id"] or view["selected_workflow"]
            if action in primary:
                extra.append(view)
            else:
                primary[action] = view
        from harnessedit.registries import WORKFLOW_IDS
        ordered = [*primary.values(), *extra][:len(WORKFLOW_IDS)]
        pairs, omitted_pairs = comparisons_view([records[row["trajectory_id"]] for row in ordered])
        return {"case_id": case["case_id"], "subclass_id": case.get("subclass_id"),
                "instruction": short(case["instruction"]),
                "applicability": task_scope(case["profile"]),
                "task_features": record_features(case["observations"][0]),
                "match_level": case["match_level"],
                "match_similarity": round(case["match_similarity"], 4),
                "input_count": case["input_count"], "requirements": short(case["analysis"], 400),
                "observations": ordered, "comparisons": pairs,
                "omitted_comparisons": omitted_pairs, "omitted_observations": max(0, len(views) - len(WORKFLOW_IDS))}
    def rule_view(rule):
        if selected:
            return {**{key: rule.get(key, "") for key in ("rule_id", "conditions", "recommendation",
                "execution_guidance", "exceptions", "scope", "workflows", "required_methods", "match_level")}, "purpose": "execution"}
        view = {key: rule.get(key, "") for key in
                ("rule_id", "conditions", "recommendation", "execution_guidance", "exceptions", "scope", "evidence_kind")}
        view["comparison_count"] = rule.get("comparison_count", 0)
        view["applicability"] = rule["applicability"]
        view["task_features"] = rule["task_features"]
        view["workflows"] = rule["workflows"]
        view["match_level"] = rule["match_level"]
        view["match_similarity"] = round(rule["match_similarity"], 4)
        view["purpose"] = "execution"
        refs = dict.fromkeys(rule["support_ids"] + rule.get("counterexample_ids", []) + rule.get("comparison_ids", []))
        view["comparisons"], view["omitted_comparisons"] = comparisons_view([records[ref] for ref in refs])
        view["observed"] = [{"context": str(s["context"] or "unscored")[:12], "workflow": s["workflow"],
            "generator": s.get("generator"), "implementation": s.get("implementation"), "recipe_id": s.get("recipe_id"),
            "tasks": s["tasks"], "reward": s["mean_reward"], "failures": s["execution_failures"]}
            for s in rule.get("evidence_summary", [])]
        if rule["match_level"] == "general":
            view["comparisons"], view["observed"] = [], []
        return view
    def encoded():
        result["workflow_evidence"] = {name: {
            "case_ids": [card["case_id"] for card in result["cases"]
                         if any(row["selected_workflow"] == name for row in card["observations"])],
            "rule_ids": [card["rule_id"] for card in result["principles"] if name in card["workflows"]]}
            for name in ([selected] if selected else candidates or {})}
        return json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    # Interleave complete cards so a long branch cannot consume the entire budget first.
    for index in range(max(len(retrieved["cases"]), len(retrieved["rules"]))):
        for source, target, project, ids, key in (
            ("rules", "principles", rule_view, shown_rules, "rule_id"),
            ("cases", "cases", case_view, shown_cases, "case_id")):
            if index >= len(retrieved[source]):
                continue
            item = retrieved[source][index]
            result[target].append(project(item))
            if len(encoded().encode()) > int(settings.get("max_prefix_bytes", 12000)):
                result[target].pop()
                omitted += 1
            else:
                ids.append(item[key])

    text = encoded() if shown_cases or shown_rules or (not selected and any(v["comparisons"] for v in preferences.values())) else ""
    cards = [*result["cases"], *result["principles"]]
    covered = {row["selected_workflow"] for card in result["cases"] for row in card["observations"]}
    covered.update(name for card in result["principles"] for name in card["workflows"])
    summary = {"memory_family": task_scope(profile)["task_family"],
               "retrieval_counts": {level: sum(card["match_level"] == level for card in cards)
                                    for level in ("family_operation", "family", "general")},
               "covered_workflows": sorted(covered), "context_bytes": len(text.encode()),
               "routing_actions": sorted(name for name, value in preferences.items() if value["correction"]),
               "budget_omitted": omitted,
               **retrieved.get("diagnostics", {})}
    return {"prefix": text, "case_ids": shown_cases, "rule_ids": shown_rules,
            "preferences": preferences,
            "omitted_items": omitted, "retrieval_summary": summary}
