"""Bounded, task-matched quality corrections against a common observed action."""
from collections import defaultdict
from statistics import mean

from harnessedit.common.paths import digest
from harnessedit.memory.trajectory_store import comparable_pairs


def preference_table(cases, candidates, anchor, settings):
    samples = defaultdict(dict)
    for case in cases:
        rows = []
        for row in case["observations"]:
            name = row["selected_workflow"]
            plan = candidates.get(name)
            if plan is None or row.get("executed_workflow", name) != name:
                continue
            if row.get("recipe_id") and row["recipe_id"] != plan.get("recipe_id"):
                continue
            expected = set(plan.get("primitives", ())) - {"AssembleInput", "Verify"}
            applied = set(row.get("planned_primitives", ())) - {"AssembleInput", "Verify"}
            if applied and applied != expected:
                continue
            rows.append(row)
        index = {row["trajectory_id"]: row for row in rows}
        # Compare with the same observed anchor, never an unrelated winner.
        for pair in comparable_pairs(rows):
            left, right = index[pair["left"]], index[pair["right"]]
            if anchor not in (left["selected_workflow"], right["selected_workflow"]):
                continue
            baseline, challenger = (left, right) if left["selected_workflow"] == anchor else (right, left)
            channel = "online" if challenger.get("source_identity", {}).get("experiment") else "offline"
            key = (challenger["selected_workflow"], channel, challenger.get("evaluation_context_id"))
            task = digest([challenger["instruction"], challenger["input_hashes"]])
            signal = challenger["reward"] - baseline["reward"]
            samples[key].setdefault(task, []).append((signal, case["match_similarity"]))
    result = {name: {"correction": 0.0, "comparisons": []} for name in candidates}
    margin = float(settings.get("tie_margin", .02))
    shrinkage = float(settings.get("support_shrinkage", 4))
    for (name, channel, protocol), tasks in sorted(samples.items(), key=lambda item: str(item[0])):
        observations = [(mean(v for v, _ in values), mean(s for _, s in values)) for values in tasks.values()]
        signs = [(1 if delta > margin else -1 if delta < -margin else 0, similarity)
                 for delta, similarity in observations]
        mass = sum(weight for _, weight in signs)
        preference = sum(sign * weight for sign, weight in signs) / mass if mass else 0.0
        strength = len(tasks) / (len(tasks) + shrinkage) * mass / len(tasks)
        scale = float(settings.get(channel + "_weight", .10 if channel == "online" else .08))
        result[name]["comparisons"].append({"channel": channel, "protocol": protocol, "anchor": anchor,
            "tasks": len(tasks), "wins": sum(s > 0 for s, _ in signs), "losses": sum(s < 0 for s, _ in signs),
            "ties": sum(s == 0 for s, _ in signs), "mean_delta": mean(d for d, _ in observations),
            "strength": strength, "correction": scale * strength * preference})
    for value in result.values():
        # Protocols remain separate; one context cannot increase the channel's bound.
        for channel in ("offline", "online"):
            groups = [r for r in value["comparisons"] if r["channel"] == channel]
            count = sum(r["tasks"] for r in groups)
            value["correction"] += sum(r["correction"] * r["tasks"] for r in groups) / count if count else 0
    return result
