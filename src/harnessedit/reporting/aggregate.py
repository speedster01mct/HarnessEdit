"""Aggregate native benchmark scores, saved decisions and paired comparisons."""
from __future__ import annotations
from harnessedit.reporting.stats import mean as _mean

import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

from harnessedit.artifacts import expand_run_artifact
from harnessedit.experiments.modes import is_online_mode
from harnessedit.experiments.engine.online import feedback_policy
from harnessedit.common.paths import atomic_text, read_json
from harnessedit.baselines import METHODS as EXTERNAL_METHODS
from harnessedit.timing import CLOCK, active_seconds
from harnessedit.reporting.latency import paired_latency




def score_mean(rows, field="Score", categories=()):
    if not categories:
        return _mean([row.get(field) for row in rows])
    values = [_mean([row.get(field) for row in rows if row["category"] == category])
              for category in categories]
    return None if any(value is None for value in values) else statistics.mean(values)


def score_curve(rows, field="Delta", categories=()):
    """Cumulative means remain missing until every required category is represented."""
    totals, counts, result = defaultdict(float), defaultdict(int), []
    keys = tuple(categories) or ("all",)
    for row in rows:
        value = row.get(field)
        if type(value) in (int, float) and math.isfinite(value):
            key = row["category"] if categories else "all"
            totals[key] += value
            counts[key] += 1
        result.append(statistics.mean(totals[key] / counts[key] for key in keys)
                      if all(counts[key] for key in keys) else None)
    return result


def _summary(rows, metric_fields, categories=(), *, direct=None):
    scored = [row for row in rows if row.get("Score") is not None]
    timing = paired_latency(rows, direct) if direct is not None else None
    return {"Score": score_mean(scored, categories=categories), "Valid": len(scored), "N": len(rows),
            "Cost": timing["relative_latency"] if timing is not None else _mean([r.get("method_cost") for r in rows]),
            **({"TimingPairs": timing["timing_pairs"], "DirectReferenceSeconds": timing["direct_reference_seconds"]} if timing is not None else {}),
            "LatencySeconds": _mean([r.get("method_seconds") for r in rows]),
            "LatencyN": sum(r.get("method_seconds") is not None for r in rows),
            **{key: _mean([r.get(key) for r in rows]) for key in metric_fields}}


def _csv(path, rows):
    import io
    if not rows:
        return
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, buffer.getvalue())


def warm_comparison(rows, specifications, *, baseline="warm-frozen", target="warm-online-full", categories=(), shared_snapshot=True):

    """Same-seed, same-task comparison in the saved Online sample order."""
    frozen, online = baseline, target
    warnings, blocked = [], []
    if not all(method in specifications for method in (frozen, online)):
        return [], [], {"available": False, "reason": f"{baseline} and {target} are both required", "warnings": []}
    left, right = specifications[frozen], specifications[online]
    for field in (("snapshot_sha256",) if shared_snapshot else ()) + ("config_fingerprint", "single_pass", "routing_cost_scale"):
        a, b = left.get(field), right.get(field)
        if a is None or b is None:
            warnings.append(f"{field} is not fully recorded")
        elif a != b:
            blocked.append(f"different {field}")
    if blocked:
        return [], [], {"available": False, "reason": "; ".join(blocked), "warnings": warnings}
    lookup = {(r["seed"], r["sample_id"]): r for r in rows
              if r["method"] == frozen and r["Score"] is not None}
    paired = []
    for row in rows:
        if row["method"] != online or row["Score"] is None:
            continue
        other = lookup.get((row["seed"], row["sample_id"]))
        if other is None:
            continue
        if row["category"] != other["category"]:
            raise ValueError("paired benchmark samples have inconsistent category metadata")
        paired.append({"seed": row["seed"], "sample_id": row["sample_id"], "category": row["category"],
                       "order_index": row["order_index"], "feedback_round": row.get("feedback_round"),
                       "FrozenScore": other["Score"], "OnlineScore": row["Score"],
                       "Delta": row["Score"] - other["Score"],
                       "frozen_workflow": other["selected_workflow"], "online_workflow": row["selected_workflow"]})
    paired.sort(key=lambda row: (row["seed"], row["order_index"]))
    summaries = []
    groups = {"All": paired}
    for row in paired:
        groups.setdefault(row["category"], []).append(row)
    for category, values in groups.items():
        if values:
            required = categories if category == "All" else ()
            summaries.append({"category": category, "FrozenScore": score_mean(values, "FrozenScore", required),
                              "OnlineScore": score_mean(values, "OnlineScore", required),
                              "Delta": score_mean(values, "Delta", required), "Valid": len(values)})
    return paired, summaries, {"available": bool(paired), "reason": "" if paired else "No jointly valid same-seed samples",
                               "warnings": warnings, "paired_samples": len(paired)}


def _audit(run: Path, row: dict) -> dict:
    """Read saved decisions only; never reconstruct historical routes with new code."""
    path = run / "result.json"
    payload = expand_run_artifact(read_json(path), path) if path.is_file() else {}
    route = payload.get("route", {})
    execution = payload.get("execution", {})
    sample = read_json(run / "sample.json") if (run / "sample.json").is_file() else {}
    failure = read_json(run / "failure.json") if (run / "failure.json").is_file() else {}
    candidates = route.get("candidates")
    recommendation = route.get("prior_recommendation") or route.get("anchor_workflow") or route.get("primary_workflow")
    important = {route.get("selected_workflow"), recommendation, "DirectPE"}
    visible = ([candidate for index, candidate in enumerate(candidates)
                if index < 3 or candidate.get("workflow") in important]
               if isinstance(candidates, list) else None)
    def cell(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")) if value is not None else "unknown"
    return {"method": row["method"], "sample_id": row["sample_id"], "seed": row["seed"],
            "router_strategy": route.get("router_strategy"), "router_id": route.get("router_id"),
            "order": row["order_index"] + 1, "feedback_round": row.get("feedback_round"),
            "needs": cell(payload.get("task_signature", {}).get("needs")),
            "reasoning_requirements": cell(payload.get("task_analysis", {}).get("reasoning_requirements")),
            "analysis_adjustments": cell(payload.get("analysis_adjustments")),
            "filtered_candidates": cell(route.get("filtered_candidates")),
            "explored": route.get("explored"),
            "exploration_probability": route.get("exploration_probability"),
            "objective": route.get("objective"),
            "knowledge_id": route.get("knowledge_id"), "prefix_sha256": route.get("prefix_sha256"),
            "snapshot_id": route.get("snapshot_id"), "prior_recommendation": recommendation,
            "decision_basis": route.get("decision_basis"),
            "memory_category": cell(route.get("memory_category")),
            "retrieval_summary": cell(route.get("retrieval_summary")),
            "recipe_id": route.get("recipe_id"), "matched_case_ids": cell(route.get("matched_case_ids")),
            "matched_rule_ids": cell(route.get("matched_rule_ids")),
            "decision_reason": route.get("selection_reason"),
            "candidates": cell(visible),
            "selected_workflow": row.get("selected_workflow"), "executed_workflow": row.get("executed_workflow"),
            "steps": cell(execution.get("steps")), "fallback_reasons": cell(execution.get("fallback_reasons")),
            "enhancements": cell(execution.get("enhancements")),
            "Score": row.get("Score"), "Cost": row.get("method_cost"),
            "error": execution.get("error") or sample.get("error") or sample.get("judge_error") or failure.get("error"),
            "artifact": str((path if path.is_file() else run / "failure.json").relative_to(run.parents[2]))
                        if path.is_file() or failure else "unknown"}


def aggregate(root: Path, *, benchmark: str, modes: tuple[str, ...] | None = None,
              metric_fields: tuple[str, ...] = (), include_subtasks: bool = False,
              score_categories=(), score_divisor=1, score_range=(0, 100), experiments=None, primary_metric="score") -> dict:
    label = {"risebench": "RISEBench", "krisbench": "KRISBench", "imgedit": "ImgEdit-Bench", "geditbench": "GEdit-Bench-EN"}[benchmark]
    supplied = experiments or {}
    experiments = list(supplied.values()) if supplied else ([root] if (root / "manifest.json").is_file() else sorted(
        path.parent for path in root.glob("*/manifest.json")))
    labels = {Path(value).resolve(): key for key, value in supplied.items()}
    if not experiments:
        raise ValueError(f"no {label} experiment manifests under {root}")
    contexts, all_rows, audits, policies, splits, selections = set(), [], [], {}, set(), set()
    specifications, judge_models, online_feedback = {}, set(), {}
    routing_policies, cost_scopes = set(), set()
    holdout, subset = False, None
    for experiment in experiments:
        manifest = read_json(experiment / "manifest.json")
        if manifest.get("benchmark") == "minibench":
            continue  # Warm-up is training data, never a test method.
        if manifest.get("benchmark") != benchmark or manifest.get("cost_scope") not in {"method_only", "primary_method_only_learning_excluded"}:
            raise ValueError(f"{label} report requires method-only {label} experiments")
        if manifest["mode"] == "warmup":
            continue
        if modes is not None and (manifest.get("experiment_label") or manifest["mode"]) not in modes:
            continue
        cost_scopes.add(manifest.get("cost_scope"))
        if len(cost_scopes) > 1:
            raise ValueError("cannot mix experiments with different learning-cost policies")
        if manifest["mode"] != "direct":
            routing_policies.add(manifest.get("routing_policy", "rule"))
        expected_objective = "quality" if manifest["mode"] == "warm-online-quality" else "full"
        if manifest["mode"] in {"warm-online-quality", "warm-online-full"} and manifest.get("objective", expected_objective) != expected_objective:
            raise ValueError("experiment mode and routing objective disagree")
        contexts.add(manifest["evaluation_context_id"])
        model = (manifest.get("judge_identity") or {}).get("model")
        if model:
            judge_models.add(model)
        splits.add(manifest.get("split", {}).get("sha256"))
        holdout = manifest.get("split", {}).get("protocol") == "stratified_holdout"
        if manifest.get("split") and set(manifest["split"]["warmup_ids"]) & {
                item["sample_id"] for item in manifest.get("samples", [])}:
            raise ValueError(f"Warm-up tasks must never enter {label} test reports")
        samples = {item["sample_id"]: item for item in manifest.get("samples", [])}
        subset = manifest.get("test_subset")
        selections.add(subset["sha256"] if subset else None)
        if subset and (set(subset["sample_ids"]) != set(samples) or len(samples) != subset["count"]):
            raise ValueError(f"{label} test subset does not match the experiment samples")
        method = labels.get(experiment.resolve()) or manifest.get("experiment_label") or (f"Fixed-{manifest['workflow']}" if manifest["workflow"] else manifest["mode"])
        if method in {"warm-online-quality", "no-cost"}:
            if not manifest.get("feedback"):
                raise ValueError("Warm-Online-Quality results lack Online feedback; legacy Frozen Warm-Online-Quality cannot be reported as Online")
            feedback = feedback_policy([0], manifest["feedback"], has_history=True)
        else:
            feedback = manifest.get("feedback") or ({"mode": "sequential", "batch_size": 1}
                                                    if is_online_mode(manifest["mode"]) else {})
        policy = (feedback.get("mode"), feedback.get("batch_size"), manifest.get("routing_cost_scale", 1.0))
        if method in policies and policies[method] != policy:
            raise ValueError("cannot combine different Online feedback protocols, round sizes or routing cost scales")
        policies[method] = policy
        spec = {"snapshot_sha256": (manifest.get("warm_start") or {}).get("snapshot_sha256"),
                "config_fingerprint": manifest.get("config_fingerprint"),
                "single_pass": manifest.get("single_pass"),
                "routing_cost_scale": manifest.get("routing_cost_scale", 1.0)}
        if method in specifications and specifications[method] != spec:
            raise ValueError("cannot combine different configurations or initial snapshots under one method")
        specifications[method] = spec
        if feedback:
            online_feedback[method] = feedback
        for seed in manifest["seeds"]:
            for index, sample_id in enumerate(manifest["order"][str(seed)]):
                run = experiment / "runs" / f"seed-{seed}" / sample_id
                row = read_json(run / "sample.json") if (run / "sample.json").is_file() else {}
                value = {"method": method, "sample_id": sample_id, "seed": seed,
                         "order_index": index, "category": samples.get(sample_id, {}).get("category"),
                         "feedback_round": row.get("feedback_round"),
                         **({"subtask": samples.get(sample_id, {}).get("subtask")} if include_subtasks else {}),
                         "status": row.get("status", "pending"), "selected_workflow": row.get("selected_workflow"),
                         "executed_workflow": row.get("executed_workflow"),
                         "method_cost": None, "method_seconds": active_seconds(row), "clock": CLOCK,
                         "analysis_reused": row.get("analysis_reused", False), "Score": None,
                         **dict.fromkeys(metric_fields)}
                if row.get("judge_valid") and (run / "judge.json").is_file():
                    evaluation = read_json(run / "judge.json")["evaluation"]
                    if evaluation["evaluation_context_id"] != manifest["evaluation_context_id"]:
                        raise ValueError("Judge does not match the experiment context")
                    score = evaluation.get("score")
                    if primary_metric == "accuracy":
                        solved = evaluation.get("metrics", {}).get("accuracy",
                            evaluation.get("metrics", {}).get("completion", evaluation.get("completion")))
                        score = 100. * int(solved) if solved in (True, False, 0, 1) and solved is not None else None
                    if (evaluation["valid"] and value["status"] == "completed"
                            and type(score) in (int, float) and math.isfinite(score)
                            and score_range[0] <= score / score_divisor <= score_range[1]):
                        value.update(Score=score / score_divisor,
                                     **{key: evaluation["metrics"].get(key) for key in metric_fields})
                all_rows.append(value)
                audits.append(_audit(run, value))
    if not all_rows:
        raise ValueError(f"no matching {label} test experiments to aggregate")
    if len(contexts) != 1:
        raise ValueError(f"cannot mix {label} datasets, Judge protocols or Generator contexts")
    if len(splits) != 1:
        raise ValueError(f"cannot mix different {label} holdouts in one report")
    if len(selections) != 1:
        raise ValueError(f"cannot mix different {label} test subsets in one report")
    if len(judge_models) > 1:
        raise ValueError("cannot mix different Judge models in one report")
    identities = [(r["method"], r["seed"], r["sample_id"]) for r in all_rows]
    if len(identities) != len(set(identities)):
        raise ValueError("duplicate method/seed/sample across experiments")
    output = root / "report"
    if len(routing_policies) > 1:
        raise ValueError("rule and vlm_experience need separate reports; do not mix routing policies across settings")
    if routing_policies == {"vlm_experience"}:
        retired = {"primary_workflow", "explored", "exploration_probability", "exploration_support", "baseline_prediction", "candidates"}
        audits = [{key: value for key, value in row.items() if key not in retired} for row in audits]
    from harnessedit.router.latency import measured_seconds
    direct_times = [row["method_seconds"] for row in all_rows
                    if row["method"] == "direct" and measured_seconds(row.get("method_seconds"))]
    reference_seconds = statistics.mean(direct_times) if direct_times else None
    direct_lookup = {(r["seed"], r["sample_id"]): r for r in all_rows if r["method"] == "direct"}
    method_timing = {name: paired_latency([r for r in all_rows if r["method"] == name], direct_lookup)
                     for name in {r["method"] for r in all_rows}}
    for row in all_rows:
        seconds = measured_seconds(row.get("method_seconds"))
        row["method_seconds"] = seconds
        reference = method_timing[row["method"]]["direct_reference_seconds"]
        row["method_cost"] = seconds / reference if seconds and reference and (row["seed"], row["sample_id"]) in direct_lookup else None
    costs_by_task = {(r["method"], r["seed"], r["sample_id"]): r["method_cost"] for r in all_rows}
    for audit in audits:
        audit["Cost"] = costs_by_task[(audit["method"], audit["seed"], audit["sample_id"])]
    _csv(output / "routing_audit.csv", audits)
    _csv(output / "samples.csv", all_rows)
    paired, comparisons, comparison_info = warm_comparison(all_rows, specifications, categories=score_categories)
    transfer_methods = {"cold-frozen", "warm-frozen-transfer"}
    transfer = transfer_methods <= specifications.keys()
    transfer_pairs, transfer_summary = [], []
    if transfer:
        for baseline, target in (("cold-frozen", "warm-frozen-transfer"),
                                 ("warm-frozen-transfer", "warm-frozen-local")):
            pairs, summary, info = warm_comparison(all_rows, specifications,
                baseline=baseline, target=target, categories=score_categories, shared_snapshot=False)
            transfer_pairs.extend({"comparison": f"{target} - {baseline}", **row} for row in pairs)
            transfer_summary.extend({"comparison": f"{target} - {baseline}", **row} for row in summary)
        _csv(output / "transfer_comparison_samples.csv", transfer_pairs)
        _csv(output / "transfer_comparison.csv", transfer_summary)
    objective_pairs, objective_summary, objective_info = warm_comparison(
        all_rows, specifications, baseline="warm-online-full", target="warm-online-quality", categories=score_categories)
    objective_fields = ("seed", "sample_id", "category", "order_index", "feedback_round", "FullScore", "QualityScore", "Delta", "full_workflow", "quality_workflow")
    objective_rename = {"FrozenScore": "FullScore", "OnlineScore": "QualityScore", "frozen_workflow": "full_workflow", "online_workflow": "quality_workflow"}
    objective_pairs = [{objective_rename.get(key, key): value for key, value in row.items()} for row in objective_pairs]
    if objective_pairs:
        _csv(output / "objective_comparison_samples.csv", objective_pairs)
    else:
        atomic_text(output / "objective_comparison_samples.csv", ",".join(objective_fields) + "\n")
    # Always replace the tables, including an empty result, to avoid stale gains.
    pair_fields = ("seed", "sample_id", "category", "order_index", "feedback_round", "FrozenScore", "OnlineScore", "Delta", "frozen_workflow", "online_workflow")
    summary_fields = ("category", "FrozenScore", "OnlineScore", "Delta", "Valid")
    for name, values, fields in (("warm_comparison_samples", paired, pair_fields), ("warm_comparison", comparisons, summary_fields)):
        if values:
            _csv(output / f"{name}.csv", values)
        else:
            atomic_text(output / f"{name}.csv", ",".join(fields) + "\n")
    tables = {}
    groupings = [("overall", ("method",)), ("categories", ("method", "category"))]
    if include_subtasks:
        groupings.append(("subtasks", ("method", "category", "subtask")))
    for filename, keys in groupings:
        groups = defaultdict(list)
        for row in all_rows:
            groups[tuple(row.get(k) for k in keys)].append(row)
        values = [{**dict(zip(keys, identity)),
                   **_summary(rows, metric_fields, score_categories if filename == "overall" else (), direct=direct_lookup)}
                  for identity, rows in sorted(groups.items(), key=lambda item: str(item[0]))]
        tables[filename] = values
        if filename == "overall":
            # Dimension diagnostics belong in a separate table, not the primary report.
            if metric_fields:
                _csv(output / "dimensions.csv", [{"method": r["method"], **{key: r[key] for key in metric_fields}} for r in values])
            _csv(output / "overall.csv", [{k: v for k, v in r.items() if k not in metric_fields} for r in values])
        else:
            _csv(output / f"{filename}.csv", values)
    atomic_text(output / "protocol.json", json.dumps(
        {"benchmark": benchmark, "protocol": "stratified_holdout" if holdout else "full_test",
         "primary_metric": primary_metric, "cost_metric": "relative_editing_latency",
         "latency_clock": CLOCK, "queue_time_included": False,
         "direct_reference_seconds": reference_seconds, "direct_timing_samples": len(direct_times),
         "relative_latency_protocol": "ratio_of_means_on_common_valid_request_seed_timings",
         "method_timing_support": method_timing,
         "score_aggregation": "category_macro_mean" if score_categories else "arithmetic_mean_of_valid_sample_scores",
         "score_categories": list(score_categories), "score_range": list(score_range),
         "split_sha256": next(iter(splits)), "warmup_excluded": True,
         "judge_model": next(iter(judge_models), None), "online_feedback": online_feedback,
         "learning_cost_included": cost_scopes != {"primary_method_only_learning_excluded"},
         "missing_decisions": {method: sum(not row.get("selected_workflow") for row in all_rows if row["method"] == method)
                               for method in specifications if method not in {"direct", *EXTERNAL_METHODS} and not method.startswith("Fixed-")},
         **({"test_subset": {key: value for key, value in subset.items() if key != "sample_ids"}} if subset else {}),
         "warm_comparison": comparison_info, "objective_comparison": objective_info,
         "study": "external" if set(specifications) <= {"direct", *EXTERNAL_METHODS} and set(specifications) & set(EXTERNAL_METHODS)
             else "router" if any(read_json(path / "manifest.json").get("router_study") for path in experiments) else "transfer" if transfer else "framework",
         "memory_sources": {labels.get(path.resolve()) or read_json(path / "manifest.json").get("experiment_label", read_json(path / "manifest.json")["mode"]):
             read_json(path / "manifest.json").get("memory_source_generator") for path in experiments}}, indent=2) + "\n")
    return {"report": str(output), "methods": len(tables["overall"]), "planned_evaluations": len(all_rows)}
