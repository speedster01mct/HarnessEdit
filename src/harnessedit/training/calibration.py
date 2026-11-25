"""Audit and source-image-grouped offline replay of observed Train trajectories."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import product
from statistics import mean
from types import SimpleNamespace

from harnessedit.config import load_project_config
from harnessedit.common.identity import execution_configuration
from harnessedit.common.paths import atomic_json, digest, project_path, read_json
from harnessedit.memory.knowledge import MemorySnapshot
from harnessedit.memory.preference import preference_table
from harnessedit.memory.retrieval import retrieve
from harnessedit.memory.trajectory_store import (
    comparable_pairs,
    group_cases,
    historical_source,
    import_history,
)
from harnessedit.profile import ProfileBucketizer
from harnessedit.runtime.factory import build_runtime
from harnessedit.schemas import SignatureResult, TaskAnalysis, TaskProfile


def source_folds(cases):
    parents = {}
    def root(image):
        parents.setdefault(image, image)
        if parents[image] != image:
            parents[image] = root(parents[image])
        return parents[image]
    for case in cases:
        images = case["observations"][0]["input_hashes"]
        for image in images[1:]:
            a, b = root(images[0]), root(image)
            parents[max(a, b)] = min(a, b)
    return {case["case_id"]: int(digest(root(case["observations"][0]["input_hashes"][0]))[:8], 16) % 3
            for case in cases}


def audit(records):
    families = defaultdict(list)
    for case in group_cases(records):
        families[case["profile"].get("task_family", "unknown")].append(case)
    result = []
    for family, cases in sorted(families.items()):
        rows = [row for case in cases for row in case["observations"]]
        result.append({"family": family, "tasks": len(cases), "valid": sum(row["valid"] for row in rows),
            "workflows": dict(Counter(row["selected_workflow"] for row in rows if row["valid"])),
            "paired_tasks": sum(bool(comparable_pairs(case["observations"])) for case in cases),
            "scoring_contexts": sorted({row["evaluation_context_id"] for row in rows if row["valid"]})})
    return result


def replay(records, runtime):
    """Every reported task has observations for all its executable candidates."""
    cases = group_cases(records)
    folds = source_folds(cases)
    prepared, excluded = [], []
    runtime.router.routing["experience"]["snapshot"] = None
    runtime.router.routing["utility"]["objective"] = "quality"
    for case in cases:
        try:
            rows = case["observations"]
            profile = TaskProfile.from_dict(case["profile"], case["input_count"])
            ids = [r["image_id"] for r in case["analysis"]["image_roles"]]
            analysis = TaskAnalysis.from_dict(case["analysis"], ids)
            signature = SignatureResult.from_profiler_dict(case["signature"].get("needs", case["signature"]))
            request = SimpleNamespace(text_instruction=case["instruction"], images=[None] * case["input_count"])
            route = runtime.router.select(request, profile, analysis, signature, ProfileBucketizer().bucketize(profile), explain=False)
            plans = {e.workflow: e.plan for e in route.estimates}
            by_name = defaultdict(list)
            for row in rows:
                name = row["selected_workflow"]
                if (row["valid"] and name in plans and row.get("executed_workflow", name) == name
                        and (not row.get("recipe_id") or row["recipe_id"] == plans[name]["recipe_id"])):
                    by_name[name].append(row)
            if set(plans) - by_name.keys():
                raise ValueError("incomplete common candidate observations")
            # Do not average rewards across scoring contexts to complete a task.
            contexts = {(row["evaluation_context_id"], digest(row["generation_context"])) for row in rows if row["valid"]}
            common = []
            for context in contexts:
                own = {name: [r["reward"] for r in values if (r["evaluation_context_id"], digest(r["generation_context"])) == context]
                       for name, values in by_name.items()}
                if all(own.values()):
                    common.append({name: mean(values) for name, values in own.items()})
            if len(common) != 1:
                raise ValueError("requires one complete comparable scoring/generation context")
            training = [r for other in cases if folds[other["case_id"]] != folds[case["case_id"]] for r in other["observations"]]
            snapshot = MemorySnapshot(digest(training), training, {"rules": []})
            pool = retrieve(snapshot, case["instruction"], runtime.router.routing["experience"],
                profile=case["profile"], analysis=case["analysis"], signature=case["signature"], candidates=plans)
            prepared.append((route, pool.get("comparison_cases", []), common[0]))
        except (ValueError, KeyError) as exc:
            excluded.append({"case_id": case["case_id"], "reason": str(exc)})
    grid = []
    for weight, shrinkage, margin in product((0., .04, .08, .12), (2, 4, 8), (.01, .02, .04)):
        settings = {"offline_weight": weight, "support_shrinkage": shrinkage, "tie_margin": margin}
        scores, baselines, headroom = [], [], []
        for route, pool, rewards in prepared:
            plans = {e.workflow: e.plan for e in route.estimates}
            anchor = max(route.estimates, key=lambda e: (e.predicted_quality_gain, e.workflow == "DirectPE", e.workflow)).workflow
            preferences = preference_table(pool, plans, anchor, settings)
            chosen = max(route.estimates, key=lambda e: (e.predicted_quality_gain + preferences[e.workflow]["correction"],
                                                         e.workflow == route.primary_workflow, e.workflow)).workflow
            scores.append(rewards[chosen])
            baselines.append(rewards[route.primary_workflow])
            headroom.append(max(rewards.values()) - rewards[route.primary_workflow])
        grid.append({**settings, "tasks": len(scores), "mean_reward": mean(scores) if scores else None,
            "prior_reward": mean(baselines) if baselines else None, "observed_headroom": mean(headroom) if headroom else None})
    return {"scope": "three source-image folds; common fully observed Train tasks only; quality objective",
            "excluded": excluded, "grid": grid}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup-root", default="../edit_benchmarks/warm_up")
    parser.add_argument("--source-history")
    parser.add_argument("--generator", default="qwen_image_edit_local")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--output", default="data/calibration/routing.json")
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--collect-timing", action="store_true")
    args = parser.parse_args(argv)
    root = project_path(args.warmup_root)
    history = historical_source(root, project_path(args.source_history) if args.source_history else None, args.generator)
    records, source = import_history(root, history)
    config = load_project_config(project_path(args.config_dir), generator=args.generator)
    runtime = build_runtime(config)
    result = {"source": source, "coverage": audit(records), "model_calls": 0}
    if args.replay:
        result["replay"] = replay(records, runtime)
    if args.collect_timing:
        from harnessedit.artifacts import expand_run_artifact
        expected = config.generators[config.default["generator"]["name"]]["model"]
        context = digest(execution_configuration(config))
        imported, skipped = 0, 0
        for row in records:
            generation = row.get("generation_context", {})
            if (row["source"].startswith("snapshot:") or generation.get("generator_model") != expected
                    or generation.get("source_execution") != context):
                skipped += 1
                continue
            path = history / row["source"]
            runtime.router.latency.observe_run(expand_run_artifact(read_json(path), path), path.parent, legacy_stages=True)
            imported += 1
        result["timing_table"] = str(runtime.router.latency.path)
        result["timing_import"] = {"eligible": imported, "incompatible_or_snapshot_only": skipped}
    atomic_json(project_path(args.output), result)
    print(args.output)


if __name__ == "__main__":
    main()
