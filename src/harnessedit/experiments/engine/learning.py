"""Batch-local experience snapshots; cursor and knowledge publish together."""
from __future__ import annotations

import json
import time

from harnessedit.diagnostics import detail
from harnessedit.artifacts import expand_run_artifact
from harnessedit.common.paths import atomic_json, atomic_text, digest, inside, read_json
from harnessedit.memory.distillation import distill, call_costs
from harnessedit.memory.knowledge import load_snapshot, write_snapshot, distillation_settings
from harnessedit.memory.trajectory_store import observation
from harnessedit.router.workflow_plan import PRIMARY
from harnessedit.memory.backends import distillation_backend
from harnessedit.memory.categories import build_case_index


def current_snapshot(memory):
    path = memory / "online_state.json"
    if not path.is_file():
        return memory / ("snapshot.json" if (memory / "snapshot.json").is_file() else "knowledge.json")
    state = read_json(path)
    snapshot = inside(memory, state["snapshot"])
    if digest(snapshot.read_bytes()) != state["snapshot_sha256"]:
        raise ValueError("committed Online experience changed")
    return snapshot


def commit_batch(rows, *, experiment, memory, base, group, objective, weights, groups=None, probes=(), final=False, flush_principles=False):
    started = time.perf_counter()
    state_path = memory / "online_state.json"
    initial = current_snapshot(memory)
    state = read_json(state_path) if state_path.is_file() else {"next_index": 0,
        "snapshot": initial.relative_to(memory).as_posix(), "batches": []}
    snapshot = load_snapshot(initial, memory)
    parent, records = snapshot.knowledge, snapshot.records
    def read_records(path):
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    new = []
    for row in [*rows, *probes]:
        path = inside(experiment, row["result_path"])
        if not path.is_file():
            continue
        payload = expand_run_artifact(read_json(path), path)
        judge = path.with_name("judge.json")
        judge_record = read_json(judge) if judge.is_file() else {}
        evaluation = judge_record.get("evaluation", {"valid": False})
        new.append(observation(payload, evaluation, source=row["result_path"],
            source_identity={"experiment": experiment.name, "seed": row["seed"],
                             "execution_fingerprint": base.default.get("benchmark_method_identity")}, seed=row["seed"], judge_record=judge_record))
        new[-1]['matched_rule_ids'] = payload.get('route', {}).get('matched_rule_ids', [])
    tasks = [{key: row.get(key) for key in ("sample_id", "seed", "result_path", "status", "judge_valid")} for row in rows]
    folder = memory / "updates" / digest({"parent": snapshot.identity, "new": new, "tasks": tasks, "objective": objective})[:24]
    if (folder / "batch.json").is_file() and (folder / "snapshot.json").is_file():
        for row in rows:
            row.update(read_json(inside(experiment, row["result_path"]).with_name("sample.json")))
        published = folder / "snapshot.json"
        return {"snapshot": published.relative_to(memory).as_posix(), "snapshot_sha256": digest(published.read_bytes()),
                "batches": [*state["batches"], folder.relative_to(memory).as_posix()]}
    atomic_text(folder / "trajectories.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in new))
    options = distillation_settings(base.default)
    initial_ids = {rule['rule_id'] for rule in read_json(memory / 'knowledge.json')['rules']}
    online_added = {rule['rule_id'] for rule in parent['rules']} - initial_ids
    new_rule_budget = max(0, int(options.get('max_online_additions', 32)) - len(online_added))
    options['max_rules_total'] = len(initial_ids) + int(options.get('max_online_additions', 32))
    child, metadata, error = parent, {"costs": {}}, ""
    if (not final or flush_principles) and any(r["valid"] for r in new) and new_rule_budget:
        try:
            clients = {worker: distillation_backend(base, worker, options) for worker in (groups or [group])}
            child, metadata = distill(records + new, clients[next(iter(clients))], folder,
                                      options, parent=parent, observed=new, backends=clients,
                                      max_new_rules=new_rule_budget)
            if child["identity"] == parent["identity"]:
                child = parent
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            log = folder / "distillation.jsonl"
            attempts = read_records(log) if log.is_file() else []
            metadata = {"costs": call_costs(attempts)}
    if error and flush_principles:
        raise RuntimeError("stage principle finalization failed: " + error)
    costs = metadata["costs"]
    learning_seconds = time.perf_counter() - started + sum(r.get("method_seconds") or 0 for r in probes)
    learning_calls = costs.get("vlm_calls", 0) + sum(r.get("method_calls") or 0 for r in probes)
    for row in rows:
        # Learning observations are retained, but excluded from the current reporting objective.
        row.update(adaptation_cost_share=0, adaptation_calls_share=0,
            learning_seconds_share=learning_seconds / len(rows), learning_calls_share=learning_calls / len(rows),
            phase="committed" if row.get("judge_valid") else "feedback_skipped")
        path = inside(experiment, row["result_path"])
        atomic_json(path.with_name("sample.json"), row)
        if path.is_file():
            payload = read_json(path)
            payload.update(method_cost=row["method_cost"], method_calls=row["method_calls"],
                learning={"batch": folder.relative_to(memory).as_posix(), "cost_included": False,
                          "seconds_share": learning_seconds / len(rows)})
            atomic_json(path, payload)
    published = folder / "snapshot.json"
    index = folder / 'case_index.json'
    if not index.is_file():
        atomic_json(index, build_case_index(records + new, min_sources=options.get('subclass_min_sources', 2)))
    snapshot_id = write_snapshot(published, trajectories=folder / "trajectories.jsonl",
        knowledge=folder / "knowledge.json" if child is not parent else None, parent=initial, root=memory,
        case_index=index)
    atomic_json(folder / "batch.json", {"parent": snapshot.identity, "snapshot_id": snapshot_id, "knowledge": child["identity"],
        "tasks": tasks, "probes": [r["result_path"] for r in probes], "costs": costs,
        "learning_seconds": learning_seconds, "commit_wall_seconds": time.perf_counter() - started,
        "learning_calls": learning_calls, "learning_cost_included": False,
        "final_batch": final, "error": error or None,
        "status": "updated" if child is not parent else "unchanged",
        "technical_status": metadata.get('technical_status'), "deferred_groups": metadata.get('deferred_groups', []),
        "max_new_rules": int(options.get('max_online_additions', 32)),
        "new_rules_used": len({rule['rule_id'] for rule in child['rules']} - initial_ids)})
    detail(f"[experience/update] tasks={len(rows)} observations={len(new)} snapshot={snapshot_id[:12]} "
          f"knowledge={child['identity'][:12]} principles={'failed' if error else 'updated' if child is not parent else 'unchanged'} "
          f"new={len({rule['rule_id'] for rule in child['rules']} - initial_ids)}/"
          f"{int(options.get('max_online_additions', 32))}", flush=True)
    return {"snapshot": published.relative_to(memory).as_posix(), "snapshot_sha256": digest(published.read_bytes()),
            "batches": [*state["batches"], folder.relative_to(memory).as_posix()]}


def probe_candidates(rows, experiment, limit, frozen_choice=None):
    """Compare explicit edits to Direct, combinations to their cores, otherwise task fit."""
    jobs = []
    for row in rows:
        if not row.get("judge_valid") or row.get("score") is None:
            continue
        path = inside(experiment, row["result_path"])
        payload = expand_run_artifact(read_json(path), path)
        route = payload.get("route", {})
        selected = row.get("selected_workflow")
        frozen = frozen_choice(row, payload) if frozen_choice is not None else None
        if frozen is not None and frozen.workflow != selected:
            jobs.append((row, {**frozen.to_dict(), "memory_reference": "frozen_m0"}, payload))
            continue
        alternatives = [c for c in route.get("candidates", []) if c["workflow"] != selected]
        if not alternatives:
            continue
        analysis = payload.get("task_analysis", {})
        explicit = not (analysis.get("unresolved_gaps") or analysis.get("reasoning_requirements"))
        selected_plan = next((c.get("plan", {}) for c in route.get("candidates", []) if c["workflow"] == selected), {})
        cores = {name for name, primitive in PRIMARY.items() if primitive in selected_plan.get("primitives", [])}
        anchor = route.get("retrieval_summary", {}).get("anchor")
        supported = set(route.get("retrieval_summary", {}).get("anchor_supported_workflows", []))
        comparisons = cores if selected == "HybridPE" else {"DirectPE"} if explicit else set()
        if anchor and selected != anchor and selected not in supported:
            comparisons = {anchor}  # Same-budget Probe fills a usable selected/anchor comparison.
        def rank(candidate):
            name = candidate["workflow"]
            return name not in comparisons, -candidate.get("predicted_quality_gain", 0), name
        alternatives.sort(key=rank)
        jobs.append((row, alternatives[0], payload))
    jobs.sort(key=lambda job: (job[1].get("memory_reference") != "frozen_m0",
                              job[0]["score"], job[0]["order_index"]))
    return jobs[:limit]


def frozen_candidate(runtime, sample, payload):
    from harnessedit.profile import ProfileBucketizer
    from harnessedit.schemas import TaskProfile, TaskAnalysis, SignatureResult
    request = sample.request()
    profile = TaskProfile.from_dict(payload["task_profile"], len(request.images))
    analysis = TaskAnalysis.from_dict(payload["task_analysis"], [i.image_id for i in request.images])
    signature = SignatureResult.from_profiler_dict(payload["task_signature"]["needs"])
    return runtime.router.select(request, profile, analysis, signature,
        ProfileBucketizer().bucketize(profile), explain=False).selected_estimate


def prepare_probe(runtime, sample, candidate, payload):
    from dataclasses import replace
    from harnessedit.profile import ProfileBucketizer
    from harnessedit.schemas import (
        ProfilerOutput,
        TaskProfile,
        TaskAnalysis,
        SignatureResult,
        PrimitiveTrace,
        RoutingCost,
    )
    request = sample.request()
    profile = TaskProfile.from_dict(payload["task_profile"], len(request.images))
    analysis = TaskAnalysis.from_dict(payload["task_analysis"], [i.image_id for i in request.images])
    signature = SignatureResult.from_profiler_dict(payload["task_signature"]["needs"])
    buckets = ProfileBucketizer().bucketize(profile)
    trace = PrimitiveTrace("TaskAnalyzer", "shared_input_analysis", stage="routing", status="reused",
                           details={"task": request.metadata()})
    profiled = ProfilerOutput(profile, analysis, signature, trace, RoutingCost(), 0)
    route = runtime.router.manual_decision(request, profile, analysis, signature, buckets, candidate["workflow"])
    # Reuse the compiled candidate, including the exact Hybrid pair and selected Skill.
    from harnessedit.router.plans import WorkflowEstimate
    estimate = WorkflowEstimate(candidate["workflow"], plan=candidate["plan"])
    context = runtime.router.proposals.context(request, analysis, profile, signature,
        candidates={estimate.workflow: estimate.plan})
    chosen = runtime.router.proposals.choose(request, analysis, signature, [estimate], candidate["workflow"], context)
    evidence = {**context, **chosen, "prior_recommendation": candidate["workflow"], "plan": candidate["plan"]}
    evidence.pop("prefix", None)
    return profiled, buckets, replace(route, estimates=[estimate], selected_by="online_probe", decision_evidence=evidence)
