"""Run one frozen policy choice per Dev task, with no exploration or feedback."""
from __future__ import annotations

from dataclasses import replace
import threading
import time

import harnessedit.experiments.engine.execution as execution
from harnessedit.experiments.engine.analysis_cache import prepare_analysis
from harnessedit.judging.learning import HarnessJudge, compile_spec
from harnessedit.common.concurrency import parallel_samples
from harnessedit.common.paths import atomic_json, digest, read_json
from harnessedit.training.planning import WarmupPlan
from harnessedit.serving.pool import file_lease, model_queue_seconds


METHODS = ("cold-frozen", "warm-frozen")


def collect(*, root, history, samples, settings, base, groups, memory,
            context_id, seed, single_pass, judge_only, methods=METHODS, max_in_flight=None, progress=None):
    snapshot = memory / "snapshot.json"
    checksum = digest(snapshot.read_bytes())
    weights = base.default["routing"]["utility"].get("cost_weights", {})
    jobs = [(method, sample, index) for method in methods for index, sample in enumerate(samples)]
    rows, lock = [], threading.Lock()
    print(f"[warmup/dev] tasks={len(jobs)} workers={len(groups)} dispatch=shared_queue "
          f"seed={seed} objective={settings['dev'].get('objective', 'full')}", flush=True)
    if progress:
        cached = [history / 'runs/dev' / method / sample.sample_id / 'sample.json' for method, sample, _ in jobs]
        progress('resume', rows=[read_json(path) for path in cached if path.is_file()])

    def process(job, group, job_index):
        method, sample, index = job
        if progress:
            progress('sample-start', sample_id=sample.sample_id, order=index + 1, worker=group)
        warm = method in {"warm-frozen", "warm-cases", "warm-principles"}
        config = execution.configure_run(base, group, memory if warm
                                         else history / "empty_dev_memory", method, single_pass)
        config.default["routing"].setdefault("experience", {}).update(
            snapshot=str(snapshot) if warm else None, snapshot_root=str(memory),
            empty_rerank_control=method == "cold-rerank",
            use_cases=method != "warm-principles", use_principles=method != "warm-cases")
        execution.set_routing_objective(config.default, settings["dev"].get("objective", "full"))
        config.default["benchmark_seed"] = seed
        runtime = execution.build_runtime(config, evaluation_context_id=context_id)
        judge = HarnessJudge(execution.judge_backend(base, group, settings["resolved_judge"]),
                             settings["resolved_judge"])
        path = history / "plans/dev" / method / f"{sample.sample_id}.json"
        run = history / "runs/dev" / method / sample.sample_id
        memory_sha = checksum if warm else None
        execution_started = queue_started = None
        if judge_only and not path.is_file():
            raise ValueError("judge-only requires existing Dev selections; run normal training to collect Dev")
        try:
            with file_lease(history / ".spec-locks" / sample.sample_id, label="Dev score specification", blocking=True):
                spec = compile_spec(sample, history / "judge_specs/dev" / f"{sample.sample_id}.json", judge)
            if not path.is_file():
                execution_started, queue_started = time.perf_counter(), model_queue_seconds()
                request = sample.request()
                profiled, buckets = (prepare_analysis(runtime, request, history / "analysis", settings["execution_fingerprint"])
                    if base.default.get("routing", {}).get("latency", {}).get("reuse_analysis", False)
                    else runtime.analyze(request))
                started = time.perf_counter()
                route = runtime.router.select(request, profiled.task_profile, profiled.task_analysis,
                    profiled.signature_result, buckets, seed=seed, allow_exploration=False)
                plan = WarmupPlan(request.metadata(), profiled, route, [route.selected_workflow],
                                  time.perf_counter() - started, "selected_workflow")
                atomic_json(path, {**plan.to_dict(), "status": "planned", "seed": seed,
                    "sample_digest": sample.provenance["sample_digest"], "memory_sha256": memory_sha})
        except Exception as exc:
            if path.is_file():
                raise
            error = f"{type(exc).__name__}: {exc}"
            atomic_json(path, {"status": "failed", "seed": seed, "error": error,
                        "sample_digest": sample.provenance["sample_digest"], "memory_sha256": memory_sha})
        raw = read_json(path)
        if (raw["seed"] != seed or raw["sample_digest"] != sample.provenance["sample_digest"]
                or raw["memory_sha256"] != memory_sha):
            raise ValueError("Dev task, seed or frozen Memory changed")
        if raw["status"] == "failed":
            row = {"method": method, "sample_id": sample.sample_id, "category": sample.evaluation_context["category"],
                   "seed": seed, "order_index": index, "status": "failed", "selected_workflow": None,
                   "score": None, "judge_valid": False, "error": raw["error"],
                   "failure_stage": "preparation", "result_path": str((run / "result.json").relative_to(history))}
            atomic_json(run / "failure.json", {"failure_stage": "preparation", "error": raw["error"]})
        else:
            plan = WarmupPlan.from_dict(raw, sample.request())
            workflow = plan.route.selected_workflow
            private = replace(sample, evaluation_context={**sample.evaluation_context, "compiled_spec": spec})
            prepared = plan.trial(workflow, path.relative_to(root))
            if execution_started is not None:
                current = replace(prepared[0], trace=replace(prepared[0].trace, status="completed"))
                prepared = (current, *prepared[1:])
            row = execution.evaluate_sample(private, experiment=history, seed=seed, order=index,
                mode=method, workflow=workflow, config=config, judge=judge, context_id=context_id,
                weights=weights, judge_only=judge_only, runtime=runtime,
                prepared=prepared, run_directory=run,
                started_at=execution_started, queued_at=queue_started)
            row.update(requested_workflow=workflow, plan_sha256=digest(plan.route.selected_estimate.plan))
            if plan.route.decision_evidence.get("retrieval_summary"):
                row["retrieval_summary"] = plan.route.decision_evidence["retrieval_summary"]
        row.update(split="dev", service_group=group)
        atomic_json(run / "sample.json", row)
        with lock:
            rows.append(row)
            if progress:
                progress('sample-done', row=row)
            else:
                print(f"[warmup/dev done={len(rows)}/{len(jobs)}] setting={method} order={index + 1}/{len(samples)} "
                      f"worker={group} sample={sample.sample_id} workflow={row['selected_workflow'] or 'unselected'} "
                      f"status={row['status']} judge={execution.judge_state(row)}", flush=True)

    for _ in parallel_samples(jobs, groups, process, max_in_flight=max_in_flight):
        pass
    if digest(snapshot.read_bytes()) != checksum:
        raise ValueError("Dev modified the frozen Train Memory")
    return sorted(rows, key=lambda row: (row["order_index"], methods.index(row["method"])))
