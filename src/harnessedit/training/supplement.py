"""Collect one new workflow on a bounded Train subset, preserving old history."""
from dataclasses import replace
import threading

from harnessedit.config import load_mapping, load_project_config
import harnessedit.experiments.engine.execution as execution
from harnessedit.judging.learning import HarnessJudge, compile_spec, learning_settings
from harnessedit.common.concurrency import parallel_samples
from harnessedit.common.paths import atomic_json, digest, project_path, read_json
from harnessedit.common.sampling import order_samples
from harnessedit.memory.knowledge import active_knowledge
from harnessedit.memory.trajectory_store import historical_source
from harnessedit.common.identity import method_configuration
from harnessedit.serving.pool import file_lease, resolve_groups
import harnessedit.training.dataset as dataset
import harnessedit.training.partition as partition
from harnessedit.memory.layout import active_pointer


def collect(*, workflow, sample_ids=(), limit=16, settings_path="configs/training/warmup.yaml", config_dir="configs",
            dataset_root=None, service_groups=None, source_history=None, dry_run=False, judge_only=False, part=None, generator=None):
    settings = load_mapping(project_path(settings_path))
    root = project_path(dataset_root or settings["dataset_root"])
    splits, data = dataset.load_dataset(root)
    requested = set(sample_ids)
    if requested - {s.sample_id for s in splits["train"]}:
        raise ValueError("supplement samples must belong to Train")
    if type(limit) is not int or limit < 1:
        raise ValueError("supplement limit must be positive")
    samples = order_samples([s for s in splits["train"] if not requested or s.sample_id in requested], settings["seed"])
    if not requested:
        samples = samples[:limit]
    base = load_project_config(project_path(config_dir), generator=generator or settings.get("generator"))
    model_id = base.default["generator"]["name"]
    if source_history:
        source = project_path(source_history)
    elif active_pointer(root, "knowledge_active.json", model_id).is_file():
        source = root / read_json(active_knowledge(root, model_id).parent / "manifest.json")["source_history"]
    else:
        source = None
    history = historical_source(root, source, model_id)
    source_parts = read_json(history / "manifest.json").get("partitions", {})
    spec_histories = {sid: history / "parts" / name for name, ids in source_parts.items() for sid in ids}
    if workflow not in base.workflows or not base.workflows[workflow].get("enabled", True):
        raise ValueError("supplement requires an enabled workflow")
    resolved = learning_settings(base, settings["judge"])
    prototype = HarnessJudge(None, resolved)
    identity = {"dataset": data, "workflow": workflow, "samples": [s.sample_id for s in samples],
                "seed": settings["seed"], "learning_context_id": prototype.context_id,
                "execution_fingerprint": digest(method_configuration(base)), "collection": "supplement"}
    if part:
        identity["partition_count"] = 2
    folder = history / "supplements" / digest(identity)[:24]
    identity["training_id"] = folder.name
    indices = {s.sample_id: i for i, s in enumerate(samples)}
    subset = {}
    if part:
        folder, samples, identity, subset = partition.prepare(folder, identity, samples,
            part=part, seed=settings["seed"], dry_run=dry_run)
    if dry_run:
        return {"status": "dry_run", "history": str(folder), "tasks": len(samples), "model_calls": 0, **subset}
    groups = resolve_groups(service_groups or settings["experiment"].get("service_groups", "auto"))
    execution.check_services(base, groups)
    weights = base.default["routing"]["utility"]["cost_weights"]
    lock = threading.Lock()
    completed = 0
    lease = folder / ".collection.lock" if part else root / ".training.lock"
    with file_lease(lease, label=f"targeted Train collection {part or ''}"):
        if part:
            (folder / "collection.json").unlink(missing_ok=True)
        atomic_json(folder / "manifest.json", identity)
        def process(sample, worker, index):
            nonlocal completed
            config = execution.configure_run(base, worker, folder / "collection_memory", "warmup", False)
            config.default["benchmark_seed"] = settings["seed"]
            judge = HarnessJudge(execution.judge_backend(base, worker, resolved), resolved)
            original_spec = spec_histories.get(sample.sample_id, history) / "judge_specs/train" / f"{sample.sample_id}.json"
            spec = compile_spec(sample, original_spec if original_spec.is_file() else
                                folder / "judge_specs/train" / f"{sample.sample_id}.json", judge)
            private = replace(sample, evaluation_context={**sample.evaluation_context, "compiled_spec": spec})
            row = execution.evaluate_sample(private, experiment=folder, seed=settings["seed"], order=indices[sample.sample_id],
                mode="warmup", workflow=workflow, config=config, judge=judge, context_id=prototype.context_id,
                weights=weights, judge_only=judge_only,
                run_directory=folder / "runs/train" / sample.sample_id / workflow)
            from harnessedit.training.runner import portable
            for artifact in (folder / "runs/train" / sample.sample_id / workflow).rglob("*.json"):
                atomic_json(artifact, portable(read_json(artifact), root, artifact.parent))
            with lock:
                completed += 1
                print(f"[warmup/supplement{'/' + part if part else ''} {completed}/{len(samples)}] worker={worker} sample={sample.sample_id} "
                      f"workflow={workflow} status={row['status']} judge={execution.judge_state(row)}", flush=True)
            return row
        rows = [row for _, row in parallel_samples(samples, groups, process)]
        if part:
            partition.finish(folder, identity, rows)
        else:
            atomic_json(folder / "summary.json", {"trials": len(rows), "valid": sum(r.get("judge_valid", False) for r in rows)})
    return {"status": "collected", "history": str(folder), "trials": len(rows), **subset,
            "next": "run_warmup.sh --stage distill with the original source history to include supplements"}
