"""Reuse Train observations to publish K0; Dev generation is an explicit operation."""
from __future__ import annotations
from harnessedit.memory.backends import _backend_config, distillation_backend

from pathlib import Path

import copy
import json

from harnessedit.config import load_mapping, load_project_config
from harnessedit.common.paths import (
    atomic_json,
    atomic_text,
    digest,
    inside,
    project_path,
    read_json,
)
from harnessedit.memory.distillation import (
    SYSTEM,
    distill,
    implementation,
    reuse_extraction,
    reuse_merge_calls,
    reuse_distillation_calls,
)
from harnessedit.memory.knowledge import (
    active_knowledge,
    load_knowledge,
    write_snapshot,
    validate_rules,
    distillation_settings,
    normalize_distillation_settings,
    memory_coverage,
)
from harnessedit.memory.trajectory_store import historical_source, import_history
from harnessedit.serving.pool import file_lease, pool_path, resolve_groups, resolve_vlm_groups
import harnessedit.training.dataset as dataset
from harnessedit.memory.layout import model_folder, active_pointer






def prepare(*, settings_path="configs/training/warmup.yaml", config_dir="configs", dataset_root=None,
            source_history=None, service_groups=None, dry_run=False, backend=None, reuse_knowledge=None,
            reuse_extract=None, resume_distill=None, generator=None):
    if sum(bool(value) for value in (reuse_knowledge, reuse_extract, resume_distill)) > 1:
        raise ValueError("Choose only one of --reuse-knowledge, --reuse-extract and --resume-distill")
    settings = load_mapping(project_path(settings_path))
    root = project_path(dataset_root or settings["dataset_root"])
    _, data = dataset.load_dataset(root)
    base = load_project_config(project_path(config_dir), generator=generator or settings.get("generator"))
    model_id = base.default["generator"]["name"]
    source = project_path(source_history) if source_history else None
    if source is None and not (model_folder(root, "memory", model_id) / "collection_active.json").is_file() and active_pointer(root, "knowledge_active.json", model_id).is_file():
        published = read_json(active_knowledge(root, model_id).parent / "manifest.json")
        reference = published["source_history"]
        source = project_path(reference) if reference.startswith("/") else inside(root, reference)
    history = historical_source(root, source, model_id)
    records, audit = import_history(root, history)
    models = {r.get("generation_context", {}).get("generator_model") for r in records}
    models.discard(None)
    expected = base.generators[model_id]["model"]
    if models and {Path(value).name for value in models} != {Path(expected).name}:
        raise ValueError(f"Train history generators {sorted(models)} do not match selected {expected}; select the source generator explicitly")
    options = distillation_settings(base.default)
    options.update(normalize_distillation_settings(settings.get("distillation", {})))
    reused = copy.deepcopy(load_knowledge(project_path(reuse_knowledge))) if reuse_knowledge else None
    if reused:
        validate_rules(reused["rules"], records)
        reused["identity"] = digest(reused["rules"])
    extraction = reuse_extraction(project_path(reuse_extract), records) if reuse_extract else None
    previous_run = (reuse_distillation_calls(project_path(resume_distill), records) if resume_distill else
                    reuse_merge_calls(project_path(reuse_extract)) if reuse_extract else None)
    model = base.default["signature_llm"]["model"]
    backend_identity = {key: value for key, value in _backend_config(base, options).items()
                        if key not in {"base_url", "api_key_env", "api_key"}}
    identifier = digest({"records": records, "data": data, "backend": backend_identity,
                         "options": options, "prompt": SYSTEM, "implementation": implementation(),
                         "reused_knowledge": reused["identity"] if reused else None,
                         "reused_extract": extraction["identity"] if extraction is not None else None,
                         "reused_merge": digest(previous_run) if previous_run else None})[:24]
    folder = model_folder(root, "memory", model_id) / "distilled" / identifier
    summary = {**audit, "distillation_id": identifier, "snapshot": str(folder / "snapshot.json"),
               "mode": "distill_only", "generator_calls": 0, "judge_calls": 0}
    if extraction is not None:
        summary["reused_extract_chunks"] = len(extraction["outputs"])
        summary["merge_cache_candidates"] = len(previous_run["entries"]) if previous_run else 0
    if resume_distill:
        summary["resume_distill"] = str(project_path(resume_distill))
        summary["resume_cache_candidates"] = len(previous_run["entries"]) if previous_run else 0
    if dry_run:
        return {**summary, "status": "dry_run", "model_calls": 0}
    if not any(r["valid"] for r in records):
        raise ValueError("No observed valid Train scores; inspect the chosen history; no generation was started")
    with file_lease(model_folder(root, "memory", model_id) / ".distillation.lock", label="Warm-up experience distillation"):
        existed = (folder / "knowledge.json").is_file()
        if existed:
            knowledge, metadata = load_knowledge(folder / "knowledge.json"), read_json(folder / "manifest.json")
            if (digest((folder / "knowledge.json").read_bytes()) != metadata["knowledge_sha256"]
                    or digest((folder / "trajectories.jsonl").read_bytes()) != metadata.get("trajectories_sha256",
                        digest("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode()))):
                raise ValueError("published experience assets changed")
        elif reused:
            knowledge = reused
            metadata = {"identity": reused["identity"], "usable": True, "dev_evaluated": False,
                        "principles_reused": True, "costs": {},
                        "knowledge_sha256": digest(json.dumps(knowledge, ensure_ascii=False, indent=2).encode() + b"\n")}
            atomic_text(folder / "trajectories.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
            atomic_json(folder / "manifest.json", metadata)
            atomic_json(folder / "knowledge.json", knowledge)
        else:
            backends = None
            if backend is None:
                selection = service_groups or settings["experiment"].get("service_groups", "auto")
                groups = resolve_vlm_groups(selection, model=model)
                backends = {group: distillation_backend(base, group, options) for group in groups}
                backend = backends[groups[0]]
                print(f"[warmup/distill] vlms={len(backends)} selection={selection} "
                      f"discovery={'manifest' if pool_path().is_file() else 'health' if selection == 'auto' else 'explicit'} "
                      f"workers={','.join(f'{group}@{client.spec.base_url}' for group, client in backends.items())}", flush=True)
            atomic_text(folder / "trajectories.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
            knowledge, metadata = distill(records, backend, folder, options, backends=backends,
                                         extraction=extraction, previous_run=previous_run)
        if extraction is not None:
            metadata["extract_source"] = {"path": str(project_path(reuse_extract).relative_to(root))
                if project_path(reuse_extract).is_relative_to(root) else str(project_path(reuse_extract)),
                "identity": extraction["identity"], "chunks": len(extraction["outputs"])}
        if resume_distill:
            metadata["resume_source"] = {"path": str(project_path(resume_distill)),
                "identity": previous_run["identity"] if previous_run else None,
                "cache_candidates": len(previous_run["entries"]) if previous_run else 0}
        metadata.update(dataset=data, source_audit=audit, distillation_id=identifier,
            technical_status="ready", dev_status="evaluated" if metadata.get("dev_evaluated") else "unvalidated",
            memory_partition="task_family", categories=memory_coverage(records, knowledge["rules"]),
            max_rules_per_family=options.get("max_rules_per_family", 18),
            source_history=audit["history"], distiller_model=model,
            source_generator=audit.get("source_generator") or {"id": model_id, "model": expected, "revision": "unknown"},
            source_input_hashes=sorted({v for r in records for v in r["input_hashes"]}),
            source_task_ids=sorted({r["task_id"] for r in records}))
        metadata["trajectories_sha256"] = digest((folder / "trajectories.jsonl").read_bytes())
        metadata["snapshot_id"] = write_snapshot(folder / "snapshot.json", trajectories=folder / "trajectories.jsonl",
                                                 knowledge=folder / "knowledge.json")
        atomic_json(folder / "manifest.json", metadata)
        atomic_json(model_folder(root, "memory", model_id) / "knowledge_active.json", {"snapshot": (folder / "snapshot.json").relative_to(root).as_posix(),
            "snapshot_sha256": digest((folder / "snapshot.json").read_bytes()), "identity": metadata["snapshot_id"]})
    print(f"[warmup/distill] status={'reused' if existed else 'published'} observations={len(records)} "
          f"valid={audit['valid_scores']} rules={len(knowledge['rules'])} generator_calls=0 judge_calls=0", flush=True)
    return {**summary, "status": "reused" if existed else "published", "rules": len(knowledge["rules"])}


def validate_dev(*, settings_path="configs/training/warmup.yaml", config_dir="configs", dataset_root=None,
                 service_groups=None, single_pass=False, dry_run=False, generator=None):
    import harnessedit.experiments.engine.execution as execution
    from harnessedit.judging.learning import learning_settings, HarnessJudge
    from harnessedit.common.sampling import order_samples
    import harnessedit.training.dev as dev
    from harnessedit.training.report import generate
    settings = load_mapping(project_path(settings_path))
    variants = settings["dev"].get("memory_variants", ["both"])
    names = {"both": "warm-frozen", "cases": "warm-cases", "principles": "warm-principles"}
    if not variants or len(set(variants)) != len(variants) or any(v not in names for v in variants):
        raise ValueError("dev.memory_variants must contain distinct cases, principles or both")
    methods = ("cold-frozen",
        *(("cold-rerank",) if settings["dev"].get("empty_memory_rerank", False) else ()),
        *(names[value] for value in variants))
    root = project_path(dataset_root or settings["dataset_root"])
    splits, data = dataset.load_dataset(root)
    base = load_project_config(project_path(config_dir), generator=generator or settings.get("generator"))
    model_id = base.default["generator"]["name"]
    snapshot = active_knowledge(root, model_id)
    settings["resolved_judge"] = learning_settings(base, settings["judge"])
    context = HarnessJudge(None, settings["resolved_judge"]).context_id
    from harnessedit.common.identity import method_configuration
    fingerprint = digest(method_configuration(base, single_pass))
    settings["execution_fingerprint"] = fingerprint
    identity = {"dataset": data, "knowledge": digest(snapshot.read_bytes()), "method": fingerprint, "methods": methods,
                "judge": context, "seed": settings["seed"], "objective": settings["dev"].get("objective", "full")}
    history = model_folder(root, "validation", model_id) / digest(identity)[:24]
    if dry_run:
        return {"status": "dry_run", "validation": str(history), "tasks": len(splits["dev"]) * len(methods)}
    groups = resolve_groups(service_groups or settings["experiment"].get("service_groups", "auto"))
    execution.check_services(base, groups)
    with file_lease(history / ".validation.lock", label="frozen Dev comparison"):
        atomic_json(history / "manifest.json", identity)
        rows = dev.collect(root=root, history=history,
            samples=order_samples(splits["dev"], settings["seed"]), settings=settings, base=base, groups=groups,
            memory=snapshot.parent, context_id=context, seed=settings["seed"], single_pass=single_pass,
            judge_only=False, methods=methods)
        report = generate(history, splits["dev"], methods=methods)
        atomic_json(history / "validation_status.json", {"snapshot_sha256": digest(snapshot.read_bytes()),
            "dev_evaluated": True, "records": len(rows), "report": report})
    return {"validation": str(history), "records": len(rows), "report": report}
