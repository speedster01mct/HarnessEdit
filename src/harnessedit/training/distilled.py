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
from harnessedit.serving.pool import file_lease, resolve_groups, resolve_vlm_groups
import harnessedit.training.dataset as dataset
from harnessedit.memory.layout import model_folder, active_pointer






def prepare(*, settings_path="configs/training/warmup.yaml", config_dir="configs", dataset_root=None,
            source_history=None, service_groups=None, dry_run=False, backend=None, reuse_knowledge=None,
            reuse_extract=None, resume_distill=None, generator=None):
    """Mutable request cache and immutable, content-identified published snapshots."""
    from harnessedit.common.paths import warmup_root
    from harnessedit.memory.categories import build_case_index
    from harnessedit.memory.distill_protocol import PROTOCOL, observed_methods
    from types import SimpleNamespace
    import shutil

    if sum(bool(v) for v in (reuse_knowledge, reuse_extract, resume_distill)) > 1:
        raise ValueError("Choose one of --reuse-knowledge, --reuse-extract and --resume-distill")
    settings = load_mapping(project_path(settings_path))
    root = project_path(dataset_root) if dataset_root else warmup_root(settings)
    _, data = dataset.load_dataset(root)
    base = load_project_config(project_path(config_dir), generator=generator or settings.get("generator"))
    model_id = base.default["generator"]["name"]
    source = project_path(source_history) if source_history else None
    if source is None and not active_pointer(root, "collection_active.json", model_id).is_file() and active_pointer(root, "knowledge_active.json", model_id).is_file():
        reference = read_json(active_knowledge(root, model_id).parent / "manifest.json")["source_history"]
        source = project_path(reference) if reference.startswith("/") else inside(root, reference)
    history = historical_source(root, source, model_id)
    records, audit = import_history(root, history)
    expected = base.generators[model_id]["model"]
    models = {Path(r["generation_context"]["generator_model"]).name for r in records
              if r.get("generation_context", {}).get("generator_model")}
    if models and models != {Path(expected).name}:
        raise ValueError(f"Train history generators {sorted(models)} do not match selected {expected}")
    options = distillation_settings(base.default)
    options.update(normalize_distillation_settings(settings.get("distillation", {})))
    reused = copy.deepcopy(load_knowledge(project_path(reuse_knowledge))) if reuse_knowledge else None
    if reused is not None:
        validate_rules(reused["rules"], records)
        reused["identity"] = digest(reused["rules"])
    extraction = reuse_extraction(project_path(reuse_extract), records) if reuse_extract else None
    previous = reuse_distillation_calls(project_path(resume_distill), records) if resume_distill else None
    model = base.default["signature_llm"]["model"]
    backend_identity = {k: v for k, v in _backend_config(base, options).items()
                        if k not in {"base_url", "api_key_env", "api_key"}}
    identifier = digest({"records": records, "dataset": data, "backend": backend_identity,
                         "options": options, "prompt": SYSTEM, "implementation": implementation(),
                         "reused_knowledge": reused["identity"] if reused is not None else None,
                         "reused_extract": extraction["identity"] if extraction is not None else None})[:24]
    work = model_folder(root, "memory", model_id) / "requests" / identifier
    summary = {**audit, "distillation_id": identifier, "request_dir": str(work),
               "mode": "distill_only", "generator_calls": 0, "judge_calls": 0}
    if previous:
        summary["resume_cache_candidates"] = len(previous["entries"])
    if extraction is not None:
        summary["reused_extract_chunks"] = len(extraction["outputs"])
    if dry_run:
        return {**summary, "status": "dry_run", "model_calls": 0}
    if not any(r["valid"] for r in records):
        raise ValueError("No observed valid Train scores; inspect history; no generation was started")
    with file_lease(model_folder(root, "memory", model_id) / ".distillation.lock", label="Warm-up experience distillation"):
        atomic_text(work / "trajectories.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
        if reused is not None:
            knowledge = reused
            atomic_json(work / "knowledge.json", knowledge)
            atomic_json(work / "case_index.json", build_case_index(records))
            metadata = {"usable": True, "principles_ready": bool(knowledge["rules"]),
                "principles_reused": True, "technical_status": "ready" if knowledge["rules"] else "case_only",
                "costs": {}, "dev_evaluated": False, "deferred_groups": [],
                "knowledge_sha256": digest((work / "knowledge.json").read_bytes())}
        else:
            clients = None
            finished = ((work / "knowledge.json").is_file() and (work / "manifest.json").is_file()
                        and not read_json(work / "manifest.json").get("deferred_groups")
                        and not read_json(work / "manifest.json").get("partial_groups")
                        and not read_json(work / "manifest.json").get("merge_fallbacks"))
            needs_model = extraction is None or sum(len(output['rules']) for output in extraction['outputs']) > 1
            if backend is None and not finished and needs_model and any(observed_methods(r) for r in records):
                selection = service_groups or settings["experiment"].get("service_groups", "auto")
                groups = resolve_vlm_groups(selection, model=model)
                clients = {g: distillation_backend(base, g, options) for g in groups}
                backend = clients[groups[0]]
                print(f"[warmup/distill] vlms={len(clients)} model={model} protocol={PROTOCOL}", flush=True)
            cached_model = read_json(work / "request.json").get("model", model) if finished and (work / "request.json").is_file() else model
            backend = backend or SimpleNamespace(name=cached_model)
            knowledge, metadata = distill(records, backend, work, options, backends=clients,
                                         extraction=extraction, previous_run=previous)
        metadata.update(dataset=data, source_audit=audit, request_id=identifier,
            memory_partition="task_family", protocol=PROTOCOL, dev_status="unvalidated",
            categories=memory_coverage(records, knowledge["rules"]),
            max_rules_total=options.get("max_rules_total", 64),
            family_soft_limit=options.get("family_soft_limit", 12),
            source_history=audit["history"], distiller_model=model,
            source_generator=audit.get("source_generator") or {"id": model_id, "model": expected, "revision": "unknown"},
            source_input_hashes=sorted({v for r in records for v in r["input_hashes"]}),
            source_task_ids=sorted({r["task_id"] for r in records}), generator_calls=0, judge_calls=0)
        if resume_distill:
            metadata["resume_source"] = str(project_path(resume_distill))
        if extraction is not None:
            metadata["extract_source"] = {"path": str(project_path(reuse_extract)), "identity": extraction["identity"],
                                          "chunks": len(extraction["outputs"])}
            metadata["reused_extract_costs"] = extraction["costs"]
            atomic_json(work / "extraction.json", extraction)
        metadata["trajectories_sha256"] = digest((work / "trajectories.jsonl").read_bytes())
        metadata["case_index_sha256"] = digest((work / "case_index.json").read_bytes())
        log = work / "distillation.jsonl"
        publication = digest({"request": identifier, "knowledge": knowledge["identity"],
                              "metadata": metadata, "log": digest(log.read_bytes()) if log.is_file() else None})[:24]
        folder = model_folder(root, "memory", model_id) / "distilled" / publication
        existed = (folder / "snapshot.json").is_file()
        for name in ("knowledge.json", "trajectories.jsonl", "case_index.json", "request.json", "distillation.jsonl", "extraction.json"):
            src, dst = work / name, folder / name
            if src.is_file():
                if dst.is_file() and dst.read_bytes() != src.read_bytes():
                    raise ValueError(f"published experience asset changed: {dst}")
                if not dst.is_file():
                    folder.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src, dst)
        metadata["distillation_id"] = publication
        metadata["snapshot_id"] = write_snapshot(folder / "snapshot.json", trajectories=folder / "trajectories.jsonl",
            knowledge=folder / "knowledge.json", case_index=folder / "case_index.json")
        if (folder / "manifest.json").is_file() and read_json(folder / "manifest.json") != metadata:
            raise ValueError("published experience metadata changed")
        atomic_json(folder / "manifest.json", metadata)
        if knowledge["rules"]:
            atomic_json(model_folder(root, "memory", model_id) / "knowledge_active.json", {
                "snapshot": (folder / "snapshot.json").relative_to(root).as_posix(),
                "snapshot_sha256": digest((folder / "snapshot.json").read_bytes()), "identity": metadata["snapshot_id"]})
    status = "reused" if existed else "published" if knowledge["rules"] else "case_only"
    merge_counts = metadata.get('merge_groups', {})
    print(f"[warmup/distill] status={status} observations={len(records)} "
          f"principles={len(knowledge['rules'])}/{metadata.get('max_rules_total', 64)} "
          f"used={metadata.get('used_principles', 0)} "
          f"merged={merge_counts.get('merged', 0)} merge_fallback={merge_counts.get('fallback', 0)} "
          f"partial={len(metadata.get('partial_groups', []))} deferred={len(metadata.get('deferred_groups', []))} "
          f"rejected={metadata.get('rejected_principles', 0)} generator_calls=0 judge_calls=0", flush=True)
    return {**summary, "status": status, "technical_status": metadata["technical_status"],
            "snapshot": str(folder / "snapshot.json"), "rules": len(knowledge["rules"]),
            "deferred_groups": metadata.get("deferred_groups", []),
            "partial_groups": metadata.get("partial_groups", []),
            "rejected_principles": metadata.get("rejected_principles", 0)}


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
    from harnessedit.common.paths import warmup_root
    root = project_path(dataset_root) if dataset_root else warmup_root(settings)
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
