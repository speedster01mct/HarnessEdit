"""Supervised workflow routing from observed Train scores, without regeneration."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

from harnessedit.common.generators import generator_id
from harnessedit.config import load_mapping, load_project_config, signature_protocol, with_router
from harnessedit.common.identity import method_configuration
from harnessedit.common.paths import (
    atomic_json,
    atomic_text,
    digest,
    project_path,
    project_root,
    read_json,
)
from harnessedit.memory.trajectory_store import historical_source, import_history
from harnessedit.router.mlp import (
    FEATURE_CONTRACT,
    WORKFLOWS,
    QualityMLP,
    load_manifest,
    masked_quality_loss,
    signature_features,
    task_encoder,
)
from harnessedit.router.workflow_plan import AXES
from harnessedit.schemas import TaskAnalysis, TaskProfile, SignatureResult
from harnessedit.serving.pool import file_lease, resolve_groups
import harnessedit.training.dataset as dataset


def options(path="configs/training/router.yaml", root=None):
    values = load_mapping(project_path(path))
    values["root"] = str(project_path(root or values["root"]))
    if values["objective"] not in {"full", "quality"} or type(values["seed"]) is not int:
        raise ValueError("router training requires a full/quality objective and an integer seed")
    return values


def _compiler(base):
    from harnessedit.knowledge.skill_bank import SkillBank
    from harnessedit.registries import build_workflow_registry
    from harnessedit.router import EditRouter
    return EditRouter(build_workflow_registry(base.workflows), fixed_generator=base.default["generator"]["name"],
        routing_config={"strategy": "mlp"}, skill_bank=SkillBank.from_config(base.skills),
        available_backends={"generator_multi_image": True, "search": True, "guidance_skills": True,
                            "structure": True, "renderer": True})


def _legacy_recipe_id(plan):
    """Original EditRouter ID for the same ordered recipe and key bindings."""
    recipe = {"cores": [name for name in plan['primitives'] if name in AXES],
              "skill_id": plan['skill_id'], "verify": 'Verify' in plan['primitives'],
              "contract": 'single_core'}
    if plan['generation_calls'] != 1:
        recipe.update(generation_calls=plan['generation_calls'], refinement_base=plan['refinement_base'])
    return digest(recipe)[:24]


def observation_table(records, samples, compiler):
    """Validate actual actions before reducing repeated observations to task targets."""
    by_id = {s.sample_id: s for s in samples}
    observations, signatures, contexts, excluded, seen = defaultdict(lambda: defaultdict(list)), {}, set(), [], set()
    contracts, task_plans = Counter(), {}
    for row in records:
        expected = None
        try:
            if row["trajectory_id"] in seen:
                continue
            seen.add(row["trajectory_id"])
            sample = by_id.get(row["task_id"])
            if sample is None or (row["instruction"] != sample.instruction or
                                  row["input_hashes"] != sample.provenance["image_sha256s"]):
                raise ValueError("observation does not match the frozen Train input")
            name = row["selected_workflow"]
            if name not in WORKFLOWS or not row["valid"]:
                raise ValueError("unscored or unregistered action")
            if row.get('executed_workflow', name) != name:
                raise ValueError('executed workflow differs from the supervised action')
            reward = row["reward"]
            if type(reward) not in (int, float) or not math.isfinite(reward) or not 0 <= reward <= 1:
                raise ValueError("observed reward must be finite in [0,1]")
            binding = digest([sample.sample_id, row['signature'], row['analysis'], row['profile']])
            if binding not in task_plans:
                signature = SignatureResult.from_profiler_dict(row["signature"].get("needs", row["signature"]))
                request = sample.request()
                analysis = TaskAnalysis.from_dict(row["analysis"], [i.image_id for i in request.images])
                profile = TaskProfile.from_dict(row["profile"], len(sample.images))
                plans = compiler.compile_plans(request, profile, analysis, signature, compiler.workflows.values())
                task_plans[binding] = signature, plans
            signature, plans = task_plans[binding]
            expected = plans[name].to_dict()
            if row.get('planned_primitives') != expected['primitives']:
                raise ValueError('historical workflow primitive sequence differs from the current recipe')
            if row.get('recipe_id') == expected['recipe_id']:
                contract = 'current'
            elif row.get('recipe_id') == _legacy_recipe_id(expected):
                contract = 'single_core'
            else:
                raise ValueError('historical recipe ID does not match current or verified EditRouter bindings')
            context = (row["evaluation_context_id"], digest(row.get("judge_identity", {})))
            contexts.add(context)
            observations[sample.sample_id][name].append((float(reward), row["trajectory_id"]))
            signatures.setdefault(sample.sample_id, signature.signature.to_dict())
            contracts[contract] += 1
        except (ValueError, KeyError, TypeError) as exc:
            excluded.append({"trajectory_id": row.get("trajectory_id"), "task_id": row.get('task_id'),
                "workflow": row.get('selected_workflow'), "reason": str(exc),
                "observed_recipe": {"primitives": row.get('planned_primitives'), 'recipe_id': row.get('recipe_id')},
                "expected_recipe": ({key: expected[key] for key in ('primitives', 'recipe_id', 'skill_id',
                    'generation_calls', 'refinement_base')} if expected is not None else None)})
    if len(contexts) > 1:
        raise ValueError("choose one Train history scoring context; mixed Judge protocols cannot be averaged")
    rows = []
    for sample in samples:
        values = observations.get(sample.sample_id)
        if not values:
            continue
        rows.append({"sample_id": sample.sample_id, "instruction": sample.instruction,
            "input_hashes": sample.provenance["image_sha256s"], "parent_group_id": sample.provenance["parent_group_id"],
            "signature": signatures[sample.sample_id],
            "qualities": {w: sum(score for score, _ in v) / len(v) for w, v in values.items()},
            "trajectory_ids": {w: [tid for _, tid in v] for w, v in values.items()},
            "observations": {w: len(v) for w, v in values.items()}})
    return rows, {"tasks": len(rows), "coverage": dict(Counter(w for r in rows for w in r["qualities"])),
                  "recipe_contracts": dict(contracts),
                  "exclusion_reasons": dict(Counter(row['reason'] for row in excluded)),
                  "dense_tasks": sum(len(r["qualities"]) == len(WORKFLOWS) for r in rows),
                  "scoring_contexts": [list(c) for c in sorted(contexts)], "excluded": excluded}


def export(*, settings_path="configs/training/router.yaml", root=None, config_dir="configs",
           generator=None, source_history=None, source_snapshot=None, **unused):
    settings = options(settings_path, root)
    root = project_path(settings["root"])
    splits, data = dataset.load_dataset(root)
    base = load_project_config(project_path(config_dir), generator=generator)
    name = base.default["generator"]["name"]
    if source_history and source_snapshot:
        raise ValueError("choose source-history or source-snapshot")
    if source_snapshot:
        from harnessedit.training.publication import load_training_snapshot
        path = project_path(source_snapshot)
        records, audit = load_training_snapshot(path, [])
        source = {"snapshot": os.path.relpath(path, project_root()), "identity": audit}
    else:
        path = historical_source(root, project_path(source_history) if source_history else None, name)
        records, audit = import_history(root, path)
        source = {"history": os.path.relpath(path, project_root()), "identity": audit["source_manifest_sha256"]}
    models = {Path(r["generation_context"]["generator_model"]).name for r in records
              if r.get("generation_context", {}).get("generator_model")}
    if models != {Path(base.generators[name]["model"]).name}:
        raise ValueError("Train observations must originate from the selected source Generator")
    rows, coverage = observation_table(records, splits["train"], _compiler(base))
    identity = digest({"dataset": data, "source": source, "rows": rows, "workflows": WORKFLOWS,
                       'export_protocol': 'verified_recipe_alias_v1'})[:24]
    folder = root / "routers" / name / "observations" / identity
    table = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    atomic_text(folder / "observations.jsonl", table)
    atomic_json(folder / "manifest.json", {"dataset": data, "source": source,
        "observations_sha256": digest(table.encode()),
        "source_generator": {"id": name, "model": base.generators[name]["model"]},
        "audit": {**coverage, "history_audit": audit}})
    print(f"[router/export] tasks={len(rows)} coverage={coverage['coverage']} excluded={len(coverage['excluded'])}", flush=True)
    print(f"[router/export] recipe_contracts={coverage['recipe_contracts']} audit={folder / 'manifest.json'}", flush=True)
    for reason, count in Counter(coverage['exclusion_reasons']).most_common():
        print(f'[router/export] excluded={count} reason={reason}', flush=True)
    return {"observations": str(folder), "audit": coverage, "generator_calls": 0, "judge_calls": 0}


def grouped_split(rows, fraction, seed):
    """Keep source groups isolated and every observed action in the training side."""
    if not 0 < fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    parents = list(range(len(rows)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    owners = {}
    for index, row in enumerate(rows):
        for key in ["group:" + row["parent_group_id"], *("image:" + h for h in row["input_hashes"])]:
            if key in owners:
                parents[find(index)] = find(owners[key])
            owners[key] = index
    groups = defaultdict(list)
    for index in range(len(rows)):
        groups[find(index)].append(index)
    values = list(groups.values())
    random.Random(seed).shuffle(values)
    if len(values) < 2:
        raise ValueError("training needs at least two independent source-image groups")
    coverage = Counter(name for group in values for name in
                       {name for index in group for name in rows[index].get('qualities', {})})
    validation, target = [], max(1, round(len(rows) * fraction))
    for group in values:
        actions = {name for index in group for name in rows[index].get('qualities', {})}
        if len(validation) + len(group) >= len(rows) or any(coverage[name] <= 1 for name in actions):
            continue
        validation.extend(group)
        coverage.subtract(actions)
        if len(validation) >= target:
            break
    if not validation:
        raise ValueError('no independent validation group can be held out while retaining every observed action '
                         'in training; add independent source-group coverage for the affected actions')
    train = sorted(set(range(len(rows))) - set(validation))
    return train, sorted(validation)


def targets_for(rows):
    target = torch.zeros(len(rows), len(WORKFLOWS))
    mask = torch.zeros_like(target)
    for index, row in enumerate(rows):
        for name, score in row["qualities"].items():
            if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("observed quality must be finite in [0,1]")
            column = WORKFLOWS.index(name)
            target[index, column], mask[index, column] = score, 1
    return target, mask


def fit_model(features, targets, mask, settings, train_indices, validation_indices=None, *, epochs=None):
    """Fit a single small head; validation never participates in gradient updates."""
    seed, device = settings["seed"], torch.device(settings.get("training_device", "cpu"))
    torch.manual_seed(seed)
    model = QualityMLP(features.shape[1], settings["hidden_dims"], settings["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"], weight_decay=settings["weight_decay"])
    x, y, m = features.to(device), targets.to(device), mask.to(device)
    train = torch.tensor(train_indices, device=device)
    validation = torch.tensor(validation_indices, device=device) if validation_indices else None
    rng = torch.Generator().manual_seed(seed)
    best, best_epoch, stale, logs, saved = math.inf, 0, 0, [], None
    for epoch in range(1, (epochs or settings["max_epochs"]) + 1):
        model.train()
        permutation = torch.randperm(len(train), generator=rng).to(device)
        for ids in train[permutation].split(settings["batch_size"]):
            optimizer.zero_grad()
            loss = masked_quality_loss(model(x[ids]), y[ids], m[ids])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            loss = float(masked_quality_loss(model(x[train]), y[train], m[train]))
            score = float(masked_quality_loss(model(x[validation]), y[validation], m[validation])) if validation is not None else loss
        logs.append({"epoch": epoch, "train_loss": loss, "validation_loss": score if validation is not None else None})
        if score < best:
            best, best_epoch, stale = score, epoch, 0
            saved = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if validation is not None and stale >= settings["patience"]:
            break
    if validation is not None:
        model.load_state_dict(saved)
    return model.cpu(), {"best_epoch": best_epoch, "best_loss": best, "epochs": logs}


def _signatures(rows, samples, settings, base, root, service_groups):
    if settings["signature_source"] == "history":
        return {row["sample_id"]: row["signature"] for row in rows}, "historical_schema_compatible"
    if settings["signature_source"] != "current":
        raise ValueError("signature_source must be current or history")
    from harnessedit.experiments.engine.analysis_cache import prepare_analysis
    from harnessedit.experiments.engine.execution import configure_run
    from harnessedit.common.concurrency import parallel_samples
    from harnessedit.runtime.factory import build_runtime
    protocol = signature_protocol(base)
    lookup, result = {sample.sample_id: sample for sample in samples}, {}
    groups = resolve_groups(service_groups or "auto")
    def process(row, group, _):
        config = configure_run(base, group, root / "unused", "cold-frozen", False)
        config.default["routing"].setdefault("experience", {})["snapshot"] = None
        runtime = build_runtime(config)
        profiled, _ = prepare_analysis(runtime, lookup[row["sample_id"]].request(), root / "router_analysis", protocol)
        return row["sample_id"], profiled.signature_result.signature.to_dict()
    for done, (_, (sid, signature)) in enumerate(parallel_samples(rows, groups, process), 1):
        result[sid] = signature
        print(f"[router/signature {done}/{len(rows)}] sample={sid}", flush=True)
    return result, protocol


def train(*, settings_path="configs/training/router.yaml", root=None, config_dir="configs", generator=None,
          source_history=None, source_snapshot=None, observations=None, service_groups=None,
          signature_source=None, without_signature=False, **unused):
    started = time.perf_counter()
    settings = options(settings_path, root)
    root, opts = project_path(settings["root"]), dict(settings["mlp"])
    opts["seed"] = settings["seed"]
    if signature_source:
        opts["signature_source"] = signature_source
    if without_signature:
        opts["use_signature"] = False
    base = load_project_config(project_path(config_dir), generator=generator)
    exported = (project_path(observations) if observations else Path(export(settings_path=settings_path, root=root,
        config_dir=config_dir, generator=generator, source_history=source_history, source_snapshot=source_snapshot)["observations"]))
    source = read_json(exported / "manifest.json")
    source["source_generator"] = {**source["source_generator"], "id": generator_id(source["source_generator"]["id"])}
    splits, data = dataset.load_dataset(root)
    if source["dataset"] != data or generator_id(source["source_generator"]["id"]) != base.default["generator"]["name"]:
        raise ValueError("observations belong to a different dataset/source Generator")
    table = (exported / "observations.jsonl").read_bytes()
    if digest(table) != source["observations_sha256"]:
        raise ValueError("observations differ from their export manifest")
    rows = [json.loads(line) for line in table.decode().splitlines() if line]
    if not rows:
        reasons = source.get('audit', {}).get('exclusion_reasons') or dict(Counter(
            item['reason'] for item in source.get('audit', {}).get('excluded', [])))
        raise ValueError(f'no usable Train observations were exported; exclusion_reasons={reasons}; '
                         f'inspect {exported / "manifest.json"} and re-export compatible history before training')
    lookup = {sample.sample_id: sample for sample in splits["train"]}
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError("observations must contain one row per Train task")
    for row in rows:
        sample = lookup.get(row["sample_id"])
        if sample is None or (row["instruction"] != sample.instruction or
                row["input_hashes"] != sample.provenance["image_sha256s"] or
                row["parent_group_id"] != sample.provenance["parent_group_id"]):
            raise ValueError("observations must match the frozen Train inputs and source groups")
    missing = set(WORKFLOWS) - {w for row in rows for w in row["qualities"]}
    if missing:
        raise ValueError(f"usable Train observations are missing actions {sorted(missing)}; "
                         f"inspect coverage/exclusions in {exported / 'manifest.json'} before targeted collection")
    targets, mask = targets_for(rows)
    train_ids, val_ids = grouped_split(rows, opts['validation_fraction'], opts['seed'])
    signature_started = time.perf_counter()
    signatures, protocol = (_signatures(rows, splits["train"], opts, base, root, service_groups)
                            if opts["use_signature"] else ({}, None))
    signature_seconds = time.perf_counter() - signature_started
    feature_started = time.perf_counter()
    encoder = task_encoder(str(project_path(opts["encoder_path"])), opts["encoder_device"], opts["cpu_threads"])
    vectors = []
    for done, row in enumerate(rows, 1):
        value = encoder.encode(lookup[row["sample_id"]].request(), root / "feature_cache")
        if opts["use_signature"]:
            value = np.concatenate((value, signature_features(signatures[row["sample_id"]])))
        vectors.append(value)
        print(f"[router/features {done}/{len(rows)}] sample={row['sample_id']}", flush=True)
    features = torch.from_numpy(np.stack(vectors)).float()
    feature_seconds = time.perf_counter() - feature_started
    fit_started = time.perf_counter()
    candidates = []
    for hidden, decay in itertools.product(opts["hidden_dims"], opts["weight_decay"]):
        candidate = {**opts, "hidden_dims": hidden, "weight_decay": decay}
        _, log = fit_model(features, targets, mask, candidate, train_ids, val_ids)
        candidates.append((log["best_loss"], candidate, log))
        print(f"[router/fit] hidden={hidden} decay={decay} epoch={log['best_epoch']} validation={log['best_loss']:.6f}", flush=True)
    _, selected, selection_log = min(candidates, key=lambda item: item[0])
    epochs = selection_log["best_epoch"]
    model, refit_log = fit_model(features, targets, mask, selected, list(range(len(rows))), epochs=epochs)
    fit_seconds = time.perf_counter() - fit_started
    architecture = {"input_dim": features.shape[1], "hidden_dims": selected["hidden_dims"], "dropout": opts["dropout"]}
    manifest = {"features": FEATURE_CONTRACT, "workflows": list(WORKFLOWS), "dataset": data,
        "source_generator": source["source_generator"], "source": source["source"], "use_signature": opts["use_signature"],
        "signature_protocol": protocol, "encoder_identity": encoder.identity,
        "encoder_path": os.path.relpath(project_path(opts["encoder_path"]), project_root()),
        "source_input_hashes": sorted({h for group in splits.values() for sample in group for h in sample.provenance["image_sha256s"]}),
        "source_task_ids": [sample.sample_id for group in splits.values() for sample in group],
        "training_settings": selected, "architecture": architecture, "refit_epochs": epochs,
        "train_tasks": [rows[i]["sample_id"] for i in train_ids], "validation_tasks": [rows[i]["sample_id"] for i in val_ids],
        "observations_sha256": digest(table),
        "training_features_sha256": digest(features.numpy().tobytes()),
        "implementation_sha256": digest({"training": Path(__file__).read_text(),
            "model": project_path("src/harnessedit/router/mlp.py").read_text()})}
    identifier = digest(manifest)[:24]
    manifest["router_id"] = identifier
    folder = root / "routers" / source["source_generator"]["id"] / "mlp" / identifier
    with file_lease(folder / ".publish.lock", label="MLP publication", blocking=True):
        weights = folder / "checkpoint.pt"
        if not weights.is_file():
            temp = folder / "checkpoint.pt.part"
            torch.save({"architecture": architecture, "state_dict": model.state_dict()}, temp)
            os.replace(temp, weights)
        manifest.update(checkpoint_sha256=digest(weights.read_bytes()), encoder_parameters=encoder.parameter_count,
                        trainable_parameters=sum(p.numel() for p in model.parameters()))
        atomic_json(folder / "manifest.json", manifest)
        atomic_json(folder / "feature_schema.json", FEATURE_CONTRACT)
        used_rows = [{**row, "signature": signatures[row["sample_id"]]} if opts["use_signature"] else row for row in rows]
        atomic_text(folder / "observations.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in used_rows))
        atomic_json(folder / "training_report.json", {"coverage": source["audit"], "selection": selection_log,
            "candidates": [{"hidden_dims": cfg["hidden_dims"], "weight_decay": cfg["weight_decay"], "log": log}
                           for _, cfg, log in candidates], "refit": refit_log,
            "timing": {"signature_seconds": signature_seconds, "features_seconds": feature_seconds,
                       "fit_seconds": fit_seconds, "total_seconds": time.perf_counter() - started}})
    return {"checkpoint": str(folder), "router_id": identifier, "tasks": len(rows),
            "parameters": manifest["trainable_parameters"], "generator_calls": 0, "judge_calls": 0}


def dev(*, checkpoint, settings_path="configs/training/router.yaml", root=None, config_dir="configs",
        generator=None, service_groups=None, source_snapshot=None, **unused):
    import harnessedit.experiments.engine.execution as execution
    from harnessedit.judging.learning import HarnessJudge, compile_spec, learning_settings
    from harnessedit.common.concurrency import parallel_samples
    from harnessedit.training.publication import resolve_snapshot
    from harnessedit.training.report import generate
    from harnessedit.common.sampling import order_samples
    settings = options(settings_path, root)
    root = project_path(settings["root"])
    folder, metadata = load_manifest(checkpoint)
    splits, identity = dataset.load_dataset(root)
    if identity != metadata["dataset"]:
        raise ValueError("checkpoint and Dev data differ")
    base = load_project_config(project_path(config_dir), generator=generator)
    base.default["routing"]["prior_profile"] = "auto"
    name = base.default["generator"]["name"]
    snapshot = resolve_snapshot(warmup_root=root, source_generator=name, path=source_snapshot)
    methods = ("cold-frozen", "llm-router", "mlp-router", "warm-frozen")
    history = folder / "dev" / name / digest({"objective": settings["objective"], "snapshot": digest(snapshot.read_bytes()),
        "config": method_configuration(base)})[:24]
    samples = order_samples(splits["dev"], settings["seed"])
    def process(job, group, _):
        method, index, sample = job
        config = execution.configure_run(base, group, history / "unused", "cold-frozen", False, objective=settings["objective"])
        strategy = "llm" if method == "llm-router" else "mlp" if method == "mlp-router" else "harness"
        config = with_router(config, strategy, settings_path=settings_path, checkpoint=folder)
        if strategy == "mlp":
            config.default["routing"]["baseline"]["feature_cache"] = str(root / "feature_cache")
        config.default["routing"].setdefault("experience", {})["snapshot"] = str(snapshot) if method == "warm-frozen" else None
        config.default["benchmark_seed"] = settings["seed"]
        judge_options = learning_settings(base)
        judge = HarnessJudge(execution.judge_backend(base, group, judge_options), judge_options)
        with file_lease(history / ".spec-locks" / sample.sample_id, label="Dev score specification", blocking=True):
            spec = compile_spec(sample, history / "judge_specs/dev" / f"{sample.sample_id}.json", judge)
        from dataclasses import replace
        sample = replace(sample, evaluation_context={**sample.evaluation_context, "compiled_spec": spec})
        row = execution.evaluate_sample(sample, experiment=history, seed=settings["seed"], order=index,
            mode="cold-frozen", workflow="", config=config, judge=judge, context_id=judge.context_id,
            weights=base.default["routing"]["utility"]["cost_weights"], run_directory=history / "runs/dev" / method / sample.sample_id)
        row.update(method=method, service_group=group)
        atomic_json(history / "runs/dev" / method / sample.sample_id / "sample.json", row)
        print(f"[router/dev] method={method} order={index + 1}/{len(samples)} worker={group} workflow={row.get('selected_workflow')} status={row['status']}", flush=True)
        return row
    jobs = [(method, i, sample) for method in methods for i, sample in enumerate(samples)]
    for _ in parallel_samples(jobs, resolve_groups(service_groups or "auto"), process):
        pass
    return generate(history, samples, methods=methods)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("export", "train", "dev"))
    parser.add_argument("--settings", dest="settings_path", default="configs/training/router.yaml")
    parser.add_argument("--root")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--generator")
    parser.add_argument("--source-history")
    parser.add_argument("--source-snapshot")
    parser.add_argument("--observations")
    parser.add_argument("--checkpoint")
    parser.add_argument("--service-groups")
    parser.add_argument("--signature-source", choices=("current", "history"))
    parser.add_argument("--without-signature", action="store_true")
    args = vars(parser.parse_args(argv))
    function = {"export": export, "train": train, "dev": dev}[args.pop("command")]
    if function is dev and not args["checkpoint"]:
        parser.error("dev requires --checkpoint")
    print(json.dumps(function(**args), ensure_ascii=False, indent=2))
