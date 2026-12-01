"""Read historical observations without replaying a policy or invoking a model."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from harnessedit.artifacts import expand_run_artifact
from harnessedit.common.paths import digest, inside, read_json


def historical_source(root: Path, source: Path | None = None, generator=None) -> Path:
    from harnessedit.memory.layout import active_pointer, model_folder, LEGACY_GENERATOR
    collection_pointer = active_pointer(root, "collection_active.json", generator)
    pointer = active_pointer(root, "active.json", generator)
    if source is not None:
        source = source.resolve()
    elif collection_pointer.is_file():
        source = inside(root, read_json(collection_pointer)["history"])
    elif pointer.is_file():
        snapshot = inside(root, read_json(pointer)["snapshot"])
        metadata = read_json(snapshot.parent / "manifest.json")
        source = inside(root, metadata["history"])
    else:
        candidates = sorted(model_folder(root, "history", generator).glob("*/manifest.json"))
        if not candidates and generator == LEGACY_GENERATOR:
            candidates = sorted((root / "history").glob("*/manifest.json"))
        if len(candidates) != 1:
            raise ValueError("Select an existing Train history with --source-history; no automatic generation")
        source = candidates[0].parent
    if not (source / "manifest.json").is_file():
        raise ValueError(f"Train history manifest not found: {source}")
    return source


def _jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def observation(payload, evaluation, *, source, source_identity, seed=None, judge_record=None):
    task, route = payload.get("task", {}), payload.get("route", {})
    run = payload.get("execution", {})
    selected = route.get("selected_workflow") or route.get("workflow")
    valid = evaluation.get("valid") is True and run.get("status") == "completed"
    reward = evaluation.get("learning_reward")
    if valid and (type(reward) not in (int, float) or not math.isfinite(reward) or not 0 <= reward <= 1):
        raise ValueError("valid historical score requires an observed reward in [0,1]")
    if not task.get("task_id") or not task.get("text_instruction") or not selected:
        raise ValueError("observation lacks task, instruction or selected workflow")
    images = task.get("images", [])
    inputs = [image.get("sha256") for image in images]
    if not inputs or any(not value for value in inputs):
        raise ValueError("observation lacks ordered input hashes")
    context = evaluation.get("evaluation_context_id")
    if valid and not context:
        raise ValueError("historical quality requires its original evaluation context")
    generator = payload.get("generator", {})
    parameters = generator.get("generation_parameters", generator.get("parameters", {}))
    attempts = payload.get("generator_attempts", [])
    if not attempts:
        attempts = payload.get("details", {}).get("generator_attempts", [])
    initial_parameters = attempts[0].get("parameters", parameters) if attempts else parameters
    actual = (attempts[0] if attempts else generator).get("execution", {})
    revision = actual.get("revision") or route.get("execution_context", {}).get("generator_revision")
    identity = {"source": source_identity, "task": task["task_id"], "workflow": selected, "reference": source}
    outputs = payload.get("workflow_outputs", {})
    plan = route.get("selected_estimate", {})
    if "plan" in plan:
        plan = plan["plan"]
    recipe = route.get("recipe_id") or plan.get("recipe_id")
    feedback = []
    for name, dimension in (judge_record or {}).get("dimensions", {}).items():
        answers = [a.get("answer", "") for a in dimension.get("attempts", []) if not a.get("error")]
        if answers:
            feedback.append({"dimension": name, "raw_score": dimension.get("raw_score"), "explanation": answers[-1][:700]})
    deliverables = {key: outputs[key] for key in
        ("target_bindings", "reason", "constraints", "skills", "structure", "hybrid_plan", "evidence") if key in outputs}
    return {"trajectory_id": digest(identity)[:24], "task_id": task["task_id"],
        "instruction": task["text_instruction"], "input_hashes": inputs,
        "profile": payload.get("task_profile", {}), "analysis": payload.get("task_analysis", {}),
        "signature": payload.get("task_signature", {}), "selected_workflow": selected,
        "recipe_id": recipe, "planned_primitives": plan.get("primitives") or run.get("primitive_sequence", []),
        "applied_primitives": run.get("applied_primitives", []),
        "executed_workflow": payload.get("workflow") or run.get("executed_workflow") or selected,
        "status": run.get("status"), "valid": valid,
        "score": evaluation.get("score", evaluation.get("metrics", {}).get("quality")) if valid else None,
        "reward": reward if valid else None, "evaluation_context_id": context,
        "protocol_id": evaluation.get("protocol_id"), "judge_identity": evaluation.get("judge_identity", {}),
        "generation_context": {"source_execution": route.get("execution_context", {}).get("method") or source_identity.get("execution_fingerprint"),
            "generator": generator.get("backend") or route.get("fixed_generator"),
            "generator_model": route.get("execution_context", {}).get("generator") or generator.get("model"),
        "parameters": initial_parameters, "seed": initial_parameters.get("seed", seed),
            **({"revision": revision} if revision else {}),
            **({"adapter": actual["adapter"]} if actual.get("adapter") else {})},
        **({"generation_stages": [{**{key: item.get(key) for key in ("attempt", "status", "parameters")},
            "images": [{key: image.get(key) for key in ("image_id", "role", "producer")} for image in item.get("images", [])]}
            for item in attempts]} if len(attempts) > 1 else {}),
        "prompt": generator.get("prompt", ""), "costs": payload.get("costs", {}),
        "latency": payload.get("latency", {}),
        "input_strategy": {"prompt_excerpt": str(generator.get("prompt") or "")[:600],
            "image_roles": [{key: image[key] for key in ("image_id", "role", "purpose") if key in image}
                            for image in generator.get("images", []) if isinstance(image, dict)],
            "execution_guidance": route.get("execution_guidance", "")},
        "deliverables": {**deliverables, **({"initial_verification": outputs["initial_verification"]}
                                         if outputs.get("initial_verification") else {})},
        "execution": {key: run.get(key) for key in ("primitive_sequence", "applied_primitives",
            "enhancements", "fallback_reasons", "repair_count", "error") if run.get(key) is not None},
        "auxiliary_outputs": sorted(outputs), "judge_evidence": {**evaluation.get("metrics", {}), "feedback": feedback},
        "source": source, "source_identity": source_identity}


def group_cases(records):
    grouped = defaultdict(list)
    for record in records:
        grouped[digest([record["instruction"], record["input_hashes"]])[:24]].append(record)
    grouped = {key: sorted(rows, key=lambda row: row["trajectory_id"]) for key, rows in grouped.items()}
    return [{"case_id": key, "instruction": rows[0]["instruction"],
             "analysis": rows[0].get("analysis", {}), "profile": rows[0].get("profile", {}),
             "signature": rows[0].get("signature", {}),
             "input_count": len(rows[0]["input_hashes"]),
             "trajectory_ids": [row["trajectory_id"] for row in rows],
             "observations": rows}
            for key, rows in sorted(grouped.items())]


def comparable_pairs(records):
    groups = defaultdict(list)
    for row in records:
        context = row["generation_context"]
        if row["valid"] and context.get("seed") is not None:
            groups[digest([row["instruction"], row["input_hashes"],
                           row["evaluation_context_id"], context])].append(row)
    pairs = []
    for _, rows in sorted(groups.items()):
        rows = sorted(rows, key=lambda row: row["trajectory_id"])
        for index, left in enumerate(rows):
            for right in rows[index + 1:]:
                if (left.get("recipe_id") or left["selected_workflow"]) != (right.get("recipe_id") or right["selected_workflow"]):
                    pairs.append({"left": left["trajectory_id"], "right": right["trajectory_id"],
                                  "left_workflow": left["selected_workflow"], "right_workflow": right["selected_workflow"],
                                  "left_recipe": left.get("recipe_id"), "right_recipe": right.get("recipe_id"),
                                  "reward_delta": right["reward"] - left["reward"]})
    return pairs



def import_history(root: Path, history: Path):
    manifest = read_json(history / "manifest.json")
    if manifest.get("partition"):
        raise ValueError("Distill the combined parent history, not an individual part")
    return _import_history(root, history, manifest)


def _import_history(root, history, manifest):
    from harnessedit.memory.layout import model_folder, dataset_source
    data_root = dataset_source(root)
    train = {row["sample_id"]: row for row in _jsonl(data_root / "data/train.jsonl")}
    dev = {row["sample_id"] for row in _jsonl(data_root / "data/dev.jsonl")}
    source_identity = {key: manifest.get(key) for key in
        ("training_id", "execution_fingerprint", "learning_context_id", "judge_identity", "collection")}
    if manifest.get("dataset", {}).get("manifest_sha256") not in (None, digest((data_root / "data/manifest.json").read_bytes())):
        raise ValueError("history and frozen training dataset differ")
    records, excluded = [], []
    for path in sorted((history / "runs/train").glob("*/*/result.json")):
        relative = path.relative_to(history).as_posix()
        try:
            payload = expand_run_artifact(read_json(path), path)
            task = payload.get("task", {})
            sid = task.get("task_id")
            if sid in dev or sid not in train:
                raise ValueError("observation is outside the frozen Train split")
            row = train[sid]
            if (row["instruction"] != task.get("text_instruction")
                    or [v["sha256"] for v in row["image_metadata"]] != [v.get("sha256") for v in task.get("images", [])]):
                raise ValueError("historical task does not match frozen inputs")
            judge_path = path.with_name("judge.json")
            evaluation = read_json(judge_path)["evaluation"] if judge_path.is_file() else {"valid": False}
            expected_context = manifest.get("learning_context_id")
            if evaluation.get("valid") and expected_context and evaluation.get("evaluation_context_id") != expected_context:
                raise ValueError("saved Judge differs from the source collection scoring context")
            plan_path = history / "plans/train" / f"{sid}.json"
            seed = read_json(plan_path).get("seed") if plan_path.is_file() else manifest.get("seed")
            item = observation(payload, evaluation, source=relative, source_identity=source_identity, seed=seed,
                               judge_record=read_json(judge_path) if judge_path.is_file() else None)
            item["source_group_id"] = row["parent_group_id"]
            item["source_sha256"] = digest({"result": read_json(path), "expanded": payload,
                                            "judge": read_json(judge_path) if judge_path.is_file() else None})
            records.append(item)
        except (ValueError, KeyError, OSError, TypeError) as exc:
            excluded.append({"source": relative, "reason": str(exc)})
    # A published numeric snapshot is a lower-detail factual source, not a source of predicted rewards.
    snapshot = model_folder(root, "memory", (manifest.get("generator") or {}).get("id")) / str(manifest.get("training_id", history.name)) / "experience.jsonl"
    present = {(r["task_id"], r["selected_workflow"]) for r in records}
    if snapshot.is_file():
        for old in _jsonl(snapshot):
            task, route = old.get("task", {}), old.get("route", {})
            sid, workflow = task.get("task_id"), route.get("workflow")
            if sid not in train or sid in dev or (sid, workflow) in present:
                continue
            try:
                if (task.get("text_instruction") != train[sid]["instruction"] or
                        [v.get("sha256") for v in task.get("images", [])] != [v["sha256"] for v in train[sid]["image_metadata"]]):
                    raise ValueError("snapshot inputs differ from frozen Train")
                run = old.get("execution", {})
                payload = {"task": task, "route": {**route, "selected_workflow": workflow}, "execution": run,
                    "task_profile": old.get("task_profile", {}), "task_analysis": old.get("task_analysis", {}),
                    "task_signature": old.get("task_signature", {}), "workflow": route.get("executed_workflow"),
                    "costs": {"routing": run.get("routing_cost", {}), "pe": run.get("pe_cost", {}),
                              "generator": run.get("generator_cost", {})}}
                ref = f"snapshot:{snapshot.relative_to(root).as_posix()}:{sid}/{workflow}"
                item = observation(payload, old.get("outcome", {}), source=ref, source_identity=source_identity)
                item["source_group_id"] = train[sid]["parent_group_id"]
                if item["valid"] and manifest.get("learning_context_id") and item["evaluation_context_id"] != manifest["learning_context_id"]:
                    raise ValueError("snapshot lost its original scoring context")
                item.update(source_sha256=digest(old), evidence_detail="summary_only")
                records.append(item)
            except (ValueError, KeyError, TypeError) as exc:
                excluded.append({"source": f"{sid}/{workflow}", "reason": str(exc)})
    parts = []
    if "partitions" in manifest:
        assignments = manifest["partitions"]
        ids = [sid for values in assignments.values() for sid in values]
        expected = manifest.get("samples", sorted(train))
        if (set(assignments) != {"part1", "part2"} or len(ids) != len(set(ids))
                or set(ids) != set(expected) or not set(ids) <= set(train)):
            raise ValueError("Warm-up parts must cover the selected Train tasks exactly once")
        for name, sample_ids in assignments.items():
            folder = history / "parts" / name
            if not (folder / "manifest.json").is_file() or not (folder / "collection.json").is_file():
                raise ValueError(f"Warm-up {name} is not collected; finish collection and copy it into {history / 'parts'}")
            child, complete = read_json(folder / "manifest.json"), read_json(folder / "collection.json")
            if (child.get("partition") != {"name": name, "parent_manifest_sha256": digest(manifest)}
                    or child.get("sample_ids") != sample_ids or complete.get("sample_ids") != sample_ids
                    or not complete.get("collected") or complete.get("manifest_sha256") != digest(child)):
                raise ValueError(f"Warm-up {name} belongs to another partition or is incomplete")
            index_path = folder / "sample_results.jsonl"
            if not index_path.is_file() or digest(index_path.read_bytes()) != complete.get("sample_results_sha256"):
                raise ValueError(f"Warm-up {name} is missing its completed trial index")
            added, audit = _import_history(root, folder, child)
            if audit["valid_scores"] != complete["valid_scores"]:
                raise ValueError(f"Warm-up {name} has missing or inconsistent scored trajectories; inspect its runs before distillation")
            if any(row["task_id"] not in sample_ids for row in added):
                raise ValueError(f"Warm-up {name} contains tasks assigned to another part")
            for row in added:
                if not row["source"].startswith("snapshot:"):
                    row["source"] = (folder.relative_to(history) / row["source"]).as_posix()
            records.extend(added)
            parts.append(audit)
    supplements = []
    for manifest_path in sorted((history / "supplements").glob("*/manifest.json")):
        added, audit = import_history(root, manifest_path.parent)
        for row in added:
            if not row["source"].startswith("snapshot:"):
                row["source"] = (manifest_path.parent.relative_to(history) / row["source"]).as_posix()
        records.extend(added)
        supplements.append(audit)
    return records, {"history": history.relative_to(root).as_posix() if history.is_relative_to(root) else str(history),
        "source_manifest_sha256": digest(manifest), "observations": len(records),
        "valid_scores": sum(r["valid"] for r in records), "tasks": len({r["task_id"] for r in records}),
        "workflows": dict(Counter(r["selected_workflow"] for r in records)), "excluded": excluded,
        "source_identity": source_identity, "source_generator": manifest.get("generator"), "supplements": supplements, **({"parts": parts} if parts else {}),
        "generator_calls": 0, "judge_calls": 0}
