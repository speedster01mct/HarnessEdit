"""Two balanced collection parts with one shared history for distillation."""
from collections import Counter, defaultdict
import json
import random

from harnessedit.common.paths import atomic_json, atomic_text, digest, read_json
from harnessedit.serving.pool import file_lease

PARTS = ("part1", "part2")


def assignments(samples, dense, seed):
    strata = defaultdict(list)
    for sample in samples:
        strata[(sample.evaluation_context["category"], sample.sample_id in dense)].append(sample.sample_id)
    rng, totals, categories, densities = random.Random(seed), Counter(), Counter(), Counter()
    chosen = {}
    for (category, is_dense), ids in sorted(strata.items()):
        ids = sorted(ids)
        rng.shuffle(ids)
        counts = Counter()
        for sid in ids:
            part = min(PARTS, key=lambda p: (counts[p], categories[category, p], totals[p], densities[is_dense, p]))
            chosen[sid] = part
            counts[part] += 1
            categories[category, part] += 1
            densities[is_dense, part] += 1
            totals[part] += 1
    return {part: [s.sample_id for s in samples if chosen[s.sample_id] == part] for part in PARTS}


def prepare(history, manifest, samples, *, part, seed, dense=(), dry_run=False):
    if part not in PARTS:
        raise ValueError("collection part must be part1 or part2")
    parts = assignments(samples, dense, seed)
    parent = {**manifest, "partitions": parts}
    selected = set(parts[part])
    folder = history / "parts" / part
    child = {**manifest, "training_id": digest([manifest["training_id"], part])[:24],
             "sample_ids": parts[part],
             "partition": {"name": part, "parent_manifest_sha256": digest(parent)}}
    if not dry_run:
        # Only this short manifest write is shared; collection has one lock per part.
        with file_lease(history / ".manifest.lock", label="Warm-up partition manifest", blocking=True):
            for target, value in ((history, parent), (folder, child)):
                path = target / "manifest.json"
                if path.is_file() and read_json(path) != value:
                    raise ValueError("Warm-up partition identity changed; use the same code, data, settings and seed on both machines")
                if not path.is_file():
                    atomic_json(path, value)
    summary = {"part": part, "history": str(history), "part_history": str(folder),
               "tasks": len(selected), "all_tasks": len(samples),
               "categories": dict(Counter(s.evaluation_context["category"] for s in samples if s.sample_id in selected)),
               "dense_tasks": len(selected & set(dense))}
    return folder, [s for s in samples if s.sample_id in selected], child, summary


def finish(folder, manifest, rows):
    ordered = sorted(rows, key=lambda r: (r["order_index"], r.get("trial_rank", 0)))
    index = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in ordered)
    atomic_text(folder / "sample_results.jsonl", index)
    status = {"collected": True, "manifest_sha256": digest(manifest), "sample_ids": manifest["sample_ids"],
              "sample_results_sha256": digest(index.encode()),
              "trials": len(rows),
              "valid_scores": sum(r.get("status") == "completed" and bool(r.get("judge_valid")) for r in rows),
              "failed_preparations": len(set(manifest["sample_ids"]) - {r["sample_id"] for r in rows}),
              "failed_trials": sum(r.get("status") != "completed" for r in rows),
              "unscored_trials": sum(r.get("status") == "completed" and not r.get("judge_valid") for r in rows)}
    atomic_json(folder / "collection.json", status)
    return status
