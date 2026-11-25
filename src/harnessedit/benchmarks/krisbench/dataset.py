"""Read upstream annotations and keep the native test pool intact."""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from harnessedit.backends.image_payloads import image_metadata
from harnessedit.common.samples import BenchmarkSample
from harnessedit.benchmarks.krisbench.scoring import TASKS

from harnessedit.common.paths import benchmarks_root, digest, inside, read_json
from harnessedit.common.sampling import order_samples, select_test_subset as _select
from harnessedit.schemas import validate_task_id
from harnessedit.common.sampling import full_test_split as split_dataset

__all__ = ("load_dataset", "split_dataset", "select_test_subset", "order_samples")


def load_dataset(config: dict, override: str | None = None):
    values = config["benchmark"]
    root = inside(benchmarks_root(config, override), values.get("directory", "KRISBench"))
    data_root = inside(root, values.get("data_directory", "KRIS_Bench"))
    discovered = {p.parent.name for p in data_root.glob("*/annotation.json")}
    if discovered != set(TASKS):
        raise ValueError(f"KRISBench needs all 20 task directories under {data_root}; "
                         f"missing={sorted(set(TASKS) - discovered)}, unknown={sorted(discovered - set(TASKS))}. "
                         "Set benchmarks_root / benchmark.directory to the existing download; no data is moved.")
    samples, identities, annotations, image_cache = [], [], {}, {}

    def image_hash(path):
        if path not in image_cache:
            data = path.read_bytes()
            image_metadata(data)
            image_cache[path] = digest(data)
        return image_cache[path]

    for task, category in TASKS.items():
        task_root = inside(data_root, task)
        path = task_root / "annotation.json"
        rows = read_json(path)
        if not isinstance(rows, dict) or not rows:
            raise ValueError(f"{task}: annotation.json must be a nonempty object")
        annotations[task] = digest(path.read_bytes())
        for local_id, row in sorted(rows.items()):
            source_id = f"{task}/{local_id}"
            sample_id = f"krisbench-{task}-{local_id}"
            validate_task_id(sample_id)
            instruction = row.get("ins_en")
            explanation = row.get("explain_en") or ""
            if not isinstance(instruction, str) or not instruction.strip() or not isinstance(explanation, str):
                raise ValueError(f"{source_id}: invalid instruction or explanation")
            names = row.get("ori_img")
            names = [names] if isinstance(names, str) else names
            if (not isinstance(names, list) or not names
                    or any(not isinstance(name, str) or not name for name in names)):
                raise ValueError(f"{source_id}: invalid ori_img")
            if task == "multi-element_composition":
                if not 2 <= len(names) <= 5:
                    raise ValueError(f"{source_id}: composition needs 2–5 source images")
            elif len(names) != (3 if task == "temporal_prediction" else 1):
                raise ValueError(f"{source_id}: unexpected number of source images")
            context = {"benchmark": "krisbench", "category": category, "source_task": task,
                       "explanation": explanation, "original_instruction": instruction}
            if task == "temporal_prediction":
                matches = [re.fullmatch(r"(\d+)-(\d+)\.[^.]+", Path(name).name) for name in names]
                if any(match is None for match in matches):
                    raise ValueError(f"{source_id}: invalid temporal frame filenames")
                frames = [int(match[2]) for match in matches]
                missing = {1, 2, 3, 4} - set(frames)
                if (len({match[1] for match in matches}) != 1 or len(set(frames)) != 3
                        or len(missing) != 1 or not set(frames) <= {1, 2, 3, 4}):
                    raise ValueError(f"{source_id}: temporal frames must identify one missing frame in 1–4")
                ordered = sorted(zip(frames, names))
                frames, names = [item[0] for item in ordered], [item[1] for item in ordered]
                context.update(frame_numbers=frames, predicted_frame=next(iter(missing)))
                bindings = "; ".join(f"img_{index} is Frame {frame}" for index, frame in enumerate(frames))
                instruction += f"\nInput image order: {bindings}. These are context frames; generate only the requested frame."
            paths = tuple(inside(task_root, name) for name in names)
            hashes = [image_hash(p) for p in paths]
            gt_name = row.get("gt_img")
            gt = inside(task_root, gt_name) if gt_name else None
            if task == "viewpoint_change" and gt is None:
                raise ValueError(f"{source_id}: viewpoint evaluation requires a GT image")
            gt_hash = image_hash(gt) if gt is not None else None
            context["ground_truth"] = gt
            identity = {"source_id": source_id, "annotation": row, "instruction": instruction,
                        "category": category, "images": hashes, "gt": gt_hash}
            provenance = {"image_sha256": hashes[0], "image_sha256s": hashes,
                          "sample_digest": digest(identity)}
            samples.append(BenchmarkSample(sample_id, source_id, instruction, paths, context, provenance))
            identities.append(identity)
    identity = {"benchmark": "krisbench", "annotations_sha256": digest(annotations),
                "dataset_sha256": digest(identities), "count": len(samples),
                "categories": dict(Counter(s.evaluation_context["category"] for s in samples))}
    return samples, identity, root




def select_test_subset(samples, config):
    return _select(samples, config, stratify_tasks=True)
