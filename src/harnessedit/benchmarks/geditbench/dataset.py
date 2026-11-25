"""Frozen original English tasks; category and Judge metadata never enter the request."""
import json
from collections import Counter
from functools import partial

from harnessedit.common.samples import BenchmarkSample
from harnessedit.benchmarks.geditbench.prompts import load_prompts
from harnessedit.benchmarks.geditbench.scoring import CATEGORIES
from harnessedit.common.images import pixel_hash, validate_training_overlap as _validate_overlap
from harnessedit.common.paths import benchmarks_root, digest, inside, read_json
from harnessedit.common.sampling import (
    full_test_split as split_dataset,
    order_samples as order_samples,
    select_test_subset as select_test_subset,
)
from harnessedit.schemas import validate_task_id

DEFAULTS = {"annotations": "data/samples.jsonl", "prompts": "evaluation/vie_prompts.py", "language": "en"}
validate_training_overlap = partial(_validate_overlap, label="GEdit-Bench",
                                    source_names=("GEdit-Bench", "geditbench", "gedit"))


def inspect_dataset(root, values=None):
    values = {**DEFAULTS, **(values or {})}
    if values["language"] != "en":
        raise ValueError("This GEdit-Bench adapter evaluates the English set only")
    annotation, prompt = (inside(root, values[key]) for key in ("annotations", "prompts"))
    load_prompts(prompt)
    rows = [json.loads(line) for line in annotation.read_text().splitlines() if line.strip()]
    samples, identities, cache, seen = [], [], {}, set()
    files = {str(path.relative_to(root)): digest(path.read_bytes()) for path in (annotation, prompt)}
    for row in sorted(rows, key=lambda item: (item["task_type"], item["key"])):
        category, key, instruction = row["task_type"], row["key"], row["instruction"]
        sample_id = f"geditbench-en-{category}-{key}"
        validate_task_id(sample_id)
        if (category not in CATEGORIES or row["instruction_language"] != "en"
                or not isinstance(instruction, str) or not instruction.strip()
                or type(row["Intersection_exist"]) is not bool or sample_id in seen):
            raise ValueError(f"{sample_id}: invalid or duplicate GEdit task")
        seen.add(sample_id)
        path = inside(root, row["image"])
        if path not in cache:
            cache[path] = (digest(path.read_bytes()), pixel_hash(path))
            files[str(path.relative_to(root))] = cache[path][0]
        sha, pixels = cache[path]
        if sha != row["image_sha256"]:
            raise ValueError(f"GEdit source image changed: {sample_id}")
        identity = {"annotation": row, "image_sha256": sha}
        provenance = {"image_sha256": sha, "image_sha256s": [sha], "pixel_sha256s": [pixels],
                      "sample_digest": digest(identity)}
        samples.append(BenchmarkSample(sample_id, key, instruction, (path,),
            {"benchmark": "geditbench", "category": category, "language": "en", "original_key": key,
             "intersection_exist": row["Intersection_exist"]}, provenance))
        identities.append(identity)
    counts = dict(Counter(s.evaluation_context["category"] for s in samples))
    if set(counts) != set(CATEGORIES):
        raise ValueError("GEdit English pool must contain all eleven edit categories")
    identity = {"benchmark": "geditbench", "language": "en", "dataset_sha256": digest(identities),
                "count": len(samples), "categories": counts,
                "annotations_sha256": files[str(annotation.relative_to(root))],
                "prompts_sha256": files[str(prompt.relative_to(root))]}
    return samples, identity, files


def load_dataset(config, override=None):
    values = config["benchmark"]
    root = inside(benchmarks_root(config, override), values.get("directory", "GEdit-Bench"))
    if not (root / "source_manifest.json").is_file():
        raise ValueError("Prepare GEdit-Bench first: python tools/prepare_gedit_bench.py")
    samples, identity, files = inspect_dataset(root, values)
    frozen = read_json(root / "source_manifest.json")
    if frozen["files"] != files or frozen["dataset_sha256"] != identity["dataset_sha256"]:
        raise ValueError("GEdit-Bench differs from source_manifest.json; inspect changed files")
    return samples, identity, root

__all__ = ["load_dataset", "split_dataset", "select_test_subset", "order_samples", "inspect_dataset"]
