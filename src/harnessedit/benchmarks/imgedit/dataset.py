"""Read the frozen Basic release, preserving official instructions and keys."""
from collections import Counter
from functools import partial

from harnessedit.common.samples import BenchmarkSample
from harnessedit.common.images import pixel_hash, validate_training_overlap as _validate_overlap
from harnessedit.benchmarks.imgedit.prompts import load_prompts
from harnessedit.benchmarks.imgedit.scoring import CATEGORIES
from harnessedit.common.paths import benchmarks_root, digest, inside, read_json
from harnessedit.common.sampling import (
    full_test_split as split_dataset,
    order_samples as order_samples,
    select_test_subset as select_test_subset,
)
from harnessedit.schemas import validate_task_id

DEFAULTS = {"annotations": "Benchmark/singleturn/singleturn.json", "images": "Benchmark/singleturn",
            "prompts": "Benchmark/singleturn/judge_prompt.json"}


validate_training_overlap = partial(_validate_overlap, label="ImgEdit")


def inspect_dataset(root, values=None):
    values = {**DEFAULTS, **(values or {})}
    annotation = inside(root, values["annotations"])
    prompt = inside(root, values["prompts"])
    load_prompts(prompt)
    rows = read_json(annotation)
    if not isinstance(rows, dict) or not rows:
        raise ValueError("ImgEdit Basic annotations must be a nonempty JSON object")
    images = inside(root, values["images"])
    samples, identities, cache = [], [], {}
    files = {str(path.relative_to(root)): digest(path.read_bytes()) for path in (annotation, prompt)}
    for key, row in sorted(rows.items()):
        sample_id = f"imgedit-basic-{key}"
        validate_task_id(sample_id)
        category, instruction = row["edit_type"], row["prompt"]
        if category not in CATEGORIES or not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"{sample_id}: invalid edit_type or instruction")
        path = inside(images, row["id"])
        if path not in cache:
            cache[path] = (digest(path.read_bytes()), pixel_hash(path))
            files[str(path.relative_to(root))] = cache[path][0]
        sha, pixels = cache[path]
        identity = {"key": key, "annotation": row, "image_sha256": sha}
        provenance = {"image_sha256": sha, "image_sha256s": [sha], "pixel_sha256s": [pixels],
                      "sample_digest": digest(identity)}
        samples.append(BenchmarkSample(sample_id, key, instruction, (path,),
                        {"benchmark": "imgedit", "category": category, "original_key": key}, provenance))
        identities.append(identity)
    counts = dict(Counter(s.evaluation_context["category"] for s in samples))
    if set(counts) != set(CATEGORIES):
        raise ValueError("ImgEdit Basic pool must contain all nine edit categories")
    identity = {"benchmark": "imgedit", "dataset_sha256": digest(identities), "count": len(samples),
                "categories": counts, "annotations_sha256": files[str(annotation.relative_to(root))],
                "prompts_sha256": files[str(prompt.relative_to(root))]}
    return samples, identity, files


def load_dataset(config, override=None):
    values = config["benchmark"]
    root = inside(benchmarks_root(config, override), values.get("directory", "ImgEdit"))
    samples, identity, files = inspect_dataset(root, values)
    manifest_path = root / "source_manifest.json"
    if not manifest_path.is_file():
        raise ValueError("Freeze ImgEdit Basic first: python tools/prepare_imgedit_bench.py")
    frozen = read_json(manifest_path)
    if frozen["files"] != files or frozen["dataset_sha256"] != identity["dataset_sha256"]:
        raise ValueError("ImgEdit Basic differs from source_manifest.json; inspect the changed data")
    return samples, identity, root

__all__ = ["load_dataset", "split_dataset", "select_test_subset", "order_samples", "inspect_dataset"]
