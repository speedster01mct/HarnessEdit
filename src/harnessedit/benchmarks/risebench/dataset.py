"""Read original RISEBench annotations without modifying or materializing inputs."""
from __future__ import annotations

import math
import io
from collections import Counter
from pathlib import Path

from PIL import Image

from harnessedit.common.samples import BenchmarkSample
from harnessedit.common.paths import benchmarks_root, digest, inside, read_json
from harnessedit.benchmarks.risebench.scoring import CATEGORIES
from harnessedit.common.sampling import order_samples, select_test_subset  # Public dataset API.
from harnessedit.schemas import validate_task_id
from harnessedit.common.sampling import full_test_split as split_dataset

__all__ = ("flag", "load_dataset", "split_dataset", "select_test_subset", "order_samples")


def flag(value) -> bool:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return False
    if type(value) is bool:
        return value
    if isinstance(value, str) and value.strip().casefold() in {"true", "false", ""}:
        return value.strip().casefold() == "true"
    raise ValueError(f"invalid RISEBench boolean flag: {value!r}")


def load_dataset(config: dict, override: str | None = None) -> tuple[list[BenchmarkSample], dict, Path]:
    values = config["benchmark"]
    root = inside(benchmarks_root(config, override), values.get("directory", "RISEBench"))
    annotations = inside(root, values.get("annotations", "datav2_total_w_subtask.json"))
    if not annotations.is_file():
        raise FileNotFoundError(f"RISEBench annotations not found: {annotations}. Expected "
                                "edit_benchmarks/RISEBench/{annotations,data/,utils.py}; "
                                "move the dataset yourself or set --benchmarks-root.")
    rows = read_json(annotations)
    if not isinstance(rows, list) or not rows:
        raise ValueError("RISEBench annotations must be a non-empty list")
    images_root = inside(root, values.get("images", "data"))
    samples, identities, seen = [], [], set()
    for row in rows:
        source_id = str(row["index"])
        sample_id = f"risebench-{source_id}"
        validate_task_id(sample_id)
        if source_id in seen:
            raise ValueError(f"duplicate RISEBench index: {source_id}")
        seen.add(source_id)
        category = row["category"]
        if category not in CATEGORIES:
            raise ValueError(f"unknown RISEBench category: {category}")
        instruction = row["instruction"]
        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError(f"{source_id}: instruction cannot be empty")
        paths, hashes = {}, {}
        for field in ("image", "reference_img"):
            value = row.get(field)
            if not value:
                continue
            path = inside(images_root, value)
            data = path.read_bytes()
            if data.startswith(b"version https://git-lfs.github.com/spec/"):
                raise ValueError(f"Git LFS pointer, not an image: {path}")
            with Image.open(io.BytesIO(data)) as image:
                image.load()
            paths[field], hashes[field] = path, digest(data)
        if "image" not in paths:
            raise ValueError(f"{source_id}: missing input image")
        context = {key: row.get(key) for key in ("category", "subtask", "reference", "reference_txt")}
        context.update({key: flag(row.get(key)) for key in (
            "reasoning_img", "consistency_free", "reasoning_wo_ins")})
        if category == "logical_reasoning":
            if bool(context.get("reference_txt")) == bool(paths.get("reference_img")):
                raise ValueError(f"{source_id}: expected exactly one logical reference")
            if context["consistency_free"]:
                raise ValueError("logical consistency_free is not supported by the official protocol")
        elif not isinstance(context.get("reference"), str) or not context["reference"].strip():
            raise ValueError(f"{source_id}: missing reference text")
        context["reference_image"] = paths.get("reference_img")
        identity = {"index": source_id, "instruction": instruction,
                    "annotation": row, "images": hashes}
        provenance = {"image": row["image"], "image_sha256": hashes["image"],
                      "sample_digest": digest(identity)}
        samples.append(BenchmarkSample(sample_id, source_id, instruction,
                                       (paths["image"],), context, provenance))
        identities.append(identity)
    identity = {"benchmark": "risebench", "annotations_sha256": digest(annotations.read_bytes()),
                "dataset_sha256": digest(identities), "count": len(samples),
                "categories": dict(Counter(s.evaluation_context["category"] for s in samples))}
    return samples, identity, root
