"""Decoded-image identities and Train/Dev overlap checks for native benchmarks."""
import json

from PIL import Image, ImageOps

from harnessedit.common.paths import digest, inside


def pixel_hash(path):
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB")
        return digest(str(image.size).encode() + image.tobytes())


def validate_training_overlap(samples, root, *, label, source_names=()):
    from harnessedit.memory.layout import dataset_source
    root = dataset_source(root)
    pixels = {value for sample in samples for value in sample.provenance["pixel_sha256s"]}
    hashes = {value for sample in samples for value in sample.provenance["image_sha256s"]}
    source_ids = {sample.source_id for sample in samples}
    seen = set()
    for split in ("train", "dev"):
        for line in (root / f"data/{split}.jsonl").read_text().splitlines():
            row = json.loads(line)
            source = row.get("source", {})
            if source.get("dataset") in source_names and source.get("sample_id") in source_ids:
                raise ValueError(f"{label} task overlaps Warm-up {split}: {row['sample_id']}")
            names = [*row["images"]]
            if row.get("reference_target"):
                names.append(row["reference_target"])
            for name in names:
                path = inside(root, name)
                if path not in seen:
                    if digest(path.read_bytes()) in hashes or pixel_hash(path) in pixels:
                        raise ValueError(f"{label} input overlaps Warm-up {split}: {row['sample_id']}")
                    seen.add(path)
