"""One dataset package, independent generator histories and published memories."""
from pathlib import Path
from harnessedit.common.generators import generator_id, generator_names

LEGACY_GENERATOR = "qwen_image2.1"


def model_folder(root, section, generator=None):
    return Path(root) / section / generator if generator else Path(root) / section


def active_pointer(root, name, generator=None):
    generator = generator_id(generator)
    path = model_folder(root, "memory", generator) / name
    for candidate in generator_names(generator):
        other = model_folder(root, "memory", candidate) / name
        if other.is_file():
            return other
    if generator == LEGACY_GENERATOR and not path.exists():
        legacy = Path(root) / "memory" / name
        if legacy.exists():
            return legacy
    return path


def package_root(path):
    for parent in Path(path).resolve().parents:
        if (parent / "data/manifest.json").is_file() or (parent / "dataset_source.json").is_file():
            return parent
    raise ValueError("training artifact must belong to a warm_up dataset package")


def dataset_source(root):
    """A writable training workspace can reference a frozen external dataset."""
    from harnessedit.common.paths import read_json, digest
    root = Path(root).resolve()
    visited = set()
    while (root / "dataset_source.json").is_file():
        if root in visited:
            raise ValueError("cyclic training dataset source")
        visited.add(root)
        ref = read_json(root / "dataset_source.json")
        root = Path(ref["path"]).resolve()
        if digest((root / "data/manifest.json").read_bytes()) != ref["manifest_sha256"]:
            raise ValueError("frozen training dataset source changed")
    return root
