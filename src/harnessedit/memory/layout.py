"""One dataset package, independent generator histories and published memories."""
from pathlib import Path

LEGACY_GENERATOR = "qwen_image_edit_local"


def model_folder(root, section, generator=None):
    return Path(root) / section / generator if generator else Path(root) / section


def active_pointer(root, name, generator=None):
    path = model_folder(root, "memory", generator) / name
    if generator == LEGACY_GENERATOR and not path.exists():
        legacy = Path(root) / "memory" / name
        if legacy.exists():
            return legacy
    return path


def package_root(path):
    for parent in Path(path).resolve().parents:
        if (parent / "data/manifest.json").is_file():
            return parent
    raise ValueError("training artifact must belong to a warm_up dataset package")
