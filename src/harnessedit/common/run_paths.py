"""Paths used by the Bash entrypoints, independent of the caller's directory."""
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo
import os

from harnessedit.common.generators import generator_names
from harnessedit.common.paths import atomic_json, digest, project_path, read_json


def argument_path(value, default):
    return Path(value).expanduser().resolve() if value else project_path(default)


def run_name():
    return datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%Y%m%d_%H%M%S_%f") + f"_{os.getpid()}"


def default_cases():
    for folder in ("../EditRouter/cases", "examples/cases"):
        path = project_path(folder)
        if (path / "README.txt").is_file():
            return path
    raise FileNotFoundError("Case inputs not found; supply --cases-dir")


def publish_pointer(path, target, **metadata):
    target = Path(target).resolve()
    asset = target / "manifest.json" if target.is_dir() else target
    atomic_json(Path(path), {"path": str(target), "sha256": digest(asset.read_bytes()), **metadata})


def read_pointer(path):
    value = read_json(Path(path))
    target = Path(value["path"]).expanduser().resolve()
    asset = target / "manifest.json" if target.is_dir() else target
    if digest(asset.read_bytes()) != value["sha256"]:
        raise ValueError("published asset changed: " + str(target))
    return target


def published_asset(generator, kind="memory"):
    """Use per-generator publication pointers, never filesystem modification order."""
    section = "warmup" if kind == "memory" else "routers"
    for name in generator_names(generator):
        pointer = project_path(f"outputs/{section}/{name}/active.json")
        if pointer.is_file():
            return read_pointer(pointer)
    if kind == "memory":
        from harnessedit.config import machine_config
        from harnessedit.memory.layout import active_pointer
        from harnessedit.memory.knowledge import active_knowledge
        root = project_path(machine_config().get("paths", {}).get("warmup_root", "../edit_benchmarks/warm_up"))
        if active_pointer(root, "knowledge_active.json", generator).is_file():
            return active_knowledge(root, generator)
    else:
        from harnessedit.config import load_mapping
        settings = load_mapping(project_path("configs/training/router.yaml"))
        root = project_path(settings["root"])
        for name in generator_names(generator):
            pointer = root / "routers" / name / "active.json"
            if pointer.is_file():
                return read_pointer(pointer)
    return None
