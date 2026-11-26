"""Deterministic paths and atomic local experiment records."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import sys
from pathlib import Path
from typing import Any


def project_root() -> Path:
    explicit = os.environ.get("HARNESS_EDIT_ROOT")
    if explicit:
        return Path(explicit).expanduser().resolve()
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "pyproject.toml").is_file() and (candidate / "src/harnessedit").is_dir():
            return candidate
    return Path.cwd().resolve()


def project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    root = project_root()
    resolved = (path if path.is_absolute() else root / path).resolve()
    if resolved.exists():
        return resolved
    relative = path
    if path.is_absolute():
        try:
            relative = path.relative_to(root)
        except ValueError:
            return resolved
    if relative.parts[:2] == ("src", "harnessedit"):
        return Path(__file__).resolve().parents[1].joinpath(*relative.parts[2:])
    if relative.parts and relative.parts[0] == "configs":
        bundled = Path(sys.prefix) / "share/harnessedit" / relative
        if bundled.exists():
            return bundled.resolve()
    return resolved


def benchmarks_root(config: dict, override: str | None = None) -> Path:
    return project_path(override or os.environ.get("EDITROUTER_BENCHMARKS_ROOT")
                        or config.get("benchmarks_root") or "../edit_benchmarks")


def models_root() -> Path:
    from harnessedit.config import machine_config
    return project_path(machine_config().get("paths", {}).get("models_root", "../models"))


def warmup_root(settings: dict | None = None) -> Path:
    """One default package for data, histories, memories and router assets."""
    from harnessedit.config import machine_config
    return project_path(machine_config().get("paths", {}).get("warmup_root")
                        or (settings or {}).get("dataset_root")
                        or (settings or {}).get("root") or "../edit_benchmarks/warm_up")


def inside(root: Path, value: str | Path) -> Path:
    path = Path(value)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"expected a contained relative path: {value}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"path escapes configured root: {value}")
    return resolved


def output_path(value: str | Path) -> Path:
    path = project_path(value)
    if path == project_root() or path == Path(path.anchor):
        raise ValueError("choose a dedicated experiment output directory")
    return path




def digest(value: Any) -> str:
    data = value if isinstance(value, bytes) else json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False
    ).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    atomic_text(path, json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".record-", delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
