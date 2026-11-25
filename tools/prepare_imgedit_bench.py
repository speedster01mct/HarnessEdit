#!/usr/bin/env python3
"""Freeze existing ImgEdit Basic assets; download only when explicitly requested."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harnessedit.config import load_mapping
from harnessedit.benchmarks.imgedit.dataset import inspect_dataset
from harnessedit.common.paths import (
    atomic_json,
    benchmarks_root,
    digest,
    inside,
    project_path,
    read_json,
)


def copy_file(source, destination):
    if destination.exists():
        if digest(source.read_bytes()) != digest(destination.read_bytes()):
            raise ValueError(f"Existing ImgEdit file differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False, prefix=".imgedit-") as handle:
        temporary = Path(handle.name)
        try:
            with source.open("rb") as original:
                shutil.copyfileobj(original, handle)
            handle.flush()
            os.fsync(handle.fileno())
            os.replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)


def extract_basic(archive, target):
    with tarfile.open(archive) as package:
        for member in package:
            path = PurePosixPath(member.name)
            if path.is_absolute() or ".." in path.parts:
                raise ValueError(f"Unsafe ImgEdit archive member: {member.name}")
            if path.parts[:2] != ("Benchmark", "singleturn") or member.isdir():
                continue
            if not member.isfile():
                raise ValueError(f"ImgEdit Basic archive entry is not a regular file: {member.name}")
            destination = inside(target, str(path))
            destination.parent.mkdir(parents=True, exist_ok=True)
            with package.extractfile(member) as original, destination.open("wb") as output:
                shutil.copyfileobj(original, output)


def download_basic(target):
    from huggingface_hub import HfApi, hf_hub_download

    for attempt in range(3):
        try:
            revision = HfApi().dataset_info("sysuyy/ImgEdit").sha
            archive = hf_hub_download("sysuyy/ImgEdit", "Benchmark.tar", repo_type="dataset", revision=revision)
            break
        except Exception:
            if attempt == 2:
                raise RuntimeError("ImgEdit Benchmark.tar download failed after three attempts") from None
    extract_basic(archive, target)
    return {"dataset": "sysuyy/ImgEdit", "revision": revision, "asset": "Benchmark.tar"}


def prepare(target, *, source=None, download=False):
    target = Path(target).resolve()
    manifest_path = target / "source_manifest.json"
    if manifest_path.is_file():
        _, identity, files = inspect_dataset(target)
        frozen = read_json(manifest_path)
        if files != frozen["files"] or identity["dataset_sha256"] != frozen["dataset_sha256"]:
            raise ValueError("Frozen ImgEdit files changed; refusing to replace source_manifest.json")
        return frozen
    origin = {"dataset": "sysuyy/ImgEdit", "revision": None, "asset": "local Basic release"}
    with tempfile.TemporaryDirectory(prefix="imgedit-prepare-") as temporary:
        if source is not None:
            source = Path(source).resolve()
        elif (target / "Benchmark/singleturn/singleturn.json").is_file():
            source = target
            try:
                inspect_dataset(source)
            except FileNotFoundError:
                if not download:
                    raise
                source = Path(temporary)
                origin = download_basic(source)
        elif download:
            source = Path(temporary)
            origin = download_basic(source)
        else:
            raise ValueError("Basic data missing. Use --source ../ImgEdit, or explicitly --download")
        _, identity, files = inspect_dataset(source)
        # Check every destination before copying anything into an existing directory.
        for name, sha in files.items():
            path = inside(target, name)
            if path.exists() and digest(path.read_bytes()) != sha:
                raise ValueError(f"Existing ImgEdit file differs: {path}")
        for name in files:
            copy_file(inside(source, name), inside(target, name))
    frozen = {**identity, "source": origin, "files": files,
              "scope": "basic", "upstream_paper_count": 734,
              "count_policy": "all_published_annotation_keys_without_trimming"}
    atomic_json(manifest_path, frozen)
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--source", help="Existing ImgEdit directory containing Benchmark/singleturn")
    inputs.add_argument("--download", action="store_true", help="Download only Benchmark.tar from Hugging Face")
    parser.add_argument("--benchmarks-root", help="Override the configured benchmark collection")
    args = parser.parse_args()
    config = load_mapping(ROOT / "configs/benchmarks/imgedit.yaml")
    target = inside(benchmarks_root(config, args.benchmarks_root), config["benchmark"]["directory"])
    frozen = prepare(target, source=project_path(args.source) if args.source else None, download=args.download)
    print(json.dumps({"dataset": str(target), "samples": frozen["count"], "categories": frozen["categories"],
                      "revision": frozen["source"]["revision"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
