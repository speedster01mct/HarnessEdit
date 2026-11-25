#!/usr/bin/env python3
"""Prepare original GEdit English tasks from local Arrow; downloads are explicit."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harnessedit.config import load_mapping
from harnessedit.benchmarks.geditbench.dataset import inspect_dataset
from harnessedit.benchmarks.geditbench.prompts import load_prompts
from harnessedit.common.paths import (
    atomic_json,
    atomic_text,
    benchmarks_root,
    digest,
    inside,
    project_path,
    read_json,
)

REPO = "stepfun-ai/GEdit-Bench"
CODE_REPO = "stepfun-ai/Step1X-Edit"
RUBRIC = "GEdit-Bench/viescore/vie_prompts.py"


def retry_resource(label, operation):
    for attempt in range(1, 4):
        try:
            return operation()
        except Exception as error:
            print(f"[prepare] {label} attempt={attempt}/3 error={type(error).__name__}: {error}", flush=True)
            if attempt == 3:
                raise RuntimeError(f"{label} failed after three attempts") from error


def download_snapshot():
    from huggingface_hub import HfApi, hf_hub_download

    revision = retry_resource("HF revision", lambda: HfApi().dataset_info(REPO).sha)
    names = ["state.json", "dataset_info.json", *[f"data-{index:05d}-of-00009.arrow" for index in range(9)]]
    files = {}
    for name in names:
        path = retry_resource(name, lambda name=name: hf_hub_download(
            REPO, name, repo_type="dataset", revision=revision))
        files[name] = Path(path)
    return files, {"dataset": REPO, "revision": revision, "asset": "official Arrow snapshot"}


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "EditRouter-GEdit-data-preparation"})
    with urllib.request.urlopen(request, timeout=45) as response:
        return response.read()


def download_rubric(destination):
    url = f"https://github.com/{CODE_REPO}/blob/main/{RUBRIC}"
    def resolve_revision():
        page = fetch(url).decode("utf-8")
        revision = re.search(r'"currentOid":"([a-f0-9]{40})"', page)
        if revision is None:
            raise ValueError("Official GitHub file page lacks its commit identity; use --rubrics-source")
        return revision[1]
    revision = retry_resource("official rubric revision", resolve_revision)
    url = f"https://raw.githubusercontent.com/{CODE_REPO}/{revision}/{RUBRIC}"
    blob = retry_resource("official VIEScore rubric", lambda: fetch(url))
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(blob)
    load_prompts(destination)
    return {"repository": CODE_REPO, "revision": revision, "file": RUBRIC}


def find_rubric(source):
    source = Path(source)
    candidates = (source,) if source.is_file() else (
        source / "vie_prompts.py", source / "viescore/vie_prompts.py", source / RUBRIC,
        source / "evaluation/vie_prompts.py")
    for candidate in candidates:
        if candidate.is_file():
            load_prompts(candidate)
            return candidate
    raise FileNotFoundError(f"Official vie_prompts.py not found under {source}")


def file_hash(path):
    result = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def source_file(source, name):
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"expected a contained relative path: {name}")
    if isinstance(source, dict):
        return source[name]
    path = source / relative
    roots = [source]
    if source.parent.name == "snapshots":
        roots.append(source.parent.parent / "blobs")
    if not any(path.resolve().is_relative_to(root) for root in roots):
        raise ValueError(f"path escapes configured root: {name}")
    # Keep snapshot names for provenance; HF files can resolve into its sibling blobs directory.
    return path


def export_arrow(source, target):
    import pyarrow as pa

    if not isinstance(source, dict):
        source = Path(source).resolve()
    state_path = source_file(source, "state.json")
    info_path = source_file(source, "dataset_info.json")
    state = read_json(state_path)
    read_json(info_path)
    names = [item["filename"] for item in state["_data_files"]]
    if not names or len(set(names)) != len(names):
        raise ValueError("GEdit Arrow state must name distinct shards")
    files = {"state.json": state_path, "dataset_info.json": info_path,
             **{name: source_file(source, name) for name in names}}
    fields = ("key", "task_type", "instruction", "instruction_language", "Intersection_exist", "input_image_raw")
    rows, assets = [], {}
    for name in names:
        shard = files[name]
        print(f"[prepare] reading {name}", flush=True)
        with pa.memory_map(str(shard), "r") as handle:
            for batch in pa.ipc.open_stream(handle):
                for start in range(0, batch.num_rows, 16):
                    for item in batch.slice(start, 16).select(fields).to_pylist():
                        if item["instruction_language"] != "en":
                            continue
                        raw = item.pop("input_image_raw")
                        blob = raw["bytes"] if raw.get("bytes") is not None else source_file(source, raw["path"]).read_bytes()
                        sha = digest(blob)
                        if sha not in assets:
                            with Image.open(io.BytesIO(blob)) as image:
                                suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}.get(image.format, ".img")
                            relative = f"images/{sha}{suffix}"
                            path = inside(target, relative)
                            path.parent.mkdir(parents=True, exist_ok=True)
                            path.write_bytes(blob)
                            assets[sha] = relative
                        rows.append({**item, "image": assets[sha], "image_sha256": sha})
    rows.sort(key=lambda row: (row["task_type"], row["key"]))
    atomic_text(target / "data/samples.jsonl", "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return {name: file_hash(path) for name, path in files.items()}


def prepare(target, *, source=None, rubrics_source=None, download=False):
    target = Path(target).resolve()
    manifest = target / "source_manifest.json"
    if manifest.is_file():
        _, identity, files = inspect_dataset(target)
        frozen = read_json(manifest)
        if frozen["files"] != files or frozen["dataset_sha256"] != identity["dataset_sha256"]:
            raise ValueError("Frozen GEdit files changed; refusing to replace source_manifest.json")
        return frozen
    origin = {"dataset": REPO, "revision": None, "asset": "local Arrow snapshot"}
    if source is not None:
        if not isinstance(source, dict):
            source = Path(source).resolve()
            if not source.is_dir():
                raise FileNotFoundError(source)
    elif (target / "data/samples.jsonl").is_file():
        source = None  # Freeze or finish an already materialized local release.
        origin["asset"] = "local materialized English release"
    elif download:
        source, origin = download_snapshot()
    else:
        raise ValueError("GEdit data missing; provide --source or explicitly --download")
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix=".gedit-prepare-") as temporary:
        staging = Path(temporary)
        rubric_target = staging / "evaluation/vie_prompts.py"
        local_rubric = rubrics_source or (target if (target / "evaluation/vie_prompts.py").is_file() else None)
        if local_rubric is not None:
            rubric_target.parent.mkdir(parents=True)
            rubric_target.write_bytes(find_rubric(local_rubric).read_bytes())
            rubric_origin = {"repository": CODE_REPO, "revision": None, "file": RUBRIC}
        elif download:
            rubric_origin = download_rubric(rubric_target)
        else:
            raise ValueError("Official rubric missing; provide --rubrics-source or explicitly --download")
        if source is not None:
            source_files = export_arrow(source, staging)
            prepared = staging
        else:
            source_files, prepared = {}, target
            destination = target / "evaluation/vie_prompts.py"
            if destination.exists() and destination.read_bytes() != rubric_target.read_bytes():
                raise ValueError(f"Existing GEdit rubric differs: {destination}")
            if not destination.exists():
                destination.parent.mkdir(parents=True, exist_ok=True)
                os.replace(rubric_target, destination)
        _, identity, files = inspect_dataset(prepared)
        for name, sha in files.items():
            path = inside(target, name)
            if path.exists() and digest(path.read_bytes()) != sha:
                raise ValueError(f"Existing GEdit file differs: {path}")
        if prepared == staging:
            for name in files:
                path = inside(target, name)
                if not path.exists():
                    path.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(inside(staging, name), path)
        frozen = {**identity, "source": {**origin, "files": source_files},
                  "rubric_source": rubric_origin, "files": files, "scope": "english_full_pool"}
        atomic_json(manifest, frozen)
    return frozen


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", help="Local save_to_disk Arrow snapshot; the old MiniBench cache is detected by default")
    parser.add_argument("--rubrics-source", help="Local official rubric file, VIEScore directory or Step1X-Edit checkout")
    parser.add_argument("--download", action="store_true", help="Explicitly fetch only missing data or the small official rubric")
    parser.add_argument("--benchmarks-root")
    args = parser.parse_args()
    config = load_mapping(ROOT / "configs/benchmarks/geditbench.yaml")
    target = inside(benchmarks_root(config, args.benchmarks_root), config["benchmark"]["directory"])
    frozen = prepare(target, source=project_path(args.source) if args.source else None,
                     rubrics_source=project_path(args.rubrics_source) if args.rubrics_source else None,
                     download=args.download)
    print(json.dumps({"dataset": str(target), "samples": frozen["count"], "categories": frozen["categories"],
                      "source_revision": frozen["source"]["revision"],
                      "rubric_revision": frozen["rubric_source"]["revision"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
