import json
from pathlib import Path
from harnessedit.common.paths import digest, read_json
from harnessedit.common.sampling import sample_hashes
from harnessedit.memory.knowledge import load_snapshot
from harnessedit.common.generators import generator_id


def serialize_records(records):
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in records)


def export_deployment_snapshot(source, source_root, destination, *, generator, metadata):
    """Flatten an immutable Online parent chain into a self-contained stage artifact."""
    from harnessedit.memory.knowledge import write_snapshot
    from harnessedit.common.paths import atomic_json, atomic_text
    destination = Path(destination)
    snapshot = load_snapshot(source, source_root)
    binding = {"memory_role": "deployment", "schema_version": 1, "generator": generator,
               "parent_identity": snapshot.identity, "metadata": metadata}
    manifest_path = destination / "manifest.json"
    if manifest_path.is_file():
        saved = read_json(manifest_path)
        if any(saved.get(key) != value for key, value in binding.items()):
            raise ValueError("deployment stage changed")
        load_deployment_snapshot(destination, generator=generator)
        return destination / "snapshot.json"
    atomic_text(destination / "trajectories.jsonl", serialize_records(snapshot.records))
    atomic_json(destination / "knowledge.json", snapshot.knowledge)
    write_snapshot(destination / "snapshot.json", trajectories=destination / "trajectories.jsonl",
                   knowledge=destination / "knowledge.json")
    assets = {name: digest((destination / name).read_bytes()) for name in
              ("snapshot.json", "trajectories.jsonl", "knowledge.json")}
    atomic_json(manifest_path, {**binding, "assets": assets,
        "snapshot_sha256": assets["snapshot.json"], "observations": len(snapshot.records),
        "principles": len(snapshot.knowledge["rules"])})
    return destination / "snapshot.json"


def load_deployment_snapshot(folder, *, generator, forbidden_samples=()):
    """Validate deployment assets without weakening the published Train contract."""
    folder = Path(folder)
    manifest = read_json(folder / "manifest.json")
    if (manifest.get("memory_role") != "deployment" or manifest.get("schema_version") != 1
            or generator_id(manifest.get("generator")) != generator_id(generator)):
        raise ValueError("deployment role or generator mismatch")
    required = {"snapshot.json", "knowledge.json", "trajectories.jsonl"}
    if set(manifest.get("assets", {})) != required:
        raise ValueError("incomplete deployment assets")
    for name, expected in manifest["assets"].items():
        if digest((folder / name).read_bytes()) != expected:
            raise ValueError("deployment asset changed: " + name)
    snapshot = load_snapshot(folder / "snapshot.json")
    hashes = {h for s in forbidden_samples for h in sample_hashes(s)}
    ids = {s.sample_id for s in forbidden_samples}
    if any(r["task_id"] in ids or set(r["input_hashes"]) & hashes for r in snapshot.records):
        raise ValueError("deployment memory overlaps audit inputs")
    return snapshot.records, {"source": "deployment", "snapshot_id": snapshot.identity,
        "snapshot_sha256": manifest["snapshot_sha256"], "knowledge_id": snapshot.knowledge["identity"],
        "source_generator": {"id": generator}, "feedback_protocol": "native_benchmark"}
