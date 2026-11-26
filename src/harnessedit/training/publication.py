from pathlib import Path
from harnessedit.common.paths import digest, project_path, read_json
from harnessedit.common.sampling import sample_hashes
from harnessedit.memory.knowledge import active_knowledge, load_snapshot
from harnessedit.memory.layout import package_root, active_pointer
from harnessedit.common.generators import generator_id


class SnapshotUnavailable(FileNotFoundError):
    """No source model Train snapshot has been published yet."""


def resolve_snapshot(*, warmup_root, source_generator, path=None, saved=None):
    source_generator = generator_id(source_generator)
    if saved:
        source = project_path(saved["path"])
        if digest(source.read_bytes()) != saved["sha256"]:
            raise ValueError("the experiment's pinned Train snapshot changed")
        if path and project_path(path) != source:
            raise ValueError("snapshot changed; choose a new study directory")
    else:
        from harnessedit.common.paths import warmup_root as shared_root
        root = shared_root() if str(warmup_root) == "../edit_benchmarks/warm_up" else project_path(warmup_root)
        if not path and not active_pointer(root, "knowledge_active.json", source_generator).is_file():
            raise SnapshotUnavailable(f"No published Train memory for {source_generator}; run scripts/run_warmup.sh --stage distill first")
        source = project_path(path) if path else active_knowledge(root, source_generator)
    origin = read_json(source.parent / "manifest.json").get("source_generator", {})
    if generator_id(origin.get("id")) != source_generator:
        raise ValueError(f"snapshot must originate from {source_generator}")
    return source


def load_training_snapshot(source, samples, *, require_principles=False):
    from harnessedit.training.dataset import load_dataset
    source = Path(source).resolve()
    snapshot = load_snapshot(source)
    metadata = read_json(source.parent / "manifest.json")
    for name, field in (("knowledge.json", "knowledge_sha256"), ("trajectories.jsonl", "trajectories_sha256")):
        if digest((source.parent / name).read_bytes()) != metadata[field]:
            raise ValueError("published Train experience changed")
    if not metadata.get("usable"):
        raise ValueError("Train experience is not published as usable")
    if require_principles and metadata.get("principles_ready") is False:
        raise ValueError("This snapshot is Case-only; complete distillation before using dual memory")
    records = snapshot.records
    splits, identity = load_dataset(package_root(source))
    if identity != metadata["dataset"]:
        raise ValueError("Train experience belongs to another frozen dataset")
    ids = {s.sample_id for group in splits.values() for s in group}
    hashes = {v for group in splits.values() for s in group for v in s.provenance["image_sha256s"]}
    if any(s.sample_id in ids or sample_hashes(s) & hashes for s in samples):
        raise ValueError("Train/Dev package overlaps benchmark tasks or input images")
    return records, {"source": "distilled", "snapshot_sha256": digest(source.read_bytes()),
        "snapshot_id": snapshot.identity, "knowledge_id": snapshot.knowledge["identity"],
        "source_generator": {**metadata["source_generator"], "id": generator_id(metadata["source_generator"]["id"])},
        "source_contexts": sorted({r["evaluation_context_id"] for r in records if r["valid"]}),
        "feedback_protocol": "native_benchmark"}
