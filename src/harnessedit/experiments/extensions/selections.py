"""Use each benchmark's native YAML subset without additional study sampling."""

from harnessedit.config import load_mapping
from harnessedit.benchmarks.adapters import adapter
from harnessedit.common.paths import project_path, digest
from harnessedit.common.sampling import sample_hashes


def load_pool(benchmark, selection=None, *, cache=None):
    selection = selection or {}
    if set(selection) - {'benchmarks_root'}:
        raise ValueError('Configure fraction/count/seed in configs/benchmarks/<benchmark>.yaml, not study selection')
    settings = load_mapping(project_path(f"configs/benchmarks/{benchmark}.yaml"))
    settings["experiment"].update(prior_profile="auto", routing_cost_scale=1.0)
    dataset, *_ = adapter(benchmark)
    samples, identity, data_root = dataset.load_dataset(settings, selection.get("benchmarks_root"))
    if cache is not None:
        cache[benchmark] = (tuple(samples), identity, data_root)
    _, samples, _ = dataset.split_dataset(samples, identity, settings)
    samples, _ = dataset.select_test_subset(samples, settings)
    if not samples:
        raise ValueError(f"empty study pool: {benchmark}")
    return samples, settings, identity


def describe(samples):
    return [{"sample_id": s.sample_id, "instruction_sha256": digest(s.instruction),
             "hashes": sorted(sample_hashes(s)), "category": s.evaluation_context["category"]}
            for s in samples]
