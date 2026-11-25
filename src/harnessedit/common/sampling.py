"""Deterministic category-balanced selection and interleaved execution order."""
from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from fractions import Fraction

from harnessedit.common.samples import BenchmarkSample
from harnessedit.common.paths import digest


def select_test_subset(samples: list[BenchmarkSample], config: dict, *, stratify_tasks: bool = False) -> tuple[list, dict | None]:
    """Balance category counts without replacement, independently of Warm-up."""
    options = config.get("test_subset", {})
    if options is None:
        options = {}
    if not isinstance(options, dict) or set(options) - {"fraction", "count", "seed"}:
        raise ValueError("test_subset accepts fraction or count, and seed")
    if "fraction" in options and "count" in options:
        raise ValueError("test_subset must use either fraction or count, not both")
    seed = options.get("seed", 0)
    if type(seed) is not int:
        raise ValueError("test_subset.seed must be an integer")
    if "count" in options:
        target = options["count"]
        if type(target) is not int or not 1 <= target <= len(samples):
            raise ValueError(f"test_subset.count must be an integer between 1 and {len(samples)}")
    else:
        fraction = options.get("fraction", 1.0)
        if type(fraction) not in (int, float) or not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("test_subset.fraction must be finite and in (0, 1]")
        target = math.floor(len(samples) * fraction + .5)
    groups = defaultdict(list)
    for sample in sorted(samples, key=lambda item: item.sample_id):
        groups[sample.evaluation_context["category"]].append(sample)
    if target < len(groups):
        raise ValueError(f"test_subset needs at least {len(groups)} samples to include every category")
    if target == len(samples):
        return samples, None
    rng = random.Random(seed)
    priority = sorted(groups)
    rng.shuffle(priority)
    quotas = dict.fromkeys(priority, 0)
    for _ in range(target):
        category = min((key for key in priority if quotas[key] < len(groups[key])), key=quotas.get)
        quotas[category] += 1
    selected = []
    for category in sorted(groups):
        candidates = task_balanced(groups[category], rng) if stratify_tasks else groups[category]
        if not stratify_tasks:
            rng.shuffle(candidates)
        selected.extend(candidates[:quotas[category]])
    selected.sort(key=lambda sample: sample.sample_id)
    definition = {"strategy": "balanced_categories", "seed": seed, "count": len(selected),
                  "pool_count": len(samples), "categories": dict(sorted(quotas.items())),
                  "sample_ids": [s.sample_id for s in selected],
                  "pool_sha256": digest(sorted((s.sample_id, s.provenance["sample_digest"]) for s in samples))}
    return selected, {**definition, "sha256": digest(definition)}


def order_samples(samples: list[BenchmarkSample], seed: int,
                  saved_ids: list[str] | None = None) -> list[BenchmarkSample]:
    """Shuffle within classes, then spread each class across the full run.

    Midpoint positions distribute unequal class sizes proportionally, avoiding
    a minority-class block or a majority-only tail. Random ties also vary class
    placement across service groups. A saved order takes precedence on resume.
    """
    by_id = {sample.sample_id: sample for sample in samples}
    if len(by_id) != len(samples):
        raise ValueError("duplicate sample IDs in benchmark order")
    if saved_ids is not None:
        if (not isinstance(saved_ids, list) or any(not isinstance(item, str) for item in saved_ids)
                or len(saved_ids) != len(samples) or set(saved_ids) != set(by_id)):
            raise ValueError("saved benchmark order must contain every current sample exactly once")
        return [by_id[item] for item in saved_ids]
    if type(seed) is not int:
        raise ValueError("benchmark order seed must be an integer")
    groups = defaultdict(list)
    for sample in samples:
        groups[sample.evaluation_context["category"]].append(sample)
    rng, positions = random.Random(seed), []
    for category in sorted(groups):
        group = sorted(groups[category], key=lambda sample: sample.sample_id)
        rng.shuffle(group)
        positions.extend((Fraction(2 * index + 1, 2 * len(group)), sample)
                         for index, sample in enumerate(group))
    rng.shuffle(positions)
    positions.sort(key=lambda item: item[0])
    return [sample for _, sample in positions]


def task_balanced(samples, rng):
    """Interleave source tasks for sampling coverage; these labels never route edits."""
    groups = defaultdict(list)
    for sample in sorted(samples, key=lambda item: item.sample_id):
        groups[sample.evaluation_context.get("source_task", "")].append(sample)
    keys = sorted(groups)
    rng.shuffle(keys)
    for values in groups.values():
        rng.shuffle(values)
    selected = []
    while any(groups.values()):
        for key in keys:
            if groups[key]:
                selected.append(groups[key].pop())
    return selected


def sample_hashes(sample):
    return set(sample.provenance.get("image_sha256s") or [sample.provenance["image_sha256"]])


def matches_task(sample, task):
    """Validate all ordered inputs, including every reference of multi-image tasks."""
    expected = sample.provenance.get("image_sha256s") or [sample.provenance["image_sha256"]]
    return (not task.get("input_roles")
            and task.get("task_id") == sample.sample_id
            and task.get("text_instruction") == sample.instruction
            and [item.get("sha256") for item in task.get("images", [])] == expected)


def full_test_split(samples, identity, config):
    """Independent Harness training leaves the native benchmark test pool intact."""
    if config.get("warmup"):
        raise ValueError("native benchmark Warm-up was removed; use configs/training/warmup.yaml and bash scripts/run_warmup.sh")
    definition = {"protocol": "external_training", "dataset_sha256": identity["dataset_sha256"],
                  "warmup_ids": [], "test_ids": sorted(s.sample_id for s in samples),
                  "warmup_categories": {},
                  "test_categories": dict(Counter(s.evaluation_context["category"] for s in samples))}
    return [], samples, {**definition, "sha256": digest(definition)}
