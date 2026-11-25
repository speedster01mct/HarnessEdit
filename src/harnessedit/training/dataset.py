"""Read the frozen input-task package without leaking private metadata to routing."""
from __future__ import annotations

import json
import random
from collections import Counter, defaultdict

from harnessedit.common.samples import BenchmarkSample
from harnessedit.common.paths import digest, inside, read_json
from harnessedit.schemas import validate_task_id

CATEGORIES = tuple(f"C{i}" for i in range(1, 9))


def load_dataset(root):
    from harnessedit.memory.layout import dataset_source
    root = dataset_source(root)
    manifest = read_json(root / "data/manifest.json")
    if not manifest.get("complete"):
        raise ValueError("training input package is not frozen")
    # Verify the original frozen bytes, including private specs and every asset.
    for name, expected in manifest["files"].items():
        if digest(inside(root, name).read_bytes()) != expected:
            raise ValueError(f"frozen dataset file changed: {name}")
    splits, groups, hashes, seen = {}, {}, {}, set()
    for split in ("train", "dev"):
        samples, parents, image_hashes = [], set(), set()
        for line in (root / "data" / f"{split}.jsonl").read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            sample_id = row["sample_id"]
            validate_task_id(sample_id)
            if sample_id in seen or row["parent_group_id"] in parents:
                raise ValueError("duplicate training sample or source group")
            seen.add(sample_id)
            parents.add(row["parent_group_id"])
            if row["primary_category"] not in CATEGORIES or not row["instruction"].strip():
                raise ValueError(f"invalid training request: {sample_id}")
            images = tuple(inside(root, value) for value in row["images"])
            roles = row["image_roles"]
            if not images or len(roles) != len(images) or any(not isinstance(r, str) or not r for r in roles):
                raise ValueError("all ordered input images require roles")
            sha = [digest(p.read_bytes()) for p in images]
            if sha != [m["sha256"] for m in row["image_metadata"]]:
                raise ValueError(f"training image identity mismatch: {sample_id}")
            image_hashes.update(sha)
            spec = read_json(inside(root, row["judge_spec"]))
            if spec["instruction"] != row["instruction"]:
                raise ValueError("Judge spec belongs to another instruction")
            context = {"category": row["primary_category"], "judge_spec": spec,
                       "image_roles": roles, "split": split,
                       "reference_target": inside(root, row["reference_target"]) if row.get("reference_target") else None}
            provenance = {"sample_digest": digest({"row": row, "spec": spec}), "image_sha256s": sha,
                          "parent_group_id": row["parent_group_id"], "source": row["source"]["dataset"],
                          "instruction_origin": row["instruction_origin"]["kind"],
                          "subtype": row.get("subtype", "")}
            samples.append(BenchmarkSample(sample_id, row["source"]["sample_id"], row["instruction"], images, context, provenance))
        splits[split], groups[split], hashes[split] = samples, parents, image_hashes
    if groups["train"] & groups["dev"] or hashes["train"] & hashes["dev"]:
        raise ValueError("Train and Dev share source groups or input images")
    identity = {"dataset_sha256": digest({s: [(v.sample_id, v.provenance["sample_digest"]) for v in a] for s, a in splits.items()}),
                "manifest_sha256": digest((root / "data/manifest.json").read_bytes()),
                "splits": {s: {"count": len(a), "categories": dict(Counter(v.evaluation_context["category"] for v in a))}
                           for s, a in splits.items()}}
    return splits, identity


def dense_samples(samples, per_category, seed):
    """Cover input-side subtypes before balancing source, mode and rewrite status."""
    if type(per_category) is not int or per_category < 0:
        raise ValueError("dense_per_category must be a nonnegative integer")
    groups, chosen, rng = defaultdict(list), set(), random.Random(seed)
    for sample in sorted(samples, key=lambda s: s.sample_id):
        groups[sample.evaluation_context["category"]].append(sample)
    for category in sorted(groups):
        pool = list(groups[category])
        if len(pool) < per_category:
            raise ValueError(f"{category} has fewer than {per_category} dense candidates")
        rng.shuffle(pool)
        counts = Counter()
        for _ in range(per_category):
            def keys(sample):
                return (sample.provenance["source"], f"images:{len(sample.images)}", sample.provenance["instruction_origin"])
            pick = min(pool, key=lambda s: (counts[("subtype", s.provenance.get("subtype", ""))],
                                            sum(counts[k] for k in keys(s))))
            chosen.add(pick.sample_id)
            counts.update(keys(pick))
            counts[("subtype", pick.provenance.get("subtype", ""))] += 1
            pool.remove(pick)
    return chosen
