"""Relative editing time uses the same request/seed set on both sides."""
from harnessedit.router.latency import measured_seconds
from harnessedit.reporting.stats import mean
from harnessedit.timing import active_seconds


def paired_latency(rows, direct):
    pairs = []
    for row in rows:
        other = direct.get((row["seed"], row["sample_id"]))
        if not other or row.get("status", "completed") != "completed" or other.get("status", "completed") != "completed":
            continue
        left = measured_seconds(active_seconds(row))
        right = measured_seconds(active_seconds(other))
        if left and right:
            pairs.append((left, right))
    numerator = mean([p[0] for p in pairs])
    denominator = mean([p[1] for p in pairs])
    return {"relative_latency": numerator / denominator if denominator else None,
            "paired_editing_seconds": numerator, "direct_reference_seconds": denominator,
            "timing_pairs": len(pairs)}
