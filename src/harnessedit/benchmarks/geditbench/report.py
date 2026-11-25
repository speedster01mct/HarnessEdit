"""Native 0–10 Overall with the official eleven-category macro average."""
from harnessedit.benchmarks.geditbench.scoring import CATEGORIES
from harnessedit.reporting.aggregate import aggregate as _aggregate


def aggregate(root, *, modes=None, experiments=None):
    return _aggregate(root, benchmark="geditbench", modes=modes, experiments=experiments, score_categories=CATEGORIES,
                      score_divisor=10, score_range=(0, 10))
