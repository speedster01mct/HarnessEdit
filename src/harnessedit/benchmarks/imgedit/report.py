"""Native 1–5 Overall, equally weighting the nine Basic categories."""
from harnessedit.benchmarks.imgedit.scoring import CATEGORIES
from harnessedit.reporting.aggregate import aggregate as _aggregate


def aggregate(root, *, modes=None, experiments=None):
    return _aggregate(root, benchmark="imgedit", modes=modes, experiments=experiments, score_categories=CATEGORIES,
                      score_divisor=20, score_range=(1, 5))
