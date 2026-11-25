"""RISEBench reporting with native AC/R/VP diagnostic tables."""
from harnessedit.reporting.aggregate import aggregate as _aggregate


def aggregate(root, *, modes=None, experiments=None):
    return _aggregate(root, benchmark="risebench", modes=modes, experiments=experiments,
                      metric_fields=("AC", "R", "VP"), include_subtasks=True, primary_metric="accuracy")
