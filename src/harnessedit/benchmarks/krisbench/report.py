"""Overall Score summaries only; no individual metric or source-task tables."""
from harnessedit.reporting.aggregate import aggregate as _aggregate


def aggregate(root, *, modes=None, experiments=None):
    return _aggregate(root, benchmark="krisbench", modes=modes, experiments=experiments)
