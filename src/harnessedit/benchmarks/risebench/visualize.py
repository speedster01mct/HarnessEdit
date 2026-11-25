"""RISEBench figure entrypoint; all effect panels use Overall Score."""
from harnessedit.reporting.plots import plot as _plot

CATEGORY_LABELS = {"temporal_reasoning": "Temporal", "causal_reasoning": "Causal",
                   "spatial_reasoning": "Spatial", "logical_reasoning": "Logical"}


def plot(root):
    return _plot(root, benchmark="risebench", label="RISEBench", category_labels=CATEGORY_LABELS)
