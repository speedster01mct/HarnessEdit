"""KRISBench figures use Overall Score for every performance comparison."""
from harnessedit.benchmarks.krisbench.scoring import CATEGORY_LABELS
from harnessedit.reporting.plots import plot as _plot


def plot(root):
    return _plot(root, benchmark="krisbench", label="KRISBench", category_labels=CATEGORY_LABELS)
