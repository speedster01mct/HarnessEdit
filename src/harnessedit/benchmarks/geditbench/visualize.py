"""Four shared figures, using GEdit's native Overall units and category names."""
from harnessedit.benchmarks.geditbench.scoring import CATEGORY_LABELS
from harnessedit.reporting.plots import plot as _plot


def plot(root):
    return _plot(root, benchmark="geditbench", label="GEdit-Bench-EN", category_labels=CATEGORY_LABELS,
                 figure_dir="report/figures")
