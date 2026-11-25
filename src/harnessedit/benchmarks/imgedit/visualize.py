"""Four figures using native Basic Overall; individual axes stay in Judge records."""
from harnessedit.benchmarks.imgedit.scoring import CATEGORY_LABELS
from harnessedit.reporting.plots import plot as _plot


def plot(root):
    return _plot(root, benchmark="imgedit", label="ImgEdit-Bench Basic", category_labels=CATEGORY_LABELS,
                 figure_dir="report/figures")
