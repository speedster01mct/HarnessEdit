"""Shared aggregation of observed finite numbers; missing values stay missing."""
import math
import statistics


def mean(values):
    values = [v for v in values if type(v) in (int, float) and math.isfinite(v)]
    return statistics.mean(values) if values else None
