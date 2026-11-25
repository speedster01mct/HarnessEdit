"""Editing execution time excludes model queues and independent judgement."""
import math

CLOCK = "editing_active"


def editing_latency(elapsed, queued):
    return {"clock": CLOCK, "method_seconds": max(0., elapsed - queued), "queue_seconds": queued}


def active_seconds(values):
    """Read current timings or subtract explicitly recorded queues from old clocks."""
    seconds = values.get("method_seconds")
    if type(seconds) not in (int, float) or not math.isfinite(seconds):
        return None
    clock = values.get("clock", values.get("latency_clock"))
    if clock == "editing_wall":
        queued = values.get("queue_seconds")
        if type(queued) not in (int, float) or not math.isfinite(queued) or queued < 0:
            return None
        seconds -= queued
    elif clock != CLOCK:
        return None
    return float(seconds) if seconds > 0 else None
