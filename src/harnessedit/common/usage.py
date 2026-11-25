"""Normalize optional model usage counters."""
from typing import Any

def usage(backend: Any) -> dict[str, int]:
    raw = getattr(backend, "last_usage", {})
    if not isinstance(raw, dict):
        return {}
    return {
        str(key): max(0, int(value))
        for key, value in raw.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
