"""Immutable local assets shared by plans and serving sessions."""
import json
from harnessedit.common.paths import atomic_json, read_json

def pinned(path, value):
    value = json.loads(json.dumps(value))
    if path.is_file() and read_json(path) != value:
        raise ValueError(f"frozen study asset changed: {path}; use a new results root")
    if not path.is_file():
        atomic_json(path, value)
    return value

