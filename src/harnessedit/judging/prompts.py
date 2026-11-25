"""Read official string literals without executing upstream Python code."""
from __future__ import annotations

import ast
from pathlib import Path

from harnessedit.common.paths import digest


def load_literals(path: Path, names: frozenset[str]) -> tuple[dict[str, str], str]:
    data = path.read_bytes()
    if len(data) > 2_000_000:
        raise ValueError("benchmark prompt source is unexpectedly large")
    values = {}
    for node in ast.parse(data.decode("utf-8")).body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in names:
                if target.id in values or not isinstance(node.value, ast.Constant) or not isinstance(node.value.value, str):
                    raise ValueError(f"expected unique literal prompt: {target.id}")
                values[target.id] = node.value.value
    if set(values) != names:
        raise ValueError(f"missing official benchmark prompts: {sorted(names - set(values))}")
    return values, digest(data)
