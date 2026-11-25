#!/usr/bin/env bash
# Default per benchmark: Direct -> Cold -> LLM Router -> MLP Router ->
# Warm-Frozen -> Online-Quality -> Online-Full -> aggregate and visualize.
# Configure router_checkpoints in configs/experiments/legacy.yaml or pass --router-checkpoint.
# --methods selects a subset; --study transfer/router retains the focused studies.
# --study external always runs Direct first, followed by the selected external baselines.
# --study main combines framework settings and implemented external baselines.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
exec "${PYTHON_BIN:-python}" "$ROOT/scripts/evaluate_benchmark.py" suite "$@"
