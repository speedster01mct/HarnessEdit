#!/usr/bin/env bash
# The focused external comparison: Direct -> EditThinker -> reports and figures.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bash "$ROOT/scripts/run_benchmarks.sh" --results-root data/editthinker "$@" --study external --methods direct,editthinker
