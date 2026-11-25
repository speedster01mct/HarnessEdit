#!/usr/bin/env bash
set -euo pipefail
# No case arguments: run cases/README.txt (6 cases x 4 methods). Single-case flags remain available.
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
exec "${PYTHON_BIN:-python}" -m harnessedit.experiments.qualitative "$@"
