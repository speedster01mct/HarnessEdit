#!/usr/bin/env bash
# Dedicated editing rewriter; framework VLMs remain the Judges.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$ROOT"
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${HUNYUAN_PYTHON_BIN:-${PYTHON_BIN:-python}}" -m harnessedit.serving.prompt_enhancer "$@"
