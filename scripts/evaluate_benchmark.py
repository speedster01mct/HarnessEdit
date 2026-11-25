#!/usr/bin/env python3
"""Benchmark-aware experiments, scoring, aggregation and figure dispatch."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from harnessedit.experiments.engine.runner import main

if __name__ == "__main__":
    main()
