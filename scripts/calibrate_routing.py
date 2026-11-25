#!/usr/bin/env python3
"""Audit historical Train comparisons without invoking a model."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from harnessedit.training.calibration import main

if __name__ == "__main__":
    main()
