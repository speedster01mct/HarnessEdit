#!/usr/bin/env python
"""Thin independent-training entrypoint."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from harnessedit.training.runner import main

if __name__ == "__main__":
    main()
