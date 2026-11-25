#!/usr/bin/env python
"""Export Warm-up observations, train a small router, or evaluate frozen Dev."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harnessedit.training.router_baselines import main

if __name__ == "__main__":
    main()
