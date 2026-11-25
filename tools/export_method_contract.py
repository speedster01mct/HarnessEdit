#!/usr/bin/env python3
"""Export the current method/prompt contract without contacting any model."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from harnessedit.memory.distillation import SYSTEM as DISTILLATION
from harnessedit.primitives.assemble_input import _REWRITE_SYSTEM
from harnessedit.primitives.construct_structure import _SYSTEM_PROMPT
from harnessedit.primitives.sketch.layout import PROMPT as LAYOUT
from harnessedit.profile.task_profiler import PROFILER_SYSTEM_PROMPT
from harnessedit.router.proposal import SYSTEM as GUIDANCE


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    templates = {"TaskProfiler": PROFILER_SYSTEM_PROMPT, "AssembleInput": _REWRITE_SYSTEM,
        "ConstructStructure": LAYOUT, "ConstructStructureLegacy": _SYSTEM_PROMPT,
        "PrincipleDistillation": DISTILLATION, "RouteGuidance": GUIDANCE}
    value = {"method_version": "0.2.0", "memory": ["Case", "Principle"],
        "hybrid_core_bounds": [2, 3], "structure_representation": "layout_v1",
        "coordinate_system": "normalized_full_source_canvas", "effective_main_lambda": .03,
        "templates": {key: {"characters": len(text), "text": text} for key, text in templates.items()},
        "measurement_note": "Template characters only; excludes dynamic context and image tokens. Not a latency measurement."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
