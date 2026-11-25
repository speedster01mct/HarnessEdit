"""Read user-supplied official prompt literals, never import/execute upstream code.

Source: VisionXLab/RISEBench, utils.py (the user's local benchmark distribution).
No upstream source or prompt corpus is vendored; its distribution remains subject
to the upstream terms. The source digest is captured in each experiment.
"""
from __future__ import annotations

from pathlib import Path

from harnessedit.judging.prompts import load_literals

NAMES = frozenset({"prompt_consist", "prompt_reasoning", "prompt_reasoning_w_input",
    "prompt_generation", "prompt_spatial_ref", "prompt_spatial_ref_img",
    "prompt_spatial_ref_w_input", "prompt_spatial_qual", "prompt_spatial_cons",
    "prompt_logical_cons_ans", "prompt_logical_cons", "prompt_logical_txt",
    "prompt_logical_img", "prompt_logical_img_wo_q"})


def load_prompts(path: Path) -> tuple[dict[str, str], str]:
    return load_literals(path, NAMES)
