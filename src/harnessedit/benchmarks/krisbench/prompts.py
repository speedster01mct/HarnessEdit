"""Load the user's official KRISBench prompts without importing scoring scripts."""
from harnessedit.judging.prompts import load_literals

NAMES = frozenset({"prompt_consist", "prompt_quality", "prompt_instruction_following",
                   "prompt_dual_evaluation", "prompt_abnormal_instruction_following",
                   "prompt_view_instruction_following", "prompt_consist_temporal",
                   "prompt_instruction_temporal", "prompt_consist_multi", "prompt_instruction_multi"})


def load_prompts(path):
    return load_literals(path, NAMES)
