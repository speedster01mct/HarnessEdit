"""Ablation policies; all task execution goes through the shared engine."""
from dataclasses import replace
import copy

MEMORY_VARIANTS = {
    "empty": (False, False),
    "cases": (True, False),
    "principles": (False, True),
    "dual": (True, True),
}


def configure_memory(config, variant):
    """Ablate retrieval/injection; retain native feedback and evidence storage.

    Raw observations remain available for principle distillation in every arm.
    Neither arm filters or rewrites the published M0. Learning remains excluded
    from primary editing latency, exactly as in ordinary Online experiments.
    """
    if variant not in MEMORY_VARIANTS:
        raise ValueError(f"unknown memory variant: {variant}")
    default = copy.deepcopy(config.default)
    cases, principles = MEMORY_VARIANTS[variant]
    default["routing"].setdefault("experience", {}).update(
        use_cases=cases, use_principles=principles)
    return replace(config, default=default)


def main(kind, argv=None):
    from harnessedit.experiments.profiles import main as run
    return run(f"ablations/{kind}", argv)
