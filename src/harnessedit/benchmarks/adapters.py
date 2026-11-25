"""Four native benchmark boundaries; execution and plotting stay shared."""
from importlib import import_module

BENCHMARKS = {
    "risebench": ("RISEBench", "RISEBenchJudge"),
    "krisbench": ("KRISBench", "KRISBenchJudge"),
    "imgedit": ("ImgEdit-Bench Basic", "ImgEditJudge"),
    "geditbench": ("GEdit-Bench-EN", "GEditBenchJudge"),
}


def adapter(name):
    if name not in BENCHMARKS:
        raise ValueError(f"unsupported benchmark: {name}")
    modules = [import_module(f"harnessedit.benchmarks.{name}.{part}")
               for part in ("dataset", "judge", "prompts", "report", "visualize")]
    modules[1] = getattr(modules[1], BENCHMARKS[name][1])
    return tuple(modules)
