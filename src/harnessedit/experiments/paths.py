"""Experiment output defaults for native benchmark commands."""
from pathlib import Path
from harnessedit.common.paths import project_path, project_root, output_path

def benchmark_output_root(benchmark: str, *, warmup: bool = False, generator=None, settings=None) -> Path:
    """Resolve configured output directories for both CLI and shell entrypoints."""
    from harnessedit.config import load_mapping

    values = load_mapping(project_root() / "configs/experiments/legacy.yaml")
    if warmup:
        return project_path(values["memory"]["warmup_root"])
    from harnessedit.config import load_project_config
    selected = generator or load_project_config(project_root() / "configs").default["generator"]["name"]
    return output_path(values["output_root"]) / "standalone" / benchmark / selected

