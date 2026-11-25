"""Resolve predownloaded VLM weights without importing model libraries."""
import os
from pathlib import Path

from harnessedit.common.paths import models_root, project_path


def model_path(model: str, role: str = "vlm") -> Path:
    variable = {"vlm": "QWEN3_VL_MODEL_PATH", "judge": "QWEN3_JUDGE_MODEL_PATH"}[role]
    override = os.environ.get(variable)
    if override:
        return project_path(override)
    # Keep the established vlms layout; accept the singular folder as well.
    candidates = [models_root() / folder / Path(model).name for folder in ("vlms", "vlm")]
    return next((path for path in candidates if path.is_dir()), candidates[0])


def main():
    import sys
    from harnessedit.config import load_project_config
    base = load_project_config(sys.argv[1])
    for role, section in (("vlm", "mllm"), ("judge", "evaluator")):
        name = base.default[section]["model"]
        print(model_path(name, role))
        print(name)


if __name__ == "__main__":
    main()
