"""Launch the packaged service supervisor without importing model libraries."""
from pathlib import Path
import subprocess
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    if "--preset" in args:
        from harnessedit.common.paths import project_path
        from harnessedit.config import load_mapping
        index = args.index("--preset")
        if index + 1 >= len(args):
            raise ValueError("--preset requires a configuration path")
        preset = load_mapping(project_path(args[index + 1]))
        del args[index:index + 2]
        allowed = {"vlm_gpus", "generator_gpus", "pe_gpus", "prompt_enhancer"}
        if set(preset) - allowed:
            raise ValueError("unknown service preset fields")
        expanded = []
        for key, value in preset.items():
            flag = "--" + key.replace("_", "-")
            if flag in args:
                continue
            expanded += [flag, ",".join(map(str, value)) if isinstance(value, list) else str(value)]
        args = [*expanded, *args]
    return subprocess.call(["bash", str(Path(__file__).with_suffix(".sh")), *args])


if __name__ == "__main__":
    raise SystemExit(main())
