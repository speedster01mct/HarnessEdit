"""Launch the packaged service supervisor without importing model libraries."""
from pathlib import Path
import os
import subprocess
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    from harnessedit.common.paths import project_path
    if not any(flag in args for flag in ("--help", "-h", "--preset", "--vlm-gpus", "--judge-gpus", "--generator-gpus",
            "--vlm-device", "--judge-device", "--generator-device", "--vlm-devices", "--judge-devices",
            "--generator-devices", "--groups", "--visible-devices")):
        preset_name = "baselines" if "--prompt-enhancer" in args else "default"
        args = ["--preset", str(project_path(f"configs/serving/{preset_name}.yaml")), *args]
    if "--generator" in args:
        from harnessedit.common.generators import generator_id
        i = args.index("--generator")
        if i + 1 < len(args):
            args[i + 1] = generator_id(args[i + 1])
    if "--preset" in args:
        from harnessedit.config import load_mapping
        index = args.index("--preset")
        if index + 1 >= len(args):
            raise ValueError("--preset requires a configuration path")
        preset = load_mapping(Path(args[index + 1]).expanduser().resolve())
        del args[index:index + 2]
        allowed = {"vlm_gpus", "judge_gpus", "generator_gpus", "pe_gpus", "prompt_enhancer"}
        if set(preset) - allowed:
            raise ValueError("unknown service preset fields")
        expanded = []
        for key, value in preset.items():
            flag = "--" + key.replace("_", "-")
            if flag in args:
                continue
            expanded += [flag, ",".join(map(str, value)) if isinstance(value, list) else str(value)]
        args = [*expanded, *args]
    for flag in ("--config-dir", "--external-settings", "--log-dir"):
        if flag in args:
            index = args.index(flag)
            if index + 1 < len(args):
                args[index + 1] = str(Path(args[index + 1]).expanduser().resolve())
    environment = dict(os.environ)
    environment.setdefault("PYTHON_BIN", sys.executable)
    return subprocess.call(["bash", str(Path(__file__).with_suffix(".sh")), *args], env=environment)


if __name__ == "__main__":
    raise SystemExit(main())
