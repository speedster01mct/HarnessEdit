"""Check each service environment before starting any model workers."""
import argparse
from importlib import import_module
import shlex
import sys

from harnessedit.common.paths import project_root


def check(roles, generator="qwen_image2.1"):
    required = {"fastapi": "fastapi", "uvicorn": "uvicorn", "torch": "torch", "accelerate": "accelerate"}
    if set(roles) & {"vlm", "judge", "prompt_enhancer"}:
        required["transformers"] = "transformers"
    if "vlm" in roles:
        required.update(lmformatenforcer="lm-format-enforcer", jsonschema="jsonschema")
    if "generator" in roles:
        required.update(numpy="numpy", PIL="Pillow")
        required["transformers" if generator == "bagel_7b_mot" else "diffusers"] = (
            "transformers" if generator == "bagel_7b_mot" else "diffusers")
    failures = []
    for module, package in required.items():
        try:
            loaded = import_module(module)
            if module == "transformers" and set(roles) & {"vlm", "judge", "prompt_enhancer"}:
                if not hasattr(loaded, "AutoModelForImageTextToText"):
                    failures.append("transformers: AutoModelForImageTextToText is unavailable; update the model environment")
        except (ImportError, OSError, RuntimeError) as exc:
            failures.append(f"{package}: {type(exc).__name__}: {exc}")
    if failures:
        command = shlex.join([sys.executable, "-m", "pip", "install", "-e", f"{project_root()}[serving]"])
        raise RuntimeError(f"Service dependencies are unavailable in {sys.executable}:\n  " +
            "\n  ".join(failures) + f"\nInstall/update the serving dependencies with:\n  {command}\n"
            "For model-library/CUDA import failures, repair the selected model environment; "
            "see environments/environment.yml (or environment_bagel.yml for BAGEL).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role", action="append", required=True,
                        choices=("vlm", "judge", "generator", "prompt_enhancer"))
    parser.add_argument("--generator", default="qwen_image2.1")
    args = parser.parse_args(argv)
    try:
        check(args.role, args.generator)
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    print(f"Service dependencies ready: roles={','.join(args.role)} python={sys.executable}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
