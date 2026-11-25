#!/usr/bin/env python3
"""Serve dedicated prompt enhancers or EditThinker through the common VLM API."""
import argparse
import os


from harnessedit.config import load_mapping
from harnessedit.baselines import NATIVE_METHODS
from harnessedit.baselines.prompt_edit import PROMPTS
from harnessedit.common.paths import digest, project_path, read_json
from harnessedit.serving.qwen3_vl import _parser, main as serve


def arguments(argv=None):
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--settings", default="configs/runtime/external_baselines.yaml")
    preliminary.add_argument("--method", choices=NATIVE_METHODS, default="hunyuan-promptenhancer-edit")
    chosen, _ = preliminary.parse_known_args(argv)
    config = load_mapping(project_path(chosen.settings))[chosen.method]
    parser = _parser()
    parser.add_argument("--settings", default=chosen.settings)
    parser.add_argument("--method", choices=NATIVE_METHODS, default=chosen.method)
    parser.add_argument("--describe", action="store_true")
    parser.add_argument("--image-max-pixels", type=int, default=config.get("image_max_pixels", 1048576))
    environment = {"qwen-edit-pe": "QWEN_EDIT_PE_MODEL_PATH", "editthinker": "EDITTHINKER_MODEL_PATH",
                   "hunyuan-promptenhancer-edit": "HUNYUAN_EDIT_MODEL_PATH"}[chosen.method]
    parser.set_defaults(model_path=os.environ.get(environment) or config["model_path"],
        model_name=config["model"], port=8079, visible_devices=None,
        max_new_tokens=config["max_tokens"], temperature=config["temperature"], enable_thinking=config.get("enable_thinking", False))
    args = parser.parse_args(argv)
    if args.visible_devices is None and not args.describe:
        parser.error("specify a free GPU with --visible-devices, outside the framework service pool")
    return args


def main(argv=None):
    args = arguments(argv)
    if args.describe:
        print(project_path(args.model_path))
        print(args.model_name)
        return
    if args.method == "qwen-edit-pe":
        prompt = project_path(args.model_path) / "system_prompt.txt"
        args.system_prompt_sha256 = digest(prompt.read_bytes())
        expected = read_json(PROMPTS / "sources.json")["qwen-edit-prompt"]["sha256"]
        if args.system_prompt_sha256 != expected:
            raise ValueError("checkpoint system_prompt.txt differs from the configured official Qwen PE prompt")
        if args.image_max_pixels <= 0:
            raise ValueError("image-max-pixels must be positive")
    serve(args)


if __name__ == "__main__":
    main()
