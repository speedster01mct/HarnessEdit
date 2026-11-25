"""Train/export/evaluate a frozen MLP router from existing warm-up observations."""
import argparse
import json
from pathlib import Path

from harnessedit.common.generators import generator_id, QWEN, FLUX
from harnessedit.common.paths import project_path, read_json, atomic_json, digest
from harnessedit.common.run_paths import argument_path, published_asset, publish_pointer, run_name
from harnessedit.config import load_project_config, load_mapping
from harnessedit.memory.layout import package_root, dataset_source


def main(argv=None):
    p = argparse.ArgumentParser(prog="train_mlp.sh", description=__doc__)
    p.add_argument("command", nargs="?", choices=("export", "train", "dev"), default="train")
    p.add_argument("--generator", type=generator_id, choices=(QWEN, FLUX), metavar="GENERATOR", help="flux or qwen_image2.1")
    p.add_argument("--root", help="Warm-up workspace (defaults to published M0's workspace)")
    p.add_argument("--settings")
    p.add_argument("--config-dir")
    for name in ("source-history", "source-snapshot", "observations", "checkpoint"):
        p.add_argument("--" + name)
    p.add_argument("--service-groups")
    p.add_argument("--signature-source", choices=("current", "history"))
    p.add_argument("--without-signature", action="store_true")
    args = p.parse_args(argv)
    try:
        cfg = argument_path(args.config_dir, "configs")
        generator = load_project_config(cfg, generator=args.generator).default["generator"]["name"]
        settings = argument_path(args.settings, "configs/training/router.yaml")
        snapshot = published_asset(generator)
        if args.root:
            root = argument_path(args.root, "")
        elif snapshot:
            root = package_root(snapshot)
        else:
            pointer = project_path(f"outputs/warmup/{generator}/latest.json")
            root = Path(read_json(pointer)["path"]) if pointer.is_file() else project_path(load_mapping(settings)["root"])
        if args.root and (root / "dataset_source.json").is_file():
            stored = generator_id(read_json(root / "dataset_source.json").get("generator"))
            if stored:
                if args.generator and generator != stored:
                    raise ValueError("workspace belongs to a different generator")
                generator = stored
                snapshot = published_asset(generator)
        kwargs = {name: str(Path(getattr(args, name)).expanduser().resolve()) if getattr(args, name) else None
                  for name in ("source_history", "source_snapshot", "observations", "checkpoint")}
        if not args.root and not root.is_relative_to(project_path("outputs")):
            # Reusing old training data/observations must not write into their package.
            original = root
            root = project_path(f"outputs/routers/{generator}/{run_name()}")
            data = dataset_source(original)
            if not kwargs["source_history"] and not kwargs["source_snapshot"] and not kwargs["observations"]:
                if snapshot:
                    kwargs["source_snapshot"] = str(snapshot)
                else:
                    from harnessedit.memory.trajectory_store import historical_source
                    kwargs["source_history"] = str(historical_source(original, generator=generator))
            atomic_json(root / "dataset_source.json", {"path": str(data),
                "manifest_sha256": digest((data / "data/manifest.json").read_bytes())})
        kwargs.update(settings_path=str(settings), config_dir=str(cfg), generator=generator,
                      root=str(root), service_groups=args.service_groups)
        from harnessedit.training import router_baselines
        if args.command == "train":
            result = router_baselines.train(**kwargs, signature_source=args.signature_source, without_signature=args.without_signature)
            publish_pointer(project_path(f"outputs/routers/{generator}/active.json"), result["checkpoint"], generator=generator)
        elif args.command == "dev":
            kwargs["checkpoint"] = kwargs["checkpoint"] or str(published_asset(generator, "router") or "")
            if not kwargs["checkpoint"]:
                raise FileNotFoundError("No published MLP checkpoint; run train_mlp.sh train first")
            result = router_baselines.dev(**kwargs)
        else:
            result = router_baselines.export(**kwargs)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"MLP error: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
