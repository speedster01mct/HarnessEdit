"""Small lazy dispatcher: editing has no experiment or GPU-service imports."""
import argparse
import sys


def main(argv=None):
    args = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="harnessedit", description=__doc__)
    parser.add_argument("command", nargs="?", choices=(
        "edit", "serve", "train", "experiment", "qualitative", "report"))
    if not args or args[0] in ("-h", "--help"):
        parser.print_help()
        print("\nExperiments: main | ablation {router,memory,objective,online} | "
              "extension {transfer,tradeoff,continual}")
        return 0
    command = args.pop(0)
    try:
        if command == "edit":
            from harnessedit.edit import main as run
            run(["edit", *args])
        elif command == "serve":
            from harnessedit.serving.launch import main as run
            return run(args)
        elif command == "train":
            kind = args.pop(0) if args else ""
            if kind == "warmup":
                from harnessedit.training.runner import main as run
            elif kind == "router":
                from harnessedit.training.router_baselines import main as run
            else:
                parser.error("train requires warmup or router")
            run(args)
        elif command == "experiment":
            kind = args.pop(0) if args else ""
            if kind == "main":
                from harnessedit.experiments.main import main as run
                return run(args)
            if kind == "ablation":
                name = args.pop(0) if args else ""
                if name not in {"router", "memory", "objective", "online"}:
                    parser.error("ablation requires router, memory, objective or online")
                from harnessedit.experiments.ablations import main as run
                return run(name, args)
            if kind == "extension":
                name = args.pop(0) if args else ""
                if name == "transfer":
                    from harnessedit.experiments.extensions.transfer import main as run
                    return run(args)
                if name in {"tradeoff", "continual"}:
                    from harnessedit.experiments.extensions.cli import main as run
                    return run(["tradeoff" if name == "tradeoff" else "knowledge-adaptation", *args])
                parser.error("extension requires transfer, tradeoff or continual")
            parser.error("experiment requires main, ablation or extension")
        elif command == "qualitative":
            from harnessedit.experiments.qualitative import main as run
            return run(args)
        elif command == "report":
            from harnessedit.experiments.engine.runner import main as run
            run(["report", *args])
        else:
            parser.error(f"unknown command: {command}")
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"harnessedit: {exc}", file=sys.stderr)
        return 1
    return 0
