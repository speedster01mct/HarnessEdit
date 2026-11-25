"""Frozen cross-generator transfer with explicit source and local memories."""


def main(argv=None):
    from harnessedit.experiments.profiles import main as run
    return run("extensions/transfer", argv)
