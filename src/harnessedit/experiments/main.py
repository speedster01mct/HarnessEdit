"""Main-table entrypoint, with its own explicit method matrix."""


def main(argv=None):
    from harnessedit.experiments.profiles import main as run
    return run("main", argv)
