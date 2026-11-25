"""Create ignored scratch roots on a fresh checkout before test collection."""
from pathlib import Path


def pytest_sessionstart(session):
    root = Path(session.config.rootpath)
    for name in ("data", "outputs"):
        (root / name).mkdir(exist_ok=True)
