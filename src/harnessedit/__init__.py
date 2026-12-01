"""HarnessEdit public package surface."""

__all__ = ["EditRouter"]


def __getattr__(name):
    if name == "EditRouter":
        from harnessedit.router import EditRouter
        globals()[name] = EditRouter
        return EditRouter
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
