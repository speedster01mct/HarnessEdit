"""Optional request-local stage notifications; no effect on ordinary execution."""
from contextlib import contextmanager
from contextvars import ContextVar

_CALLBACK = ContextVar('execution_progress', default=None)


def report_progress(message):
    callback = _CALLBACK.get()
    if callback is not None:
        callback(message)


@contextmanager
def execution_progress(callback):
    token = _CALLBACK.set(callback)
    try:
        yield
    finally:
        _CALLBACK.reset(token)
