"""Detailed study logs; ordinary entrypoints retain their existing console output."""
from contextlib import contextmanager
from datetime import datetime, timezone
import logging
import os
import sys
import uuid


LOGGER = logging.getLogger('harnessedit.study')


def detail(message, *, flush=True):
    if LOGGER.handlers:
        LOGGER.debug(message)
    else:
        print(message, flush=flush)


@contextmanager
def study_log(root, *, verbose=False, log_path=None):
    session = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S') + f'-{os.getpid()}-{uuid.uuid4().hex[:8]}'
    path = log_path if log_path is not None else root / 'logs' / session / 'study.log'
    path.parent.mkdir(parents=True, exist_ok=True)
    old = LOGGER.handlers[:], LOGGER.level, LOGGER.propagate
    file_handler = logging.FileHandler(path, encoding='utf-8', delay=False)
    file_handler.setFormatter(logging.Formatter('%(asctime)s %(levelname)s [%(threadName)s] %(message)s'))
    handlers = [file_handler]
    if verbose:
        handlers.append(logging.StreamHandler(sys.stdout))
    LOGGER.handlers, LOGGER.propagate = handlers, False
    LOGGER.setLevel(logging.DEBUG)
    try:
        yield path
    except BaseException:
        LOGGER.exception('Study interrupted or failed')
        raise
    finally:
        for handler in handlers:
            handler.close()
        LOGGER.handlers, LOGGER.propagate = old[0], old[2]
        LOGGER.setLevel(old[1])
