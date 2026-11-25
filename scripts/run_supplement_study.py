#!/usr/bin/env python3
"""Run the supplement experiments without duplicating editing pipelines."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from harnessedit.experiments.extensions.cli import main

if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (ValueError, OSError, RuntimeError) as exc:
        log = getattr(exc, 'study_log', None)
        message = str(exc) if not log else str(exc).splitlines()[0][:240]
        print(f'[study/error] {message}' + (f'\nError details: {log}' if log else ''), file=sys.stderr)
        raise SystemExit(1)
