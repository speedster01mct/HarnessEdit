"""One throttled status line per study; detailed events go to the session log."""
from contextlib import contextmanager
import sys
import shutil
import threading
import time
import unicodedata

from harnessedit.diagnostics import LOGGER
from harnessedit.common.paths import atomic_json, read_json


GENERATOR_NAMES = {'qwen_image_edit_local': 'Qwen', 'flux2_klein_9b': 'FLUX'}
BENCHMARK_NAMES = {'risebench': 'RISE', 'geditbench': 'GEdit', 'krisbench': 'KRIS', 'imgedit': 'ImgEdit'}


def _fit_line(message, columns):
    def width(text):
        return sum(2 if unicodedata.east_asian_width(c) in {'W', 'F'} else 1 for c in text)
    limit = max(4, columns - 1)
    if width(message) <= limit:
        return message
    message = message.replace('Overall ', '').replace('Samples ', '').replace(' | ', ' ')
    if width(message) <= limit:
        return message
    result, used = [], 0
    for char in message:
        size = 2 if unicodedata.east_asian_width(char) in {'W', 'F'} else 1
        if used + size > limit - 3:
            break
        result.append(char)
        used += size
    return ''.join(result) + '...'


def task_key(generator, benchmark, label, stage=None):
    return f'{generator}/{benchmark}/{label}/stage-{stage}'


def work_plan(config, pools):
    units = {}
    for generator in config['generators']:
        benchmarks = config['benchmarks'] if config['study'] == 'tradeoff' else config['continual']['sequence']
        for stage, benchmark in enumerate(benchmarks, 1):
            labels = [*config.get('controls', []), *[f'lambda-{v:g}' for v in config['effective_lambdas']]] if config['study'] == 'tradeoff' else ['continual-online']
            for label in labels:
                number = stage if config['study'] == 'knowledge-adaptation' else None
                title = f'{GENERATOR_NAMES.get(generator, generator)} | {BENCHMARK_NAMES.get(benchmark, benchmark)}'
                if label.startswith('lambda-'):
                    title += f' | λ={label.removeprefix("lambda-")}'
                units[task_key(generator, benchmark, label, number)] = {'title': title, 'total': len(pools[benchmark])}
    return units


class StudyProgress:
    def __init__(self, path, name, units, *, verbose=False, interval_seconds=10, heartbeat_seconds=30, stream=None):
        self.path, self.name, self.units = path, name, units
        self.stream = stream if stream is not None else sys.stdout
        self.tty = self.stream.isatty() and not verbose
        self.lock, self.stop = threading.RLock(), threading.Event()
        self.started = time.monotonic()
        self.last_emit, self.last_save = float('-inf'), float('-inf')
        self.interval, self.heartbeat_seconds = interval_seconds, heartbeat_seconds
        self.status, self.phase_name, self.current = 'running', 'Preparing study', None
        self.thread, self.line_open, self.dirty = None, False, True
        self.states = {key: {'status': 'pending', 'completed': False, 'resolved': 0,
                            'valid': 0, 'phase': 'Waiting', 'active': {}} for key in units}
        self.seen = {key: {} for key in units}
        if path.is_file():
            saved = read_json(path)
            if saved.get('units') == units:
                for key, old in saved.get('tasks', {}).items():
                    if key in self.states:
                        self.states[key].update({k: old[k] for k in ('completed', 'valid', 'resolved') if k in old})
                        self.states[key]['status'] = 'cached' if old.get('completed') else 'pending'

    def __enter__(self):
        with self.lock:
            self._emit(force=True, newline=True)
        self.thread = threading.Thread(target=self._heartbeat, name='study-status', daemon=True)
        self.thread.start()
        return self

    def __exit__(self, kind, error, traceback):
        self.stop.set()
        if self.thread:
            self.thread.join()
        with self.lock:
            if kind is None:
                self.status = 'completed' if all(s['completed'] for s in self.states.values()) else 'incomplete'
            else:
                self.status = 'interrupted' if kind is KeyboardInterrupt else 'failed'
            self.phase_name = {'completed': 'Completed', 'incomplete': 'Incomplete',
                               'failed': 'Failed; see study.log', 'interrupted': 'Interrupted; resumable'}[self.status]
            self.current = None
            self._emit(force=True, newline=True)

    def _snapshot(self):
        return {'study': self.name, 'status': self.status, 'phase': self.phase_name, 'current': self.current,
                'wall_seconds': round(time.monotonic() - self.started, 1), 'units': self.units,
                'tasks': self.states, 'completed_tasks': sum(s['completed'] for s in self.states.values()),
                'total_tasks': len(self.units)}

    def _save(self, force=False):
        now = time.monotonic()
        if force or now - self.last_save >= 1:
            atomic_json(self.path, self._snapshot())
            self.last_save = now

    def _emit(self, *, force=False, newline=False, heartbeat=False):
        now = time.monotonic()
        if not force and not self.dirty and not heartbeat:
            return
        self._save(force)
        if not force and now - self.last_emit < self.interval:
            return
        noun = ' groups' if self.name == 'D' else ' stages'
        done = sum(s['completed'] for s in self.states.values())
        message = f'[{self.name}] Overall {done}/{len(self.units)}{noun}'
        if self.current is not None:
            state, unit = self.states[self.current], self.units[self.current]
            percent = 100 * state['resolved'] / unit['total'] if unit['total'] else 0
            message += f' | {unit["title"]} | Samples {state["resolved"]}/{unit["total"]} ({percent:.0f}%)'
            failures = state['resolved'] - state['valid']
            if failures:
                message += f' | Failed {failures}'
            message += f' | {state["phase"]}'
        else:
            message += f' | {self.phase_name}'
        if self.tty:
            message = _fit_line(message, shutil.get_terminal_size((120, 20)).columns)
            self.stream.write('\r\033[2K' + message + ('\n' if newline else ''))
            self.line_open = not newline
        else:
            self.stream.write(message + '\n')
        self.stream.flush()
        self.last_emit, self.dirty = now, False

    def phase(self, text, *, force=True):
        with self.lock:
            self.phase_name = text
            self.dirty = True
            self._emit(force=force, newline=force)
            LOGGER.debug(f'[phase] {text}')

    def _heartbeat(self):
        while not self.stop.wait(1):
            with self.lock:
                self._emit(heartbeat=time.monotonic() - self.last_emit >= self.heartbeat_seconds)

    @contextmanager
    def task(self, key):
        with self.lock:
            if self.current is not None:
                raise RuntimeError('D/E groups must run sequentially')
            self.current = key
            state = self.states[key]
            state.update(status='running', phase='Preparing requests', active={})
            self.dirty = True
            self._emit(force=True, newline=True)
            LOGGER.debug(f'[task/start] {key}')
        try:
            yield lambda event, **values: self.event(key, event, **values)
        except BaseException as exc:
            with self.lock:
                status = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
                state.update(status=status, completed=False, phase='Failed', active={})
                self.dirty = True
                self._emit(force=True, newline=True)
                self.current = None
                LOGGER.debug(f'[task/{status}] {key}: {exc}')
            raise
        else:
            with self.lock:
                state.update(status='completed', completed=True, phase='Done', active={})
                self.dirty = True
                self._emit(force=True, newline=True)
                self.current = None
                LOGGER.debug(f'[task/done] {key}')
                self._save(True)

    @staticmethod
    def _stage(message):
        if 'Probe' in message:
            return 'Online probe'
        if 'distill' in message or 'committing cases' in message:
            return 'Updating memory'
        if 'feedback committed' in message:
            return 'Memory committed'
        if 'waiting' in message:
            return 'Waiting for results'
        if 'editing' in message or 'dispatch=' in message:
            return 'Editing and judging'
        return message

    def event(self, key, event, **values):
        with self.lock:
            state = self.states[key]
            if event == 'resume':
                self.seen[key] = {r['sample_id']: r['status'] == 'completed' and bool(r.get('judge_valid'))
                                  for r in values['rows'] if r['status'] != 'pending'}
                state['phase'] = 'Checking saved results'
                LOGGER.debug(f'[resume] {key}: {len(self.seen[key])} cached results')
            elif event == 'sample-start':
                state['active'][values['sample_id']] = values.get('worker')
                state['phase'] = 'Editing and judging'
                LOGGER.debug(f'[sample/start] {key}: {values}')
            elif event == 'sample-done':
                row = values['row']
                if row['status'] != 'pending':
                    self.seen[key][row['sample_id']] = row['status'] == 'completed' and bool(row.get('judge_valid'))
                else:
                    self.seen[key].pop(row['sample_id'], None)
                state['active'].pop(row['sample_id'], None)
                LOGGER.debug(f'[sample/done] {key}: {row}')
            elif event == 'stage':
                state['phase'] = self._stage(values['message'])
                LOGGER.debug(f'[stage] {key}: {values["message"]}')
            else:
                raise ValueError(f'unknown study progress event: {event}')
            state.update(resolved=len(self.seen[key]), valid=sum(self.seen[key].values()))
            self.dirty = True
            self._emit()
