"""Quiet display, exact Online work plans and resumable sample accounting."""
from concurrent.futures import ThreadPoolExecutor
import copy
import io
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from harnessedit.diagnostics import detail, study_log
from harnessedit.common.paths import read_json
from harnessedit.experiments.extensions.progress import StudyProgress, task_key, work_plan


class StudyProgressTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.path = self.root / 'progress.json'

    def row(self, key, valid=True, status='completed'):
        return {'sample_id': key, 'status': status, 'judge_valid': valid, 'selected_workflow': 'DirectPE',
                'method_seconds': 12, 'queue_seconds': 99, 'judge_seconds': 40}

    def test_only_twenty_lambda_conditions_and_eight_continual_stages(self):
        config = {'study': 'tradeoff', 'generators': ['qwen', 'flux'], 'benchmarks': ['risebench', 'geditbench'],
                  'effective_lambdas': [0, .01125, .0225, .045, .09], 'seed': 0}
        units = work_plan(config, {'risebench': range(3), 'geditbench': range(7)})
        self.assertEqual(len(units), 20)
        self.assertEqual(sum(u['total'] for u in units.values()), 100)
        self.assertIn(task_key('qwen', 'risebench', 'lambda-0.0225'), units)
        self.assertFalse(any('dev' in k or 'direct' in k for k in units))
        config = {'study': 'knowledge-adaptation', 'generators': ['qwen', 'flux'], 'seed': 0,
                  'continual': {'sequence': ['a', 'b', 'c', 'd']}}
        units = work_plan(config, {k: range(i + 1) for i, k in enumerate('abcd')})
        self.assertEqual(len(units), 8)
        self.assertEqual(sum(u['total'] for u in units.values()), 20)
        self.assertFalse(any('reset' in k or 'order' in k for k in units))

    def test_counts_deduplicate_cached_results_without_rewriting_cost(self):
        units = {'task': {'title': 'Qwen | RISE | λ=0.0225', 'total': 2}}
        first, second = self.row('a'), self.row('b', valid=False, status='failed')
        original = copy.deepcopy(first)
        with patch('sys.stdout', new_callable=io.StringIO):
            with StudyProgress(self.path, 'D', units) as tracker:
                with tracker.task('task') as progress:
                    progress('resume', rows=[first, self.row('pending', status='pending')])
                    progress('sample-done', row=first)
                    progress('sample-done', row=first)
                    progress('sample-done', row=second)
                    self.assertEqual(tracker.states['task']['valid'], 1)
                    self.assertEqual(tracker.states['task']['resolved'], 2)
                    progress('sample-done', row=self.row('b'))
                    progress('stage', message='Exporting memory')
                    self.assertEqual(tracker._snapshot()['completed_tasks'], 0)
        saved = read_json(self.path)
        self.assertEqual(saved['completed_tasks'], 1)
        self.assertEqual(saved['tasks']['task']['valid'], 2)
        self.assertNotIn('valid_samples', saved)
        self.assertEqual(first, original)
        restored = StudyProgress(self.path, 'D', units)
        self.assertTrue(restored.states['task']['completed'])
        self.assertEqual(restored.states['task']['valid'], 2)

    def test_sample_threads_are_safe_but_groups_cannot_overlap(self):
        units = {key: {'title': key, 'total': 20} for key in ('first', 'second')}
        with patch('sys.stdout', new_callable=io.StringIO):
            with StudyProgress(self.path, 'E', units) as tracker:
                with tracker.task('first') as progress:
                    with self.assertRaisesRegex(RuntimeError, 'sequentially'):
                        with tracker.task('second'):
                            pass
                    with ThreadPoolExecutor(max_workers=8) as pool:
                        futures = [pool.submit(progress, 'sample-done', row=self.row(str(index))) for index in range(20)]
                        for future in futures:
                            future.result()
        saved = read_json(self.path)
        self.assertEqual(saved['tasks']['first']['valid'], 20)
        self.assertEqual(saved['completed_tasks'], 1)

    def test_feedback_or_export_failure_does_not_complete_stage(self):
        units = {'task': {'title': 'online', 'total': 1}}
        with patch('sys.stdout', new_callable=io.StringIO):
            with self.assertRaisesRegex(RuntimeError, 'export failed'):
                with StudyProgress(self.path, 'E', units) as tracker:
                    with tracker.task('task') as progress:
                        progress('sample-done', row=self.row('a'))
                        progress('stage', message='Exporting memory')
                        raise RuntimeError('export failed')
        saved = read_json(self.path)
        self.assertEqual(saved['tasks']['task']['valid'], 1)
        self.assertEqual(saved['completed_tasks'], 0)
        self.assertEqual(saved['status'], 'failed')

    def test_default_output_is_throttled_and_hides_sample_details(self):
        units = {'task': {'title': 'Qwen | RISE | λ=0.0225', 'total': 20}}
        output = io.StringIO()
        with patch('harnessedit.experiments.extensions.progress.time.monotonic', return_value=100.):
            with StudyProgress(self.path, 'D', units, stream=output) as tracker:
                with tracker.task('task') as progress:
                    for index in range(20):
                        progress('sample-start', sample_id=f'private-id-{index}', order=index, worker=2)
                        progress('sample-done', row=self.row(f'private-id-{index}'))
                    progress('stage', message='committing cases and distilling principles')
                    self.assertLessEqual(len(output.getvalue().splitlines()), 2)
                    with patch('harnessedit.experiments.extensions.progress.time.monotonic', return_value=140.):
                        tracker._emit(heartbeat=True)
        text = output.getvalue()
        self.assertIn('Samples 20/20', text)
        self.assertIn('Updating memory', text)
        self.assertNotIn('private-id', text)
        self.assertNotIn('valid_samples', text)
        self.assertNotIn('worker', text)
        self.assertLessEqual(len(text.splitlines()), 5)

    def test_details_go_to_unique_session_log_and_verbose_is_opt_in(self):
        with patch('sys.stdout', new_callable=io.StringIO) as output:
            with study_log(self.root) as first:
                detail('private sample details')
            self.assertEqual(output.getvalue(), '')
            with study_log(self.root, verbose=True) as second:
                detail('verbose sample details')
        self.assertNotEqual(first, second)
        self.assertIn('private sample details', first.read_text())
        self.assertIn('verbose sample details', output.getvalue())
