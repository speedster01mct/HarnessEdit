"""Native Online windows and across-run sample standard deviation."""
import csv
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from harnessedit.common.paths import atomic_json, atomic_text
from harnessedit.reporting.curves import generate


class CurveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def source(self, seed, mode, outcomes, seconds):
        folder = self.root / f'default/seed-{seed}/runs/risebench/qwen/{mode}/fixture'
        samples = [{'sample_id': f's{i}'} for i in range(len(outcomes))]
        atomic_json(folder / 'manifest.json', {'benchmark': 'risebench', 'generator_id': 'qwen',
            'mode': mode, 'objective': 'full', 'seeds': [seed], 'samples': samples,
            'evaluation_context_id': 'native-fixture'})
        rows = []
        for index, outcome in enumerate(outcomes):
            result = f'runs/seed-{seed}/s{index}/result.json'
            atomic_json(folder / result, {'primary': True})
            atomic_json((folder / result).with_name('judge.json'), {'evaluation': {
                'valid': True, 'evaluation_context_id': 'native-fixture', 'metrics': {'accuracy': outcome}}})
            rows.append({'seed': seed, 'sample_id': f's{index}', 'order_index': index,
                'status': 'completed', 'judge_valid': True, 'category': 'logical_reasoning',
                'result_path': result, 'method_seconds': seconds, 'clock': 'editing_active'})
        atomic_text(folder / 'sample_results.jsonl', ''.join(json.dumps(row) + '\n' for row in rows))
        return folder

    def test_windows_use_primary_outputs_and_paired_direct_latency(self):
        self.source(0, 'direct', [0]*4, 2)
        self.source(1, 'direct', [0]*4, 3)
        self.source(0, 'warm-frozen', [0, 0, 1, 1], 4)
        self.source(1, 'warm-frozen', [1, 0, 1, 1], 6)
        with patch('harnessedit.serving.pool.check_services', side_effect=AssertionError('reports cannot contact models')):
            result = generate(self.root, window=2, stride=2)
        with Path(result['curves']).open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 2)
        self.assertEqual(float(rows[0]['quality_mean']), 25)
        self.assertAlmostEqual(float(rows[0]['quality_sd']), math.sqrt(1250))
        self.assertEqual(float(rows[0]['relative_latency_mean']), 2)
        self.assertEqual(int(rows[0]['std_ddof']), 1)
        self.assertEqual(result['incomplete_sources'], [])

    def test_one_run_has_no_invented_standard_deviation_or_direct_baseline(self):
        self.source(0, 'warm-online', [1, 1], 4)
        result = generate(self.root, window=2, stride=1)
        with Path(result['curves']).open() as file:
            row = next(csv.DictReader(file))
        self.assertEqual(row['quality_sd'], '')
        self.assertEqual(row['relative_latency_mean'], '')

    def test_incomplete_records_are_reported_as_missing_sources(self):
        folder = self.source(0, 'warm-online', [1, 0], 4)
        atomic_text(folder / 'sample_results.jsonl', '')
        result = generate(self.root, window=2, stride=1)
        self.assertEqual(len(result['incomplete_sources']), 1)
        self.assertEqual(result['windows'], 0)

    def test_online_gain_uses_jointly_valid_request_pairs(self):
        self.source(0, 'warm-frozen', [0, 1, 0, 1], 4)
        online = self.source(0, 'warm-online', [1, 0, 1, 1], 5)
        rows = [json.loads(line) for line in (online / 'sample_results.jsonl').read_text().splitlines()]
        rows[1]['judge_valid'] = False
        atomic_text(online / 'sample_results.jsonl', ''.join(json.dumps(row) + '\n' for row in rows))
        result = generate(self.root, window=2, stride=2)
        with Path(result['paired']['curves']).with_name('online_paired_windows.csv').open() as file:
            windows = list(csv.DictReader(file))
        self.assertEqual([int(row['paired_samples']) for row in windows], [1, 2])
        self.assertEqual([float(row['delta']) for row in windows], [100, 50])
        self.assertEqual(result['paired']['samples'], 3)

    def test_window_latency_uses_matching_direct_requests(self):
        direct = self.source(0, 'direct', [0, 0], 2)
        rows = [json.loads(line) for line in (direct / 'sample_results.jsonl').read_text().splitlines()]
        rows[1]['method_seconds'] = 100
        atomic_text(direct / 'sample_results.jsonl', ''.join(json.dumps(row) + '\n' for row in rows))
        self.source(0, 'warm-frozen', [1, 1], 4)
        result = generate(self.root, window=1, stride=1)
        with Path(result['curves']).with_name('online_windows.csv').open() as file:
            windows = list(csv.DictReader(file))
        self.assertEqual([float(row['relative_latency']) for row in windows], [2, .04])
