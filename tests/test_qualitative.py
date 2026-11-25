"""Qualitative entrypoint boundaries, using mocks only; no models or HTTP."""
from contextlib import nullcontext
import argparse
import copy
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from harnessedit.common.paths import atomic_json, read_json
import harnessedit.experiments.qualitative as cases
import harnessedit.serving.qualitative as services
from tests.helpers import ROOT, image_bytes, request


class QualitativeTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.manifest = self.root / 'pool.json'
        self.pool = {'kind': 'qualitative', 'status': 'ready', 'config_dir': str(ROOT / 'configs'),
            'external_settings': str(ROOT / 'configs/runtime/external_baselines.yaml'),
            'generator': [{'base_url': 'http://generator/v1', 'devices': '0', 'model': 'Qwen-Image-2.1',
                           'generator_id': services.GENERATOR}],
            'vlm': [{'base_url': 'http://vlm/v1', 'devices': '3', 'model': 'Qwen3.5-9B'}],
            'judge': [{'base_url': 'http://judge/v1', 'devices': '4', 'model': 'Qwen3.8-27B'}],
            'prompt_enhancer': [
                {'base_url': 'http://pe/v1', 'devices': '1', 'method': 'qwen-edit-pe', 'model': 'Qwen-Image-2.1-PE-I2I'},
                {'base_url': 'http://thinker/v1', 'devices': '2', 'method': 'editthinker', 'model': 'EditThinker-8B'}]}
        atomic_json(self.manifest, self.pool)

    def config(self, method='direct'):
        with services.bind_services(self.manifest):
            return cases.prepare_config(self.pool, method, 7)

    def test_methods_and_prompt_contract(self):
        for supplied, expected in [('reasonpe', 'reasonpe'), ('ReasonedPE', 'reasonpe'),
                                   ('qwen-edit-pe', 'qwenpei2i'), ('direct', 'direct')]:
            self.assertEqual(cases.method_name(supplied), expected)
        for method in cases.METHODS:
            args = cases.parser().parse_args(['--image', 'image.png', '--prompt', 'Edit it.', '--method', method])
            self.assertEqual(args.method, method)
        with self.assertRaises(SystemExit), patch('sys.stderr', new_callable=io.StringIO):
            cases.parser().parse_args(['--image', 'image.png', '--prompt', 'x', '--prompt-file', 'p.txt', '--method', 'direct'])

    def test_service_binding_overrides_and_restores_inherited_study_endpoints(self):
        previous = {'EDITROUTER_SERVICE_GROUP': '5', 'EDITROUTER_VLM_BASE_URL': 'http://study/v1',
                    'EDITROUTER_SERVICE_MANIFEST': 'another-pool.json'}
        with patch.dict(os.environ, previous):
            config = self.config('reasonpe')
            self.assertEqual(config.default['mllm']['base_url'], 'http://vlm/v1')
            self.assertEqual(config.generators[services.GENERATOR]['base_url'], 'http://generator/v1')
            for name, value in previous.items():
                self.assertEqual(os.environ[name], value)
        routing = config.default['routing']
        self.assertIsNone(routing['experience']['snapshot'])
        self.assertFalse(routing['experience']['use_cases'])
        self.assertFalse(routing['experience']['use_principles'])
        self.assertFalse(routing['latency']['observe'])
        self.assertEqual(config.default['benchmark_seed'], 7)

    def test_specialists_do_not_share_urls_or_use_worker_vlm(self):
        for method, url, model in [('qwenpei2i', 'http://pe/v1', 'Qwen-Image-2.1-PE-I2I'),
                                    ('editthinker', 'http://thinker/v1', 'EditThinker-8B')]:
            config = self.config(method)
            self.assertEqual(config.default['external_baseline']['base_urls'], [url])
            self.assertEqual(config.default['external_baseline']['model'], model)
            with patch.object(cases, 'check_entry') as health, patch.object(cases.baselines, 'check_service'):
                cases.check_required_services(config, self.pool, method)
            self.assertEqual([call.args[0]['base_url'] for call in health.call_args_list],
                             ['http://generator/v1', url])

    def test_direct_never_builds_framework_or_calls_rewriter(self):
        config = self.config()
        with patch.object(cases, 'build_runtime', side_effect=AssertionError('No profiler/Judge for Direct')), \
             patch.object(cases, 'GeneratorNode'), patch.object(cases, 'build_generator_backend'), \
             patch.object(cases, 'direct_edit', return_value=({}, {})) as direct, \
             patch('harnessedit.baselines.prompt_edit.rewrite', side_effect=AssertionError('No rewrite')):
            cases.execute_case(request(), config, 'direct', self.root, 7, Mock())
        self.assertIsNone(direct.call_args.kwargs['prompt'])
        self.assertEqual(direct.call_args.kwargs['seed'], 7)
        self.assertNotIn('evaluator', direct.call_args.kwargs)

    def test_fixed_workflow_uses_manual_path_without_final_judge(self):
        config = self.config('reasonpe')
        runtime = Mock()
        profiled = SimpleNamespace(task_profile='profile', task_analysis='analysis', signature_result='signature')
        runtime.analyze.return_value = profiled, 'buckets'
        runtime.execute_analyzed.return_value = SimpleNamespace(payload={}, paths={})
        with patch.object(cases, 'build_runtime', return_value=runtime):
            cases.execute_case(request(), config, 'reasonpe', self.root, 7, Mock())
        self.assertEqual(runtime.router.manual_decision.call_args.args[-1], 'ReasonedPE')
        runtime.router.select.assert_not_called()
        self.assertFalse(runtime.execute_analyzed.call_args.kwargs['evaluate_outcome'])

    def test_generation_failure_is_saved_without_closing_services(self):
        image = self.root / 'source.png'
        image.write_bytes(image_bytes())
        args = cases.parser().parse_args(['--image', str(image), '--prompt', 'Make it blue.',
            '--method', 'direct', '--case-name', 'example', '--output-root', str(self.root / 'output')])
        with patch.object(cases, 'resolve_manifest', return_value=(self.manifest, self.pool)), \
             patch.object(cases, 'check_required_services'), \
             patch.object(cases, 'execute_case', side_effect=RuntimeError('Generator disconnected')), \
             patch.object(services, 'stop_service_groups', side_effect=AssertionError('Case must not stop models')), \
             patch('sys.stdout', new_callable=io.StringIO), patch('sys.stderr', new_callable=io.StringIO):
            self.assertEqual(cases.run(args), 1)
        folder = next((self.root / 'output/example/direct').iterdir())
        self.assertEqual(read_json(folder / 'summary.json')['status'], 'failed')
        self.assertEqual(read_json(folder / 'result.json')['execution']['status'], 'failed')
        self.assertIn('Generator disconnected', (folder / 'run.log').read_text())
        self.assertFalse((folder / 'final_image.png').exists())

    def test_eight_card_plan_preserves_all_three_primary_pools(self):
        args = SimpleNamespace(config_dir=ROOT / 'configs', external_settings=ROOT / 'configs/runtime/external_baselines.yaml',
            host='127.0.0.1', gpus=services.parse_gpus('0,1,2,3,4,5,6,7'), generator_port=8008,
            qwenpe_port=8079, editthinker_port=8099, vlm_port=8011, judge_port=8051)
        with services.bind_services(self.root / 'unpublished.json'):
            plans = services.service_plan(args)
        self.assertEqual([p['entry']['devices'] for p in plans], ['0','1','2','3','4','5','6','7','0','1'])
        self.assertEqual([p['role'] for p in plans], ['vlm']*4 + ['judge']*2 + ['generator']*2 + ['prompt_enhancer']*2)
        self.assertEqual({p['entry']['model'] for p in plans[:4]}, {'Qwen3.5-9B'})
        self.assertEqual({p['entry']['model'] for p in plans[4:6]}, {'Qwen3.8-27B'})
        self.assertEqual(plans[6]['command'][plans[6]['command'].index('--load-mode') + 1], 'single')
        self.assertEqual(len({p['port'] for p in plans}), 10)
        with self.assertRaises(argparse.ArgumentTypeError):
            services.parse_gpus('0,00,2,3,4,5,6,7')

    def test_manifest_is_not_discovered_from_benchmark_pool(self):
        with patch.object(services, 'active_path', return_value=self.root / 'missing.json'), \
             patch.dict(os.environ, {'EDITROUTER_SERVICE_MANIFEST': str(self.manifest)}):
            with self.assertRaisesRegex(FileNotFoundError, 'Start scripts/run_qualitative_service.sh'):
                services.resolve_manifest()
        self.pool['status'] = 'stopped'
        atomic_json(self.manifest, self.pool)
        with self.assertRaisesRegex(ValueError, 'not ready'):
            services.resolve_manifest(self.manifest)

    def test_health_rejects_wrong_specialized_method(self):
        entry = self.pool['prompt_enhancer'][1]
        health = {'model': 'EditThinker-8B', 'visible_devices': '2', 'prompt_enhancer_method': 'qwen-edit-pe'}
        response = Mock(status=200)
        response.read.return_value = json.dumps(health).encode()
        opener = Mock()
        opener.open.return_value.__enter__ = Mock(return_value=response)
        opener.open.return_value.__exit__ = Mock(return_value=False)
        with patch.object(services, 'build_opener', return_value=opener):
            with self.assertRaisesRegex(ValueError, 'specialized model method mismatch'):
                services.check_entry(entry)

    def test_launcher_interrupt_stops_only_owned_children_and_removes_pointer(self):
        weights = self.root / 'weights'
        weights.mkdir()
        plans = [{'role': role, 'label': f'{role}_{index}', 'entry': {**copy.deepcopy(entry), 'model_path': str(weights)},
                  'port': 10000 + index, 'command': ['not-executed']}
                 for index, (role, entry) in enumerate([
                     ('generator', self.pool['generator'][0]), ('prompt_enhancer', self.pool['prompt_enhancer'][0]),
                     ('prompt_enhancer', self.pool['prompt_enhancer'][1]), ('vlm', self.pool['vlm'][0]), ('judge', self.pool['judge'][0])])]
        children = [Mock(pid=10000 + i) for i in range(5)]
        for child in children:
            child.poll.return_value = None
        pointer = self.root / 'active.json'
        args = SimpleNamespace(log_root=self.root / 'services', config_dir=ROOT / 'configs',
            external_settings=ROOT / 'configs/runtime/external_baselines.yaml', host='127.0.0.1',
            gpus=['0', '1', '2', '3'], max_used_memory_mib=1024, startup_timeout=30)
        with patch.object(services, 'active_path', return_value=pointer), \
             patch.object(services, 'file_lease', side_effect=lambda *a, **k: nullcontext()), \
             patch.object(services, 'service_plan', return_value=plans), patch.object(services, 'check_free_gpus'), \
             patch.object(services.socket, 'socket'), patch.object(services, 'check_entry'), \
             patch.object(services.subprocess, 'Popen', side_effect=children), \
             patch.object(services.signal, 'signal'), patch.object(services.time, 'sleep', side_effect=KeyboardInterrupt), \
             patch('harnessedit.baselines.check_service'), \
             patch.object(services, 'stop_service_groups') as stop, \
             patch('sys.stdout', new_callable=io.StringIO):
            services.launch(args)
        stop.assert_called_once_with([child.pid for child in children])
        self.assertFalse(pointer.exists())
        manifest = next((self.root / 'services').rglob('pool.json'))
        self.assertEqual(read_json(manifest)['status'], 'stopped')


if __name__ == '__main__':
    unittest.main()
