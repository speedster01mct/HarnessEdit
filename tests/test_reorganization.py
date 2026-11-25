"""Architectural boundaries and new experiment contracts; no live model calls."""
import ast
import copy
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from harnessedit.common.identity import method_configuration
from harnessedit.common.paths import atomic_json, digest, read_json
from harnessedit.config import ConfigError, load_mapping, load_project_config
from harnessedit.experiments.ablations import MEMORY_VARIANTS, configure_memory
from harnessedit.experiments.profiles import run
from tests.helpers import ROOT
from tests import test_experiment_suite as suite


class ArchitectureTests(unittest.TestCase):
    def test_runtime_and_services_do_not_import_experiment_or_training_jobs(self):
        package = ROOT / 'src/harnessedit'
        areas = ['common', 'runtime', 'profile', 'router', 'workflows', 'primitives',
                 'memory', 'knowledge', 'backends', 'serving', 'judging']
        for area in areas:
            for path in (package / area).rglob('*.py'):
                for node in ast.walk(ast.parse(path.read_text())):
                    imports = ([node.module or ''] if isinstance(node, ast.ImportFrom)
                               else [n.name for n in node.names] if isinstance(node, ast.Import) else [])
                    for name in imports:
                        self.assertFalse(name.startswith(('harnessedit.experiments', 'harnessedit.training', 'editrouter')),
                                         f'{path}: {name}')

    def test_all_profiles_declare_their_own_scope(self):
        main = load_mapping(ROOT / 'configs/experiments/main.yaml')
        self.assertNotIn('mlp-router', main['methods'])
        self.assertNotIn('warm-online-quality', main['methods'])
        for kind in ['router', 'memory', 'objective', 'online']:
            profile = load_mapping(ROOT / f'configs/experiments/ablations/{kind}.yaml')
            self.assertEqual(profile['category'], 'ablation')
            self.assertIn(f'ablations/{kind}', profile['output_root'])
        for name in ['tradeoff', 'continual']:
            profile = load_mapping(ROOT / f'configs/experiments/extensions/{name}.yaml')
            self.assertEqual(len(profile['services']['vlm_gpus']), 4)
            self.assertEqual(len(profile['services']['generator_gpus']), 2)
            self.assertEqual(profile['services']['judge_gpus'], [4, 5])
            self.assertEqual(profile['seed'], 0)

    def test_vendored_prompts_keep_their_source_hashes(self):
        folder = ROOT / 'src/harnessedit/baselines/prompts'
        for source in read_json(folder / 'sources.json').values():
            if isinstance(source, dict) and 'file' in source:
                self.assertEqual(digest((folder / source['file']).read_bytes()), source['sha256'])


class MemoryPolicyTests(unittest.TestCase):
    def test_all_four_read_policies_are_explicit_and_do_not_mutate_m0_config(self):
        base = load_project_config(ROOT / 'configs')
        before = copy.deepcopy(base.default)
        identities = set()
        for variant, flags in MEMORY_VARIANTS.items():
            cfg = configure_memory(base, variant)
            memory = cfg.default['routing']['experience']
            self.assertEqual((memory['use_cases'], memory['use_principles']), flags)
            self.assertEqual(memory['distillation'], before['routing']['experience']['distillation'])
            identities.add(digest(method_configuration(cfg)))
        self.assertEqual(len(identities), 4)
        self.assertEqual(base.default, before)

    def test_unknown_memory_policy_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'unknown memory variant'):
            configure_memory(load_project_config(ROOT / 'configs'), 'typo')


class MemoryDispatchTests(unittest.TestCase):
    setUp = suite.SuiteTests.setUp
    snapshot = suite.SuiteTests.snapshot
    run_suite = suite.SuiteTests.run_suite

    def test_resolved_memory_configuration_reaches_the_common_runner(self):
        self.snapshot(suite.GENERATORS[0])
        identities = []
        for variant in MEMORY_VARIANTS:
            result = self.run_suite(generator=suite.GENERATORS[0], benchmarks=['risebench'],
                methods=['warm-frozen'], memory_variant=variant)
            cfg = self.calls[-1]['run_config']
            memory = cfg.default['routing']['experience']
            self.assertEqual((memory['use_cases'], memory['use_principles']), MEMORY_VARIANTS[variant])
            identities.append(result['jobs'][0]['spec']['method_identity'])
        self.assertEqual(len(set(identities)), 4)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / 'outputs')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / 'run'
        self.calls = []
        def execute(**kwargs):
            self.calls.append(kwargs)
            return {'jobs': [{'status': 'planned' if kwargs['dry_run'] else 'completed'}], 'reports': {}}
        self.mock = patch('harnessedit.experiments.profiles.recipes.run', side_effect=execute)
        self.mock.start()
        self.addCleanup(self.mock.stop)

    def invoke(self, profile='main', **kwargs):
        return run(profile, generators=['qwen_image2.1'], benchmarks=['risebench'],
                   results_root=self.root, **kwargs)

    def test_memory_dry_run_has_four_isolated_arms_without_writing(self):
        result = self.invoke('ablations/memory', methods=['warm-frozen'], dry_run=True)
        self.assertEqual(result['status'], 'dry_run')
        self.assertEqual({c['memory_variant'] for c in self.calls}, set(MEMORY_VARIANTS))
        self.assertEqual(len({str(c['results_root']) for c in self.calls}), 4)
        self.assertFalse(self.root.exists())
        self.assertEqual(result['model_calls'], 0)

    def test_online_seeds_have_separate_plans_and_memory_roots(self):
        self.invoke('ablations/online', dry_run=True)
        self.assertEqual([c['seed'] for c in self.calls], [0, 1, 2])
        self.assertEqual(len({str(c['results_root']) for c in self.calls}), 3)

    def test_changed_recipe_cannot_overwrite_existing_run(self):
        self.invoke(methods=['direct'])
        self.assertEqual(read_json(self.root / 'state.json')['status'], 'completed')
        with self.assertRaisesRegex(ValueError, 'run definition changed'):
            self.invoke(methods=['warm-online-full'])

    def test_incomplete_jobs_are_not_reported_as_complete(self):
        self.mock.stop()
        with patch('harnessedit.experiments.profiles.recipes.run', return_value={'jobs': [{'status': 'completed_with_errors'}]}):
            result = self.invoke(methods=['direct'])
        self.assertEqual(result['status'], 'incomplete')
        self.assertEqual(read_json(self.root / 'state.json')['status'], 'incomplete')

    def test_report_only_uses_saved_definition_without_loading_runtime(self):
        self.invoke(methods=['direct'])
        with patch('harnessedit.experiments.profiles.load_project_config', side_effect=AssertionError('must not reload runtime')), \
             patch('harnessedit.experiments.profiles.recorded_jobs', return_value=[{'status': 'incomplete'}]):
            result = self.invoke(report_only=True)
        self.assertEqual(result['status'], 'incomplete')
        self.assertTrue(self.calls[-1]['report_only'])

    def test_main_rejects_unregistered_method_and_wrong_memory_scope(self):
        for kwargs in [{'methods': ['atr']}, {'memory_variants': ['cases']}]:
            with self.assertRaises(ValueError):
                self.invoke(dry_run=True, **kwargs)
        self.assertEqual(self.calls, [])


class MachineConfigTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.local = Path(self.temp.name) / 'local.yaml'
        self.env = patch.dict(os.environ, {'HARNESS_EDIT_LOCAL_CONFIG': str(self.local)})
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_deployment_paths_do_not_change_semantic_method_identity(self):
        before = load_project_config(ROOT / 'configs')
        self.local.write_text('paths:\n  models_root: /different/weights\n  benchmarks_root: /different/data\n')
        after = load_project_config(ROOT / 'configs')
        self.assertTrue(after.generators['qwen_image2.1']['model_path'].startswith('/different/weights'))
        self.assertEqual(method_configuration(before), method_configuration(after))
        self.assertEqual(load_mapping(ROOT / 'configs/benchmarks/risebench.yaml')['benchmarks_root'], '/different/data')

    def test_local_config_cannot_silently_change_routing_protocol(self):
        self.local.write_text('default:\n  routing:\n    utility:\n      latency_weight: 999\n')
        with self.assertRaises(ConfigError):
            load_project_config(ROOT / 'configs')

    def test_service_preset_cycles_are_rejected(self):
        a, b = Path(self.temp.name) / 'a.yaml', Path(self.temp.name) / 'b.yaml'
        a.write_text(f'services:\n  preset: {b}\n')
        b.write_text(f'services:\n  preset: {a}\n')
        with self.assertRaisesRegex(ConfigError, 'reference cycle'):
            load_mapping(a)
