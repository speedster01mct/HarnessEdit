"""Supplement experiment invariants; no downloads, model services or GPU required."""
from contextlib import nullcontext
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import copy
import csv
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from harnessedit.config import load_project_config, load_mapping
from harnessedit.common.paths import atomic_json, atomic_text, digest, read_json
from harnessedit.experiments.options import StudyRunOptions
from harnessedit.experiments.extensions.selections import load_pool
from harnessedit.experiments.extensions.common import Study, timing_reference, pinned
from harnessedit.reporting.studies import generate
from harnessedit.memory.snapshot import export_deployment_snapshot, load_deployment_snapshot
from harnessedit.memory.knowledge import write_snapshot
from harnessedit.router.latency import LatencyModel
from tests.helpers import ROOT
from tests.test_memory_retrieval import record, rule


def sample(key, hashes=None, category='objects'):
    return SimpleNamespace(sample_id=key, instruction='edit ' + key,
        provenance={'image_sha256s': hashes or [key], 'sample_digest': key}, evaluation_context={'category': category})


class StudyTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(dir=ROOT / 'data')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def memory(self):
        rows = [record('one', 'replace the car'), record('two', 'recolor the shirt')]
        folder = self.root / 'source'
        atomic_text(folder / 'trajectories.jsonl', ''.join(json.dumps(r) + '\n' for r in rows))
        atomic_json(folder / 'knowledge.json', {'memory_kind': 'distilled_experience',
            'identity': 'known', 'rules': [rule('p', ['one'])]})
        write_snapshot(folder / 'snapshot.json', trajectories=folder / 'trajectories.jsonl', knowledge=folder / 'knowledge.json')
        return folder

    def test_lambda_override_and_seed_contract(self):
        base = load_project_config(ROOT / 'configs')
        settings = {'experiment': {'routing_cost_scale': .75}}
        options = StudyRunOptions(('x',), order_seed=2, generation_seed=42, effective_lambda=.0225,
                                  latency_reference={'stages': {}}, read_only_audit=True)
        options.configure(base, settings)
        self.assertEqual(settings['experiment']['routing_cost_scale'], 1)
        self.assertEqual(base.default['routing']['utility']['latency_weight'], .0225)
        self.assertFalse(base.default['routing']['latency']['observe'])
        self.assertEqual(options.metadata()['sample_ids'], ['x'])
        for invalid in (True, float('nan'), float('inf'), -1):
            with self.assertRaises(ValueError):
                replace(options, effective_lambda=invalid)
        with self.assertRaises(ValueError):
            replace(options, flush_principles=True)
        with self.assertRaises(ValueError):
            replace(options, sample_ids=('x', 'x'))

    def test_explicit_selection_bypasses_old_subset_without_unknown_ids(self):
        samples = [sample('a'), sample('b')]
        options = StudyRunOptions(('b',))
        self.assertEqual(options.select(samples), [samples[1]])
        with self.assertRaises(ValueError):
            options.select([samples[0]])

    def test_pool_obeys_each_native_yaml_and_preserves_unsampled_cache(self):
        from harnessedit.common.sampling import select_test_subset
        all_samples = [sample(f's{i:03}') for i in range(200)]
        dataset = SimpleNamespace(
            load_dataset=lambda *args: (all_samples, {'native': True}, self.root),
            split_dataset=lambda rows, *args: ([], rows, {}), select_test_subset=select_test_subset)
        cache = {}
        with patch('harnessedit.experiments.extensions.selections.adapter', return_value=(dataset,)):
            for benchmark in ('imgedit', 'risebench', 'krisbench', 'geditbench'):
                original = load_mapping(ROOT / f'configs/benchmarks/{benchmark}.yaml')
                expected, _ = select_test_subset(all_samples, original)
                rows, settings, _ = load_pool(benchmark, cache=cache)
                self.assertEqual(settings['test_subset'], original['test_subset'])
                self.assertEqual([s.sample_id for s in rows], [s.sample_id for s in expected])
                self.assertEqual(len(cache[benchmark][0]), 200)
        with self.assertRaisesRegex(ValueError, 'configs/benchmarks'):
            load_pool('risebench', {'fraction': 1.0})

    def test_continual_is_eight_stages_with_local_m0_and_cross_benchmark_carry(self):
        from harnessedit.experiments.extensions.continual import continual
        config = load_mapping(ROOT / 'configs/experiments/extensions/continual.yaml')
        pools = {b: [sample(f'{b}-{i}') for i in range(3)] for b in config['continual']['sequence']}
        bindings = {}
        for generator in config['generators']:
            path = self.root / generator / 'm0.json'
            atomic_json(path, {'generator': generator})
            bindings[generator] = {'path': str(path)}
        calls = []
        def job(**kwargs):
            folder = self.root / 'jobs' / str(len(calls))
            calls.append({**kwargs, 'folder': folder})
            return folder
        def export(folder, generator, metadata, progress):
            path = folder / 'exported_memory/snapshot.json'
            atomic_json(path, {'generator': generator, **metadata})
            return path
        study = SimpleNamespace(root=self.root, config=config, bindings=bindings, job=job,
                                export_memory=export)
        with patch('harnessedit.experiments.extensions.continual.running', side_effect=lambda *args: nullcontext()), \
             patch('harnessedit.experiments.extensions.continual.timing_reference', return_value={}):
            continual(study, pools, {b: {} for b in pools})
        self.assertEqual(len(calls), 8)
        for call in calls:
            meta = call['metadata']
            self.assertEqual(call['samples'], pools[call['benchmark']])
            self.assertEqual(call['label'], 'continual-online')
            self.assertNotIn('repeat', meta)
            self.assertNotIn('condition', meta)
            if meta['stage'] == 1:
                self.assertEqual(call['memory'], bindings[call['generator']]['path'])
                self.assertEqual(call['memory_kind'], 'train')
            else:
                previous = next(r for r in calls if r['generator'] == call['generator']
                    and r['metadata']['stage'] == meta['stage'] - 1)
                self.assertEqual(call['memory'], str(previous['folder'] / 'exported_memory/snapshot.json'))
                self.assertEqual(call['memory_kind'], 'deployment')

    def test_tradeoff_is_twenty_independent_online_conditions_without_dev_or_direct(self):
        from harnessedit.experiments.extensions.tradeoff import execute
        config = load_mapping(ROOT / 'configs/experiments/extensions/tradeoff.yaml')
        pools = {b: [sample(f'{b}-{i}') for i in range(3)] for b in config['benchmarks']}
        bindings = {g: {'path': f'{g}/m0.json'} for g in config['generators']}
        calls, exported = [], []
        def job(**kwargs):
            calls.append(kwargs)
            return self.root / str(len(calls))
        study = SimpleNamespace(root=self.root, config=config, bindings=bindings, progress=None, job=job,
                                export_memory=lambda *args: exported.append(args))
        with patch('harnessedit.experiments.extensions.tradeoff.running', side_effect=lambda *args: nullcontext()), \
             patch('harnessedit.experiments.extensions.tradeoff.timing_reference', return_value={}):
            execute(study, pools, {b: {} for b in pools})
        self.assertEqual(len(calls), 20)
        self.assertEqual(len(exported), 20)
        for call in calls:
            self.assertEqual(call['memory'], bindings[call['generator']]['path'])
            self.assertEqual(call['memory_kind'], 'train')
            self.assertEqual(call['samples'], pools[call['benchmark']])
            self.assertTrue(call['label'].startswith('lambda-'))

    def test_deployment_is_self_contained_and_rejects_audit_overlap(self):
        folder = self.memory()
        exported = export_deployment_snapshot(folder / 'snapshot.json', folder, self.root / 'export',
            generator='qwen_image_edit_local', metadata={'stage': 1})
        original = {p.name: p.read_bytes() for p in folder.iterdir()}
        for p in folder.iterdir():
            p.unlink()
        rows, identity = load_deployment_snapshot(exported.parent, generator='qwen_image_edit_local')
        self.assertEqual(len(rows), 2)
        self.assertEqual(identity['source'], 'deployment')
        with self.assertRaisesRegex(ValueError, 'overlaps'):
            load_deployment_snapshot(exported.parent, generator='qwen_image_edit_local',
                                     forbidden_samples=[sample('audit', rows[0]['input_hashes'])])
        with self.assertRaisesRegex(ValueError, 'generator'):
            load_deployment_snapshot(exported.parent, generator='flux2_klein_9b')
        (exported.parent / 'trajectories.jsonl').write_text('')
        with self.assertRaisesRegex(ValueError, 'changed'):
            load_deployment_snapshot(exported.parent, generator='qwen_image_edit_local')

    def test_frozen_latency_observations_never_write(self):
        model = LatencyModel({'latency': {'observe': False, 'directory': str(self.root / 'timing')}})
        model.observe({'Reason': 5}, direct_seconds=10)
        self.assertFalse(model.path.exists())

    def test_frozen_assets_reject_changes(self):
        path = self.root / 'selection.json'
        pinned(path, {'ids': ['a']})
        pinned(path, {'ids': ['a']})
        with self.assertRaisesRegex(ValueError, 'changed'):
            pinned(path, {'ids': ['b']})

    def test_different_lambdas_have_distinct_jobs_and_failures_are_not_complete(self):
        config = load_mapping(ROOT / 'configs/experiments/extensions/tradeoff.yaml')
        study = Study(self.root, config, {}, {})
        memory = self.memory() / 'snapshot.json'
        settings = {'experiment': {}}
        with patch('harnessedit.experiments.engine.runner.run_experiment', return_value={'status': 'completed'}) as run:
            for weight in (0, .0225):
                study.job(generator='qwen_image_edit_local', benchmark='risebench', samples=[sample('a')],
                    settings=settings, label='same-name', reference={'stages': {}}, memory=memory, effective_lambda=weight)
            self.assertEqual(len(study.jobs), 2)
            self.assertEqual(run.call_args.kwargs['study_options'].effective_lambda, .0225)
            self.assertEqual(run.call_args.kwargs['mode'], 'warm-online')
            self.assertEqual(run.call_args.kwargs['seeds'], [0])
            self.assertTrue(run.call_args.kwargs['study_options'].flush_principles)
            run.return_value = {'status': 'completed_with_errors'}
            with self.assertRaisesRegex(RuntimeError, 'unresolved'):
                study.job(generator='qwen_image_edit_local', benchmark='risebench', samples=[sample('a')],
                    settings=settings, label='failure', reference={'stages': {}}, memory=memory)
        self.assertIn('failed', {j['status'] for j in read_json(self.root / 'plan.json').values()})

    def test_final_batch_principle_failure_stops_stage(self):
        from harnessedit.experiments.engine.learning import commit_batch
        source = self.memory()
        run = self.root / 'run/result.json'
        atomic_json(run, {})
        atomic_json(run.with_name('judge.json'), {'evaluation': {'valid': True}})
        rows = [{'sample_id': 'new', 'seed': 0, 'result_path': 'run/result.json', 'judge_valid': True}]
        base = load_project_config(ROOT / 'configs')
        with patch('harnessedit.experiments.engine.learning.observation', return_value=record('new', 'change another car')), \
             patch('harnessedit.experiments.engine.learning.expand_run_artifact', return_value={}), \
             patch('harnessedit.experiments.engine.learning.distillation_backend', return_value=object()), \
             patch('harnessedit.experiments.engine.learning.distill', side_effect=RuntimeError('VLM failed')) as distill:
            with self.assertRaisesRegex(RuntimeError, 'finalization'):
                commit_batch(rows, experiment=self.root, memory=source, base=base, group=0,
                    objective='full', weights={}, final=True, flush_principles=True)
            self.assertEqual(distill.call_count, 1)
            self.assertFalse(list(source.glob('updates/*/batch.json')))

    def test_export_failure_keeps_stage_incomplete_in_plan(self):
        config = load_mapping(ROOT / 'configs/experiments/extensions/continual.yaml')
        memory = self.memory() / 'snapshot.json'
        generator = 'qwen_image_edit_local'
        study = Study(self.root, config, {generator: {'path': str(memory), 'sha256': digest(memory.read_bytes())}}, {})
        with patch('harnessedit.experiments.engine.runner.run_experiment', return_value={'status': 'completed'}):
            folder = study.job(generator=generator, benchmark='risebench', samples=[sample('s')],
                settings={'experiment': {}}, label='continual-online', reference={}, memory=memory,
                metadata={'stage': 1, 'part': 'continual'})
        self.assertEqual(next(iter(study.jobs.values()))['status'], 'executed')
        with patch('harnessedit.experiments.engine.learning.current_snapshot', return_value=memory), \
             patch('harnessedit.memory.snapshot.export_deployment_snapshot', side_effect=RuntimeError('export interrupted')):
            with self.assertRaisesRegex(RuntimeError, 'export interrupted'):
                study.export_memory(folder, generator, {'stage': 1})
        self.assertEqual(next(iter(read_json(self.root / 'plan.json').values()))['status'], 'failed')

    def write_job(self, label, quality, seconds, metadata=None, weight=.0225, mode='warm-online'):
        folder = self.root / 'runs' / label
        generator = 'qwen_image_edit_local'
        atomic_json(folder / 'manifest.json', {'samples': [{'sample_id': 's', 'category': 'reason'}],
            'evaluation_context_id': 'ctx', 'generator_id': generator, 'benchmark': 'risebench', 'mode': mode,
            'generator': {'model': 'Qwen-Image-2.1', 'revision': 'test', 'default_params': {'seed': 0}},
            'dataset': {'identity': 'frozen'}, 'judge_identity': {'model': 'test-judge', 'protocol': 'native'},
            'objective': 'full', 'prior_profile': 'auto', 'prior_strength': .01,
            'seeds': [0], 'order': {'0': ['s']}, 'warm_start': {'snapshot_sha256': 'm0-id'},
            'study_options': {'effective_lambda': weight, 'generation_seed': 0,
                              'latency_reference': {'stages': {}}},
            'feedback': {'batch_size': 12}, 'online_probe_trials_per_batch': 1})
        path = folder / 'runs/seed-0/s/result.json'
        atomic_json(path, {'task': {'task_id': 's', 'text_instruction': 'test instruction',
            'images': [{'image_id': 'base', 'sha256': 'input-image-hash'}]},
            'route': {'execution_context': {'method': 'execution-id'}}})
        atomic_json(path.with_name('judge.json'), {'evaluation': {'valid': True, 'score': 99,
                    'evaluation_context_id': 'ctx', 'metrics': {'accuracy': quality}}})
        rows = [{'sample_id': 's', 'category': 'reason', 'result_path': 'runs/seed-0/s/result.json',
                 'status': 'completed', 'judge_valid': True, 'method_seconds': seconds, 'order_index': 0,
                 'latency_clock': 'editing_active', 'queue_seconds': 200,
                 'judge_seconds': 900, 'judge_queue_seconds': 500}]
        atomic_text(folder / 'sample_results.jsonl', ''.join(json.dumps(r) + '\n' for r in rows))
        source = self.memory()
        snapshot = export_deployment_snapshot(source / 'snapshot.json', source, folder / 'exported_memory',
                                             generator=generator, metadata=metadata or {})
        return {'experiment': str(folder.relative_to(self.root)), 'generator': generator, 'benchmark': 'risebench',
                'mode': mode, 'label': label, 'status': 'completed', 'options': {'effective_lambda': weight},
                'metadata': metadata or {}, 'exported_memory': str(snapshot.relative_to(self.root)),
                'exported_sha256': digest(snapshot.read_bytes())}

    def test_report_uses_native_accuracy_and_lambda_reference_without_direct(self):
        reference = self.write_job('lambda-0.0225', 0, 10, {'part': 'tradeoff'})
        improved = self.write_job('lambda-0', 1, 25, {'part': 'tradeoff'}, weight=0)
        config = load_mapping(ROOT / 'configs/experiments/extensions/tradeoff.yaml')
        config.update(generators=['qwen_image_edit_local'], benchmarks=['risebench'], effective_lambdas=[0, .0225])
        atomic_json(self.root / 'manifest.json', {'schema_version': 2, 'config': config})
        atomic_json(self.root / 'plan.json', {'a': reference, 'b': improved})
        with patch('harnessedit.reporting.studies.plot'):
            result = generate(self.root)
        self.assertTrue(result['recorded_jobs_complete'])
        with (self.root / 'report/tradeoff.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(float(rows[0]['quality']), 0)
        self.assertEqual(float(rows[1]['quality']), 100)
        self.assertEqual(float(rows[1]['relative_latency_to_lambda_ref']), 2.5)
        self.assertNotIn('Cost', rows[1])
        self.assertFalse((self.root / 'report/dev_quality_latency.csv').exists())
        # Missing sample outputs cannot be mistaken for a complete Online condition.
        (self.root / improved['experiment'] / 'sample_results.jsonl').write_text('')
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            generate(self.root)

    def test_dry_run_does_not_create_study_outputs_or_start_services(self):
        from harnessedit.experiments.extensions.cli import main
        with patch('harnessedit.experiments.extensions.cli.prepare', return_value=({'risebench': [], 'geditbench': []}, {}, {}, {})), \
             patch('harnessedit.experiments.extensions.cli.preflight', return_value=({}, [])), \
             patch('harnessedit.serving.studies.running', side_effect=AssertionError('no services')), \
             patch('sys.stdout', new_callable=io.StringIO):
            result = main(['tradeoff', '--dry-run', '--results-root', str(self.root / 'unused')])
        self.assertEqual(result, 0)
        self.assertFalse((self.root / 'unused').exists())

    def test_smoke_never_overrides_native_sampling(self):
        from harnessedit.experiments.extensions.cli import main
        def prepared(config):
            benchmarks = config['benchmarks'] if config['study'] == 'tradeoff' else config['continual']['sequence']
            return {b: [] for b in benchmarks}, {}, {}, {}
        for study in ('tradeoff', 'knowledge-adaptation'):
            with patch('harnessedit.experiments.extensions.cli.prepare', side_effect=prepared) as prepare, \
                 patch('harnessedit.experiments.extensions.cli.preflight', return_value=({}, [])), \
                 patch('sys.stdout', new_callable=io.StringIO):
                self.assertEqual(main([study, '--profile', 'smoke', '--dry-run']), 0)
            self.assertNotIn('selection', prepare.call_args.args[0])

    def test_continual_report_reads_history_without_reexecuting_and_rejects_mismatch(self):
        online = self.write_job('continual-online', 1, 25, {'part': 'continual', 'stage': 1})
        old = self.write_job('existing', 0, 10)
        source = self.root / old['experiment']
        before = {str(path): path.read_bytes() for path in source.rglob('*') if path.is_file()}
        config = load_mapping(ROOT / 'configs/experiments/extensions/continual.yaml')
        config.update(generators=['qwen_image_edit_local'], continual={'sequence': ['risebench']},
            historical_results={'qwen_image_edit_local': {'risebench': {'warm-online': str(source)}}})
        atomic_json(self.root / 'manifest.json', {'schema_version': 2, 'config': config,
                    'bindings': {'qwen_image_edit_local': {'sha256': 'm0-id'}}})
        atomic_json(self.root / 'plan.json', {'online': online})
        with patch('harnessedit.reporting.studies.plot'), \
             patch('harnessedit.experiments.engine.runner.run_experiment', side_effect=AssertionError('read only')):
            self.assertTrue(generate(self.root)['recorded_jobs_complete'])
            with (self.root / 'report/continual_vs_standalone.csv').open() as stream:
                result = next(csv.DictReader(stream))
            self.assertEqual(result['standalone_online_status'], 'compatible')
            self.assertEqual(float(result['gain_over_standalone_online']), 100)
            self.assertEqual(before, {str(path): path.read_bytes() for path in source.rglob('*') if path.is_file()})
            saved = read_json(source / 'manifest.json')
            saved['warm_start']['snapshot_sha256'] = 'other-m0'
            atomic_json(source / 'manifest.json', saved)
            generate(self.root)
        with (self.root / 'report/continual_vs_standalone.csv').open() as stream:
            result = next(csv.DictReader(stream))
        self.assertEqual(result['standalone_online_status'], 'incompatible')
        self.assertEqual(result['gain_over_standalone_online'], '')
        self.assertFalse((self.root / 'report/audit_matrix.csv').exists())

    def test_new_e_config_has_both_generators_without_repeated_transfer(self):
        from harnessedit.experiments.extensions.common import validate_config
        config = load_mapping(ROOT / 'configs/experiments/extensions/continual.yaml')
        validate_config(config)
        self.assertEqual(config['generators'], ['qwen_image_edit_local', 'flux2_klein_9b'])
        self.assertNotIn('transfer', config)
        invalid = copy.deepcopy(config)
        invalid['continual']['order_seeds'] = [0, 1, 2]
        with self.assertRaisesRegex(ValueError, 'no Reset'):
            validate_config(invalid)
        self.assertEqual(len(config['services']['vlm_gpus']), 6)
        self.assertEqual(len(config['services']['generator_gpus']), 2)
        config['services']['generator_gpus'] = [0, 7]
        with self.assertRaisesRegex(ValueError, 'six single-card'):
            validate_config(config)

    def test_request_pool_releases_task_level_vlm_reservations(self):
        from harnessedit.common.concurrency import parallel_samples
        pool = {'vlm': [{'base_url': f'http://vlm-{i}', 'devices': str(i)} for i in range(6)],
                'generator': [{'base_url': f'http://gen-{i}', 'devices': str(i + 6)} for i in range(2)]}
        with patch('harnessedit.common.concurrency.load_pool', return_value=pool), \
             patch('harnessedit.common.concurrency.group_lease', side_effect=AssertionError('task lease blocks pipeline')):
            rows = list(parallel_samples(range(12), list(range(6)), lambda item, group, index: item,
                                         max_in_flight=12))
        self.assertEqual(sorted(value for _, value in rows), list(range(12)))

    def test_pooled_vlm_can_borrow_another_idle_replica(self):
        from harnessedit.serving.pool import model_lease, pooled_vlm_requests
        vlms = [{'base_url': f'http://vlm-{i}', 'devices': str(i)} for i in range(6)]
        pool = {'vlm': vlms, 'generator': [
            {'base_url': f'http://gen-{i}', 'devices': str(i + 6)} for i in range(2)]}
        with patch('harnessedit.serving.pool.load_pool', return_value=pool), \
             patch('harnessedit.serving.pool.pool_path', return_value=self.root / 'pool.json'):
            with model_lease(vlms[0]['base_url']) as busy:
                self.assertEqual(busy, vlms[0]['base_url'])
                with pooled_vlm_requests():
                    with model_lease(vlms[0]['base_url']) as idle:
                        self.assertIn(idle, [entry['base_url'] for entry in vlms[1:]])

    def test_parallel_plan_writes_keep_every_completed_job(self):
        config = load_mapping(ROOT / 'configs/experiments/extensions/tradeoff.yaml')
        study = Study(self.root, config, {}, {})
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(study._save_job, str(i), {'status': 'completed'}) for i in range(20)]
            for future in futures:
                future.result()
        self.assertEqual(len(read_json(self.root / 'plan.json')), 20)

    def test_service_sessions_isolate_shared_storage_and_preserve_old_logs(self):
        from harnessedit.serving.paths import service_session
        settings = {'root': str(self.root / 'shared_services'), 'run_name': 'D'}
        with patch('harnessedit.serving.paths.machine_key', return_value='machine-A'):
            first = service_session(self.root / 'D', 'qwen_image_edit_local', settings)
            resumed = service_session(self.root / 'D', 'qwen_image_edit_local', settings)
        with patch('harnessedit.serving.paths.machine_key', return_value='machine-B'):
            other = service_session(self.root / 'E', 'qwen_image_edit_local', {**settings, 'run_name': 'E'})
        self.assertEqual(len({first.folder, resumed.folder, other.folder}), 3)
        self.assertIn('machine-A', first.folder.parts)
        self.assertIn('machine-B', other.folder.parts)
        self.assertNotEqual(first.manifest, resumed.manifest)
        self.assertFalse((self.root / 'shared_services').exists())

    def test_gpu_lease_is_machine_local_and_not_a_shared_results_lock(self):
        from harnessedit.serving.paths import gpu_lease_path
        with patch('harnessedit.serving.paths.machine_key', return_value='machine-A'):
            a = gpu_lease_path()
            self.assertEqual(a, gpu_lease_path())
        with patch('harnessedit.serving.paths.machine_key', return_value='machine-B'):
            b = gpu_lease_path()
        self.assertEqual(a.parent, Path('/tmp'))
        self.assertNotEqual(a, b)

    def test_log_namespace_does_not_change_scientific_configuration(self):
        from harnessedit.serving.paths import scientific_config, run_name
        config = load_mapping(ROOT / 'configs/experiments/extensions/tradeoff.yaml')
        changed = copy.deepcopy(config)
        changed['services'].update(root='/different/logs', run_name='D-resume')
        self.assertEqual(scientific_config(config), scientific_config(changed))
        self.assertEqual(changed['services']['run_name'], 'D-resume')
        with self.assertRaises(ValueError):
            run_name('../escape')

    def test_missing_timing_uses_estimates_without_executing_train(self):
        from harnessedit.router.latency import reference_seconds
        config = load_mapping(ROOT / 'configs/experiments/extensions/tradeoff.yaml')
        measured = {'stages': {'Direct': {'total': 60., 'count': 3}}}
        with patch('harnessedit.experiments.extensions.common.LatencyModel') as model, \
             patch('harnessedit.training.dataset.load_dataset', side_effect=AssertionError('No Train trials')):
            model.return_value.table.return_value = measured
            model.return_value.path = self.root / 'local.json'
            reference = timing_reference(self.root, 'qwen_image_edit_local', config)
        self.assertEqual(reference_seconds(reference)['Direct'], 20.)
        self.assertEqual(reference_seconds(reference)['SearchEvidence'], 20.)
        self.assertNotIn('SearchEvidence', reference['stages'])
        self.assertEqual(measured, {'stages': {'Direct': {'total': 60., 'count': 3}}})
        self.assertFalse((self.root / 'calibration/qwen_image_edit_local/train_trials').exists())
        self.assertEqual(timing_reference(self.root, 'qwen_image_edit_local', config), reference)

    def test_estimates_change_routing_penalty_without_becoming_measurements(self):
        from harnessedit.router.latency import missing_stages
        reference = {'stages': {'Direct': {'total': 10., 'count': 1}},
                     'estimated_stages': {'SearchEvidence': {'seconds': 20.}}}
        model = LatencyModel({'utility': {'latency_weight': .1},
                              'latency': {'reference': reference, 'observe': False}})
        plan = SimpleNamespace(primitives=['SearchEvidence'], generation_calls=1)
        baseline = SimpleNamespace(primitives=[], generation_calls=1)
        penalty, info = model.incremental(plan, baseline)
        self.assertAlmostEqual(penalty, .2)
        self.assertFalse(info['latency_calibrated'])
        self.assertTrue(info['latency_reference_complete'])
        self.assertEqual(missing_stages(reference, ['SearchEvidence']), ['SearchEvidence'])
        model.weight = 0
        self.assertEqual(model.incremental(plan, baseline)[0], 0.)

    def test_timing_strict_mode_and_frozen_hash_are_enforced(self):
        config = load_mapping(ROOT / 'configs/experiments/extensions/tradeoff.yaml')
        config['timing']['fallback']['enabled'] = False
        with patch('harnessedit.experiments.extensions.common.LatencyModel') as model:
            model.return_value.table.return_value = {'stages': {}}
            model.return_value.path = self.root / 'local.json'
            with self.assertRaisesRegex(ValueError, 'missing timing stages'):
                timing_reference(self.root, 'flux2_klein_9b', config)
            config['timing']['fallback']['enabled'] = True
            reference = timing_reference(self.root, 'flux2_klein_9b', config)
        self.assertEqual(reference['estimated_stages']['GenerateImage']['seconds'], 5.)
        path = self.root / 'calibration/flux2_klein_9b/reference.json'
        saved = read_json(path)
        saved['reference']['estimated_stages']['SearchEvidence']['seconds'] = 999.
        atomic_json(path, saved)
        with self.assertRaisesRegex(ValueError, 'frozen timing reference changed'):
            timing_reference(self.root, 'flux2_klein_9b', config)

    def test_judge_trace_append_does_not_duplicate_calibration_time(self):
        model = LatencyModel({'latency': {'directory': str(self.root / 'timings')}})
        run = self.root / 'edit'
        event = {'action': 'ConstructStructure', 'status': 'completed',
                 'latency_seconds': 12, 'timing': {'queue_seconds': 2}}
        atomic_text(run / 'trace.jsonl', json.dumps(event) + '\n')
        payload = {'latency': {'clock': 'editing_active'}, 'route': {}}
        model.observe_run(payload, run)
        atomic_text(run / 'trace.jsonl', json.dumps(event) + '\n' +
                    json.dumps({'stage': 'benchmark_judge', 'status': 'completed', 'latency_seconds': 999}) + '\n')
        model.observe_run(payload, run)
        self.assertEqual(model.table()['stages']['ConstructStructure'], {'total': 10., 'count': 1})
        self.assertNotIn('benchmark_judge', model.table()['stages'])

    def test_bootstrap_repair_archives_only_pre_experiment_failures(self):
        from harnessedit.experiments.extensions.common import pin_study_manifest
        old = {'implementation': 'old', 'config': {'timing': {'references': {}}}}
        new = {'implementation': 'new', 'config': {'timing': {'references': {}, 'max_trials_per_workflow': 4}}}
        atomic_json(self.root / 'manifest.json', old)
        pin_study_manifest(self.root, new)
        self.assertEqual(read_json(self.root / 'manifest.json'), new)
        self.assertEqual(len(list((self.root / 'bootstrap_history').glob('*/manifest.json'))), 1)
        atomic_json(self.root / 'plan.json', {'formal': {'status': 'failed'}})
        with self.assertRaisesRegex(ValueError, 'changed'):
            pin_study_manifest(self.root, {**new, 'implementation': 'another'})
