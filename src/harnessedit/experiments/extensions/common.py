from harnessedit.common.records import pinned
"""Shared immutable plans, execution and calibration for supplementary studies."""
from pathlib import Path
import copy
import json
import math
import threading
import time

from harnessedit.config import load_project_config
from harnessedit.diagnostics import detail
from harnessedit.common.paths import atomic_json, digest, project_path, project_root, read_json
from harnessedit.common.identity import execution_configuration
from harnessedit.training.publication import resolve_snapshot, load_training_snapshot
from harnessedit.router.latency import (
    LatencyModel,
    missing_stages,
    reference_seconds,
    measured_seconds,
)
from harnessedit.experiments.options import StudyRunOptions




def validate_config(config):
    from harnessedit.benchmarks.adapters import BENCHMARKS
    if config.get('schema_version') != 2:
        raise ValueError('Use schema_version: 2 with the single-seed Warm-Online study configs')
    controls = config.get("controls", [])
    if not isinstance(controls, list) or len(controls) != len(set(controls)) or set(controls) - {"direct", "warm-frozen"}:
        raise ValueError("tradeoff controls must be distinct direct/warm-frozen modes")
    if controls and config["study"] != "tradeoff":
        raise ValueError("controls belong only to tradeoff")
    timing = config.get('timing', {})
    if timing.get('auto_calibrate'):
        raise ValueError('D/E no longer execute Train calibration; remove timing.auto_calibrate')
    fallback = timing.get('fallback', {})
    if not isinstance(fallback, dict) or type(fallback.get('enabled', True)) is not bool:
        raise ValueError('timing.fallback must be a mapping with a boolean enabled flag')
    for field in ('stage_seconds', 'generator_seconds'):
        values = fallback.get(field, {})
        if not isinstance(values, dict) or any(measured_seconds(v) is None for v in values.values()):
            raise ValueError(f'timing.fallback.{field} must map names to finite positive seconds')
    if {'phases', 'seeds'} & set(config) or type(config.get('seed')) is not int:
        raise ValueError('Use one integer seed; Dev/phases and seed sweeps are no longer supported')
    if set(config.get('selection') or {}) - {'benchmarks_root'}:
        raise ValueError('Study sampling overrides are disabled; edit configs/benchmarks/<benchmark>.yaml:test_subset')
    generators = config.get('generators', [])
    if not generators or len(set(config.get('benchmarks', []))) != len(config.get('benchmarks', [])):
        raise ValueError('empty generators or duplicate benchmarks')
    lambdas = config.get('effective_lambdas', [config.get('effective_lambda')])
    if (not lambdas or len(set(lambdas)) != len(lambdas) or any(type(v) not in (int, float)
            or not math.isfinite(v) or v < 0 for v in lambdas)):
        raise ValueError('lambdas must be unique finite nonnegative numbers')
    if config['study'] == 'tradeoff':
        if not config.get('benchmarks') or set(config['benchmarks']) - set(BENCHMARKS):
            raise ValueError('invalid tradeoff benchmarks')
        ref = config.get('reference_lambda')
        if type(ref) not in (int, float) or not math.isfinite(ref) or ref < 0:
            raise ValueError('reference_lambda must be finite and nonnegative')
    if config['study'] == 'knowledge-adaptation':
        c = config['continual']
        if set(c) != {'sequence'} or not c['sequence'] or len(set(c['sequence'])) != len(c['sequence']) or set(c['sequence']) - set(BENCHMARKS):
            raise ValueError('continual accepts only sequence; no Reset, split or repeated seeds')
    online = config['online']
    if (type(online['feedback_batch_size']) is not int or online['feedback_batch_size'] < 1
            or type(online['probe_trials_per_batch']) is not int or not 0 <= online['probe_trials_per_batch'] <= 2):
        raise ValueError('invalid Online batch/Probe policy')
    for generator, benchmarks in config.get('historical_results', {}).items():
        load_project_config(project_root() / 'configs', generator=generator)
        if not isinstance(benchmarks, dict):
            raise ValueError('historical_results must map generators to benchmark experiments')
        for benchmark, sources in benchmarks.items():
            if benchmark not in BENCHMARKS or not isinstance(sources, dict) or set(sources) - {'cold-frozen', 'warm-online'}:
                raise ValueError('historical_results accepts cold-frozen/warm-online experiment paths only')
            if any(not isinstance(path, str) or not path for path in sources.values()):
                raise ValueError('historical result references must be nonempty path strings')
    if len(set(generators)) != len(generators):
        raise ValueError('duplicate study generators')
    services = config['services']
    if services.get('run_name') is not None:
        from harnessedit.serving.paths import run_name
        run_name(services['run_name'])
    vlm = [str(v) for v in services.get('vlm_gpus', [])]
    judges = [str(v) for v in services.get('judge_gpus', [])]
    edits = [str(v) for v in services.get('generator_gpus', [])]
    if (len(vlm) != 4 or len(judges) != 2 or len(edits) != 2 or len(set(vlm + judges + edits)) != 8
            or any(not v.isdigit() for v in vlm + judges + edits)):
        raise ValueError('study requires four single-card VLMs, two Judges and two Generators')
    parallel = config.get('parallelism', {})
    if set(parallel) - {'max_in_flight'} or type(parallel.get('max_in_flight', 12)) is not int or parallel.get('max_in_flight', 12) < 1:
        raise ValueError('parallelism accepts only max_in_flight (positive integer); independent_jobs is removed')
    for g in set(generators):
        load_project_config(project_root() / 'configs', generator=g)


def train_binding(config, generator, samples):
    supplied = config.get('snapshots', {}).get(generator)
    source = resolve_snapshot(warmup_root=config['warmup_root'], source_generator=generator, path=supplied)
    _, identity = load_training_snapshot(source, samples)
    return {'path': str(source), 'sha256': digest(source.read_bytes()), 'identity': identity}


def code_identity():
    package = project_path('src/harnessedit')
    return digest({str(p.relative_to(package)): digest(p.read_bytes()) for p in sorted(package.rglob('*.py'))})


def pin_study_manifest(root, value):
    """A calibration-only failed bootstrap has no scientific runs to mix versions.

    Archive that startup manifest when repairing calibration. Once any Dev or
    benchmark job exists, the ordinary immutable-version rule remains strict.
    """
    value = json.loads(json.dumps(value))
    path = root / 'manifest.json'
    if path.is_file() and read_json(path) != value:
        previous = read_json(path)
        plan = read_json(root / 'plan.json') if (root / 'plan.json').is_file() else {}
        has_results = bool(plan) or any(
            folder.is_dir() and next(folder.iterdir(), None) is not None
            for folder in (root / 'runs', root / 'dev'))
        def contract(manifest):
            result = copy.deepcopy(manifest)
            result.pop('implementation', None)
            timing = result.get('config', {}).get('timing', {})
            for key in ('auto_calibrate', 'max_trials_per_workflow', 'fallback'):
                timing.pop(key, None)
            return result
        if not has_results and contract(previous) == contract(value):
            archive = root / 'bootstrap_history' / digest(previous)[:24]
            pinned(archive / 'manifest.json', previous)
            if (root / 'state.json').is_file() and not (archive / 'state.json').is_file():
                atomic_json(archive / 'state.json', read_json(root / 'state.json'))
            atomic_json(path, value)
            detail(f'[study] calibration-only startup archived to {archive}; formal results are untouched')
            return
    pinned(path, value)


class Study:
    def __init__(self, root, config, bindings, selection_metadata, *, validated_data=None):
        from harnessedit.serving.paths import scientific_config
        self.root, self.config, self.bindings = root, config, bindings
        self.validated_data = validated_data or {}
        self._lock = threading.RLock()
        pin_study_manifest(root, {'schema_version': 2, 'config': scientific_config(config),
            'bindings': bindings, 'selection': selection_metadata, 'implementation': code_identity()})
        self.jobs = read_json(root / 'plan.json') if (root / 'plan.json').is_file() else {}
        self.progress = None

    def configure_progress(self, pools, *, verbose=False):
        from harnessedit.experiments.extensions.progress import StudyProgress, work_plan
        self.progress = StudyProgress(self.root / 'progress.json',
            'D' if self.config['study'] == 'tradeoff' else 'E', work_plan(self.config, pools), verbose=verbose)
        return self.progress

    def _save_job(self, key, job):
        with self._lock:
            self.jobs[key] = copy.deepcopy(job)
            atomic_json(self.root / 'plan.json', self.jobs)

    def job(self, *, generator, benchmark, samples, settings, label, reference, memory=None,
            memory_kind='train', effective_lambda=None, metadata=None, progress=None, mode='warm-online'):
        from harnessedit.experiments.engine.runner import run_experiment
        if mode not in {'direct', 'warm-frozen', 'warm-online'}:
            raise ValueError('unsupported study mode')
        if mode != 'direct' and not memory:
            raise ValueError('memory-based studies require an initial memory snapshot')
        memory = str(memory) if memory else None
        seed = self.config['seed']
        options = StudyRunOptions(tuple(s.sample_id for s in samples), order_seed=seed, generation_seed=seed,
            effective_lambda=self.config.get('effective_lambda', .0225) if effective_lambda is None else effective_lambda,
            latency_reference=reference, memory_kind=memory_kind, flush_principles=True,
            global_m0=self.bindings.get(generator, {}).get('path'),
            max_in_flight=self.config.get('parallelism', {}).get('max_in_flight', 12))
        spec = {'generator': generator, 'benchmark': benchmark, 'label': label, 'mode': mode,
                'options': options.metadata(), 'memory_sha256': digest(Path(memory).read_bytes()) if memory else None,
                'metadata': metadata or {}}
        key = digest(spec)[:24]
        folder = self.root / 'runs' / generator / benchmark / key
        job = {**spec, 'experiment': str(folder.relative_to(self.root)), 'status': 'running'}
        self._save_job(key, job)
        state = copy.deepcopy(settings)
        state['experiment'].update(prior_profile='auto', routing_cost_scale=1.,
            feedback_batch_size=self.config['online']['feedback_batch_size'],
            online_probe_trials_per_batch=self.config['online']['probe_trials_per_batch'])
        detail(f'[study] {label} {generator}/{benchmark} n={len(samples)} id={key}')
        try:
            started = time.perf_counter()
            result = run_experiment(mode=mode, generator=generator, benchmark=benchmark,
                experiment_root=folder, settings_override=state, seeds=[seed],
                benchmarks_override=(self.config.get('selection') or {}).get('benchmarks_root'),
                experience_snapshot=memory, memory_source_generator=generator if memory_kind == 'train' else None,
                warmup_root=self.config['warmup_root'], experiment_label=label,
                service_groups=self.config['services'].get('groups', 'auto'), study_options=options,
                validated_data=self.validated_data.get(benchmark), progress=progress)
            job.update(status='executed' if mode == 'warm-online' else 'completed', result=result,
                       stream_wall_seconds=time.perf_counter() - started)
            if result['status'] != 'completed':
                raise RuntimeError(f"{label}: unresolved execution or Judge errors; see {folder}")
        except BaseException as exc:
            job.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=str(exc))
            raise
        finally:
            self._save_job(key, job)
        return folder

    def export_memory(self, folder, generator, metadata, progress=None):
        from harnessedit.experiments.engine.learning import current_snapshot
        from harnessedit.memory.snapshot import export_deployment_snapshot
        key = next(k for k, value in self.jobs.items() if value['experiment'] == str(folder.relative_to(self.root)))
        job = copy.deepcopy(self.jobs[key])
        memory_root = folder / 'memory' / f'seed-{self.config["seed"]}'
        if progress:
            progress('stage', message='Exporting memory')
        try:
            snapshot = export_deployment_snapshot(current_snapshot(memory_root), memory_root,
                folder / 'exported_memory', generator=generator,
                metadata={**metadata, 'seed': self.config['seed'],
                    'global_m0': self.bindings[generator]['sha256'], 'online_ids': job['options']['sample_ids']})
            job.update(status='completed', exported_memory=str(snapshot.relative_to(self.root)),
                       exported_sha256=digest(snapshot.read_bytes()))
        except BaseException as exc:
            job.update(status='interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed', error=str(exc))
            raise
        finally:
            self._save_job(key, job)
        return snapshot


def timing_reference(root, generator, config, *, progress=None):
    """Load existing timings and fill missing priors without executing any trials."""
    path = root / 'calibration' / generator / 'reference.json'
    needed = ('Direct', 'GroundTarget', 'Reason', 'Constrain', 'SearchEvidence',
              'ConstructStructure', 'AssembleInput', 'Verify', 'GenerateImage', 'RouteGuidance')
    if path.is_file():
        saved = read_json(path)
        if digest(saved['reference']) != saved['sha256']:
            raise ValueError('frozen timing reference changed')
        absent = set(needed) - reference_seconds(saved['reference']).keys()
        if absent:
            raise ValueError(f'frozen timing reference lacks {absent}: {path}; '
                             'use a new results root')
        if progress:
            progress.phase(f'{generator}: reusing frozen timing priors; starting Warm-Online')
        return saved['reference']
    base = load_project_config(project_root() / 'configs', generator=generator)
    g = base.generators[generator]
    model = LatencyModel(base.default['routing'], {'generator': g['model'],
        'generator_revision': g.get('revision', 'local'), 'vlm': base.default['mllm']['model'],
        'method': digest(execution_configuration(base))})
    supplied = config.get('timing', {}).get('references', {}).get(generator)
    reference = read_json(project_path(supplied)) if supplied else model.table()
    if 'reference' in reference:
        reference = reference['reference']
    reference = copy.deepcopy(reference)
    options = config.get('timing', {}).get('fallback', {})
    defaults = {'GroundTarget': 5., 'Reason': 5., 'Constrain': 5., 'SearchEvidence': 20.,
                'ConstructStructure': 10., 'AssembleInput': 2., 'Verify': 5., 'RouteGuidance': 2.}
    generation = options.get('generator_seconds', {}).get(generator,
        {'qwen_image2.1': 20., 'flux2_klein_9b': 5.}.get(generator))
    defaults.update(Direct=generation, GenerateImage=generation)
    defaults.update(options.get('stage_seconds', {}))
    if any(measured_seconds(value) is None for value in defaults.values()):
        raise ValueError('Timing estimates must be finite positive seconds')
    missing = [stage for stage in needed if stage not in reference_seconds(reference)]
    if missing and options.get('enabled', True):
        estimates = reference.setdefault('estimated_stages', {})
        values = reference_seconds(reference)
        for stage in missing:
            sibling = {'Direct': 'GenerateImage', 'GenerateImage': 'Direct'}.get(stage)
            derived = sibling in values if sibling else False
            estimates[stage] = {'seconds': values[sibling] if derived else defaults[stage],
                                'source': f'derived_from_{sibling}' if derived else 'preset',
                                'reason': 'No compatible measured timing; no calibration trials executed'}
        missing = []
    if missing:
        raise ValueError(f'{generator}: missing timing stages {missing}; enable timing.fallback.enabled')
    estimated = sorted(set(needed) & set(missing_stages(reference, needed)))
    kind = 'measured' if not estimated else 'estimated' if len(estimated) == len(needed) else 'mixed'
    pinned(path, {'generator': generator, 'reference': reference,
                  'reference_kind': kind, 'estimated_stage_names': estimated,
                  'source': str(supplied or model.path), 'sha256': digest(reference)})
    if progress:
        progress.phase(f'{generator}: timing ready; measured={len(needed)-len(estimated)}, '
                       f'estimated={len(estimated)}; no Train trials')
    return reference


