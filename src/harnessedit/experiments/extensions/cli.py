"""Two single-seed Warm-Online studies, with quiet console output by default."""
import argparse
import importlib.util
import json
from pathlib import Path

from harnessedit.config import load_mapping, load_project_config
from harnessedit.diagnostics import detail, study_log
from harnessedit.common.paths import project_path, project_root, output_path, atomic_json, read_json
from harnessedit.serving.pool import file_lease
from harnessedit.experiments.extensions.common import Study, pinned, train_binding, validate_config
from harnessedit.experiments.extensions.progress import work_plan
from harnessedit.experiments.extensions.selections import describe, load_pool


def prepare(config):
    pools, settings, identities, validated_data = {}, {}, {}, {}
    benchmarks = config['benchmarks'] if config['study'] == 'tradeoff' else config['continual']['sequence']
    for number, benchmark in enumerate(benchmarks, 1):
        print(f'[Prepare {number}/{len(benchmarks)}] Validate {benchmark} data and native YAML subset', flush=True)
        pools[benchmark], settings[benchmark], identities[benchmark] = load_pool(
            benchmark, config.get('selection'), cache=validated_data)
    metadata = {'datasets': identities, 'pools': {b: describe(s) for b, s in pools.items()},
        'subset_source': 'configs/benchmarks/<benchmark>.yaml:test_subset',
        'test_subsets': {b: settings[b].get('test_subset', {}) for b in pools}}
    return pools, settings, metadata, validated_data


def preflight(config, pools, saved_bindings=None):
    errors, bindings = [], {}
    all_samples = [s for rows in pools.values() for s in rows]
    for generator in config['generators']:
        try:
            lookup = {**config, 'snapshots': dict(config.get('snapshots', {}))}
            if saved_bindings and generator in saved_bindings:
                lookup['snapshots'][generator] = saved_bindings[generator]['path']
            bindings[generator] = train_binding(lookup, generator, all_samples)
            if saved_bindings and generator in saved_bindings and bindings[generator] != saved_bindings[generator]:
                raise ValueError('pinned source snapshot changed')
        except (ValueError, OSError) as exc:
            errors.append(f'Memory {generator}: {exc}')
    if config['services']['mode'] == 'auto':
        from harnessedit.serving.models import model_path
        base = load_project_config(project_root() / 'configs')
        for role, section in (('vlm', 'mllm'), ('judge', 'evaluator')):
            path = model_path(base.default[section]['model'], role)
            if not path.is_dir():
                errors.append(f'missing local {role} weights: {path}')
        for generator in config['generators']:
            base = load_project_config(project_root() / 'configs', generator=generator)
            path = base.generators[generator].get('model_path')
            if path and not project_path(path).is_dir():
                errors.append(f'{generator}: missing Generator weights: {path}')
    if importlib.util.find_spec('matplotlib') is None:
        errors.append('matplotlib is required for final figures')
    if config['services']['mode'] == 'existing' and len(config['generators']) > 1:
        errors.append('existing services support one generator per invocation; select one or use auto')
    return bindings, errors


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', choices=['tradeoff', 'knowledge-adaptation'])
    parser.add_argument('--settings')
    parser.add_argument('--results-root')
    parser.add_argument('--service-root')
    parser.add_argument('--run-name')
    parser.add_argument('--generators', nargs='+')
    parser.add_argument('--benchmarks', nargs='+', help='D only')
    parser.add_argument('--lambdas', nargs='+', type=float, help='D only')
    parser.add_argument('--profile', choices=['paper', 'smoke'], default='paper')
    parser.add_argument('--services', choices=['auto', 'existing'])
    parser.add_argument('--service-groups')
    parser.add_argument('--verbose', action='store_true', help='also print detailed events to the terminal')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--report-only', action='store_true')
    args = parser.parse_args(argv)
    name = 'tradeoff' if args.study == 'tradeoff' else 'continual'
    config = load_mapping(project_path(args.settings or f'configs/experiments/extensions/{name}.yaml'))
    if config['study'] != args.study:
        parser.error('settings study does not match entrypoint')
    if args.study != 'tradeoff' and (args.benchmarks or args.lambdas):
        parser.error('benchmark/lambda filters belong to D; configure E sequence in --settings')
    for field in ('generators', 'benchmarks'):
        if getattr(args, field):
            config[field] = getattr(args, field)
    if args.lambdas:
        config['effective_lambdas'] = args.lambdas
    if args.services:
        config['services']['mode'] = args.services
    if args.service_root:
        config['services']['root'] = str(project_path(args.service_root))
    if args.run_name:
        config['services']['run_name'] = args.run_name
    if args.service_groups:
        config['services']['groups'] = args.service_groups
    if args.profile == 'smoke':
        if args.study == 'tradeoff':
            config['effective_lambdas'] = [0, .0225]
        else:
            config['continual']['sequence'] = config['continual']['sequence'][:2]
    config['profile'] = args.profile
    validate_config(config)
    root = output_path(args.results_root or str(Path(config['results_root']) / ('smoke' if args.profile == 'smoke' else '')))
    if args.report_only:
        from harnessedit.reporting.studies import generate
        with file_lease(root / '.study.lock', label='supplement report'):
            report = generate(root, historical_results=config.get('historical_results') if args.settings else None)
        print(f'Report: {report["report"]}', flush=True)
        state = read_json(root / 'state.json') if (root / 'state.json').is_file() else {}
        return 0 if report['recorded_jobs_complete'] and state.get('status') == 'completed' else 1
    pools, settings, metadata, validated_data = prepare(config)
    saved = read_json(root / 'manifest.json').get('bindings', {}) if (root / 'manifest.json').is_file() else {}
    print('[Prepare] Validate warm-up memory M0, weights and dependencies', flush=True)
    bindings, errors = preflight(config, pools, saved)
    plan = {'study': config['study'], 'root': str(root), 'mode': 'warm-online',
        'groups': len(work_plan(config, pools)), 'seed': config['seed'],
        'pool_counts': {b: len(s) for b, s in pools.items()}, 'test_subsets': metadata.get('test_subsets', {}),
        'memory': bindings, 'preflight_errors': errors, 'model_calls': 0}
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        return 1 if errors else 0
    if errors:
        raise ValueError('study preflight failed:\n' + '\n'.join(errors))
    name = 'D' if args.study == 'tradeoff' else 'E'
    print(f'[{name}] Warm-Online: {plan["groups"]} groups/stages; selected samples: ' +
          ', '.join(f'{b}={len(s)}' for b, s in pools.items()), flush=True)
    with file_lease(root / '.study.lock', label='supplement study'), study_log(root, verbose=args.verbose) as log:
        print(f'[{name}] Detailed log: {log}', flush=True)
        detail(f'[plan] {json.dumps(plan, ensure_ascii=False)}')
        study = Study(root, config, bindings, metadata, validated_data=validated_data)
        pinned(root / 'selections.json', metadata)
        atomic_json(root / 'state.json', {'status': 'running', 'log': str(log)})
        try:
            with study.configure_progress(pools, verbose=args.verbose) as progress:
                if args.study == 'tradeoff':
                    from harnessedit.experiments.extensions.tradeoff import execute
                    execute(study, pools, settings)
                else:
                    from harnessedit.experiments.extensions.continual import continual
                    continual(study, pools, settings)
                progress.phase('Generating report and figures')
                from harnessedit.reporting.studies import generate
                report = generate(root)
                if not report['recorded_jobs_complete']:
                    raise RuntimeError(f'incomplete study: see {report["report"]}')
                atomic_json(root / 'state.json', {'status': 'completed', 'report': report, 'log': str(log)})
        except BaseException as exc:
            exc.study_log = str(log)
            atomic_json(root / 'state.json', {'status': 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed',
                                             'error': str(exc), 'log': str(log)})
            raise
    print(f'[{name}] Results: {root / "report"}', flush=True)
    return 0
