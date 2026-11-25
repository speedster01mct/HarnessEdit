from harnessedit.reporting.stats import mean
"""Native Online scores, lambda sensitivity and read-only historical comparisons."""
from collections import Counter
import csv
import io
import json
import math

from harnessedit.artifacts import expand_run_artifact
from harnessedit.common.paths import (
    atomic_text,
    atomic_json,
    digest,
    project_path,
    read_json,
    inside,
)
from harnessedit.memory.snapshot import load_deployment_snapshot
from harnessedit.timing import active_seconds
from harnessedit.router.latency import missing_stages
from harnessedit.reporting.latency import paired_latency
from harnessedit.experiments.extensions.progress import (
    task_key,
    work_plan,
    GENERATOR_NAMES,
    BENCHMARK_NAMES,
)


def csv_file(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    if not fields:
        atomic_text(path, '')
        return
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(path, stream.getvalue())




def summarize(folder, benchmark):
    rows = [json.loads(line) for line in (folder / 'sample_results.jsonl').read_text().splitlines() if line.strip()]
    manifest = read_json(folder / 'manifest.json')
    expected = {s['sample_id'] for s in manifest['samples']}
    if not expected or len(rows) != len(expected) or {r['sample_id'] for r in rows} != expected:
        raise ValueError(f'incomplete/duplicate sample records: {folder}')
    scored = []
    for row in rows:
        score = None
        if row.get('status') == 'completed' and row.get('judge_valid'):
            ev = read_json(inside(folder, row['result_path']).with_name('judge.json'))['evaluation']
            if ev['evaluation_context_id'] != manifest['evaluation_context_id'] or not ev.get('valid'):
                raise ValueError('saved Judge context mismatch')
            if benchmark == 'risebench':
                value = ev.get('metrics', {}).get('accuracy', ev.get('metrics', {}).get('completion', ev.get('completion')))
                score = 100. * int(value) if value is not None and value in (True, False, 0, 1) else None
            else:
                value = ev.get('score')
                if type(value) in (int, float) and math.isfinite(value):
                    score = value / {'imgedit': 20, 'geditbench': 10}.get(benchmark, 1)
        row['_native_quality'] = score
        scored.append((row['category'], score))
    categories = {r['category'] for r in rows}
    if benchmark in {'imgedit', 'geditbench'}:
        from importlib import import_module
        required = set(import_module(f'harnessedit.benchmarks.{benchmark}.scoring').CATEGORIES)
        if categories != required:
            raise ValueError(f'incomplete macro categories for {benchmark}')
        values = [mean([s for c, s in scored if c == category]) for category in sorted(categories)]
        quality = mean(values) if all(v is not None for v in values) else None
    else:
        quality = mean([s for _, s in scored])
    return {'quality': quality, 'N': len(rows), 'valid': sum(s is not None for _, s in scored),
            'seconds': mean([active_seconds(r) for r in rows]),
            'editing_queue_seconds': mean([r.get('queue_seconds') for r in rows]),
            'judge_seconds': mean([r.get('judge_seconds') for r in rows]),
            'judge_queue_seconds': mean([r.get('judge_queue_seconds') for r in rows])}, rows


def _provenance(folder, rows):
    result, methods = {}, set()
    for row in rows:
        path = inside(folder, row['result_path'])
        payload = expand_run_artifact(read_json(path), path)
        task = payload['task']
        hashes = [image['sha256'] for image in task['images']]
        if task['task_id'] != row['sample_id'] or not hashes or not all(hashes):
            raise ValueError('missing or inconsistent task/image identity')
        result[row['sample_id']] = digest([task['text_instruction'], hashes])
        method = payload.get('route', {}).get('execution_context', {}).get('method')
        methods.add(method)
    return result, methods


def _effective_lambda(manifest):
    value = manifest.get('study_options', {}).get('effective_lambda', manifest.get('effective_lambda'))
    return value if type(value) in (int, float) and math.isfinite(value) else None


def load_existing(path, mode, generator, benchmark, current_folder, current_rows, study_manifest):
    """Read only. Missing/incompatible history never starts an experiment or Judge."""
    result = {'mode': mode, 'path': str(path or ''), 'status': 'not-configured', 'reason': '',
              'quality': None, 'seconds': None}
    if not path:
        return result
    try:
        folder = project_path(path)
        old = read_json(folder / 'manifest.json')
        new = read_json(current_folder / 'manifest.json')
        stats, rows = summarize(folder, benchmark)
        result.update(quality=stats['quality'], seconds=stats['seconds'])
        reasons = []
        for field, expected in [('generator_id', generator), ('benchmark', benchmark), ('mode', mode)]:
            if old.get(field) != expected:
                reasons.append(f'{field} mismatch')
        for field in ('generator', 'dataset', 'judge_identity', 'objective', 'prior_profile', 'prior_strength'):
            if field not in old or field not in new or old[field] != new[field]:
                reasons.append(f'{field} missing/mismatch')
        if stats['valid'] != stats['N']:
            reasons.append('incomplete valid historical scores')
        old_inputs, old_methods = _provenance(folder, rows)
        new_inputs, new_methods = _provenance(current_folder, current_rows)
        if old_inputs != new_inputs:
            reasons.append('sample IDs/instructions/ordered image hashes mismatch')
        if None in old_methods or None in new_methods or old_methods != new_methods:
            reasons.append('execution identity missing/mismatch')
        seed = study_manifest['config']['seed']
        if old.get('seeds') != [seed] or old.get('order') != new.get('order'):
            reasons.append('request seed/order mismatch')
        generated_seed = old.get('study_options', {}).get('generation_seed',
                            old['seeds'][0] if len(old.get('seeds', [])) == 1 else None)
        if generated_seed != seed:
            reasons.append('generation seed mismatch')
        weight = _effective_lambda(old)
        if weight is None or weight != study_manifest['config']['effective_lambda']:
            reasons.append('effective lambda missing/mismatch')
        old_reference = old.get('study_options', {}).get('latency_reference')
        new_reference = new.get('study_options', {}).get('latency_reference')
        if old_reference is None or new_reference is None or digest(old_reference) != digest(new_reference):
            reasons.append('routing timing reference missing/mismatch')
        if mode == 'warm-online':
            if old.get('warm_start', {}).get('snapshot_sha256') != study_manifest['bindings'][generator]['sha256']:
                reasons.append('initial local M0 mismatch')
            online = study_manifest['config']['online']
            if old.get('feedback', {}).get('batch_size') != online['feedback_batch_size']:
                reasons.append('feedback batch size mismatch')
            if old.get('online_probe_trials_per_batch') != online['probe_trials_per_batch']:
                reasons.append('Probe policy mismatch')
        result.update(status='incompatible' if reasons else 'compatible', reason='; '.join(reasons))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        result.update(status='unavailable', reason=f'{type(exc).__name__}: {exc}')
    return result


def historical_comparisons(summaries, sources, manifest, references):
    comparisons = []
    for row in summaries:
        generator, benchmark = row['generator'], row['benchmark']
        entry = {'generator': generator, 'benchmark': benchmark, 'stage': row['stage'],
                 'continual_quality': row['quality'], 'continual_seconds': row['seconds']}
        selected = references.get(generator, {}).get(benchmark, {})
        folder, rows = sources[row['job_id']]
        for mode in ('cold-frozen', 'warm-online'):
            old = load_existing(selected.get(mode), mode, generator, benchmark, folder, rows, manifest)
            prefix = 'cold_frozen' if mode == 'cold-frozen' else 'standalone_online'
            entry.update({f'{prefix}_{key}': value for key, value in old.items() if key != 'mode'})
            entry[f'gain_over_{prefix}'] = (row['quality'] - old['quality']
                if old['status'] == 'compatible' and row['quality'] is not None and old['quality'] is not None else None)
        comparisons.append(entry)
    return comparisons


def generate(root, *, historical_results=None):
    manifest = read_json(root / 'manifest.json')
    if manifest.get('schema_version') != 2:
        raise ValueError('This report is for schema 2 Online studies; preserve legacy results with their original reporter')
    config = manifest['config']
    jobs = read_json(root / 'plan.json') if (root / 'plan.json').is_file() else {}
    report = root / 'report'
    summaries, routing, learning, memory, sources = [], [], [], [], {}
    actual_units = set()
    complete = bool(jobs)
    for job_id, job in jobs.items():
        actual_units.add(task_key(job['generator'], job['benchmark'], job['label'], job['metadata'].get('stage')))
        complete = complete and job['status'] == 'completed' and job['mode'] in {'warm-online', *config.get('controls', [])}
        folder = inside(root, job['experiment'])
        if not (folder / 'sample_results.jsonl').is_file():
            complete = False
            continue
        stats, rows = summarize(folder, job['benchmark'])
        sources[job_id] = folder, rows
        key = {'job_id': job_id, 'generator': job['generator'], 'benchmark': job['benchmark'],
               'lambda': job['options']['effective_lambda'], 'mode': job['mode'], **job['metadata']}
        reference = job['options'].get('latency_reference') or {'stages': {}}
        estimated = sorted(set(reference.get('estimated_stages', {})) &
                           set(missing_stages(reference, reference.get('estimated_stages', {}))))
        kind = ('estimated' if estimated and not reference.get('stages') else
                'mixed' if estimated else 'measured')
        summaries.append({**key, **stats, 'timing_reference_kind': kind,
                          'estimated_stages': ','.join(estimated),
                          'timing_reference_sha256': digest(reference)})
        complete = complete and stats['valid'] == stats['N'] and stats['seconds'] is not None
        for field in ('selected_workflow', 'executed_workflow'):
            for workflow, count in Counter(r.get(field) or 'unknown' for r in rows).items():
                routing.append({**key, 'field': field, 'workflow': workflow, 'count': count, 'fraction': count / len(rows)})
        learning.append({**key, 'stream_wall_seconds': job.get('stream_wall_seconds'), 'learning_seconds': sum(r.get('learning_seconds_share', 0) for r in rows),
                         'learning_calls': sum(r.get('learning_calls_share', 0) for r in rows)})
        if job['mode'] != 'warm-online':
            continue
        if not job.get('exported_memory'):
            complete = False
            continue
        snapshot = inside(root, job['exported_memory'])
        if digest(snapshot.read_bytes()) != job['exported_sha256']:
            raise ValueError('exported memory changed')
        load_deployment_snapshot(snapshot.parent, generator=job['generator'])
        item = read_json(snapshot.parent / 'manifest.json')
        memory.append({**key, 'observations': item['observations'], 'principles': item['principles']})
    benchmarks = config['benchmarks'] if config['study'] == 'tradeoff' else config['continual']['sequence']
    expected = set(work_plan(config, {b: [] for b in benchmarks}))
    complete = bool(complete and actual_units == expected and len(jobs) == len(expected))
    comparisons = []
    if config['study'] == 'tradeoff':
        for row in summaries:
            if 'direct' in config.get('controls', []):
                direct = next((r for r in summaries if r['generator'] == row['generator'] and
                    r['benchmark'] == row['benchmark'] and r['mode'] == 'direct'), None)
                direct_rows = sources[direct['job_id']][1] if direct else []
                row.update(paired_latency(sources[row['job_id']][1],
                    {(r['seed'], r['sample_id']): r for r in direct_rows}))
            reference = next((r for r in summaries if r['generator'] == row['generator']
                and r['benchmark'] == row['benchmark'] and r['mode'] == 'warm-online' and r['lambda'] == config['reference_lambda']), None)
            row['reference_lambda'] = config['reference_lambda']
            row['relative_latency_to_lambda_ref'] = (row['seconds'] / reference['seconds']
                if reference and reference['seconds'] and row['seconds'] is not None else None)
        csv_file(report / 'tradeoff.csv', summaries)
    else:
        references = config.get('historical_results', {}) if historical_results is None else historical_results
        comparisons = historical_comparisons(summaries, sources, manifest, references)
        csv_file(report / 'continual_scores.csv', summaries)
        csv_file(report / 'continual_vs_standalone.csv', comparisons)
        atomic_json(report / 'historical_sources.json', references)
    csv_file(report / 'routing.csv', routing)
    csv_file(report / 'learning_cost.csv', learning)
    csv_file(report / 'memory_growth.csv', memory)
    atomic_text(report / 'REPORT.md', '# Warm-Online supplement study\n\n' +
        f"Status: {'COMPLETE' if complete else 'PARTIAL'}. Groups: {len(jobs)}/{len(expected)}.\n\n" +
        'Each condition uses one fixed seed. Quality is computed from main outputs before their batch feedback.\n\n' +
        'seconds is effective editing time, excluding final Judge, client/server queues and post-task learning. '
        'Internal VerifyPE remains part of editing.\n\n' +
        ('Direct and Frozen controls are executed on matching inputs; relative_latency uses paired Direct timings.\n\n'
         if config.get('controls') else 'No Direct control is executed; optional latency is relative to the declared lambda reference.\n\n') +
        'Routing timing priors may contain explicitly labeled preset estimates; reported seconds remain measured. '
        'D/E execute no Train calibration trials.\n\n' +
        'D normalizes optional relative latency to the stated lambda reference, not to Direct. '
        'E compares against explicitly mapped read-only historical results; missing/incompatible sources leave gains empty. '
        'Historical quality with a non-compatible status is descriptive only. Inspect compatibility reasons in the CSV.\n\n' +
        'No repeated-seed SD, held-out audit, FWT or forgetting estimates are computed. '
        'Do not average native scores across different benchmarks.\n')
    plot(report, config['study'], summaries, comparisons)
    return {'jobs': len(jobs), 'expected_groups': len(expected), 'recorded_jobs_complete': complete, 'report': str(report)}


def plot(folder, study, summaries, comparisons):
    if not summaries:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    panels = sorted({(r['generator'], r['benchmark']) for r in summaries})
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4), squeeze=False)
    for ax, (generator, benchmark) in zip(axes.flat, panels):
        rows = [r for r in summaries if (r['generator'], r['benchmark']) == (generator, benchmark)]
        if study == 'tradeoff':
            controls = [r for r in rows if r.get('mode') in {'direct', 'warm-frozen'} and r['quality'] is not None and r['seconds'] is not None]
            rows = sorted((r for r in rows if r.get('mode', 'warm-online') == 'warm-online' and r['quality'] is not None and r['seconds'] is not None), key=lambda r: r['lambda'])
            for control in controls:
                ax.scatter([control['seconds']], [control['quality']], marker='x')
                ax.annotate(control['mode'], (control['seconds'], control['quality']), fontsize=8)
            ax.plot([r['seconds'] for r in rows], [r['quality'] for r in rows], 'o-')
            for row in rows:
                ax.annotate(f'λ={row["lambda"]:g}', (row['seconds'], row['quality']), fontsize=8)
            ax.set_xlabel('Effective editing seconds')
        else:
            row = next((r for r in comparisons if r['generator'] == generator and r['benchmark'] == benchmark), None)
            labels, values = [], []
            if row:
                for prefix, label in [('cold_frozen', 'Cold Frozen'), ('standalone_online', 'Standalone Online')]:
                    if row[f'{prefix}_status'] == 'compatible' and row[f'{prefix}_quality'] is not None:
                        labels.append(label)
                        values.append(row[f'{prefix}_quality'])
            if rows[0]['quality'] is not None:
                labels.append('Continual Online')
                values.append(rows[0]['quality'])
            ax.bar(labels, values)
            ax.tick_params(axis='x', labelrotation=15)
        ax.set_title(f'{GENERATOR_NAMES.get(generator, generator)}\n{BENCHMARK_NAMES.get(benchmark, benchmark)}')
        ax.set_ylabel('Native quality')
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(folder / f'{"tradeoff" if study == "tradeoff" else "continual_comparison"}.{ext}')
    plt.close(fig)
