"""Six README cases × four methods, with resumable final-image collection."""
import argparse
import csv
import io
from pathlib import Path
import re
import shutil

from harnessedit.common.identity import method_configuration
from harnessedit.common.paths import (
    atomic_json,
    atomic_text,
    digest,
    inside,
    project_root,
    project_path,
    read_json,
)
from harnessedit.inputs import load_request
from harnessedit.experiments.qualitative import (
    WORKFLOWS,
    check_required_services,
    prepare_config,
    run as run_case,
)
from harnessedit.serving.qualitative import bind_services, resolve_manifest, session_id
from harnessedit.schemas import validate_task_id
from harnessedit.serving.pool import file_lease

COLUMNS = ('direct', 'qwenpei2i', 'editthinker', 'harnessedit')
HEADINGS = re.compile(r'^(\d{2})\s+([A-Za-z]+PE)[：:]\s*(.+)$', re.MULTILINE)


def read_cases(directory):
    directory = Path(directory).expanduser().resolve()
    readme = directory / 'README.txt'
    text = readme.read_text(encoding='utf-8-sig')
    headings = list(HEADINGS.finditer(text))
    if [match.group(1) for match in headings] != [f'{n:02}' for n in range(1, 7)]:
        raise ValueError('Case README must define exactly six numbered workflow sections, 01 through 06')
    workflow_methods = {workflow: method for method, workflow in WORKFLOWS.items()}
    cases = []
    for index, heading in enumerate(headings):
        number, workflow, title = heading.groups()
        if workflow not in workflow_methods:
            raise ValueError(f'Case {number}: unsupported workflow {workflow}')
        section = text[heading.end():headings[index + 1].start() if index + 1 < len(headings) else len(text)]
        photos = re.findall(r'^照片[：:]\s*(.+)$', section, re.MULTILINE)
        prompts = re.findall(r'^原始请求（所有方法一致）[：:]\s*\n(.*?)(?=^用途[：:])',
                             section, re.MULTILINE | re.DOTALL)
        if len(photos) != 1 or len(prompts) != 1 or not prompts[0].strip():
            raise ValueError(f'Case {number}: expected one photo and one original prompt before 用途')
        relative = Path(photos[0].strip())
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError(f'Case {number}: photo must be relative to the cases directory')
        image = directory / relative
        if not image.is_file():
            # This README uses photos/name.jpg while the six supplied files are directly in cases/.
            image = directory / relative.name
        if not image.is_file():
            raise FileNotFoundError(f'Case {number}: image not found: {relative}')
        if not image.resolve().is_relative_to(directory):
            raise ValueError(f'Case {number}: image escapes the cases directory')
        validate_task_id(image.stem)
        if not image.stem.startswith(number + '_'):
            raise ValueError(f'Case {number}: image filename must start with {number}_')
        cases.append({'id': image.stem, 'number': number, 'title': title, 'workflow': workflow,
                      'engine_method': workflow_methods[workflow], 'image': image.resolve(),
                      'prompt': prompts[0].strip()})
    return cases, readme, text


def prepare_plan(directory, pool, seed):
    cases, readme, text = read_cases(directory)
    normalized, records = {}, []
    for case in cases:
        request = load_request([case['image']], case['prompt'], case['id'])
        normalized[case['id']] = request.images[0].data
        records.append({key: value for key, value in case.items() if key != 'image'})
        records[-1].update(source_filename=case['image'].name, source_sha256=digest(case['image'].read_bytes()),
                           input_sha256=request.images[0].sha256, input_file=f'inputs/{case["id"]}.png')
    methods = list(dict.fromkeys(['direct', 'qwenpei2i', 'editthinker', *(c['engine_method'] for c in cases)]))
    configurations = {method: prepare_config(pool, method, seed) for method in methods}
    # Check shared generator, both specialist identities, and the framework VLM once before any generation.
    for method in ('direct', 'qwenpei2i', 'editthinker', cases[0]['engine_method']):
        check_required_services(configurations[method], pool, method)
    identity = {'schema_version': 1, 'seed': seed, 'readme_sha256': digest(readme.read_bytes()),
                'cases': records, 'columns': list(COLUMNS),
                'method_fingerprints': {method: digest(method_configuration(config))
                                        for method, config in configurations.items()},
                'runner_sha256': digest([digest(Path(__file__).read_bytes()),
                                         digest(project_path('src/harnessedit/experiments/qualitative.py').read_bytes())])}
    return identity, normalized, text


def jobs_for(cases):
    for case in cases:
        for method in COLUMNS:
            engine = case['engine_method'] if method == 'harnessedit' else method
            suffix = 'harnessedit_' + case['workflow'] if method == 'harnessedit' else method
            yield case, method, engine, f'{case["id"]}/{method}', f'{case["id"]}__{suffix}.png'


def collect_completed(root, case, engine, filename, job, seed):
    """Recover a completed edit even if interruption preceded the batch-state write."""
    if not job['attempts']:
        return False
    attempt = job['attempts'][-1]
    folder = inside(root, attempt['directory'])
    required = ['summary.json', 'manifest.json', 'result.json', 'final_image.png', 'input.png', 'input.json']
    if any(not (folder / name).is_file() for name in required):
        if job['status'] == 'completed':
            raise ValueError(f'Completed case artifacts are missing: {folder}; preserve history and use a new batch')
        return False
    summary, manifest, result = (read_json(folder / name) for name in required[:3])
    if summary.get('status') != 'completed' or result.get('execution', {}).get('status') != 'completed':
        if job['status'] == 'completed':
            raise ValueError(f'Completed case status changed: {folder}')
        return False
    if (manifest.get('method') != engine or manifest.get('generation_seed') != seed
            or manifest.get('input_sha256') != case['input_sha256'] or manifest.get('memory') != 'none'
            or summary.get('requested_workflow') != WORKFLOWS.get(engine)
            or (engine in WORKFLOWS and result.get('workflow') != WORKFLOWS[engine])
            or digest((folder / 'input.png').read_bytes()) != case['input_sha256']
            or read_json(folder / 'input.json').get('text_instruction') != case['prompt']):
        raise ValueError(f'Cached qualitative run does not match the frozen case: {folder}')
    source = folder / 'final_image.png'
    sha256 = digest(source.read_bytes())
    if job.get('image_sha256') and job['image_sha256'] != sha256:
        raise ValueError(f'Completed output image changed: {source}')
    target = root / 'images' / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.png.tmp')
    shutil.copyfile(source, temporary)
    temporary.replace(target)
    attempt['status'] = 'completed'
    job.update(status='completed', image=f'images/{filename}', image_sha256=sha256, summary=summary, error='')
    return True


def write_report(root, identity, state):
    rows = []
    for case, method, engine, key, _ in jobs_for(identity['cases']):
        job = state['jobs'][key]
        summary = job.get('summary', {})
        rows.append({'case': case['id'], 'method': method, 'engine_method': engine,
            'requested_workflow': case['workflow'] if method == 'harnessedit' else '',
            'executed_workflow': summary.get('executed_workflow', ''), 'status': job['status'],
            'image': job.get('image', ''), 'editing_seconds': summary.get('editing_seconds'),
            'generation_calls': summary.get('generation_calls'),
            'run_directory': job['attempts'][-1]['directory'] if job['attempts'] else '', 'error': job.get('error', '')})
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(root / 'summary.csv', stream.getvalue())
    done = sum(row['status'] == 'completed' for row in rows)
    lines = ['# Six qualitative cases / four methods', '',
             f'Status: {state["status"]}. Final images collected: {done}/24.', '',
             'Shared image seed: ' + str(identity['seed']) + '. Fixed workflows use no memory and no final Judge.', '',
             'Only final generated images are in `images/`. Inputs and per-method intermediate artifacts are separate.', '',
             '[CSV summary](summary.csv) | [Original case README](cases_README.txt)', '']
    for case in identity['cases']:
        lines += [f'## {case["id"]}: {case["workflow"]}', '', case['prompt'], '',
                  f'[Source image]({case["input_file"]})', '',
                  '| Method | Status | Final image | Full run |', '| --- | --- | --- | --- |']
        for row in (r for r in rows if r['case'] == case['id']):
            image = f'[PNG]({row["image"]})' if row['image'] else 'Not generated'
            record = root / row['run_directory'] / 'summary.md' if row['run_directory'] else None
            run = 'See CSV error' if row['error'] else 'Pending'
            if record and record.is_file():
                run = f'[Records]({row["run_directory"]}/summary.md)'
            label = f'HarnessEdit / {case["workflow"]}' if row['method'] == 'harnessedit' else row['method']
            lines.append(f'| {label} | {row["status"]} | {image} | {run} |')
        lines.append('')
    atomic_text(root / 'README.md', '\n'.join(lines))


def run_batch(args):
    manifest, pool = resolve_manifest(args.service_manifest)
    root = (args.resume.expanduser().resolve() if args.resume else
            args.output_root.expanduser().resolve() / 'batches' / session_id())
    if args.resume and not (root / 'manifest.json').is_file():
        raise FileNotFoundError(f'No qualitative batch manifest: {root}')
    saved = read_json(root / 'manifest.json') if args.resume else None
    directory = (args.cases_dir.expanduser().resolve() if args.cases_dir else
                 Path(saved['cases_directory']) if saved else project_root() / 'examples/cases')
    print(f'[Batch] Reading six cases from {directory / "README.txt"}', flush=True)
    with bind_services(manifest):
        identity, inputs, readme_text = prepare_plan(directory, pool, args.seed)
    if saved and (digest(saved['identity']) != saved['sha256'] or saved['identity'] != identity):
        raise ValueError('Frozen cases, seed, or implementation changed; use a new batch instead of mixing runs')
    if not args.resume:
        root.mkdir(parents=True, exist_ok=False)
    with file_lease(root / '.batch.lock', label='qualitative batch'):
        if not saved:
            atomic_json(root / 'manifest.json', {'identity': identity, 'sha256': digest(identity),
                'cases_directory': str(directory), 'service_manifest': str(manifest)})
            atomic_text(root / 'cases_README.txt', readme_text)
        for case in identity['cases']:
            path = inside(root, case['input_file'])
            if path.is_file() and digest(path.read_bytes()) != case['input_sha256']:
                raise ValueError(f'Frozen batch input changed: {path}')
            if not path.is_file():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(inputs[case['id']])
        state_path = root / 'state.json'
        state = read_json(state_path) if state_path.is_file() else {
            'status': 'running', 'jobs': {key: {'status': 'pending', 'attempts': []}
                                        for _, _, _, key, _ in jobs_for(identity['cases'])}}
        expected_keys = {key for _, _, _, key, _ in jobs_for(identity['cases'])}
        if set(state['jobs']) != expected_keys:
            raise ValueError('Batch job state differs from the frozen 24-job plan')
        state['status'] = 'running'
        atomic_json(state_path, state)
        (root / 'images').mkdir(exist_ok=True)
        print(f'[Batch] 6 cases × 4 methods = 24 jobs | output: {root}', flush=True)
        try:
            for index, (case, method, engine, key, filename) in enumerate(jobs_for(identity['cases']), 1):
                job = state['jobs'][key]
                label = f'HarnessEdit / {case["workflow"]}' if method == 'harnessedit' else method
                print(f'[Batch {index}/24] Case {case["number"]}/06 | {label}', flush=True)
                if collect_completed(root, case, engine, filename, job, args.seed):
                    atomic_json(state_path, state)
                    print(f'[Resume] Reusing completed image: {filename}', flush=True)
                    done = sum(j['status'] == 'completed' for j in state['jobs'].values())
                    print(f'[Overall] {index}/24 jobs processed | {done}/24 final images collected', flush=True)
                    continue
                attempt_dir = root / 'runs' / case['id'] / method / session_id()
                job['attempts'].append({'directory': str(attempt_dir.relative_to(root)), 'status': 'running'})
                job.update(status='running', error='')
                atomic_json(state_path, state)
                single = argparse.Namespace(image=str(inside(root, case['input_file'])), prompt=case['prompt'],
                    prompt_file=None, method=engine, seed=args.seed, case_name=case['id'],
                    output_root=root / 'runs', service_manifest=manifest)
                try:
                    code = run_case(single, run_directory=attempt_dir, preserve_image_bytes=True)
                    if code == 130:
                        raise KeyboardInterrupt
                    if code != 0 or not collect_completed(root, case, engine, filename, job, args.seed):
                        summary_path = attempt_dir / 'summary.json'
                        error = read_json(summary_path).get('error') if summary_path.is_file() else 'No successful final output'
                        raise RuntimeError(error or 'Method did not complete')
                except KeyboardInterrupt:
                    job.update(status='interrupted', error='Interrupted; resume this batch to continue')
                    job['attempts'][-1]['status'] = 'interrupted'
                    raise
                except Exception as exc:
                    job.update(status='failed', error=f'{type(exc).__name__}: {exc}')
                    job['attempts'][-1]['status'] = 'failed'
                    print(f'[Batch/error] {key}: {job["error"]}', flush=True)
                atomic_json(state_path, state)
                done = sum(j['status'] == 'completed' for j in state['jobs'].values())
                print(f'[Overall] {index}/24 jobs processed | {done}/24 final images collected', flush=True)
                write_report(root, identity, state)
            state['status'] = 'completed' if all(j['status'] == 'completed' for j in state['jobs'].values()) else 'partial'
            if state['status'] == 'completed':
                expected_files = {filename for _, _, _, _, filename in jobs_for(identity['cases'])}
                if {p.name for p in (root / 'images').iterdir()} != expected_files:
                    raise ValueError('Image collection does not contain exactly the expected 24 PNG files')
        except KeyboardInterrupt:
            state['status'] = 'interrupted'
        except Exception:
            state['status'] = 'partial'
            raise
        finally:
            atomic_json(state_path, state)
            write_report(root, identity, state)
        done = sum(j['status'] == 'completed' for j in state['jobs'].values())
        print(f'[Batch] {state["status"]}: {done}/24 final images', flush=True)
        print(f'[Images] {root / "images"}\n[Summary] {root / "README.md"}', flush=True)
        return 0 if state['status'] == 'completed' else 130 if state['status'] == 'interrupted' else 1
