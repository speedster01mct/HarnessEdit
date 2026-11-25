"""Run the six-case qualitative comparison, or one method on a supplied image."""
import argparse
from pathlib import Path
import sys
import threading
import time

import harnessedit.baselines as baselines
from harnessedit.backends.generator import build_generator_backend
from harnessedit.config import load_project_config
from harnessedit.diagnostics import detail, study_log
from harnessedit.common.paths import atomic_json, atomic_text, digest, project_root, read_json
from harnessedit.execution_progress import execution_progress
from harnessedit.inputs import load_request
from harnessedit.serving.qualitative import (
    GENERATOR,
    bind_services,
    check_entry,
    resolve_manifest,
    session_id,
)
from harnessedit.registries import (
    build_generator_registry,
    build_workflow_registry,
    validate_fixed_generator,
)
from harnessedit.runtime.direct import execute as direct_edit
from harnessedit.runtime.factory import build_runtime
from harnessedit.runtime.generator_node import GeneratorNode
from harnessedit.schemas import validate_task_id
from harnessedit.serving.pool import model_queue_seconds
from harnessedit.timing import active_seconds

WORKFLOWS = {'reasonpe': 'ReasonedPE', 'groundedpe': 'GroundedPE', 'constrainedpe': 'ConstrainedPE',
             'evidencepe': 'EvidencePE', 'structurepe': 'StructurePE', 'skillguidedpe': 'SkillGuidedPE',
             'verifype': 'VerifyPE', 'hybridpe': 'HybridPE', 'harnessdirectpe': 'DirectPE'}
EXTERNAL = {'qwenpei2i': 'qwen-edit-pe', 'editthinker': 'editthinker'}
METHODS = ('direct', *EXTERNAL, *WORKFLOWS)


def method_name(value):
    name = value.strip().lower().replace('-', '').replace('_', '')
    aliases = {'reasonedpe': 'reasonpe', 'qweneditpe': 'qwenpei2i', 'directpe': 'direct',
               'constrainpe': 'constrainedpe', 'groundpe': 'groundedpe', 'skillpe': 'skillguidedpe'}
    name = aliases.get(name, name)
    if name not in METHODS:
        raise argparse.ArgumentTypeError('Unknown method. Choose: ' + ', '.join(METHODS))
    return name


def parser():
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument('--image', '--input-image')
    prompt = result.add_mutually_exclusive_group()
    prompt.add_argument('--prompt', '--instruction')
    prompt.add_argument('--prompt-file', type=Path)
    result.add_argument('--method', type=method_name)
    result.add_argument('--batch', action='store_true', help='Run all six README cases with four methods (default without single-case arguments)')
    result.add_argument('--cases-dir', type=Path, help='Case directory with README.txt; defaults to project cases/')
    result.add_argument('--resume', type=Path, help='Resume an existing qualitative batch directory')
    result.add_argument('--seed', type=int, default=0)
    result.add_argument('--case-name', default='')
    result.add_argument('--output-root', type=Path, default=project_root() / 'outputs/qualitative')
    result.add_argument('--service-manifest', type=Path)
    return result


class Progress:
    """Print stage transitions and one short heartbeat during long requests."""
    def __init__(self):
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.stage, self.started = 'Preparing case', time.monotonic()

    def __enter__(self):
        self.thread = threading.Thread(target=self._heartbeat, name='qualitative-progress', daemon=True)
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()

    def __call__(self, message):
        with self.lock:
            self.stage, self.started = message, time.monotonic()
            print(f'[Stage] {message}', flush=True)
            detail(f'[stage] {message}')

    def _heartbeat(self):
        while not self.stop.wait(30):
            with self.lock:
                print(f'[Waiting] {self.stage} | {time.monotonic() - self.started:.0f}s in this stage', flush=True)


def prepare_config(pool, method, seed):
    """No snapshot resolution, learning, timing collection or benchmark settings."""
    config = load_project_config(pool['config_dir'], generator=GENERATOR)
    routing = config.default['routing']
    routing.update(strategy='harness', execution_guidance=False)
    routing.setdefault('experience', {}).update(snapshot=None, snapshot_root=None, use_cases=False, use_principles=False)
    routing.setdefault('latency', {}).update(observe=False, reference={'stages': {}}, reuse_analysis=False)
    config.default['benchmark_seed'] = seed
    # The manifest controls transport; configured identities must still match the served models.
    if config.generators[GENERATOR]['model'] != pool['generator'][0]['model']:
        raise ValueError('Generator configuration changed after service startup; restart qualitative services')
    if method in WORKFLOWS and config.default['mllm']['model'] != pool['vlm'][0]['model']:
        raise ValueError('VLM configuration changed after service startup; restart qualitative services')
    if method in EXTERNAL:
        config = baselines.configure(config, EXTERNAL[method], pool['external_settings'])
        values = config.default['external_baseline']
        entries = [entry for entry in pool['prompt_enhancer'] if entry['method'] == EXTERNAL[method]]
        if len(entries) != 1 or entries[0]['model'] != values['model']:
            raise ValueError('Specialist configuration/manifest mismatch')
        values['base_urls'] = [entries[0]['base_url']]
    return config


def check_required_services(config, pool, method):
    check_entry(pool['generator'][0])
    if method in WORKFLOWS:
        check_entry(pool['vlm'][0])
    elif method in EXTERNAL:
        entry = next(e for e in pool['prompt_enhancer'] if e['method'] == EXTERNAL[method])
        check_entry(entry)
        baselines.check_service(config)


def execute_case(request, config, method, root, seed, progress):
    if method in WORKFLOWS:
        workflow = WORKFLOWS[method]
        runtime = build_runtime(config, requested_workflow=workflow)
        started, queued = time.perf_counter(), model_queue_seconds()
        # Use the same analyzed fixed-workflow path as runtime.run; root already contains input/log records.
        progress(f'HarnessEdit / {workflow}: analyzing input')
        profiled, buckets = runtime.analyze(request)
        progress(f'HarnessEdit / {workflow}: compiling fixed workflow (no memory)')
        routed_at = time.perf_counter()
        route = runtime.router.manual_decision(request, profiled.task_profile, profiled.task_analysis,
                                               profiled.signature_result, buckets, workflow)
        result = runtime.execute_analyzed(request, profiled, buckets, route, output_dir=str(root.parent),
            artifact_dir=str(root), seed=seed, evaluate_outcome=False, started=started,
            queued_at=queued, router_seconds=time.perf_counter() - routed_at)
        return result.payload, result.paths
    spec = validate_fixed_generator(build_generator_registry(config.generators), GENERATOR,
                                    build_workflow_registry(config.workflows))
    node = GeneratorNode(build_generator_backend(spec))
    if method == 'editthinker':
        from harnessedit.baselines.editthinker import execute
        return execute(request, config, node, root)
    started, queued = time.perf_counter(), model_queue_seconds()
    prompt, preparation = None, None
    if method == 'qwenpei2i':
        from harnessedit.baselines.prompt_edit import rewrite
        prompt, preparation = rewrite(request, config, root)
    return direct_edit(request, node, root, generator=GENERATOR, seed=seed, prompt=prompt,
                       preparation=preparation, started_at=started, queued_at=queued)


def write_summary(root, request, method, seed, payload, status, error=''):
    latency = payload.get('latency', {})
    seconds = active_seconds(latency)
    costs = payload.get('costs', {}).get('generator', {})
    count = costs.get('edit_calls')
    generator_record = read_json(root / 'editthinker.json') if (root / 'editthinker.json').is_file() else {}
    overview = {'status': status, 'method': method, 'requested_workflow': WORKFLOWS.get(method),
                'executed_workflow': payload.get('workflow'), 'generator': GENERATOR, 'seed': seed,
                'memory': 'none', 'final_judge': 'not_run', 'editing_seconds': seconds,
                'generation_calls': count, 'error': error}
    atomic_json(root / 'summary.json', overview)
    links = ['[Input](input.png)', '[Result](result.json)', '[Log](run.log)']
    for name in ('trace.jsonl', 'details.json', 'rewrite.json', 'editthinker.json', 'failure.json'):
        if (root / name).is_file():
            links.append(f'[{name}]({name})')
    lines = [f'# Qualitative case: {method}', '', f'Status: {status}', '',
             f'Generator: Qwen-Image-2.1; image seed: {seed}; memory: none; final Judge: not run.', '',
             '## Original instruction', '', request.text_instruction, '', '## Execution', '',
             f'- Requested workflow: {WORKFLOWS.get(method, "external/direct baseline")}',
             f'- Executed workflow: {payload.get("workflow", "unavailable")}',
             f'- Generation calls: {count if count is not None else "unavailable"}',
             f'- Active editing seconds: {seconds if seconds is not None else "unavailable"}', '',
             ' | '.join(links), '']
    if status == 'completed':
        lines += ['## Final image', '', '![Final image](final_image.png)', '']
    if method in WORKFLOWS:
        lines += ['Fixed workflow / no memory. Inspect trace and primitive artifacts for actual assistance and fallback status.', '']
    if generator_record:
        lines += [f'EditThinker stop reason: {generator_record.get("stop_reason", "unknown")}', '']
    if error:
        lines += ['## Error', '', error, '']
    atomic_text(root / 'summary.md', '\n'.join(lines))


def run(args, *, run_directory=None, preserve_image_bytes=False):
    instruction = args.prompt_file.expanduser().resolve().read_text(encoding='utf-8') if args.prompt_file else args.prompt
    case_name = args.case_name.strip() or 'case-' + session_id()
    validate_task_id(case_name)
    request = load_request([args.image], instruction, case_name, preserve_image_bytes=preserve_image_bytes)
    manifest, pool = resolve_manifest(args.service_manifest)
    with bind_services(manifest):
        config = prepare_config(pool, args.method, args.seed)
        print(f'[Case] {case_name} | method={args.method} | generator=Qwen-Image-2.1 | seed={args.seed}', flush=True)
        print('[Services] Checking the models required by this method', flush=True)
        check_required_services(config, pool, args.method)
        root = (Path(run_directory).resolve() if run_directory is not None else
                args.output_root.expanduser().resolve() / case_name / args.method / session_id())
        root.mkdir(parents=True, exist_ok=False)
        (root / 'input.png').write_bytes(request.images[0].data)
        atomic_json(root / 'input.json', {**request.metadata(), 'original_file_sha256':
                                         digest(Path(request.images[0].source_path).read_bytes())})
        atomic_json(root / 'manifest.json', {'schema_version': 1, 'method': args.method,
            'requested_workflow': WORKFLOWS.get(args.method), 'generator': GENERATOR, 'generation_seed': args.seed,
            'service_manifest': str(manifest), 'service_manifest_sha256': digest(manifest.read_bytes()),
            'memory': 'none', 'final_judge': False, 'input_sha256': request.images[0].sha256,
            'generator_parameters': {**config.generators[GENERATOR]['default_params'], 'seed': args.seed}})
        print(f'[Output] Run directory: {root}', flush=True)
        payload, status, error = {}, 'failed', ''
        try:
            with study_log(root, log_path=root / 'run.log'), Progress() as progress, execution_progress(progress):
                payload, _ = execute_case(request, config, args.method, root, args.seed, progress)
                status = payload.get('execution', {}).get('status', 'failed')
                error = payload.get('execution', {}).get('error') or ''
                if status != 'completed' or not (root / 'final_image.png').is_file():
                    raise RuntimeError(error or f'Editing ended with status={status} or no final image')
        except KeyboardInterrupt:
            status, error = 'interrupted', 'Interrupted by user; model services remain running'
        except Exception as exc:
            status, error = 'failed', f'{type(exc).__name__}: {exc}'
        finally:
            if status != 'completed':
                if not (root / 'failure.json').exists():
                    atomic_json(root / 'failure.json', {'failure_stage': 'qualitative_case', 'error': error,
                        'requested_workflow': WORKFLOWS.get(args.method)})
                if not (root / 'result.json').exists():
                    atomic_json(root / 'result.json', {'task': request.metadata(),
                        'execution': {'status': status, 'error': error}, 'images': {'final': None}})
            write_summary(root, request, args.method, args.seed, payload, status, error)
        if status == 'completed':
            print(f'[Done] Final image: {root / "final_image.png"}', flush=True)
        else:
            print(f'[Case/error] {error}\n[Details] {root / "run.log"}', file=sys.stderr, flush=True)
        print(f'[Output] Summary: {root / "summary.md"}', flush=True)
        return 0 if status == 'completed' else 130 if status == 'interrupted' else 1


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    single_requested = any((args.image, args.prompt is not None, args.prompt_file, args.method))
    batch_requested = args.batch or args.cases_dir is not None or args.resume is not None or not single_requested
    if batch_requested and (single_requested or args.case_name):
        cli.error('Batch mode cannot be combined with --image/--prompt/--method/--case-name')
    if not batch_requested and (not args.image or args.method is None or
                                (args.prompt is None and args.prompt_file is None)):
        cli.error('Single-case mode requires --image, --prompt (or --prompt-file), and --method')
    try:
        if batch_requested:
            from harnessedit.experiments.qualitative_batch import run_batch
            return run_batch(args)
        return run(args)
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        print(f'[Case/error] {exc}', file=sys.stderr, flush=True)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
