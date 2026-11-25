"""Persistent 4/2/2 pools plus two co-resident specialists for qualitative cases."""
from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener
import uuid

from harnessedit.config import load_project_config
from harnessedit.common.paths import atomic_json, project_path, project_root, read_json
from harnessedit.serving.paths import gpu_lease_path, machine_key
from harnessedit.serving.pool import file_lease, load_pool, stop_service_groups

GENERATOR = 'qwen_image2.1'
SERVICE_ROOT = project_root() / 'outputs/services/qualitative'
ENDPOINT_ENV = ('EDITROUTER_SERVICE_GROUP', 'EDITROUTER_VLM_BASE_URL', 'EDITROUTER_GENERATOR_BASE_URL',
                'EDITROUTER_SERVICE_HOST', 'EDITROUTER_VLM_BASE_PORT', 'EDITROUTER_GENERATOR_BASE_PORT',
                'EDITROUTER_SERVICE_PORT_STRIDE', 'EDITROUTER_JUDGE_BASE_URL', 'EDITROUTER_JUDGE_BASE_PORT')


def active_path():
    return SERVICE_ROOT / machine_key() / 'active.json'


def session_id():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + uuid.uuid4().hex[:8]


@contextmanager
def bind_services(manifest):
    """Never let inherited D/E endpoint overrides redirect a qualitative request."""
    names = (*ENDPOINT_ENV, 'EDITROUTER_SERVICE_MANIFEST')
    previous = {name: os.environ.get(name) for name in names}
    for name in ENDPOINT_ENV:
        os.environ.pop(name, None)
    os.environ['EDITROUTER_SERVICE_MANIFEST'] = str(manifest)
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def resolve_manifest(value=None):
    if value:
        path = Path(value).expanduser().resolve()
    else:
        pointer = active_path()
        if not pointer.is_file():
            raise FileNotFoundError('No qualitative services registered. Start scripts/run_qualitative_service.sh first.')
        path = Path(read_json(pointer)['manifest'])
    if not path.is_file():
        raise FileNotFoundError(f'Service manifest not found: {path}; restart qualitative services')
    pool = read_json(path)
    if pool.get('kind') != 'qualitative' or pool.get('status') != 'ready':
        raise ValueError(f'Qualitative services are not ready: {path}')
    with bind_services(path):
        load_pool()  # Validate the common model-pool schema without making requests.
    return path, pool


def check_entry(entry, *, timeout=3):
    url = entry['base_url'].rstrip('/').removesuffix('/v1') + '/health'
    with build_opener(ProxyHandler({})).open(url, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f'HTTP {response.status}: {url}')
        health = json.loads(response.read())
    for field, expected in [('model', entry['model']), ('visible_devices', entry['devices'])]:
        if health.get(field) != expected:
            raise ValueError(f'{url}: {field}={health.get(field)!r}, expected {expected!r}')
    if entry.get('model_path') and Path(health.get('model_path', '')).resolve() != Path(entry['model_path']).resolve():
        raise ValueError(f'{url}: loaded checkpoint path differs from the service manifest')
    if entry.get('generator_id') and health.get('generator_id') != entry['generator_id']:
        raise ValueError(f'{url}: Generator identity mismatch')
    if entry.get('method') and health.get('prompt_enhancer_method') != entry['method']:
        raise ValueError(f'{url}: specialized model method mismatch')
    return health


def parse_gpus(value):
    values = [part.strip() for part in value.split(',')]
    if len(values) != 8 or any(not v.isdigit() for v in values) or len({int(v) for v in values}) != 8:
        raise argparse.ArgumentTypeError('--gpus requires eight distinct GPU indices: four VLMs, two Judges, two Generators')
    return [str(int(v)) for v in values]


def service_plan(args):
    """Build commands using local configuration only; no model imports or inference."""
    from harnessedit.baselines import configure
    from harnessedit.serving.models import model_path
    base = load_project_config(args.config_dir, generator=GENERATOR)
    external = {method: configure(base, method, args.external_settings).default['external_baseline']
                for method in ('qwen-edit-pe', 'editthinker')}
    generator = base.generators[GENERATOR]
    descriptors = []
    for role, indices, port, name, path in (
        ('vlm', range(4), args.vlm_port, base.default['mllm']['model'], model_path(base.default['mllm']['model'])),
        ('judge', range(4, 6), args.judge_port, base.default['evaluator']['model'], model_path(base.default['evaluator']['model'], 'judge')),
        ('generator', range(6, 8), args.generator_port, generator['model'], os.environ.get('QWEN_IMAGE_EDIT_MODEL_PATH') or generator['model_path'])):
        for replica, index in enumerate(indices):
            descriptors.append((role, args.gpus[index], port + replica * 10, name, path, None))
    for index, method, port, variable in ((0, 'qwen-edit-pe', args.qwenpe_port, 'QWEN_EDIT_PE_MODEL_PATH'),
                                         (1, 'editthinker', args.editthinker_port, 'EDITTHINKER_MODEL_PATH')):
        values = external[method]
        descriptors.append(('prompt_enhancer', args.gpus[index], port, values['model'],
                            os.environ.get(variable) or values['model_path'], method))
    ports = [item[2] for item in descriptors]
    if len(set(ports)) != len(ports) or any(not 1 <= p <= 65535 for p in ports):
        raise ValueError('All service ports must be distinct integers in [1,65535]')
    plans = []
    for index, (role, gpu, port, model, path, method) in enumerate(descriptors):
        entry = {'base_url': f'http://{args.host}:{port}/v1', 'devices': gpu,
                 'model': model, 'model_path': str(project_path(path))}
        if role == 'generator':
            entry['generator_id'] = GENERATOR
            command = [sys.executable, '-m', 'harnessedit.serving.image_edit', '--generator', GENERATOR,
                       '--config-dir', str(args.config_dir), '--load-mode', 'single']
        elif role in ('vlm', 'judge'):
            command = [sys.executable, '-m', 'harnessedit.serving.qwen3_vl', '--device-map', 'auto']
        else:
            entry['method'] = method
            command = [sys.executable, '-m', 'harnessedit.serving.prompt_enhancer', '--method', method,
                       '--settings', str(args.external_settings)]
        command += ['--model-path', entry['model_path'], '--model-name', entry['model'],
                    '--visible-devices', gpu, '--host', args.host, '--port', str(port)]
        plans.append({'role': role, 'label': f'{role}_{index}', 'entry': entry, 'command': command, 'port': port})
    return plans


def check_free_gpus(gpus, max_used):
    try:
        raw = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used',
                                       '--format=csv,noheader,nounits'], text=True, timeout=10)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError('Cannot check GPU occupancy with nvidia-smi') from exc
    used = {parts[0].strip(): int(parts[1].strip()) for line in raw.splitlines()
            if len(parts := line.split(',')) == 2}
    for gpu in gpus:
        if gpu not in used:
            raise ValueError(f'GPU {gpu} is not visible to nvidia-smi')
        if used[gpu] > max_used:
            raise RuntimeError(f'GPU {gpu} is busy ({used[gpu]} MiB); choose eight available GPUs')


def launch(args):
    folder = args.log_root / machine_key() / session_id()
    manifest = folder / 'pool.json'
    pointer = active_path()
    with file_lease(gpu_lease_path(), label='local model-service GPUs'), \
         file_lease(pointer.with_suffix('.lock'), label='qualitative service launcher'), bind_services(manifest):
        plans = service_plan(args)
        for plan in plans:
            if not Path(plan['entry']['model_path']).is_dir():
                raise FileNotFoundError(f'{plan["role"]}: weights not found: {plan["entry"]["model_path"]}')
            # Probe availability by binding, never connect to or reuse another run's service.
            with socket.socket() as probe:
                try:
                    probe.bind((args.host, plan['port']))
                except OSError as exc:
                    raise RuntimeError(f'Port {plan["port"]} is already in use') from exc
        check_free_gpus(args.gpus, args.max_used_memory_mib)
        folder.mkdir(parents=True, exist_ok=False)
        pool = {'schema_version': 1, 'kind': 'qualitative', 'status': 'starting', 'owner_pid': os.getpid(),
                'machine': machine_key(), 'generator_id': GENERATOR,
                'config_dir': str(args.config_dir), 'external_settings': str(args.external_settings),
                **{role: [p['entry'] for p in plans if p['role'] == role]
                   for role in ('vlm', 'judge', 'generator', 'prompt_enhancer')}}
        atomic_json(manifest, pool)
        children, logs = [], []
        old_handlers = {}
        def interrupted(signum, frame):
            raise KeyboardInterrupt
        for sig in (signal.SIGINT, signal.SIGTERM):
            old_handlers[sig] = signal.signal(sig, interrupted)
        try:
            print(f'[Services] Logs: {folder}', flush=True)
            for plan in plans:
                log = (folder / f'{plan["label"]}.log').open('x', encoding='utf-8')
                logs.append(log)
                child = subprocess.Popen(plan['command'], cwd=project_root(), stdin=subprocess.DEVNULL,
                    stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                children.append(child)
                print(f'[Load] {plan["entry"]["model"]} | GPU {plan["entry"]["devices"]} | {plan["entry"]["base_url"]}', flush=True)
            pool['processes'] = [{'role': plan['role'], 'pid': child.pid,
                                   'log': str(folder / f'{plan["label"]}.log')}
                                  for plan, child in zip(plans, children)]
            atomic_json(manifest, pool)
            deadline, last_notice, pending = time.monotonic() + args.startup_timeout, 0., list(plans)
            while pending:
                if any(child.poll() is not None for child in children):
                    raise RuntimeError(f'A model process exited while loading; inspect logs in {folder}')
                for plan in list(pending):
                    try:
                        check_entry(plan['entry'], timeout=1)
                    except (OSError, ValueError, RuntimeError) as exc:
                        plan['last_error'] = str(exc)
                    else:
                        pending.remove(plan)
                        print(f'[Ready] {plan["entry"]["model"]}', flush=True)
                if pending and time.monotonic() > deadline:
                    raise TimeoutError('Model loading timed out: ' + '; '.join(
                        f'{p["role"]}: {p.get("last_error", "loading")}' for p in pending))
                if pending and time.monotonic() - last_notice >= 30:
                    print('[Loading] ' + ', '.join(p['role'] for p in pending), flush=True)
                    last_notice = time.monotonic()
                if pending:
                    time.sleep(1)
            # Preserve the existing specialized PE prompt/pixel-budget identity checks.
            from harnessedit.baselines import configure, check_service
            base = load_project_config(args.config_dir, generator=GENERATOR)
            for method in ('qwen-edit-pe', 'editthinker'):
                check_service(configure(base, method, args.external_settings))
            pool['status'] = 'ready'
            atomic_json(manifest, pool)
            atomic_json(pointer, {'manifest': str(manifest), 'owner_pid': os.getpid()})
            print(f'[Services] All framework, Judge, Generator and specialist replicas are ready. Manifest: {manifest}', flush=True)
            print('[Services] Keep this terminal open. Run cases in another terminal; Ctrl+C stops these services.', flush=True)
            while all(child.poll() is None for child in children):
                time.sleep(1)
            raise RuntimeError(f'A model process exited; inspect logs in {folder}')
        except KeyboardInterrupt:
            pool['status'] = 'stopped'
            print('\n[Services] Stopping owned model processes', flush=True)
        except Exception as exc:
            pool['status'] = 'failed'
            pool['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            for sig in old_handlers:
                signal.signal(sig, signal.SIG_IGN)
            try:
                stop_service_groups([child.pid for child in children])
                for child in children:
                    child.wait(timeout=5)
            finally:
                if pointer.is_file() and read_json(pointer).get('manifest') == str(manifest):
                    pointer.unlink()
                atomic_json(manifest, pool)
                for log in logs:
                    log.close()
                for sig, handler in old_handlers.items():
                    signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', type=parse_gpus, default=parse_gpus('0,1,2,3,4,5,6,7'),
                        help='Eight indices: four framework VLMs, two Judges, two Generators; specialists share the first two VLM cards')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--generator-port', type=int, default=8008)
    parser.add_argument('--qwenpe-port', type=int, default=8079)
    parser.add_argument('--editthinker-port', type=int, default=8099)
    parser.add_argument('--vlm-port', type=int, default=8011)
    parser.add_argument('--judge-port', type=int, default=8051)
    parser.add_argument('--config-dir', type=Path, default=project_root() / 'configs')
    parser.add_argument('--external-settings', type=Path, default=project_root() / 'configs/runtime/external_baselines.yaml')
    parser.add_argument('--log-root', type=Path, default=SERVICE_ROOT)
    parser.add_argument('--startup-timeout', type=float, default=1800)
    parser.add_argument('--max-used-memory-mib', type=int, default=1024)
    args = parser.parse_args(argv)
    for key in ('config_dir', 'external_settings', 'log_root'):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    if args.host in ('0.0.0.0', '::') or not args.host.strip():
        parser.error('--host must be a connectable local address, e.g. 127.0.0.1')
    if not math.isfinite(args.startup_timeout) or args.startup_timeout <= 0 or args.max_used_memory_mib < 0:
        parser.error('Startup timeout must be positive; GPU memory threshold must be nonnegative')
    try:
        launch(args)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
        print(f'[Services/error] {exc}', file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
