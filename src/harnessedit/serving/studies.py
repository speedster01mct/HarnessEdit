"""Owned service process groups; never terminate an existing user's services."""
from contextlib import contextmanager
import os
import signal
import subprocess
import sys
import time

from harnessedit.common.paths import project_root, read_json, atomic_json
from harnessedit.serving.pool import file_lease, resolve_groups, pool_path
from harnessedit.config import load_project_config
from harnessedit.diagnostics import detail
from harnessedit.serving.health import check_services
from harnessedit.serving.paths import service_session, gpu_lease_path


def validate_layout(options):
    from harnessedit.serving.pool import load_pool
    pool = load_pool() or {}
    for role, key, count in [('vlm', 'vlm_gpus', 4), ('judge', 'judge_gpus', 2), ('generator', 'generator_gpus', 2)]:
        if not options.get('strict_layout', True):
            count = len(options[key])
        entries = pool.get(role, [])
        if len(entries) != count or {e.get('devices') for e in entries} != {str(v) for v in options[key]}:
            raise ValueError(f'{role}: expected {count} independent single-card replicas on {options[key]}')
    if len(resolve_groups(options.get('groups', 'auto'))) != (4 if options.get('strict_layout', True) else len(options['vlm_gpus'])):
        raise ValueError('studies must use all four framework VLM entrances')


@contextmanager
def running(generator, root, options):
    config_dir = options.get("config_dir", str(project_root() / "configs"))
    extra = list(options.get("serve_args", []))
    if any(arg.split('=')[0] in {'--vlm-gpus', '--judge-gpus', '--generator-gpus', '--vlm-device', '--judge-device', '--generator-device', '--groups'}
           for arg in extra):
        raise ValueError('configure GPU placement through vlm_gpus/judge_gpus/generator_gpus, not serve_args')
    # Do not allow a pass-through flag to silently escape this run's namespace.
    if any(arg == '--log-dir' or arg.startswith('--log-dir=') for arg in extra):
        raise ValueError('set services.root / --service-root instead of --log-dir in serve_args')
    session = service_session(root, generator, options)
    folder = session.folder
    if options.get("mode", "auto") == "existing":
        with file_lease(gpu_lease_path(), label='local supplementary GPU pool'):
            base = load_project_config(config_dir, generator=generator)
            check_services(base, resolve_groups(options.get("groups", "auto")))
            validate_layout(options)
            atomic_json(folder / 'attachment.json', {'host': session.host, 'run_name': session.name,
                'session_id': session.session_id, 'external_manifest': str(pool_path().resolve()),
                'owns_services': False})
            from harnessedit.serving.topology import execution_topology
            execution_topology(root, generator, session_folder=folder)
            detail(f'[services] attached to {pool_path()}; session={folder}')
            yield
        return
    manifest = session.manifest
    old = os.environ.get("EDITROUTER_SERVICE_MANIFEST")
    process = None
    # Separate hosts may run D/E concurrently, including on one shared checkout.
    # Separate log names on the same host must not permit double GPU allocation.
    with file_lease(gpu_lease_path(), label='local supplementary GPU pool'):
        folder.mkdir(parents=True, exist_ok=False)
        atomic_json(folder / 'session.json', {'host': session.host, 'run_name': session.name,
            'session_id': session.session_id, 'generator': generator,
            'results_root': str(root), 'manifest': str(manifest), 'owns_services': True})
        detail(f'[services] generator={generator}; session={folder}')
        os.environ["EDITROUTER_SERVICE_MANIFEST"] = str(manifest)
        args = [sys.executable, "-m", "harnessedit", "serve", "--generator", generator,
                "--config-dir", str(config_dir),
                "--vlm-gpus", ','.join(str(v) for v in options['vlm_gpus']),
                "--judge-gpus", ','.join(str(v) for v in options['judge_gpus']),
                "--generator-gpus", ','.join(str(v) for v in options['generator_gpus']),
                "--log-dir", str(folder / "logs")]
        environment = options.get("generator_envs", {}).get(generator)
        if environment:
            args += ["--generator-env", environment]
        args += extra
        try:
            with (folder / "launcher.log").open("x") as log:
                process = subprocess.Popen(args, cwd=project_root(), stdout=log, stderr=subprocess.STDOUT,
                                           start_new_session=True)
                deadline = time.monotonic() + options.get("startup_timeout", 1800)
                last_notice = 0
                while True:
                    if process.poll() is not None:
                        raise RuntimeError(f"service launcher exited ({process.returncode}); see {folder / 'launcher.log'}")
                    if manifest.is_file():
                        try:
                            read_json(manifest)
                            base = load_project_config(config_dir, generator=generator)
                            check_services(base, resolve_groups(options.get("groups", "auto")))
                            break
                        except (OSError, ValueError, RuntimeError, ConnectionError):
                            pass
                    if time.monotonic() > deadline:
                        raise TimeoutError(f"service startup timed out; see {folder}")
                    if time.monotonic() - last_notice > 30:
                        detail(f"[services] waiting for {generator}; logs={folder}")
                        last_notice = time.monotonic()
                    time.sleep(2)
                from harnessedit.serving.topology import execution_topology
                validate_layout(options)
                execution_topology(root, generator, session_folder=folder)
                yield
        finally:
            if process is not None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    process.wait()
            if old is None:
                os.environ.pop("EDITROUTER_SERVICE_MANIFEST", None)
            else:
                os.environ["EDITROUTER_SERVICE_MANIFEST"] = old
