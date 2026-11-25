"""Machine-local GPU leases and machine/run/session-scoped service artifacts."""
from dataclasses import dataclass
from datetime import datetime, timezone
import os
from pathlib import Path
import re
import socket
import uuid

from harnessedit.common.paths import digest, project_path


def run_name(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]{0,79}', value):
        raise ValueError('run-name must be 1–80 letters/digits/underscore/dot/hyphen, starting with a letter or digit')
    return value


def machine_key():
    hostname = socket.gethostname()
    try:
        machine_id = Path('/etc/machine-id').read_text().strip()
    except OSError:
        machine_id = ''
    label = re.sub(r'[^A-Za-z0-9_.-]', '_', hostname)[:60] or 'host'
    return label + '-' + digest([hostname, machine_id])[:12]


def gpu_lease_path():
    # /tmp is intentionally node-local, not the shared project/NFS tree and not
    # TMPDIR (which may itself point at shared storage). All D/E roots on one
    # machine must contend for the same eight GPUs, regardless of log namespace.
    return Path('/tmp') / f'editrouter-gpu-{os.getuid()}-{machine_key()}.lock'


@dataclass(frozen=True)
class ServiceSession:
    host: str
    name: str
    session_id: str
    folder: Path

    @property
    def manifest(self):
        return self.folder / 'pool.json'


def service_session(root, generator, options):
    root = Path(root).resolve()
    host = machine_key()
    name = run_name(options.get('run_name') or ('study-' + digest(str(root))[:12]))
    session_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + f'-{os.getpid()}-{uuid.uuid4().hex[:8]}'
    base = project_path(options['root']) if options.get('root') else root / 'services'
    folder = base / host / name / session_id / run_name(generator)
    return ServiceSession(host, name, session_id, folder)


def scientific_config(config):
    """Relocating logs or renaming a launch must not invalidate measured results."""
    import copy
    result = copy.deepcopy(config)
    for key in ('root', 'run_name'):
        result.get('services', {}).pop(key, None)
    return result
