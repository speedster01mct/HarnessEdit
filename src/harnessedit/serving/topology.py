"""Pin measured service and hardware topology across resumptions."""
from harnessedit.common.records import pinned

def execution_topology(root, generator, *, session_folder=None):
    """Save only stable serving/hardware fields, never credentials or transient PIDs."""
    import os
    import socket
    import subprocess
    from harnessedit.serving.pool import load_pool
    pool = load_pool() or {}
    def sanitize(value):
        if isinstance(value, dict):
            return {k: sanitize(v) for k, v in value.items() if k in {
                'groups', 'vlm', 'judge', 'generator', 'prompt_enhancer', 'method', 'group_id', 'base_url', 'model', 'model_name',
                'device', 'devices', 'visible_devices', 'gpu', 'gpus', 'generator_id'}}
        if isinstance(value, list):
            return [sanitize(v) for v in value]
        return value
    hardware = subprocess.run(['nvidia-smi', '--query-gpu=uuid,name,memory.total', '--format=csv,noheader'],
                              capture_output=True, text=True, check=True).stdout.strip()
    topology = pinned(root / 'services' / 'topology' / generator / 'topology.json', {
        'host': socket.gethostname(), 'pool': sanitize(pool), 'gpus': hardware,
        'cuda_visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES')})
    if session_folder is not None:
        pinned(session_folder / 'topology.json', topology)
    return topology

