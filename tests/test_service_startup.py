"""Exercise process imports, environment checks and readiness without model weights."""
from contextlib import nullcontext
import json
import os
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest

from harnessedit.serving import pool, qwen3_vl
from tests.helpers import ROOT


@pytest.mark.parametrize('module', ['harnessedit.serving.pool', 'harnessedit.serving.launch'])
def test_module_entrypoints_do_not_preimport_their_own_runtime(module):
    result = subprocess.run([sys.executable, '-W', 'error::RuntimeWarning', '-m', module, '--help'],
        cwd=ROOT, capture_output=True, text=True, timeout=10,
        env={**os.environ, 'PYTHONPATH': str(ROOT/'src')})
    assert result.returncode == 0, result.stderr
    assert 'RuntimeWarning' not in result.stderr


def test_public_router_export_stays_lazy_and_compatible():
    source = """import sys
import harnessedit
assert 'harnessedit.serving.pool' not in sys.modules
assert 'torch' not in sys.modules
from harnessedit import EditRouter
from harnessedit.router import EditRouter as Expected
assert EditRouter is Expected
"""
    result = subprocess.run([sys.executable, '-c', source], cwd=ROOT,
        env={**os.environ, 'PYTHONPATH': str(ROOT/'src')}, capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stderr


def test_runtime_manifests_use_original_service_dependencies():
    import tomllib
    import yaml
    config = tomllib.loads((ROOT/'pyproject.toml').read_text())
    packages = yaml.safe_load((ROOT/'environments/environment.yml').read_text())['dependencies'][-1]['pip']
    declared = config['project']['dependencies'] + config['project']['optional-dependencies']['serving'] + packages
    assert not any(name.startswith(('jsonschema', 'lm-format-enforcer')) for name in declared)


def test_vlm_relative_model_path_resolves_from_project_root(tmp_path, monkeypatch):
    weights = tmp_path/'weights'
    weights.mkdir()
    monkeypatch.setenv('HARNESS_EDIT_ROOT', str(tmp_path))
    monkeypatch.setitem(sys.modules, 'uvicorn', SimpleNamespace(run=Mock()))
    args = SimpleNamespace(model_path='weights', visible_devices='0', host='127.0.0.1', port=8011)
    with patch.object(qwen3_vl, '_load_model', return_value=(None, None, None)) as loader, \
         patch.object(qwen3_vl, '_create_app', return_value=object()):
        qwen3_vl.main(args)
    assert loader.call_args.args[0].model_path == str(weights)


def test_oversized_request_is_rejected_before_gpu_transfer_or_schema_work():
    class Inputs(dict):
        to = Mock(side_effect=AssertionError('must not allocate GPU memory'))
    processor = Mock()
    processor.apply_chat_template.return_value = Inputs(input_ids=np.array([[1, 2, 3]]))
    args = qwen3_vl._parser().parse_args([])
    model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=16), device='cuda:0')
    payload = {'messages': [{'role': 'user', 'content': 'cases'}], 'max_input_tokens': 2,
               'response_format': {'type': 'json_object'}}
    with pytest.raises(ValueError, match='max_input_tokens'):
        qwen3_vl._generate(processor, model, SimpleNamespace(inference_mode=nullcontext), payload, args)


def test_pool_waits_for_all_roles_and_checks_identity(monkeypatch):
    manifest = {role: [{'base_url': f'http://localhost:{8000+index}/v1', 'model': role}]
                for index, role in enumerate(('vlm', 'judge', 'generator'))}
    count = 0
    class Response:
        status = 200
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def read(self): return json.dumps({'status': 'ok', 'model': self.model}).encode()
    def opened(url, **kwargs):
        nonlocal count
        count += 1
        if count == 1:
            raise OSError('still loading')
        response = Response()
        response.model = ('vlm', 'judge', 'generator')[int(url.split(':')[2].split('/')[0])-8000]
        return response
    monkeypatch.setattr(pool, 'build_opener', lambda *args: SimpleNamespace(open=opened))
    monkeypatch.setattr(pool.time, 'sleep', lambda seconds: None)
    pool.wait_for_pool(manifest, [], 3)
    assert count == 4
    manifest['judge'][0]['model'] = 'wrong judge'
    with pytest.raises(RuntimeError, match='health model'):
        pool.wait_for_pool(manifest, [], 3)


def test_pool_wait_stops_when_owned_worker_has_exited():
    child = subprocess.Popen([sys.executable, '-c', 'pass'])
    child.wait(timeout=5)
    with pytest.raises(RuntimeError, match='exited while loading'):
        pool.wait_for_pool({'vlm': [{'base_url': 'http://localhost:8011/v1'}]}, [child.pid], 3)


def test_changed_distillation_capacity_cannot_reuse_an_incompatible_cache(tmp_path):
    from harnessedit.memory.distillation import distill
    from harnessedit.testing import FakeVLMBackend
    from tests.test_memory_retrieval import record
    rows = [record('a', 'change car')]
    distill(rows, FakeVLMBackend(), tmp_path, {}, observed=rows, max_new_rules=0)
    with pytest.raises(ValueError, match='inputs changed'):
        distill(rows, FakeVLMBackend(), tmp_path, {}, observed=rows, max_new_rules=1)
