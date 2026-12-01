"""Exercise separate model roles and local loading with fake services only."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import io
import json
import os
import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from harnessedit.config import load_project_config, with_service_group
from harnessedit.judging.learning import learning_settings
from harnessedit.memory.backends import distillation_backend
from harnessedit.serving import pool
from harnessedit.serving.models import model_path
from tests.helpers import ROOT


@pytest.fixture
def services(tmp_path, monkeypatch):
    for name in tuple(os.environ):
        if name.startswith(('EDITROUTER_', 'QWEN3_')):
            monkeypatch.delenv(name)
    monkeypatch.setenv('EDITROUTER_SERVICE_MANIFEST', str(tmp_path / 'pool.json'))
    manifest = {role: [{'devices': str(offset + i), 'base_url': f'http://127.0.0.1:{port + 10*i}/v1',
                        'model': model} for i in range(count)]
                for role, offset, port, count, model in (
                    ('vlm', 0, 8011, 4, 'Qwen3.5-9B'), ('judge', 4, 8051, 2, 'Qwen3.8-27B'),
                    ('generator', 6, 8008, 2, 'Qwen-Image-2.1'))}
    pool.pool_path().write_text(json.dumps(manifest))
    monkeypatch.setattr(pool.random.SystemRandom, 'shuffle', lambda *args: None)
    return manifest


def test_framework_and_warmup_scoring_keep_different_identities(services):
    base = load_project_config(ROOT / 'configs')
    assert learning_settings(base)['model'] == 'Qwen3.8-27B'
    for group in range(4):
        worker = with_service_group(base, group)
        assert worker.default['mllm']['model'] == 'Qwen3.5-9B'
        assert worker.default['evaluator']['base_url'] == services['judge'][group % 2]['base_url']
        assert worker.default['evaluator']['model'] == 'Qwen3.8-27B'
        backend = distillation_backend(base, group, {})
        assert backend.spec.model == 'Qwen3.5-9B'


def test_overriding_framework_endpoint_preserves_custom_judge_pool(services, monkeypatch):
    services['judge'][0]['base_url'] = 'http://127.0.0.1:9051/v1'
    pool.pool_path().write_text(json.dumps(services))
    monkeypatch.setenv('EDITROUTER_VLM_BASE_URL', 'http://other-framework:8011/v1')
    base = load_project_config(ROOT / 'configs')
    assert base.default['mllm']['base_url'] == 'http://other-framework:8011/v1'
    assert base.default['evaluator']['base_url'] == 'http://127.0.0.1:9051/v1'


def test_no_manifest_default_endpoints_share_two_generators_and_judges(tmp_path, monkeypatch):
    for name in tuple(os.environ):
        if name.startswith('EDITROUTER_'):
            monkeypatch.delenv(name)
    monkeypatch.setenv('EDITROUTER_SERVICE_MANIFEST', str(tmp_path / 'missing.json'))
    assert pool.service_group_urls(3) == ('http://127.0.0.1:8041/v1', 'http://127.0.0.1:8018/v1')
    assert pool.judge_service_url(3) == 'http://127.0.0.1:8061/v1'


def test_rebinding_worker_does_not_shift_judge_ports_again(tmp_path, monkeypatch):
    for name in tuple(os.environ):
        if name.startswith('EDITROUTER_'):
            monkeypatch.delenv(name)
    monkeypatch.setenv('EDITROUTER_SERVICE_MANIFEST', str(tmp_path / 'missing.json'))
    monkeypatch.setenv('EDITROUTER_SERVICE_GROUP', '3')
    base = load_project_config(ROOT / 'configs')
    assert base.default['evaluator']['base_url'] == 'http://127.0.0.1:8061/v1'
    rebound = with_service_group(with_service_group(base, 3), 3)
    assert rebound.default['evaluator']['base_url'] == 'http://127.0.0.1:8061/v1'
    assert with_service_group(rebound, 0).default['evaluator']['base_url'] == 'http://127.0.0.1:8051/v1'


def test_two_judges_borrow_idle_peers_without_reserving_other_six_cards(services):
    url = services['judge'][0]['base_url']
    with pool.model_lease(url) as first, pool.model_lease(url) as second:
        assert first == services['judge'][0]['base_url']
        assert second == services['judge'][1]['base_url']
        with ExitStack() as stack:
            urls = [stack.enter_context(pool.model_lease(e['base_url']))
                    for role in ('vlm', 'generator') for e in services[role]]
            assert len(set(urls)) == 6


def test_third_scoring_request_waits_for_judge_even_when_framework_cards_idle(services):
    entered, started = Event(), Event()
    def request():
        started.set()
        with pool.model_lease(services['judge'][0]['base_url']) as url:
            entered.set()
            return url
    with ThreadPoolExecutor(max_workers=1) as executor:
        with pool.model_lease(services['judge'][0]['base_url']), pool.model_lease(services['judge'][1]['base_url']):
            pending = executor.submit(request)
            assert started.wait(2)
            assert not entered.wait(.1)
        assert pending.result(timeout=3) in {e['base_url'] for e in services['judge']}


def test_colocated_specialist_and_framework_requests_share_physical_gpu_lock(services):
    services['prompt_enhancer'] = [{'devices': '0', 'base_url': 'http://127.0.0.1:8079/v1',
                                  'model': 'EditThinker-8B', 'method': 'editthinker'}]
    pool.pool_path().write_text(json.dumps(services))
    entered, started = Event(), Event()
    def request():
        started.set()
        with pool.model_lease(services['prompt_enhancer'][0]['base_url']):
            entered.set()
    with ThreadPoolExecutor(max_workers=1) as executor:
        with pool.model_lease(services['vlm'][0]['base_url']):
            pending = executor.submit(request)
            assert started.wait(2)
            assert not entered.wait(.1)
            with pool.model_lease(services['vlm'][1]['base_url']):
                assert not entered.is_set()
        pending.result(timeout=3)
        assert entered.is_set()


def test_health_refuses_9b_behind_an_endpoint_declared_as_27b(services):
    class Response(io.BytesIO):
        status = 200
    def opened(url, **kwargs):
        model = 'Qwen-Image-2.1' if url.split(':')[-1].split('/')[0] in ('8008','8018') else 'Qwen3.5-9B'
        return Response(json.dumps({'model': model}).encode())
    with patch.object(pool, 'build_opener') as opener:
        opener.return_value.open.side_effect = opened
        with pytest.raises(RuntimeError, match="judge 0.*expected 'Qwen3.8-27B'"):
            pool.check_services(list(range(4)), vlm_model='Qwen3.5-9B', judge_model='Qwen3.8-27B',
                                generator_model='Qwen-Image-2.1')
        assert opener.return_value.open.call_count == 8


def test_local_weight_paths_support_vlm_folder_and_independent_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv('QWEN3_VL_MODEL_PATH', raising=False)
    monkeypatch.delenv('QWEN3_JUDGE_MODEL_PATH', raising=False)
    monkeypatch.setattr('harnessedit.serving.models.models_root', lambda: tmp_path)
    framework = tmp_path / 'vlm/Qwen3.5-9B'
    judge = tmp_path / 'vlms/Qwen3.8-27B'
    framework.mkdir(parents=True)
    judge.mkdir(parents=True)
    assert model_path('Qwen3.5-9B') == framework
    assert model_path('Qwen3.8-27B', 'judge') == judge
    monkeypatch.setenv('QWEN3_VL_MODEL_PATH', str(tmp_path / 'other-framework'))
    assert model_path('Qwen3.5-9B') == tmp_path / 'other-framework'
    assert model_path('Qwen3.8-27B', 'judge') == judge


def test_service_children_use_the_callers_python_unless_explicitly_overridden(monkeypatch):
    from harnessedit.serving.launch import main
    monkeypatch.delenv('PYTHON_BIN', raising=False)
    with patch('harnessedit.serving.launch.subprocess.call', return_value=0) as called:
        assert main(['--help']) == 0
        assert called.call_args.kwargs['env']['PYTHON_BIN'] == sys.executable
        monkeypatch.setenv('PYTHON_BIN', '/explicit/environment/python')
        main(['--help'])
        assert called.call_args.kwargs['env']['PYTHON_BIN'] == '/explicit/environment/python'


@pytest.mark.parametrize('model', ['Qwen3.5-9B', 'Qwen3.8-27B'])
def test_model_loader_never_downloads_and_resolves_both_checkpoint_roles(tmp_path, model):
    from harnessedit.serving.qwen3_vl import _parser, _load_model
    processor, auto = Mock(), Mock()
    args = _parser().parse_args(['--model-path', str(tmp_path / model)])
    modules = {'torch': SimpleNamespace(bfloat16='bf16'),
               'lmformatenforcer': SimpleNamespace(),
               'transformers': SimpleNamespace(AutoModelForMultimodalLM=auto, AutoProcessor=processor)}
    with patch.dict(sys.modules, modules):
        _load_model(args)
    processor.from_pretrained.assert_called_once_with(str(tmp_path / model), local_files_only=True)
    assert auto.from_pretrained.call_args.kwargs['local_files_only'] is True
    assert auto.from_pretrained.call_args.kwargs['device_map'] == 'auto'
    auto.from_pretrained.return_value.eval.assert_called_once()
