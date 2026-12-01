"""Exercise distillation through the real client and service routes, without GPU models."""
import copy
import json
import sys
from contextlib import nullcontext
from types import SimpleNamespace
from urllib.parse import urlparse

import numpy as np
import pytest

from harnessedit.backends.chat import ChatBackendSpec, ChatCompletionBackend
from harnessedit.common.paths import read_json
from harnessedit.memory.distillation import distill
from harnessedit.serving import qwen3_vl
from harnessedit.testing import FakeVLMBackend
from tests.test_memory_retrieval import record


@pytest.fixture
def local_vlm(monkeypatch):
    class App:
        def __init__(self, **kwargs):
            self.routes = {}
        def route(self, path):
            def register(fn):
                self.routes[path] = fn
                return fn
            return register
        get = post = route

    class HTTPError(Exception):
        def __init__(self, status_code, detail):
            super().__init__(detail)

    class Inputs(dict):
        def to(self, device):
            return self

    class Processor:
        def apply_chat_template(self, messages, **kwargs):
            self.messages = messages
            # A deterministic stand-in tokenizer; both routes must use exactly
            # the same full template, including the appended schema.
            size = len(json.dumps(messages, ensure_ascii=False).encode()) // 3 + 1
            return Inputs(input_ids=np.ones((1, size), dtype=int))
        def batch_decode(self, tokens, **kwargs):
            return [self.output]

    processor = Processor()
    generated, requests = [], []
    fake = FakeVLMBackend()
    control = SimpleNamespace(respond=fake.think_json_messages)
    model = SimpleNamespace(device='cpu', config=SimpleNamespace(max_position_embeddings=32768),
                            generation_config=SimpleNamespace(eos_token_id=4))
    def generate(input_ids, **kwargs):
        generated.append(copy.deepcopy(processor.messages))
        response = control.respond(processor.messages)
        processor.output = response if isinstance(response, str) else json.dumps(response)
        return np.concatenate((input_ids, np.array([[4]])), axis=1)
    model.generate = generate
    monkeypatch.setitem(sys.modules, 'fastapi', SimpleNamespace(FastAPI=App, HTTPException=HTTPError))
    args = qwen3_vl._parser().parse_args([])
    app = qwen3_vl._create_app(processor, model, SimpleNamespace(inference_mode=nullcontext), args)
    def transport(request, **kwargs):
        payload = json.loads(request.data)
        requests.append((urlparse(request.full_url).path, payload))
        response = app.routes[urlparse(request.full_url).path](payload)
        return json.dumps(response).encode(), 'application/json'
    monkeypatch.setattr('harnessedit.backends.chat.urlopen_with_retry', transport)
    settings = {'max_input_tokens': 4096, 'max_tokens': 4096}
    backend = ChatCompletionBackend(ChatBackendSpec('test', 'http://127.0.0.1:8011/v1', 'Qwen3.5-9B',
                                                  default_params={**settings, 'enable_thinking': False}))
    return SimpleNamespace(backend=backend, settings=settings, app=app, processor=processor,
                           generated=generated, requests=requests, control=control)


def logs(folder):
    return [json.loads(line) for line in (folder / 'distillation.jsonl').read_text().splitlines()]


def test_tokenize_measures_schema_and_context_without_generating(local_vlm):
    env = local_vlm
    payload = {'messages': [{'role': 'system', 'content': 'distill'}, {'role': 'user', 'content': 'case'}],
               'response_format': {'type': 'json_schema', 'json_schema': {'schema': {'type': 'object'}}},
               'max_input_tokens': 7, 'max_tokens': 32760}
    measured = env.app.routes['/v1/tokenize'](payload)
    assert measured['input_tokens'] > 7
    assert measured['input_token_budget'] == 7
    assert 'JSON Schema' in env.processor.messages[0]['content']
    assert [m['role'] for m in env.processor.messages] == ['system', 'user']
    assert not env.generated


def test_large_case_is_compacted_before_generation_with_all_workflows_and_refs(local_vlm, tmp_path):
    env = local_vlm
    workflows = ['DirectPE', 'ReasonedPE', 'SkillGuidedPE', 'ConstrainedPE', 'StructurePE', 'EvidencePE', 'VerifyPE']
    rows = [record(str(i), 'replace the car', wf) for i, wf in enumerate(workflows)]
    for row in rows:
        row['profile']['explicit_constraints'] = ['retain the background ' * 1000] * 4
        row['deliverables']['reason']['conclusion'] = 'retain the original horizon'
    source = copy.deepcopy(rows)
    knowledge, meta = distill(rows, env.backend, tmp_path, env.settings)
    assert knowledge['rules'] and not meta['deferred_groups']
    sent = json.loads(env.generated[0][1]['content'])
    observations = sent['evidence'][0]['observations']
    assert {row['selected_workflow'] for row in observations} == set(workflows)
    assert {row['evidence_key'] for row in observations} == set(sent['method_evidence']['Reason'])
    assert all(row['deliverables']['reason']['conclusion'] == 'retain the original horizon' for row in observations)
    entries = logs(tmp_path)
    assert entries[0]['input_tokens'] <= entries[0]['input_token_budget'] == 4096
    assert entries[0]['input_view'].startswith('summary_')
    assert rows == source
    assert any(path == '/v1/tokenize' for path, _ in env.requests)


def test_repair_context_is_bounded_and_resized_before_second_generation(local_vlm, tmp_path):
    env = local_vlm
    fake = FakeVLMBackend()
    def respond(messages):
        payload = json.loads(messages[1]['content'])
        return fake.think_json_messages(messages) if payload['previous_error'] else {'unexpected': 'x' * 60000}
    env.control.respond = respond
    knowledge, meta = distill([record('a', 'replace car')], env.backend, tmp_path, env.settings)
    assert knowledge['rules'] and not meta['deferred_groups']
    assert len(env.generated) == 2
    repaired = json.loads(env.generated[1][1]['content'])
    assert 'invalid_response_excerpt' in repaired['previous_response']
    assert 'requires principles' in repaired['previous_error']
    assert all(row['input_tokens'] <= 4096 for row in logs(tmp_path))


def test_unfit_input_is_explicit_deferred_without_generation_or_format_retries(local_vlm, tmp_path):
    env = local_vlm
    knowledge, meta = distill([record('a', 'replace car')], env.backend, tmp_path,
                             {**env.settings, 'max_input_tokens': 64})
    assert not knowledge['rules'] and meta['deferred_groups']
    assert not env.generated and meta['costs']['vlm_calls'] == 0
    entries = logs(tmp_path)
    assert len(entries) == 1 and entries[0]['error_kind'] == 'input_budget'
    assert entries[0]['generated'] is False


def test_unfit_case_does_not_abort_other_families(local_vlm, tmp_path):
    env = local_vlm
    data = [record(str(i), 'one very large case', 'ReasonedPE') for i in range(30)]
    other = record('portrait', 'recolor the shirt', 'ReasonedPE')
    other['profile']['task_family'] = 'portrait_edit'
    knowledge, meta = distill([*data, other], env.backend, tmp_path, env.settings)
    assert meta['groups']['deferred'] == 1 and meta['groups']['completed'] == 1
    assert knowledge['rules'] and all(rule['applicability']['task_family'] == 'portrait_edit'
                                      for rule in knowledge['rules'])
    assert len(env.generated) == 1


def test_large_merge_preserves_candidates_when_text_cannot_fit(local_vlm, tmp_path):
    env = local_vlm
    fake = FakeVLMBackend()
    def respond(messages):
        payload = json.loads(messages[1]['content'])
        result = fake.think_json_messages(messages)
        if 'evidence' in payload:
            result['principles'] = [p for p in result['principles'] if p['method'] == 'Reason']
            result['principles'][0]['conditions'] += payload['evidence'][0]['instruction']
            result['principles'][0]['guidance'] = 'Retain the base context. ' * 400
        return result
    env.control.respond = respond
    rows = [record('a', 'clock state', 'ReasonedPE'), record('b', 'shadow state', 'ReasonedPE')]
    knowledge, meta = distill(rows, env.backend, tmp_path, {**env.settings, 'chunk_bytes': 1})
    assert len(knowledge['rules']) == 2 and meta['merge_fallbacks']
    assert {ref for rule in knowledge['rules'] for ref in rule['support_ids']} == {'a', 'b'}
    assert len(env.generated) == meta['costs']['vlm_calls'] == 2
    assert logs(tmp_path)[-1]['error_kind'] == 'input_budget'


def test_online_affected_family_uses_the_same_token_fitting(local_vlm, tmp_path):
    env = local_vlm
    old = record('a', 'replace the clock', 'ReasonedPE')
    parent, _ = distill([old], FakeVLMBackend(), tmp_path / 'parent', {})
    new = record('b', 'replace the shadow', 'ReasonedPE')
    new['profile']['explicit_constraints'] = ['preserve background ' * 1000] * 4
    knowledge, meta = distill([old, new], env.backend, tmp_path / 'online', env.settings,
                             parent=parent, observed=[new], max_new_rules=32)
    assert knowledge['rules'] and not meta['deferred_groups']
    assert all(row['input_tokens'] <= 4096 for row in logs(tmp_path / 'online'))


@pytest.mark.parametrize('constant', ['NaN', 'Infinity', '-Infinity', '1e999', '-1e999'])
def test_nonstandard_json_numbers_are_repairable_and_log_serializable(local_vlm, tmp_path, constant):
    env = local_vlm
    fake = FakeVLMBackend()
    def respond(messages):
        payload = json.loads(messages[1]['content'])
        return fake.think_json_messages(messages) if payload['previous_error'] else '{"principles":[' + constant + ']}'
    env.control.respond = respond
    knowledge, meta = distill([record('a', 'replace car')], env.backend, tmp_path, env.settings)
    assert knowledge['rules'] and not meta['deferred_groups']
    assert 'invalid_json_response' in logs(tmp_path)[0]['response']


def test_duplicate_model_principles_combine_support_before_id_validation(tmp_path):
    class DuplicateClient(FakeVLMBackend):
        def think_json_messages(self, messages):
            result = super().think_json_messages(messages)
            principle = next(p for p in result['principles'] if p['method'] == 'Reason')
            result['principles'] = [{**principle, 'evidence_keys': [ref]} for ref in principle['evidence_keys']]
            return result
    knowledge, meta = distill([record('a', 'replace car'), record('b', 'replace clock')],
                             DuplicateClient(), tmp_path, {})
    assert knowledge['rules'] and not meta['deferred_groups']
    assert len(knowledge['rules']) == 1 and set(knowledge['rules'][0]['support_ids']) == {'a', 'b'}


def test_partial_repair_keeps_valid_rules_when_its_request_cannot_fit(local_vlm, tmp_path):
    env = local_vlm
    fake = FakeVLMBackend()
    def respond(messages):
        payload = json.loads(messages[1]['content'])
        response = fake.think_json_messages(messages)
        if payload['previous_error']:
            response['principles'] = [p for p in response['principles'] if p['method'] == 'AssembleInput']
        else:
            next(p for p in response['principles'] if p['method'] == 'AssembleInput')['guidance'] = None
            # The next request sees a smaller serving budget, after the first
            # response has already produced a valid Reason principle.
            env.backend.spec.default_params['max_input_tokens'] = 64
        return response
    env.control.respond = respond
    data = [record('a', 'replace car', 'ReasonedPE')]
    first, meta = distill(data, env.backend, tmp_path, env.settings)
    assert first['rules'] and meta['partial_groups'] and not meta['deferred_groups']
    assert len(env.generated) == 1 and logs(tmp_path)[-1]['error_kind'] == 'input_budget'
    env.backend.spec.default_params['max_input_tokens'] = 4096
    second, meta = distill(data, env.backend, tmp_path, env.settings)
    assert meta['technical_status'] == 'ready' and len(second['rules']) == 2
    assert first['rules'][0]['rule_id'] in {rule['rule_id'] for rule in second['rules']}
    sent = [payload for path, payload in env.requests if path == '/v1/chat/completions']
    assert sent[-1]['response_format']['json_schema']['schema']['properties']['principles']['maxItems'] == 1


def test_complete_json_fence_is_removed_without_an_extra_generation(local_vlm, tmp_path):
    env = local_vlm
    fake = FakeVLMBackend()
    env.control.respond = lambda messages: '```json\n' + json.dumps(fake.think_json_messages(messages)) + '\n```'
    knowledge, meta = distill([record('a', 'car')], env.backend, tmp_path, env.settings)
    assert knowledge['rules'] and meta['technical_status'] == 'ready'
    assert len(env.generated) == 1 and read_json(tmp_path / 'progress.json')['retries'] == 0
