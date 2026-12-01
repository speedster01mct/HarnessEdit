"""Valid principles survive bad siblings, failed repairs and process restarts."""
import copy
import json

import pytest

from harnessedit.common.paths import atomic_text, read_json
from harnessedit.memory.distillation import distill, reuse_distillation_calls
from harnessedit.memory.distill_protocol import candidate_response, text_response
from harnessedit.testing import FakeVLMBackend
from tests.helpers import principle_response
from tests.test_joint_memory import group
from tests.test_memory_retrieval import record


TEXT = {'conditions': 'The base scene is established and a resolved target state is available.',
        'guidance': 'Apply the recorded target state while preserving the base scene.', 'exceptions': ''}


class MixedClient(FakeVLMBackend):
    def __init__(self, repair='invalid'):
        super().__init__()
        self.repair = repair
        self.requests = []

    def think_json_messages(self, messages):
        payload = json.loads(messages[1]['content'])
        if 'candidates' in payload:
            return super().think_json_messages(messages)
        self.requests.append(payload)
        valid = principle_response(payload, 'Reason', TEXT)
        bad = principle_response(payload, 'AssembleInput', {**TEXT, 'guidance': None})
        if payload['previous_error']:
            if self.repair == 'empty':
                return {'principles': []}
            if self.repair == 'valid':
                return {'principles': [principle_response(payload, 'AssembleInput', TEXT)]}
            if self.repair == 'broken_envelope':
                return {'wrong': True}
            return {'principles': [bad]}
        return {'principles': [valid, bad]}


def test_mixed_response_keeps_valid_principle_with_visible_unresolved_count(tmp_path):
    knowledge, meta = distill([record('a', 'car', 'ReasonedPE')], MixedClient(), tmp_path, {'max_retries': 0})
    assert len(knowledge['rules']) == 1 and knowledge['rules'][0]['method_scope'] == 'Reason'
    assert meta['groups'] == {'total': 1, 'completed': 0, 'partial': 1, 'empty': 0, 'deferred': 0}
    assert meta['partial_groups'] and meta['rejected_principles'] == 1
    assert meta['technical_status'] == 'ready_with_warnings'
    checkpoint = read_json(next((tmp_path / 'groups').glob('*.json')))
    assert len(checkpoint['accepted_response']['principles']) == 1
    assert checkpoint['rejected_principles'][0]['index'] == 1
    progress = read_json(tmp_path / 'progress.json')
    assert progress['partial'] == progress['rejected'] == 1


def test_repair_only_receives_rejected_items_and_keeps_whole_case(tmp_path):
    client = MixedClient('valid')
    data = [record('a', 'car'), record('b', 'car', 'ReasonedPE')]
    knowledge, meta = distill(data, client, tmp_path, {})
    assert {rule['method_scope'] for rule in knowledge['rules']} == {'Reason', 'AssembleInput'}
    assert meta['technical_status'] == 'ready' and not meta['partial_groups']
    assert len(client.requests) == 2
    repair = client.requests[1]
    assert repair['repair_only'] and repair['max_principles'] == 1
    assert [p['method'] for p in repair['previous_response']['principles']] == ['AssembleInput']
    assert {r['selected_workflow'] for case in repair['evidence'] for r in case['observations']} == {'DirectPE', 'ReasonedPE'}


@pytest.mark.parametrize('repair', ['invalid', 'broken_envelope'])
def test_failed_repair_cannot_erase_previously_accepted_principles(tmp_path, repair):
    knowledge, meta = distill([record('a', 'car', 'ReasonedPE')], MixedClient(repair), tmp_path, {})
    assert len(knowledge['rules']) == 1
    assert meta['partial_groups'] and not meta['deferred_groups']
    assert read_json(tmp_path / 'progress.json')['retries'] == 1


@pytest.mark.parametrize('delete_checkpoint', [False, True])
def test_resume_partial_retries_only_bad_items_even_after_checkpoint_loss(tmp_path, delete_checkpoint):
    data, settings = [record('a', 'car', 'ReasonedPE')], {'max_retries': 0}
    first, _ = distill(data, MixedClient(), tmp_path, settings)
    if delete_checkpoint:
        for path in (tmp_path / 'groups').glob('*.json'):
            path.unlink()
    client = MixedClient('valid')
    second, meta = distill(data, client, tmp_path, settings)
    assert meta['technical_status'] == 'ready' and not meta['partial_groups']
    assert len(client.requests) == 1
    assert [p['method'] for p in client.requests[0]['previous_response']['principles']] == ['AssembleInput']
    assert first['rules'][0]['rule_id'] in {r['rule_id'] for r in second['rules']}


def test_withdrawing_bad_claims_does_not_turn_an_accepted_group_into_empty(tmp_path):
    data = [record('a', 'car', 'ReasonedPE')]
    knowledge, meta = distill(data, MixedClient('empty'), tmp_path, {})
    assert knowledge['rules'] and meta['groups']['completed'] == 1 and meta['groups']['empty'] == 0
    # Force reconstruction from log after the final repair returned [].
    (tmp_path / 'knowledge.json').unlink()
    for path in (tmp_path / 'groups').glob('*.json'):
        path.unlink()
    class Idle(FakeVLMBackend):
        def think_json_messages(self, messages):
            raise AssertionError('accepted principles must be recovered without another request')
    recovered, meta = distill(data, Idle(), tmp_path, {})
    assert recovered == knowledge and meta['technical_status'] == 'ready'


def test_old_rejected_logs_are_salvaged_without_modifying_the_source(tmp_path):
    source, target = tmp_path / 'old', tmp_path / 'new'
    data = [record('a', 'car', 'ReasonedPE')]
    distill(data, MixedClient(), source, {})
    atomic_text(source / 'trajectories.jsonl', ''.join(json.dumps(row) + '\n' for row in data))
    log = source / 'distillation.jsonl'
    entries = [json.loads(line) for line in log.read_text().splitlines()]
    for row in entries:
        row.pop('accepted_response', None)  # The old implementation discarded valid siblings.
        row['rules'] = []
        row['status'] = 'deferred'
    atomic_text(log, ''.join(json.dumps(row) + '\n' for row in entries))
    before = {p: p.read_bytes() for p in source.iterdir() if p.is_file()}
    previous = reuse_distillation_calls(source, data)
    assert len(previous['entries']) == 2
    client = MixedClient('empty')
    knowledge, meta = distill(data, client, target, {}, previous_run=previous)
    assert knowledge['rules'] and meta['technical_status'] == 'ready'
    assert client.requests[0]['repair_only']
    assert before == {p: p.read_bytes() for p in source.iterdir() if p.is_file()}


@pytest.mark.parametrize('guidance', [
    'Use the resolved state; do not switch to another workflow.',
    'Keep the image roles. Never use EvidencePE to invent missing evidence.',
    'Use the observed method and do not adjust generator parameters.',
    'Apply the target state without changing the background; avoid changing steps or seed.',
])
def test_negative_execution_boundaries_are_not_positive_policy_changes(guidance):
    assert text_response({**TEXT, 'guidance': guidance}, 'Reason')


@pytest.mark.parametrize('field,empty', [('exceptions', None), ('counterexample_keys', ''), ('comparison_keys', None)])
def test_omitted_optional_values_have_empty_defaults_without_inventing_evidence(field, empty):
    bundle = group([record('a', 'car')])
    text = principle_response(bundle['payload'], 'Reason', TEXT)
    text[field] = empty
    original = copy.deepcopy(text)
    result = candidate_response({'principles': [text]}, bundle, max_rules=8)[0]
    assert result[field] == ('' if field == 'exceptions' else [])
    assert result['evidence_keys'] == original['evidence_keys'] and text == original


def test_partially_accepted_groups_still_enter_family_merge(tmp_path):
    class Client(MixedClient):
        def think_json_messages(self, messages):
            result = super().think_json_messages(messages)
            payload = json.loads(messages[1]['content'])
            if 'evidence' in payload and not payload['previous_error']:
                result['principles'][0]['conditions'] += payload['evidence'][0]['instruction']
            return result
    rows = [record('a', 'clock', 'ReasonedPE'), record('b', 'shadow', 'ReasonedPE')]
    knowledge, meta = distill(rows, Client(), tmp_path, {'chunk_bytes': 1, 'max_retries': 0})
    assert meta['groups']['partial'] == 2 and meta['merge_groups']['merged'] >= 1
    assert {ref for rule in knowledge['rules'] for ref in rule['support_ids']} == {'a', 'b'}
