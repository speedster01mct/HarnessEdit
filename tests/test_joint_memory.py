"""Evidence identity, lifecycle and execution boundaries of joint distillation."""
import json

import pytest

from harnessedit.memory.applicability import rule_applies
from harnessedit.memory.categories import build_case_index
from harnessedit.memory.distillation import distill, evidence_packet, _merge_rule
from harnessedit.memory.distill_protocol import (
    candidate_response, evidence_groups, make_rule, DistillContractError,
)
from harnessedit.memory.knowledge import MemorySnapshot, normalize_distillation_settings
from harnessedit.memory.retrieval import retrieve
from harnessedit.testing import FakeVLMBackend
from tests.helpers import principle_response
from tests.test_memory_retrieval import record


TEXT = {'conditions': 'A specified target state must be derived from the supplied facts.',
        'guidance': 'Use the recorded derived state to describe the requested outcome.', 'exceptions': ''}


def group(rows):
    return evidence_groups(rows, evidence_packet(rows), build_case_index(rows), 24000)[0]


def test_valid_keep_partition_is_not_a_fallback(tmp_path):
    class Client(FakeVLMBackend):
        def think_json_messages(self, messages):
            payload = json.loads(messages[1]['content'])
            if 'evidence' in payload:
                text = {**TEXT, 'conditions': TEXT['conditions'] + payload['evidence'][0]['instruction']}
                return {'principles': [principle_response(payload, 'Reason', text)]}
            return {'principles': [{'source_candidates': [c['candidate_key']],
                **{key: c[key] for key in ('conditions', 'guidance', 'exceptions')}} for c in payload['candidates']]}
    rows = [record('a', 'clock state'), record('b', 'shadow state')]
    knowledge, metadata = distill(rows, Client(), tmp_path, {'chunk_bytes': 1})
    assert len(knowledge['rules']) == 2
    assert metadata['merge_groups'] == {'total': 1, 'merged': 1, 'fallback': 0}


def test_online_revisits_old_paths_and_other_cases_in_affected_family(tmp_path):
    rows = [record('a', 'replace car'), record('b', 'replace car', 'ReasonedPE'),
            record('c', 'another car'), record('d', 'portrait')]
    rows[-1]['profile']['task_family'] = 'portrait_edit'
    class Client(FakeVLMBackend):
        def think_json_messages(self, messages):
            payload = json.loads(messages[1]['content'])
            if 'evidence' in payload:
                assert {r['selected_workflow'] for c in payload['evidence'] for r in c['observations']} == {'DirectPE', 'ReasonedPE'}
                assert len(payload['evidence']) == 2
                assert sum(len(c['comparisons']) for c in payload['evidence']) == 1
            return super().think_json_messages(messages)
    distill(rows, Client(), tmp_path, {}, parent={'rules': []}, observed=[rows[1]])


def test_different_provenance_does_not_split_case_or_create_comparisons():
    rows = [record('a', 'replace car'), record('b', 'replace car', 'ReasonedPE')]
    rows[1]['generation_context']['source_execution'] = 'another implementation'
    bundle = group(rows)
    assert len(bundle['payload']['evidence']) == 1
    assert len(bundle['payload']['evidence'][0]['observations']) == 2
    assert not bundle['comparison_map']


def test_narrow_principle_does_not_acquire_unrelated_support_or_baseline_applicability():
    rows = [record('a', 'replace car'), record('b', 'replace car', 'ReasonedPE'), record('c', 'clock state')]
    bundle = group(rows)
    key = next(key for key, ref in bundle['evidence_map'].items() if ref == 'b')
    text = principle_response(bundle['payload'], 'Reason', TEXT, evidence_keys=[key])
    principle = make_rule(text, bundle, rows)
    assert principle['support_ids'] == ['b']
    assert principle['comparison_ids'] == ['a', 'b']
    assert 'c' not in principle['support_ids']
    assert not rule_applies(principle, 'DirectPE', {'primitives': []})
    assert rule_applies(principle, 'HybridPE', {'primitives': ['Reason', 'Constrain', 'AssembleInput']})


def test_combined_method_requires_jointly_observed_capabilities():
    rows = [record('a', 'replace car', 'ReasonedPE')]
    bundle = group(rows)
    text = principle_response(bundle['payload'], 'Reason', TEXT)
    text['required_methods'] = ['Reason', 'AssembleInput']
    principle = make_rule(text, bundle, rows)
    assert not rule_applies(principle, 'ReasonedPE', {'primitives': ['Reason']})
    assert rule_applies(principle, 'ReasonedPE', {'primitives': ['Reason', 'AssembleInput']})


@pytest.mark.parametrize('mutation', ['extra', 'unknown_reference', 'missing', 'unknown_method'])
def test_response_schema_rejects_invalid_fields_and_references(mutation):
    bundle = group([record('a', 'replace car')])
    text = principle_response(bundle['payload'], 'Reason', TEXT)
    if mutation == 'extra':
        text['support_ids'] = ['invented']
    elif mutation == 'unknown_reference':
        text['evidence_keys'] = ['invented']
    elif mutation == 'missing':
        text.pop('exceptions')
    else:
        text['method'] = 'Invented'
    with pytest.raises(DistillContractError):
        candidate_response({'principles': [text]}, bundle, max_rules=8)


def test_revision_keeps_persistent_identity_and_inherited_references():
    first = {'rule_id': 'existing', 'conditions': TEXT['conditions'], 'execution_guidance': TEXT['guidance'],
        'exceptions': '', 'scope': 'fixture', 'applicability': {'task_family': 'object_edit'},
        'support_ids': ['a'], 'counterexample_ids': [], 'comparison_ids': ['a', 'b']}
    second = {**first, 'rule_id': 'temporary', 'support_ids': ['c']}
    revised = _merge_rule({**TEXT, 'exceptions': 'Avoid unresolved targets.'}, [first, second], 'Reason', {'existing'})
    assert revised['rule_id'] == 'existing'
    assert revised['support_ids'] == ['a', 'c']
    assert revised['comparison_ids'] == ['a', 'b']
    assert revised['source_rule_ids'] == ['temporary']


def test_zero_new_capacity_still_refines_old_principles(tmp_path):
    rows = [record('a', 'replace car')]
    parent, _ = distill(rows, FakeVLMBackend(), tmp_path/'initial', {})
    extra = record('b', 'replace another car')
    child, metadata = distill([*rows, extra], FakeVLMBackend(), tmp_path/'online', {},
                              parent=parent, observed=[extra], max_new_rules=0)
    assert metadata['costs']['vlm_calls'] > 0
    assert len(child['rules']) == len(parent['rules'])
    assert {r['rule_id'] for r in child['rules']} == {r['rule_id'] for r in parent['rules']}
    assert all('b' in rule['support_ids'] for rule in child['rules'])


def test_internal_merge_errors_propagate(tmp_path, monkeypatch):
    import harnessedit.memory.distillation as module
    def broken(*args, **kwargs):
        raise KeyError('internal bug')
    monkeypatch.setattr(module, '_merge_rule', broken)
    class Client(FakeVLMBackend):
        def think_json_messages(self, messages):
            payload = json.loads(messages[1]['content'])
            if 'evidence' in payload:
                return {'principles': [principle_response(payload, 'Reason', {**TEXT,
                    'conditions': payload['evidence'][0]['instruction']})]}
            return super().think_json_messages(messages)
    with pytest.raises(KeyError, match='internal bug'):
        distill([record('a', 'car'), record('b', 'clock')], Client(), tmp_path, {'chunk_bytes': 1})


def test_merge_fallback_can_be_retried_without_reextracting(tmp_path):
    class Client(FakeVLMBackend):
        fail = True
        extractions = 0
        def think_json_messages(self, messages):
            payload = json.loads(messages[1]['content'])
            if 'evidence' in payload:
                self.extractions += 1
                return {'principles': [principle_response(payload, 'Reason', {**TEXT,
                    'conditions': payload['evidence'][0]['instruction']})]}
            return {'principles': []} if self.fail else super().think_json_messages(messages)
    client = Client()
    rows = [record('a', 'car'), record('b', 'clock')]
    _, partial = distill(rows, client, tmp_path, {'chunk_bytes': 1})
    assert partial['merge_fallbacks']
    client.fail = False
    _, complete = distill(rows, client, tmp_path, {'chunk_bytes': 1})
    assert not complete['merge_fallbacks'] and client.extractions == 2


def test_input_mode_changes_soft_similarity_and_keeps_parent_fallback():
    row = record('a', 'replace car')
    snapshot = MemorySnapshot('fixture', [row], {'rules': []})
    scores = []
    for mode in ('single_image', 'multi_image_reference'):
        result = retrieve(snapshot, row['instruction'], {'min_similarity': 0},
            profile={**row['profile'], 'input_mode': mode}, analysis=row['analysis'])
        scores.append(result['cases'][0]['match_similarity'])
    assert scores[0] > scores[1] > 0


def test_similar_candidates_across_merge_chunks_are_consolidated(tmp_path):
    class Client(FakeVLMBackend):
        def think_json_messages(self, messages):
            payload = json.loads(messages[1]['content'])
            if 'evidence' in payload:
                return {'principles': [principle_response(payload, 'Reason', {**TEXT,
                    'conditions': 'A derived state is needed for ' + payload['evidence'][0]['instruction']})]}
            return super().think_json_messages(messages)
    rows = [record(str(i), f'replace target {i}') for i in range(17)]
    knowledge, metadata = distill(rows, Client(), tmp_path, {'chunk_bytes': 1})
    assert len(knowledge['rules']) == 1
    assert len(knowledge['rules'][0]['support_ids']) == 17
    assert metadata['merge_groups']['total'] == 3


def test_large_case_summary_keeps_identity_all_paths_and_final_outcomes():
    rows = [record('a', 'x' * 50000), record('b', 'x' * 50000, 'ReasonedPE')]
    rows[1]['deliverables']['reason'] = {'intermediate': 'z' * 50000, 'conclusion': 'advance to 11:40'}
    packets = evidence_packet(rows, max_bytes=4096)
    bundle = evidence_groups(rows, packets, build_case_index(rows), 4096)[0]
    assert len(bundle['trajectory_ids']) == 2
    assert packets[0]['observations'][1]['deliverables']['reason']['conclusion'] == 'advance to 11:40'
    assert packets[0]['instruction']['truncated']


def test_legacy_capacity_options_map_to_live_settings():
    with pytest.warns(FutureWarning):
        settings = normalize_distillation_settings({'max_rules': 5, 'max_rules_per_family': 2})
    assert settings == {'max_rules_total': 5, 'family_soft_limit': 2}
