"""Offline invariants for family-local methods and reusable shared memories."""
import copy
import json
from pathlib import Path
from threading import Barrier
from unittest.mock import patch

import pytest

from harnessedit.common.paths import atomic_json, atomic_text, digest, read_json
from harnessedit.common.identity import execution_configuration
from harnessedit.config import load_project_config
from harnessedit.memory.categories import build_case_index
from harnessedit.memory.distillation import distill, _normalize_rules, _ground_rules, reuse_distillation_calls, _read_calls
from harnessedit.memory.distill_protocol import text_response
from harnessedit.memory.knowledge import MemorySnapshot, load_snapshot, write_snapshot
from harnessedit.memory.retrieval import retrieve
from harnessedit.schemas import TASK_FAMILIES
from harnessedit.testing import FakeVLMBackend
from harnessedit.training import entry
from tests.helpers import ROOT, principle_response
from tests.test_bash_entrypoints import frozen_dataset
from tests.test_memory_retrieval import record, rule


GOOD = {'conditions': 'A confirmed reference provides target appearance while the base defines the scene.',
        'guidance': 'Bind the existing reference to the target properties and retain the base scene geometry.',
        'exceptions': 'Not applicable when the input roles remain unknown.'}


def rows():
    return [record('a', 'replace the car'), record('b', 'replace the car', 'ReasonedPE', .8),
            record('c', 'recolor the shirt')]


class Client(FakeVLMBackend):
    def __init__(self, response=None):
        super().__init__()
        self.response = response
        self.requests = []
    def think_json_messages(self, messages):
        payload = json.loads(messages[1]['content'])
        if 'candidates' in payload:
            return super().think_json_messages(messages)
        self.requests.append(payload)
        self.last_usage = {'prompt_tokens': 10, 'completion_tokens': 5}
        response = self.response(payload) if callable(self.response) else copy.deepcopy(self.response)
        if response is None:
            response = copy.deepcopy(GOOD)
        if 'principles' not in response:
            method = 'Reason' if 'Reason' in payload['method_catalog'] else payload['method_catalog'][0]
            response = {'principles': [principle_response(payload, method, response)]}
        return response


@pytest.mark.parametrize('value', [None, '', ' ', [], [''], [None], ['', None], '[]'])
def test_legacy_empty_counterexamples_are_equivalent_without_inventing_ids(value):
    candidate = _normalize_rules([{**rule('p', ['a']), 'counterexample_ids': value}])[0]
    assert candidate['counterexample_ids'] == []
    _ground_rules([candidate], rows(), max_rules=1)


@pytest.mark.parametrize('value', [0, False, {}, [0], [{'trajectory_id': 'a'}]])
def test_legacy_nonempty_bad_reference_shapes_remain_errors(value):
    with pytest.raises(ValueError, match='counterexample_ids'):
        _normalize_rules([{**rule('p', ['a']), 'counterexample_ids': value}])


def test_legacy_unknown_evidence_is_still_rejected():
    candidate = _normalize_rules([rule('p', ['invented'])])[0]
    with pytest.raises(ValueError, match='references'):
        _ground_rules([candidate], rows(), max_rules=1)


def test_python_owned_references_remove_the_original_failure(tmp_path):
    client = Client()
    knowledge, metadata = distill(rows(), client, tmp_path, {})
    assert metadata['technical_status'] == 'ready'
    assert metadata['costs']['vlm_calls'] == len(client.requests) == metadata['groups']['total']
    assert all('candidate_rules' not in req and 'method_catalog' in req for req in client.requests)
    assert all(set(r['support_ids']) <= {'a', 'b', 'c'} for r in knowledge['rules'])
    assert all(set(r['counterexample_ids']) <= {'a', 'b', 'c'} for r in knowledge['rules'])
    assert all(r['purpose'] == 'execution' for r in knowledge['rules'])
    assert not any(r['stage'].startswith('merge') for r in map(json.loads, (tmp_path/'distillation.jsonl').read_text().splitlines()))


def test_missing_fields_are_repaired_with_actual_response_and_error(tmp_path):
    client = Client(lambda p: GOOD if p['previous_error'] else {'guidance': 'bind roles', 'conditions': None, 'exceptions': ''})
    k, metadata = distill(rows(), client, tmp_path, {})
    assert k['rules'] and metadata['groups']['deferred'] == 0
    retries = [r for r in client.requests if r['previous_error']]
    assert retries and 'conditions' in retries[0]['previous_error']
    assert retries[0]['previous_response']['principles'][0]['conditions'] is None


def test_one_bad_group_does_not_abort_other_families_and_resume_skips_success(tmp_path):
    data = rows()
    data[-1]['profile']['task_family'] = 'portrait_edit'
    client = Client(lambda p: {'guidance': 0} if p['task_family'] == 'object_edit' else GOOD)
    first, metadata = distill(data, client, tmp_path, {})
    assert metadata['technical_status'] == 'ready_with_warnings'
    assert metadata['groups']['completed'] and metadata['deferred_groups']
    assert all(r['applicability']['task_family'] == 'portrait_edit' for r in first['rules'])
    fixed = Client()
    second, metadata = distill(data, fixed, tmp_path, {})
    assert second['rules'] and not metadata['deferred_groups']
    assert all(p['task_family'] == 'object_edit' for p in fixed.requests)


def test_completed_log_survives_crash_before_group_checkpoint(tmp_path):
    data = rows()
    data[-1]['profile']['task_family'] = 'portrait_edit'
    distill(data, Client(lambda p: {'guidance': 0} if p['task_family'] == 'object_edit' else GOOD), tmp_path, {})
    for path in (tmp_path/'groups').glob('*.json'):
        if read_json(path)['status'] == 'completed':
            path.unlink()
    log = tmp_path/'distillation.jsonl'
    with log.open('ab') as handle:
        handle.write(b'{"incomplete":')
    fixed = Client()
    _, meta = distill(data, fixed, tmp_path, {})
    assert meta['technical_status'] == 'ready'
    assert all(p['task_family'] == 'object_edit' for p in fixed.requests)
    assert list(tmp_path.glob('incomplete-tail-*.txt'))


@pytest.mark.parametrize('body', ['[]', '{}\n[]\n', '{}\n{broken\n{}\n'])
def test_log_corruption_is_not_treated_as_a_model_format_error(tmp_path, body):
    log = tmp_path/'distillation.jsonl'
    log.write_text(body)
    with pytest.raises(ValueError, match='corrupt distillation log'):
        _read_calls(log)


def test_explicit_empty_is_completed_but_missing_guidance_is_deferred(tmp_path):
    _, empty = distill(rows(), Client({'principles': []}), tmp_path/'empty', {})
    assert empty['technical_status'] == 'case_only' and empty['groups']['empty']
    assert not empty['deferred_groups']
    _, bad = distill(rows(), Client({'conditions': 'x'}), tmp_path/'bad', {'max_retries': 0})
    assert bad['deferred_groups'] and bad['groups']['empty'] == 0


@pytest.mark.parametrize('response,method', [
    ({**GOOD, 'guidance': 'Use ConsultSkill to establish precise bounding boxes.'}, 'ConsultSkill'),
    ({**GOOD, 'guidance': 'Switch to a viewpoint adjustment workflow.'}, 'Reason'),
    ({**GOOD, 'guidance': 'Execute SkillGuidedPE workflow.'}, 'Reason'),
    ({**GOOD, 'guidance': 'Use seed 0 and 40 steps unless cost constraints dictate otherwise.'}, 'Reason')])
def test_supplied_bad_principle_cannot_get_an_executable_instruction(response, method):
    with pytest.raises(ValueError):
        text_response(response, method)


@pytest.mark.parametrize('guidance', [
    'Use bounding boxes already supplied by GroundTarget to apply the retrieved editing instructions.',
    'ConsultSkill reads the editing method; GroundTarget supplies bounding boxes.',
    'ConsultSkill does not inspect images or produce bounding boxes.',
    'Never use ConsultSkill to generate bounding boxes.',
    'ConsultSkill should produce instructions that refer to bounding boxes supplied by GroundTarget.',
])
def test_skill_guidance_can_refer_to_existing_geometry_or_state_its_limits(guidance):
    assert text_response({**GOOD, 'guidance': guidance}, 'ConsultSkill')['guidance'] == guidance


@pytest.mark.parametrize('guidance', [
    'ConsultSkill generates bounding boxes for the target.',
    'Use ConsultSkill to inspect the source image.',
    'ConsultSkill should localize target objects.',
])
def test_skill_guidance_still_cannot_claim_image_inspection_or_localization(guidance):
    with pytest.raises(ValueError, match='only retrieves instructions'):
        text_response({**GOOD, 'guidance': guidance}, 'ConsultSkill')


def test_service_failure_is_not_hidden_as_no_experience(tmp_path):
    client = Client(lambda _: (_ for _ in ()).throw(RuntimeError('connection refused')))
    with pytest.raises(RuntimeError, match='connection refused'):
        distill(rows(), client, tmp_path, {})
    log = json.loads((tmp_path/'distillation.jsonl').read_text().splitlines()[0])
    assert log['error_kind'] == 'service_or_internal'
    assert not (tmp_path/'knowledge.json').exists()


def test_truncation_is_visible_and_never_published_as_a_valid_response(tmp_path):
    client = Client()
    client.last_finish_reason = 'length'
    k, metadata = distill(rows(), client, tmp_path, {'max_retries': 0})
    assert not k['rules'] and metadata['deferred_groups']
    logs = [json.loads(x) for x in (tmp_path/'distillation.jsonl').read_text().splitlines()]
    assert all(x['finish_reason'] == 'length' and 'truncated' in x['error'] for x in logs)


def test_missing_backend_configuration_is_not_a_deferred_format_error(tmp_path):
    from types import SimpleNamespace
    client = Client()
    client.spec = SimpleNamespace(model='Qwen3.5-9B', base_url='')
    with pytest.raises(ValueError, match='service configuration'):
        distill(rows(), client, tmp_path, {})
    assert not client.requests


def test_group_checkpoint_integrity_is_enforced(tmp_path):
    distill(rows(), Client(), tmp_path, {})
    path = next((tmp_path/'groups').glob('*.json'))
    body = read_json(path)
    body['response']['guidance'] = 'tampered'
    atomic_json(path, body)
    # Remove the completed build view to exercise per-group revalidation.
    (tmp_path/'knowledge.json').unlink()
    with pytest.raises(ValueError, match='checkpoint identity'):
        distill(rows(), Client(), tmp_path, {})


def test_same_protocol_resumes_across_distiller_fix_without_changing_source(tmp_path):
    source = tmp_path/'source'
    client = Client()
    data = rows()
    (source).mkdir()
    (source/'trajectories.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in data))
    distill(data, client, source, {})
    before = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}
    previous = reuse_distillation_calls(source, data)
    idle = Client()
    with patch('harnessedit.memory.distillation.implementation', return_value='fixed'):
        k, metadata = distill(data, idle, tmp_path/'target', {}, previous_run=previous)
    assert k['rules'] and not idle.requests and metadata['costs']['vlm_calls'] == 0
    assert before == {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}


def test_inherited_evidence_and_counterexamples_survive_exact_dedup(tmp_path):
    data = [record(str(i), f'replace object {i}') for i in range(14)]
    for row in data:
        row['selected_workflow'] = 'ReasonedPE'
    def both_methods(payload):
        return {'principles': [principle_response(payload, method, GOOD) for method in ('Reason', 'AssembleInput')
                               if method in payload['method_catalog']]}
    k, _ = distill(data, Client(both_methods), tmp_path, {'chunk_bytes': 4096})
    assert len(k['rules']) == 2  # Delivered Reason and the saved assembled input remain distinct.
    assert all(set(p['support_ids']) == {r['trajectory_id'] for r in data} for p in k['rules'])


def test_counterevidence_is_from_compatible_observed_comparisons(tmp_path):
    base, assisted = record('a','replace car',reward=.8), record('b','replace car','ReasonedPE',.4)
    base.update(deliverables={}, input_strategy={}, prompt='')
    k, _ = distill([base, assisted], Client(), tmp_path, {})
    assert k['rules'][0]['counterexample_ids'] == ['b']
    assert k['rules'][0]['evidence_kind'] == 'paired_comparison'


def test_unscored_fact_never_acquires_quality(tmp_path):
    data = [record('a', 'replace the car')]
    data[0].update(valid=False, score=None, reward=None, status='failed')
    k, _ = distill(data, Client(), tmp_path, {})
    assert k['rules'][0]['evidence_kind'] == 'execution_observation'
    assert k['rules'][0]['evidence_summary'][0]['mean_reward'] is None


def test_no_artifact_is_not_invented_from_a_workflow_name(tmp_path):
    data = [record('a', 'replace the car', 'ReasonedPE')]
    data[0].update(deliverables={}, input_strategy={}, prompt='')
    client = Client()
    k, m = distill(data, client, tmp_path, {})
    assert not k['rules'] and not client.requests and m['technical_status'] == 'case_only'


def test_every_family_and_open_set_is_preserved_and_queryable(tmp_path):
    data = [record('a', 'a novel coupled edit')]
    data[0]['profile'].update(task_family='open_set', operation_group='open_set')
    k, _ = distill(data, Client(), tmp_path, {})
    index = read_json(tmp_path/'case_index.json')
    assert set(index['families']) == set(TASK_FAMILIES)
    assert index['families']['open_set']['case_ids']
    result = retrieve(MemorySnapshot('open', data, k), 'a novel coupled edit', {'min_similarity': 0},
                      profile=data[0]['profile'], analysis=data[0]['analysis'])
    assert result['cases'] and result['rules']
    assert k['rules'][0]['applicability'] == {'task_family':'open_set'}
    other = {**data[0]['profile'], 'input_mode':'multi_image_reference'}
    unrelated = retrieve(MemorySnapshot('other-open', data, k), 'a novel coupled edit', {'min_similarity': 0},
                        profile=other, analysis=data[0]['analysis'])
    assert unrelated['cases'] and not unrelated['rules']


def test_subclasses_adapt_to_inputs_not_winners_or_repeated_seeds():
    data = rows()
    index = build_case_index(data)
    assert index['families']['object_edit']['subclasses']
    changed = copy.deepcopy(data)
    for r in changed:
        r.update(reward=0, score=0, selected_workflow='VerifyPE')
    assert build_case_index(changed)['identity'] == index['identity']
    repeated = [data[0], {**data[0], 'trajectory_id':'another-seed'}]
    assert not build_case_index(repeated)['families']['object_edit']['subclasses']


def test_shared_source_variants_do_not_count_as_independent_support():
    data = rows()
    for r in data:
        r['source_group_id'] = 'shared-source'
    assert not build_case_index(data)['families']['object_edit']['subclasses']


def test_parallel_workers_and_python_capacity_do_not_require_a_merge(tmp_path):
    data = []
    for i in range(4):
        r = record(str(i),f'replace object {i}')
        r['generation_context']['source_execution'] = f'impl-{i}'
        data.append(r)
    barrier = Barrier(4, timeout=4)
    def response(_):
        barrier.wait()
        return GOOD
    clients = {i: Client(response) for i in range(4)}
    k, metadata = distill(data, clients[0], tmp_path, {'max_rules_total': 2, 'chunk_bytes': 1}, backends=clients)
    assert len(k['rules']) == 2 and metadata['costs']['vlm_calls'] == 4
    assert metadata['worker_groups'] == [0,1,2,3]
    assert not any('candidate_rules' in p for c in clients.values() for p in c.requests)


def test_data_identity_not_worker_assignment_determines_rules(tmp_path):
    first,_ = distill(rows(), Client(), tmp_path/'first', {})
    second,_ = distill(list(reversed(rows())), Client(), tmp_path/'second', {}, backends={3:Client()})
    assert first['identity'] == second['identity'] and first['rules'] == second['rules']


def test_online_failure_preserves_parent_rules_and_identity(tmp_path):
    data = rows()
    parent, _ = distill(data, Client(), tmp_path/'parent', {})
    client = Client({'guidance': 0})
    k, meta = distill(data, client, tmp_path/'child', {}, parent=parent, observed=[data[-1]])
    assert k['identity'] == parent['identity'] and k['rules'] == parent['rules']
    assert meta['deferred_groups']


def test_distiller_identity_does_not_change_image_execution_identity():
    base = load_project_config(ROOT/'configs')
    with patch('harnessedit.common.identity.policy_identity', return_value='before'):
        before = digest(execution_configuration(base))
    with patch('harnessedit.common.identity.policy_identity', return_value='fixed-distiller'):
        after = digest(execution_configuration(base))
    assert before == after
    with patch('harnessedit.common.identity.execution_policy_identity', return_value='changed-recipe'):
        assert digest(execution_configuration(base)) != before


def test_default_entry_uses_shared_package_and_no_outputs_pointer(tmp_path):
    frozen_dataset(tmp_path)
    args = entry.parser().parse_args(['--generator','flux','--stage','collect'])
    with patch.object(entry,'warmup_root',return_value=tmp_path), patch(
        'harnessedit.training.runner.train',return_value={'history':'saved'}) as train:
        result = entry.run(args)
    assert result['workspace'] == str(tmp_path)
    assert Path(train.call_args.kwargs['dataset_root']) == tmp_path
    assert not (tmp_path/'dataset_source.json').exists()
    assert not (tmp_path/'outputs').exists()


@pytest.fixture
def historical_package():
    from tests.test_distilled_experience import DistilledExperienceTests
    fixture = DistilledExperienceTests()
    fixture.setUp()
    try:
        yield fixture
    finally:
        fixture.doCleanups()


def test_deferred_retry_publishes_new_snapshot_without_changing_old_assets(historical_package):
    from harnessedit.training.distilled import prepare
    f = historical_package
    result = f.history/'runs/train/train-task/ReasonedPE/result.json'
    payload = read_json(result)
    payload['execution']['applied_primitives'].append('Constrain')
    payload['workflow_outputs']['constraints'] = {'preserve': ['base background']}
    atomic_json(result, payload)
    kwargs = dict(settings_path=str(f.settings), source_history=str(f.history))
    partial = prepare(**kwargs, backend=Client(lambda p: {'guidance': 0} if 'Reason' in p['method_catalog'] else GOOD))
    assert partial['technical_status'] == 'case_only'
    first = Path(partial['snapshot']).parent
    saved = {p: p.read_bytes() for p in first.iterdir() if p.is_file()}
    fixed = Client()
    complete = prepare(**kwargs, backend=fixed)
    assert complete['technical_status'] == 'ready'
    assert complete['request_dir'] == partial['request_dir']
    assert complete['snapshot'] != partial['snapshot']
    assert all('Reason' in p['method_catalog'] for p in fixed.requests)
    assert all(p.read_bytes() == contents for p, contents in saved.items())
    assert load_snapshot(Path(complete['snapshot'])).case_index['min_sources'] == 2
    with patch('harnessedit.training.distilled.resolve_vlm_groups', side_effect=AssertionError('cache needs no service')):
        assert prepare(**kwargs)['snapshot'] == complete['snapshot']


def test_case_only_cannot_replace_active_dual_memory(historical_package):
    from harnessedit.training.distilled import prepare
    from harnessedit.training.publication import load_training_snapshot
    f = historical_package
    kwargs = dict(settings_path=str(f.settings), source_history=str(f.history))
    valid = prepare(**kwargs, backend=Client())
    pointer = Path(valid['snapshot']).parents[2] / 'knowledge_active.json'
    published = pointer.read_bytes()
    settings = read_json(f.settings)
    settings['distillation']['subclass_min_sources'] = 3
    atomic_json(f.settings, settings)
    empty = prepare(**kwargs, backend=Client({'principles': []}))
    assert empty['technical_status'] == 'case_only' and pointer.read_bytes() == published
    snapshot = load_snapshot(Path(empty['snapshot']))
    assert len(snapshot.records) == 2 and not snapshot.knowledge['rules']
    assert snapshot.case_index['min_sources'] == 3
    with pytest.raises(ValueError, match='Case-only'):
        load_training_snapshot(Path(empty['snapshot']), [], require_principles=True)
    assert len(load_training_snapshot(Path(empty['snapshot']), [])[0]) == 2


def test_published_case_index_has_integrity_protection(tmp_path):
    data = rows()
    atomic_text(tmp_path/'trajectories.jsonl', ''.join(json.dumps(r)+'\n' for r in data))
    atomic_json(tmp_path/'case_index.json', build_case_index(data))
    write_snapshot(tmp_path/'snapshot.json', trajectories=tmp_path/'trajectories.jsonl', case_index=tmp_path/'case_index.json')
    atomic_json(tmp_path/'case_index.json', {'cases': {}})
    with pytest.raises(ValueError, match='changed'):
        load_snapshot(tmp_path/'snapshot.json')


def test_legacy_history_without_method_artifacts_keeps_cases_without_service_calls(historical_package):
    from harnessedit.training.distilled import prepare
    f = historical_package
    path = f.history/'runs/train/train-task/ReasonedPE/result.json'
    value = read_json(path)
    value.pop('workflow_outputs')
    value['execution'].pop('applied_primitives')
    atomic_json(path, value)
    with patch('harnessedit.training.distilled.resolve_vlm_groups', side_effect=AssertionError('no extraction needed')):
        result = prepare(settings_path=str(f.settings), source_history=str(f.history))
    assert result['technical_status'] == 'case_only'
    snapshot = load_snapshot(Path(result['snapshot']))
    assert len(snapshot.records) == 2 and not snapshot.knowledge['rules']


def test_inherited_case_index_is_refreshed_for_new_paths_of_an_existing_case():
    data = rows()
    index = build_case_index(data, min_sources=3)
    extra = copy.deepcopy(data[0])
    extra['trajectory_id'] = 'new-path'
    snapshot = MemorySnapshot('new-version', [*data, extra], {'rules': []}, index)
    updated = snapshot.retrieval_view['case_index']
    assert updated['min_sources'] == 3
    assert 'new-path' in {r for case in updated['cases'].values() for r in case['trajectory_ids']}


def test_shared_memory_and_router_pointers_take_precedence_over_legacy_outputs(tmp_path):
    from harnessedit.common.run_paths import published_asset, publish_pointer
    from harnessedit.common.generators import QWEN
    root, legacy = tmp_path/'shared', tmp_path/'legacy'
    f = root/'memory'/QWEN/'distilled'/'published'
    atomic_text(f/'trajectories.jsonl', ''.join(json.dumps(r)+'\n' for r in rows()))
    identity = write_snapshot(f/'snapshot.json', trajectories=f/'trajectories.jsonl')
    atomic_json(root/'memory'/QWEN/'knowledge_active.json', {
        'snapshot': (f/'snapshot.json').relative_to(root).as_posix(),
        'snapshot_sha256': digest((f/'snapshot.json').read_bytes()), 'identity': identity})
    old = legacy/'old-snapshot.json'
    atomic_json(old, {'old': True})
    publish_pointer(legacy/f'outputs/warmup/{QWEN}/active.json', old)
    checkpoint = root/'routers'/QWEN/'weights'
    atomic_json(checkpoint/'manifest.json', {'new': True})
    publish_pointer(root/f'routers/{QWEN}/active.json', checkpoint)
    publish_pointer(legacy/f'outputs/routers/{QWEN}/active.json', old)
    with patch('harnessedit.common.paths.warmup_root', return_value=root), patch(
        'harnessedit.common.run_paths.project_path', side_effect=lambda path: legacy/path):
        assert published_asset(QWEN) == f/'snapshot.json'
        assert published_asset(QWEN, 'router') == checkpoint
