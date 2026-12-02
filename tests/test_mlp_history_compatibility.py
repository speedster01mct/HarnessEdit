"""Export existing EditRouter scores without confusing recipe versions with actions."""
import copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from harnessedit.artifacts import expand_run_artifact
from harnessedit.common.paths import atomic_json, atomic_text, digest, read_json
from harnessedit.config import load_project_config
from harnessedit.memory.trajectory_store import observation
from harnessedit.training.router_baselines import _compiler, export, grouped_split, observation_table, train
from tests.helpers import ROOT, build_runtime, request


# IDs persisted by EditRouter's original single_core serializer, independent of
# the current exporter's compatibility helper.
LEGACY_IDS = {'DirectPE': '4fc8f7d5b6c269b26ff03bcb',
              'GroundedPE': 'c1e9ccbab7bdf99c814bca15',
              'ReasonedPE': 'e5097c9b869a64c44d20e998',
              'ConstrainedPE': '09f1b92da4e01dac6e53069d',
              'VerifyPE': '208090ccfc67ea03a257a180'}


@pytest.fixture
def history_case(tmp_path):
    runtime = build_runtime(tmp_path / 'runtime')
    task = request()
    profiled, _ = runtime.analyze(task)
    compiler = _compiler(load_project_config(ROOT / 'configs'))
    plans = compiler.compile_plans(task, profiled.task_profile, profiled.task_analysis,
                                  profiled.signature_result, compiler.workflows.values())
    sample = SimpleNamespace(sample_id=task.task_id, instruction=task.text_instruction, images=task.images,
        provenance={'image_sha256s': [i.sha256 for i in task.images], 'parent_group_id': 'parent'},
        request=Mock(return_value=task))
    def row(workflow, *, legacy=True):
        return {'trajectory_id': workflow, 'task_id': sample.sample_id, 'instruction': sample.instruction,
            'input_hashes': sample.provenance['image_sha256s'], 'selected_workflow': workflow,
            'executed_workflow': workflow, 'valid': True, 'reward': .7,
            'signature': profiled.signature_result.to_dict(), 'analysis': profiled.task_analysis.to_dict(),
            'profile': profiled.task_profile.to_dict(), 'planned_primitives': plans[workflow].to_dict()['primitives'],
            'recipe_id': LEGACY_IDS[workflow] if legacy else plans[workflow].to_dict()['recipe_id'],
            'evaluation_context_id': 'scorecard', 'judge_identity': {'model': 'judge'}}
    return SimpleNamespace(runtime=runtime, task=task, sample=sample, compiler=compiler, plans=plans, row=row)


def test_original_recipe_ids_keep_valid_targets_and_read_each_input_once(history_case):
    env = history_case
    records = [env.row(name) for name in LEGACY_IDS]
    source = copy.deepcopy(records)
    rows, audit = observation_table(records, [env.sample], env.compiler)
    assert rows[0]['qualities'] == {name: .7 for name in LEGACY_IDS}
    assert audit['recipe_contracts'] == {'single_core': 5} and not audit['excluded']
    assert env.sample.request.call_count == 1
    assert records == source


def test_current_and_legacy_representations_produce_the_same_targets(history_case):
    env = history_case
    current, _ = observation_table([env.row(name, legacy=False) for name in LEGACY_IDS], [env.sample], env.compiler)
    legacy, _ = observation_table([env.row(name) for name in LEGACY_IDS], [env.sample], env.compiler)
    assert current == legacy


@pytest.mark.parametrize('change', ['sequence', 'skill', 'refinement', 'unknown_id', 'missing_id', 'executed'])
def test_real_action_changes_and_unverifiable_ids_stay_excluded(history_case, change):
    env = history_case
    row = env.row('VerifyPE' if change == 'refinement' else 'DirectPE')
    if change == 'sequence':
        row['planned_primitives'] = ['Reason', 'ConsultSkill', 'AssembleInput']
    elif change == 'executed':
        row['executed_workflow'] = 'ReasonedPE'
    elif change == 'missing_id':
        row['recipe_id'] = None
    elif change == 'unknown_id':
        row['recipe_id'] = 'unknown-recipe'
    else:
        historical = {'cores': [], 'skill_id': 'a-different-skill' if change == 'skill' else None,
                      'verify': change == 'refinement', 'contract': 'single_core'}
        if change == 'refinement':
            historical.update(generation_calls=2, refinement_base='original')
        row['recipe_id'] = digest(historical)[:24]
    rows, audit = observation_table([row], [env.sample], env.compiler)
    assert not rows and len(audit['excluded']) == 1
    assert sum(audit['exclusion_reasons'].values()) == 1
    assert audit['excluded'][0]['workflow'] == row['selected_workflow']
    if change != 'executed':
        assert audit['excluded'][0]['expected_recipe']


def test_real_artifact_roundtrip_preserves_legacy_action_metadata(history_case, tmp_path):
    env = history_case
    result = env.runtime.run(env.task, workflow_name='ReasonedPE', output_dir=tmp_path / 'run', evaluate_outcome=False)
    path = Path(result.paths['result_path'])
    payload = expand_run_artifact(read_json(path), path)
    payload['route']['recipe_id'] = LEGACY_IDS['ReasonedPE']
    row = observation(payload, {'valid': True, 'learning_reward': .8, 'evaluation_context_id': 'scorecard'},
                      source=str(path), source_identity={'execution_fingerprint': 'original'}, seed=0)
    rows, audit = observation_table([row], [env.sample], env.compiler)
    assert rows[0]['qualities'] == {'ReasonedPE': .8}
    assert audit['recipe_contracts'] == {'single_core': 1}


def test_export_reports_reasons_and_persists_observed_and_expected_recipes(history_case, tmp_path, capsys):
    env = history_case
    records = [env.row('DirectPE'), {**env.row('ReasonedPE'), 'recipe_id': 'unknown'}]
    model = load_project_config(ROOT / 'configs').generators['qwen_image2.1']['model']
    for row in records:
        row['generation_context'] = {'generator_model': model}
    with patch('harnessedit.training.router_baselines.dataset.load_dataset', return_value=({'train': [env.sample]}, {'data': 'frozen'})), \
         patch('harnessedit.training.router_baselines.historical_source', return_value=tmp_path / 'history'), \
         patch('harnessedit.training.router_baselines.import_history', return_value=(records, {'source_manifest_sha256': 'history'})):
        result = export(root=tmp_path)
    output = capsys.readouterr().out
    assert 'tasks=1' in output and 'single_core' in output and 'reason=historical recipe ID' in output
    manifest = Path(result['observations']) / 'manifest.json'
    assert str(manifest) in output
    excluded = read_json(manifest)['audit']['excluded'][0]
    assert excluded['observed_recipe']['recipe_id'] == 'unknown'
    assert excluded['expected_recipe']['recipe_id'] == env.plans['ReasonedPE'].to_dict()['recipe_id']


def test_empty_export_reports_the_audit_before_feature_encoding(tmp_path):
    data = {'data': 'frozen'}
    folder = tmp_path / 'observations'
    atomic_text(folder / 'observations.jsonl', '')
    atomic_json(folder / 'manifest.json', {'dataset': data,
        'observations_sha256': digest(b''), 'source_generator': {'id': 'qwen_image2.1'},
        'audit': {'excluded': [{'reason': 'historical workflow recipe differs from the current binding contract'}]}})
    with patch('harnessedit.training.router_baselines.dataset.load_dataset', return_value=({'train': []}, data)), \
         patch('harnessedit.training.router_baselines.task_encoder', side_effect=AssertionError('no encoder load')):
        with pytest.raises(ValueError, match='no usable Train observations.*exclusion_reasons=.*recipe differs') as error:
            train(root=tmp_path, observations=folder)
    assert str(folder / 'manifest.json') in str(error.value)


def test_validation_preserves_a_rare_action_and_its_entire_source_group():
    rows = [{'parent_group_id': str(i), 'input_hashes': [str(i)], 'qualities': {'DirectPE': .7}}
            for i in range(8)]
    rows[0]['qualities']['StructurePE'] = .8
    rows[1]['input_hashes'] = rows[0]['input_hashes']
    for seed in range(12):
        training, validation = grouped_split(rows, .25, seed)
        assert {0, 1} <= set(training) and validation
        assert {name for index in training for name in rows[index]['qualities']} == {'DirectPE', 'StructurePE'}
        assert not set(training) & set(validation)


def test_impossible_grouped_validation_explains_the_actual_coverage_problem():
    rows = [{'parent_group_id': 'a', 'input_hashes': ['a'], 'qualities': {'DirectPE': .7}},
            {'parent_group_id': 'b', 'input_hashes': ['b'], 'qualities': {'StructurePE': .8}}]
    with pytest.raises(ValueError, match='no independent validation group'):
        grouped_split(rows, .2, 0)
