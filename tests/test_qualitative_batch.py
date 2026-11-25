"""Batch collection and resume contracts; all service/model calls are mocked."""
from contextlib import ExitStack
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import harnessedit.experiments.qualitative as qualitative
import harnessedit.experiments.qualitative_batch as batch
from harnessedit.common.paths import atomic_json, digest, read_json
from tests.helpers import ROOT, image_bytes


class QualitativeBatchTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.directory = self.root / 'cases'
        self.directory.mkdir()
        self.image = image_bytes()
        self.workflows = ('ReasonedPE', 'ConstrainedPE', 'SkillGuidedPE', 'HybridPE', 'VerifyPE', 'DirectPE')
        sections = []
        for index, workflow in enumerate(self.workflows, 1):
            case = f'{index:02}_example'
            (self.directory / f'{case}.png').write_bytes(self.image)
            sections.append(f'{index:02} {workflow}：Example\n照片：photos/{case}.png\n'
                '原始请求（所有方法一致）：\n'
                'Write "LUNCH": SOUP — $6, SALAD — $8, PASTA — $12.\n'
                '用途：Private expected answer; do not send to models.\n检查要点：Keep private.\n')
        self.readme = self.directory / 'README.txt'
        self.readme.write_text('\n'.join(sections), encoding='utf-8')
        self.manifest = self.root / 'pool.json'
        atomic_json(self.manifest, {})
        self.args = qualitative.parser().parse_args(['--cases-dir', str(self.directory),
            '--output-root', str(self.root / 'output'), '--service-manifest', str(self.manifest)])
        self.calls = []
        self.fail = None
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.object(batch, 'resolve_manifest', return_value=(self.manifest, {})))
        stack.enter_context(patch.object(batch, 'prepare_config', side_effect=lambda pool, method, seed: {'method': method, 'seed': seed}))
        stack.enter_context(patch.object(batch, 'method_configuration', side_effect=lambda config: config))
        self.health = stack.enter_context(patch.object(batch, 'check_required_services'))
        self.edit = stack.enter_context(patch.object(batch, 'run_case', side_effect=self.fake_edit))
        stack.enter_context(patch('sys.stdout', new_callable=io.StringIO))
        stack.enter_context(patch('sys.stderr', new_callable=io.StringIO))

    def fake_edit(self, args, *, run_directory, preserve_image_bytes):
        data = Path(args.image).read_bytes()
        self.calls.append((args.case_name, args.method, args.prompt, data, preserve_image_bytes))
        run_directory.mkdir(parents=True)
        if (args.case_name, args.method) == self.fail:
            return 1
        workflow = qualitative.WORKFLOWS.get(args.method)
        (run_directory / 'input.png').write_bytes(data)
        (run_directory / 'final_image.png').write_bytes(self.image)
        atomic_json(run_directory / 'input.json', {'text_instruction': args.prompt})
        atomic_json(run_directory / 'manifest.json', {'method': args.method, 'generation_seed': args.seed,
            'input_sha256': digest(data), 'memory': 'none'})
        atomic_json(run_directory / 'summary.json', {'status': 'completed', 'requested_workflow': workflow,
            'executed_workflow': workflow or args.method, 'editing_seconds': 1, 'generation_calls': 1})
        atomic_json(run_directory / 'result.json', {'workflow': workflow or args.method,
            'execution': {'status': 'completed'}})
        (run_directory / 'summary.md').write_text('Mocked records', encoding='utf-8')
        return 0

    def output(self):
        return next((self.root / 'output/batches').iterdir())

    def test_supplied_readme_uses_original_prompts_and_six_assigned_workflows(self):
        cases, _, _ = batch.read_cases(ROOT / 'examples/cases')
        self.assertEqual(tuple(case['workflow'] for case in cases), self.workflows)
        self.assertTrue(all(case['image'].is_file() for case in cases))
        self.assertIn('SOUP — $6, SALAD — $8, PASTA — $12', cases[3]['prompt'])
        self.assertNotIn('11:40', cases[0]['prompt'])
        for case in cases:
            self.assertNotIn('用途', case['prompt'])
            self.assertNotIn('检查要点', case['prompt'])

    def test_plan_has_24_distinct_outputs_and_framework_direct_is_separate(self):
        cases, _, _ = batch.read_cases(self.directory)
        jobs = list(batch.jobs_for(cases))
        self.assertEqual(len(jobs), 24)
        self.assertEqual(len({job[4] for job in jobs}), 24)
        self.assertEqual(jobs[20][2], 'direct')
        self.assertEqual(jobs[23][2], 'harnessdirectpe')
        self.assertTrue(jobs[23][4].endswith('__harnessedit_DirectPE.png'))
        self.assertNotIn('Private', cases[0]['prompt'])

    def test_batch_collects_only_24_final_images_and_resume_does_not_generate_again(self):
        self.assertEqual(batch.run_batch(self.args), 0)
        root = self.output()
        self.assertEqual(len(list((root / 'images').iterdir())), 24)
        self.assertEqual(len(list((root / 'inputs').iterdir())), 6)
        self.assertEqual(len(self.calls), 24)
        self.assertTrue(all(call[3] == (root / 'inputs' / f'{call[0]}.png').read_bytes() and call[4]
                            for call in self.calls))
        self.assertEqual(self.calls[0][2], self.calls[3][2])
        self.assertTrue((root / 'summary.csv').is_file())
        self.args.resume = root
        self.assertEqual(batch.run_batch(self.args), 0)
        self.assertEqual(len(self.calls), 24)

    def test_failure_continues_remaining_cases_and_resume_retries_only_missing_image(self):
        self.fail = ('01_example', 'direct')
        self.assertEqual(batch.run_batch(self.args), 1)
        root = self.output()
        self.assertEqual(len(list((root / 'images').iterdir())), 23)
        self.assertEqual(len(self.calls), 24)
        self.assertEqual(read_json(root / 'state.json')['status'], 'partial')
        self.fail, self.args.resume = None, root
        self.assertEqual(batch.run_batch(self.args), 0)
        self.assertEqual(len(self.calls), 25)
        job = read_json(root / 'state.json')['jobs']['01_example/direct']
        self.assertEqual([attempt['status'] for attempt in job['attempts']], ['failed', 'completed'])
        self.assertEqual(len(list((root / 'images').iterdir())), 24)

    def test_resume_recovers_completion_written_before_state_save(self):
        self.assertEqual(batch.run_batch(self.args), 0)
        root = self.output()
        state = read_json(root / 'state.json')
        state['jobs']['01_example/direct']['status'] = 'running'
        state['jobs']['01_example/direct']['attempts'][-1]['status'] = 'running'
        atomic_json(root / 'state.json', state)
        (root / state['jobs']['01_example/direct']['image']).unlink()
        self.args.resume = root
        self.assertEqual(batch.run_batch(self.args), 0)
        self.assertEqual(len(self.calls), 24)

    def test_changed_prompt_or_completed_image_prevents_mixing_results(self):
        self.assertEqual(batch.run_batch(self.args), 0)
        root = self.output()
        self.args.resume = root
        original = self.readme.read_text(encoding='utf-8')
        self.readme.write_text(original.replace('SOUP — $6', 'SOUP — $7'), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'Frozen cases'):
            batch.run_batch(self.args)
        self.assertEqual(len(self.calls), 24)
        self.readme.write_text(original, encoding='utf-8')
        state = read_json(root / 'state.json')
        attempt = root / state['jobs']['01_example/direct']['attempts'][-1]['directory']
        (attempt / 'final_image.png').write_bytes(b'changed output')
        with self.assertRaisesRegex(ValueError, 'output image changed'):
            batch.run_batch(self.args)
        self.assertEqual(len(self.calls), 24)

    def test_missing_photo_fails_before_health_checks_or_generation(self):
        (self.directory / '03_example.png').unlink()
        with self.assertRaises(FileNotFoundError):
            batch.run_batch(self.args)
        self.health.assert_not_called()
        self.edit.assert_not_called()

    def test_missing_prompt_boundary_is_rejected_instead_of_including_private_notes(self):
        self.readme.write_text(self.readme.read_text(encoding='utf-8').replace('用途：', 'Description:'),
                               encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'original prompt before 用途'):
            batch.run_batch(self.args)
        self.health.assert_not_called()
        self.edit.assert_not_called()

    def test_default_entry_selects_batch_and_rejects_mixed_arguments(self):
        with patch.object(batch, 'run_batch', return_value=0) as run:
            self.assertEqual(qualitative.main([]), 0)
            run.assert_called_once()
        with self.assertRaises(SystemExit):
            qualitative.main(['--batch', '--image', 'image.png', '--prompt', 'x', '--method', 'direct'])


if __name__ == '__main__':
    unittest.main()
