from __future__ import annotations

import tempfile
import io
import threading
import time
import unittest
from unittest.mock import patch
from pathlib import Path

from harnessedit.experiments.engine.online import feedback_policy, run_batches
from harnessedit.common.paths import atomic_json, read_json


class BatchedOnlineTests(unittest.TestCase):
    def test_four_groups_share_round_start_memory_and_wait_at_the_barrier(self):
        with tempfile.TemporaryDirectory() as temporary:
            memory, seen, commits, active_groups = [], {}, [], set()
            guard, barrier = threading.Lock(), threading.Barrier(4, timeout=5)
            def process(item, group, index):
                with guard:
                    self.assertNotIn(group, active_groups)
                    active_groups.add(group)
                    seen[item] = list(memory)
                barrier.wait()
                time.sleep(.003 * (4 - index % 4))
                with guard:
                    active_groups.remove(group)
                return {"item": item}
            def commit(rows):
                self.assertFalse(active_groups)
                values = [row["item"] for row in rows]
                commits.append(values)
                memory.extend(values)
            path = Path(temporary) / "state.json"
            run_batches(items=list(range(8)), groups=[0, 1, 2, 3],
                        policy={"mode": "batched", "batch_size": 4}, state_path=path,
                        process=process, save=lambda row: None, commit=commit, resolved=lambda row: True,
                        verify_prefix=lambda items: None, verify_wave=lambda items: None)
            self.assertEqual(commits, [[0, 1, 2, 3], [4, 5, 6, 7]])
            self.assertTrue(all(seen[i] == [] for i in range(4)))
            self.assertTrue(all(seen[i] == [0, 1, 2, 3] for i in range(4, 8)))
            self.assertEqual(read_json(path), {"next_index": 8})

    def test_unresolved_judge_blocks_entire_round_and_next_round(self):
        with tempfile.TemporaryDirectory() as temporary:
            saved, committed = [], []
            path = Path(temporary) / "state.json"
            run_batches(items=list(range(8)), groups=[0, 1, 2, 3],
                        policy={"mode": "batched", "batch_size": 4}, state_path=path,
                        process=lambda item, group, index: {"item": item, "valid": item != 1},
                        save=saved.append, commit=committed.append, resolved=lambda row: row["valid"],
                        verify_prefix=lambda items: None, verify_wave=lambda items: None)
            self.assertEqual({row["item"] for row in saved}, {0, 1, 2, 3})
            self.assertFalse(committed)
            self.assertFalse(path.exists())

    def test_resume_with_fewer_groups_keeps_original_round_boundaries(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "state.json"
            atomic_json(path, {"next_index": 4})
            batches, verified = [], []
            policy = feedback_policy([7], {"mode": "batched", "batch_size": 4}, has_history=True)
            with patch("sys.stdout", new_callable=io.StringIO) as output:
                run_batches(items=list(range(10)), groups=[7], policy=policy, state_path=path,
                            process=lambda item, group, index: {"item": item}, save=lambda row: None,
                            commit=lambda rows: batches.append([r["item"] for r in rows]), resolved=lambda row: True,
                            verify_prefix=verified.extend, verify_wave=lambda items: None, stage="warm-online-full")
            self.assertEqual(verified, [0, 1, 2, 3])
            self.assertEqual(batches, [[4, 5, 6, 7], [8, 9]])
            self.assertIn("[warm-online-full] round=2/3 processed=4/10", output.getvalue())
            self.assertIn("[warm-online-full] round=3/3 processed=10/10 feedback committed", output.getvalue())

    def test_legacy_protocol_and_invalid_checkpoint_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "sequential"):
            feedback_policy([0, 1], None, has_history=True)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "state.json"
            atomic_json(path, {"next_index": 3})
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                run_batches(items=list(range(8)), groups=[0, 1],
                            policy={"mode": "batched", "batch_size": 4}, state_path=path,
                            process=None, save=None, commit=None, resolved=None,
                            verify_prefix=None, verify_wave=None)

    def test_progress_events_keep_resume_boundary_and_commit_order(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'state.json'
            atomic_json(path, {'next_index': 2})
            events, verified, commits = [], [], []
            def parallel(items, groups, process, **kwargs):
                return [(index, process(item, groups[0], index)) for index, item in enumerate(items)]
            def commit(rows):
                commits.append([r['item'] for r in rows])
                events.append('commit')
            def progress(event, **values):
                self.assertEqual(event, 'stage')
                events.append(values['message'])
            with patch('harnessedit.experiments.engine.online.parallel_samples', side_effect=parallel):
                run_batches(items=list(range(5)), groups=[0], policy={'mode': 'batched', 'batch_size': 2},
                    state_path=path, process=lambda item, group, index: {'item': item}, save=lambda row: None,
                    commit=commit, resolved=lambda row: True, verify_prefix=verified.extend,
                    verify_wave=lambda items: None, progress=progress)
            self.assertEqual(verified, [0, 1])
            self.assertEqual(commits, [[2, 3], [4]])
            self.assertIn('batch=2/3, committed=2/5', events[0])
            self.assertEqual(events[1], 'commit')
            self.assertIn('feedback committed, committed=4/5', events[2])
            self.assertEqual(read_json(path)['next_index'], 5)
