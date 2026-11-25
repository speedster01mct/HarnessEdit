from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from harnessedit.backends.chat import ChatBackendSpec, ChatCompletionBackend
from harnessedit.backends.generator import build_generator_backend
from harnessedit.config import load_project_config
from harnessedit.experiments.engine.online import feedback_policy
from harnessedit.common.concurrency import parallel_samples
from harnessedit.experiments.engine.online import run_batches
from harnessedit.common.paths import read_json
from harnessedit.registries import build_generator_registry
from harnessedit.serving.pool import model_lease
from harnessedit.workflows.base import BasePEWorkflow, WorkflowBudgetExceeded
from tests.helpers import ROOT, image_bytes


class PipelineTests(unittest.TestCase):
    def test_streaming_scheduler_has_bounded_input_consumption(self):
        released, entered, done = threading.Event(), threading.Barrier(3), threading.Event()
        consumed, results = [], []
        def source():
            for item in range(10):
                consumed.append(item)
                yield item
        def process(item, group, index):
            if item < 2:
                entered.wait(timeout=3)
                if not released.wait(timeout=3):
                    raise AssertionError("test did not release queued work")
            return item
        def run():
            results.extend(row for _, row in parallel_samples(source(), [0, 1], process))
            done.set()
        worker = threading.Thread(target=run)
        worker.start()
        try:
            entered.wait(timeout=3)
            self.assertEqual(consumed[:2], [0, 1])
            self.assertLessEqual(len(consumed), 5)  # Two running, two prefetched and one producer-held item.
        finally:
            released.set()
            worker.join(timeout=5)
        self.assertTrue(done.is_set())
        self.assertEqual(sorted(results), list(range(10)))

    def test_shared_queue_lets_fast_group_take_more_than_half_the_cases(self):
        slow_started, release_slow = threading.Event(), threading.Event()
        counts, guard = Counter(), threading.Lock()
        def process(item, group, index):
            if group == 0:
                slow_started.set()
                if not release_slow.wait(3):
                    raise AssertionError("fast group waited for the slow group")
            else:
                if not slow_started.wait(3):
                    raise AssertionError("slow group never started")
            with guard:
                counts[group] += 1
                if counts[1] >= 5:
                    release_slow.set()
            return item
        try:
            rows = list(parallel_samples(range(8), [0, 1], process))
        finally:
            release_slow.set()
        self.assertEqual(sorted(row for _, row in rows), list(range(8)))
        self.assertGreaterEqual(counts[1], 5)
        self.assertLessEqual(counts[0], 3)

    def test_slot_refills_even_while_result_consumer_is_paused(self):
        next_started = threading.Event()
        def process(item, group, index):
            if index == 1:
                next_started.set()
            return item
        stream = parallel_samples(range(5), [0], process)
        try:
            self.assertEqual(next(stream), (0, 0))
            self.assertTrue(next_started.wait(3), "saving the previous row blocked task refill")
        finally:
            stream.close()

    def test_slow_input_producer_does_not_hide_an_already_completed_result(self):
        allow_more, first_received = threading.Event(), threading.Event()
        rows, errors = [], []
        def source():
            yield 0
            if not allow_more.wait(3):
                raise AssertionError("test did not release input")
            yield 1
        def consume():
            try:
                for index, result in parallel_samples(source(), [0, 1], lambda item, group, index: item):
                    rows.append(result)
                    first_received.set()
            except BaseException as exc:
                errors.append(exc)
        consumer = threading.Thread(target=consume)
        consumer.start()
        try:
            self.assertTrue(first_received.wait(2), "input prefill blocked completed results")
        finally:
            allow_more.set()
            consumer.join(4)
        self.assertFalse(consumer.is_alive())
        self.assertEqual(errors, [])
        self.assertEqual(sorted(rows), [0, 1])

    def test_persistent_group_slots_stay_within_inflight_limit(self):
        active, peak, guard = Counter(), Counter(), threading.Lock()
        barrier = threading.Barrier(4, timeout=3)
        def process(item, group, index):
            with guard:
                active[group] += 1
                peak[group] = max(peak[group], active[group])
            barrier.wait()
            with guard:
                active[group] -= 1
            return item
        rows = list(parallel_samples(range(8), [2, 7, 8, 9], process))
        self.assertEqual(dict(peak), {2: 1, 7: 1, 8: 1, 9: 1})
        self.assertEqual(sum(active.values()), 0)
        self.assertEqual(sorted(index for index, _ in rows), list(range(8)))

    def test_worker_error_stops_and_closes_the_input_producer(self):
        closed = threading.Event()
        def source():
            try:
                yield from range(100)
            finally:
                closed.set()
        def process(item, group, index):
            if item == 2:
                raise ValueError("deliberate worker error")
            return item
        with self.assertRaisesRegex(ValueError, "deliberate worker error"):
            list(parallel_samples(source(), [0, 1], process))
        self.assertTrue(closed.is_set())

    def test_input_error_surfaces_and_early_consumer_close_stops_prefetch(self):
        def broken():
            yield 0
            raise ValueError("deliberate input error")
        with self.assertRaisesRegex(ValueError, "deliberate input error"):
            list(parallel_samples(broken(), [0], lambda item, group, index: item))
        consumed, closed = [], threading.Event()
        def source():
            try:
                for item in range(100):
                    consumed.append(item)
                    yield item
            finally:
                closed.set()
        stream = parallel_samples(source(), [0], lambda item, group, index: item)
        next(stream)
        stream.close()
        self.assertTrue(closed.is_set())
        self.assertLessEqual(len(consumed), 5)

    def test_two_jobs_overlap_vlm_and_generator_without_overlapping_same_model(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ,
                {"EDITROUTER_SERVICE_MANIFEST": str(Path(temporary) / "pool.json")}, clear=True):
            base = load_project_config(ROOT / "configs")
            spec = build_generator_registry(base.generators).get(base.default["generator"]["name"])
            first_prepared, generating, overlapped = threading.Event(), threading.Event(), threading.Event()
            active, peak, guard = Counter(), Counter(), threading.Lock()
            def transport(request, **kwargs):
                kind = "generator" if "/images/" in request.full_url else "vlm"
                payload = json.loads(request.data)
                with guard:
                    active[kind] += 1
                    peak[kind] = max(peak[kind], active[kind])
                try:
                    if kind == "generator":
                        generating.set()
                        if not overlapped.wait(timeout=3):
                            raise AssertionError("VLM could not run while Generator was occupied")
                        time.sleep(.01)
                        return image_bytes(), "image/png"
                    prompt = payload["messages"][0]["content"]
                    if prompt == "prepare-1":
                        if not generating.wait(timeout=3):
                            raise AssertionError("Generator did not start")
                        overlapped.set()
                    time.sleep(.005)
                    return json.dumps({"choices": [{"message": {"content": prompt}}],
                                       "usage": {"completion_tokens": len(prompt)}}).encode(), {}
                finally:
                    with guard:
                        active[kind] -= 1
            def process(item, group, index):
                if item and not first_prepared.wait(timeout=3):
                    raise AssertionError("first preparation did not finish")
                client = ChatCompletionBackend(ChatBackendSpec("vlm", "http://127.0.0.1:8011/v1", "Qwen3.8-27B"))
                client.think(f"prepare-{item}")
                first_prepared.set()
                build_generator_backend(spec).generate("edit", image_bytes())
                answer = client.think(f"judge-{item}")
                return answer, client.last_usage["completion_tokens"]
            with patch("harnessedit.backends.chat.urlopen_with_retry", side_effect=transport), \
                 patch("harnessedit.backends.generator.urlopen_with_retry", side_effect=transport):
                rows = list(parallel_samples([0, 1], [0, 1], process))
            self.assertTrue(overlapped.is_set())
            self.assertEqual(dict(peak), {"vlm": 1, "generator": 1})
            self.assertEqual(sum(active.values()), 0)
            self.assertEqual(sorted(row for _, row in rows), [("judge-0", 7), ("judge-1", 7)])

    def test_pipelined_online_commits_eight_jobs_at_a_time_without_feedback_leakage(self):
        with tempfile.TemporaryDirectory() as temporary:
            memory, observations, commits = [], {}, []
            barrier, guard, active, peak = threading.Barrier(8, timeout=5), threading.Lock(), Counter(), Counter()
            def process(item, group, index):
                with guard:
                    active[group] += 1
                    peak[group] = max(peak[group], active[group])
                    observations[item] = list(memory)
                barrier.wait()
                with guard:
                    active[group] -= 1
                return {"item": item}
            def commit(rows):
                self.assertEqual(sum(active.values()), 0)
                values = [row["item"] for row in rows]
                commits.append(values)
                memory.extend(values)
            policy = feedback_policy(list(range(8)), None, has_history=False)
            self.assertEqual(policy["batch_size"], 8)
            path = Path(temporary) / "state.json"
            run_batches(items=list(range(16)), groups=list(range(8)), policy=policy, state_path=path,
                        process=process, save=lambda row: None, commit=commit, resolved=lambda row: True,
                        verify_prefix=lambda rows: None, verify_wave=lambda rows: None)
            self.assertEqual(commits, [list(range(8)), list(range(8, 16))])
            self.assertTrue(all(observations[i] == [] for i in range(8)))
            self.assertTrue(all(observations[i] == list(range(8)) for i in range(8, 16)))
            self.assertEqual(dict(peak), dict.fromkeys(range(8), 1))
            self.assertEqual(read_json(path), {"next_index": 16})
            self.assertEqual(feedback_policy([0], policy, has_history=True), policy)

    def test_workflow_budget_excludes_model_queue_wait_but_still_limits_execution(self):
        workflow = object.__new__(BasePEWorkflow)
        workflow._started, workflow._queue_started = 10, 3
        workflow.name = "ReasonedPE"
        workflow.budget = SimpleNamespace(timeout_seconds=5)
        with patch("harnessedit.workflows.base.model_queue_seconds", return_value=8), \
             patch("harnessedit.workflows.base.time.perf_counter", return_value=20):
            workflow._check_time()
        with patch("harnessedit.workflows.base.model_queue_seconds", return_value=8), \
             patch("harnessedit.workflows.base.time.perf_counter", return_value=21):
            with self.assertRaises(WorkflowBudgetExceeded):
                workflow._check_time()

    def test_batch_size_defaults_to_number_of_vlm_entrances(self):
        policy = feedback_policy(list(range(6)), None, has_history=False)
        self.assertEqual(policy["batch_size"], 6)
        self.assertEqual(feedback_policy([0], policy, has_history=True), policy)

    def test_single_card_compatibility_serializes_the_two_model_endpoints(self):
        with tempfile.TemporaryDirectory() as temporary, patch.dict(os.environ,
                {"EDITROUTER_SERVICE_MANIFEST": str(Path(temporary) / "pool.json")}, clear=True):
            vlm, generator = "http://127.0.0.1:8011/v1", "http://127.0.0.1:8008/v1"
            Path(temporary, "pool.json").write_text(json.dumps({"groups": [{"group_id": 0,
                "vlm_base_url": vlm, "generator_base_url": generator,
                "vlm_devices": "0", "generator_devices": "0"}]}))
            waiting, entered = threading.Event(), threading.Event()
            def generate():
                waiting.set()
                with model_lease(generator):
                    entered.set()
            with model_lease(vlm):
                worker = threading.Thread(target=generate)
                worker.start()
                self.assertTrue(waiting.wait(timeout=3))
                self.assertFalse(entered.wait(timeout=.03))
            worker.join(timeout=3)
            self.assertTrue(entered.is_set())


if __name__ == "__main__":
    unittest.main()
