"""Historical reuse, task/experience decisions and batch feedback; no live models."""
import copy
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

from harnessedit.experiments.engine.analysis_cache import prepare_analysis
from harnessedit.experiments.engine.learning import commit_batch
from harnessedit.experiments.engine.online import run_batches
from harnessedit.common.paths import atomic_json, atomic_text, digest, read_json
from harnessedit.memory.knowledge import load_knowledge, validate_rules
from harnessedit.memory.distillation import (
    distill,
    extraction_batches,
    reuse_extraction,
    reuse_merge_calls,
    reuse_distillation_calls,
)
from harnessedit.memory.trajectory_store import import_history
from harnessedit.profile import TaskProfiler
from harnessedit.testing import FakeVLMBackend
from harnessedit.training.distilled import prepare
from tests.helpers import ROOT, build_runtime, image_bytes, request


class CountingVLM(FakeVLMBackend):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def think_json_messages(self, messages):
        self.calls += 1
        return super().think_json_messages(messages)


class DistilledExperienceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "warm_up"
        timing_path = patch("harnessedit.router.latency.project_path", return_value=self.root / "timing")
        timing_path.start()
        self.addCleanup(timing_path.stop)
        self.history = self.root / "history/old-training"
        self.settings = self.root / "settings.json"
        files = {}
        for split in ("train", "dev"):
            sid = f"{split}-task"
            blob = image_bytes() + sid.encode()
            image = self.root / f"data/assets/{sid}.png"
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(blob)
            spec = self.root / f"data/specs/{sid}.json"
            atomic_json(spec, {"instruction": "Make the blue square red"})
            row = {"sample_id": sid, "parent_group_id": sid, "primary_category": "C1",
                "instruction": "Make the blue square red", "images": [str(image.relative_to(self.root))],
                "image_roles": ["edit"], "image_metadata": [{"sha256": digest(blob)}],
                "source": {"dataset": "fixture", "sample_id": sid}, "instruction_origin": {"kind": "original"},
                "judge_spec": str(spec.relative_to(self.root))}
            path = self.root / f"data/{split}.jsonl"
            atomic_text(path, json.dumps(row) + "\n")
            for item in (image, spec, path):
                files[str(item.relative_to(self.root))] = digest(item.read_bytes())
        atomic_json(self.root / "data/manifest.json", {"complete": True, "files": files})
        atomic_json(self.history / "manifest.json", {"training_id": "old-training",
            "execution_fingerprint": "OLD-CODE", "learning_context_id": "harness-old"})
        atomic_json(self.history / "readiness.json", {"usable": False, "complete": False, "pending": ["old schema"]})
        atomic_json(self.root / "memory/active.json", {"do_not_overwrite": True})
        atomic_json(self.settings, {"dataset_root": str(self.root), "distillation": {"max_rules": 4},
                                  "experiment": {"service_groups": "auto"}})
        row = json.loads((self.root / "data/train.jsonl").read_text())
        analysis = FakeVLMBackend().think_json_messages([
            {"role": "system", "content": "one-shot task analyzer"}, {"role": "user", "content": []}])
        for workflow, reward in (("DirectPE", .7), ("ReasonedPE", .8)):
            payload = {"task": {"task_id": "train-task", "text_instruction": row["instruction"],
                "images": [{"image_id": "img_0", "sha256": row["image_metadata"][0]["sha256"]}]},
                "route": {"selected_workflow": workflow}, "workflow": workflow,
                "task_profile": analysis["task_profile"], "task_analysis": analysis["task_analysis"],
                "task_signature": analysis["task_signature"], "execution": {"status": "completed"},
                "generator": {"backend": "old-generator", "generation_parameters": {"seed": 0}},
                "costs": {"pe": {"vlm_calls": 1}, "evaluation": {"vlm_calls": 900}}}
            folder = self.history / "runs/train/train-task" / workflow
            atomic_json(folder / "result.json", payload)
            atomic_json(folder / "judge.json", {"evaluation": {"valid": True, "score": reward * 100,
                "learning_reward": reward, "evaluation_context_id": "harness-old", "metrics": {}}})

    def test_old_history_reused_without_current_schema_or_execution(self):
        backend = CountingVLM()
        before = (self.root / "memory/active.json").read_bytes()
        source = {str(p): p.read_bytes() for p in self.history.rglob("*.json")}
        with patch("harnessedit.runtime.factory.build_runtime", side_effect=AssertionError("no runtime")), \
             patch("harnessedit.experiments.engine.execution.check_services", side_effect=AssertionError("no Generator readiness")), \
             patch.object(TaskProfiler, "profile", side_effect=AssertionError("no reanalysis")):
            result = prepare(settings_path=str(self.settings), source_history=str(self.history), backend=backend)
            self.assertGreater(backend.calls, 0)
            calls = backend.calls
            repeated = prepare(settings_path=str(self.settings), source_history=str(self.history), backend=backend)
            default_reuse = prepare(settings_path=str(self.settings), backend=backend)
        self.assertEqual(repeated["status"], "reused")
        self.assertEqual(default_reuse["snapshot"], result["snapshot"])
        self.assertEqual(backend.calls, calls)
        self.assertEqual(result["generator_calls"], 0)
        self.assertEqual(result["judge_calls"], 0)
        self.assertEqual(before, (self.root / "memory/active.json").read_bytes())
        self.assertEqual(source, {str(p): p.read_bytes() for p in self.history.rglob("*.json")})
        records, audit = import_history(self.root, self.history)
        self.assertEqual(audit["valid_scores"], 2)
        self.assertEqual(records[0]["generation_context"]["source_execution"], "OLD-CODE")

    def test_dry_run_never_calls_vlm_and_excludes_dev(self):
        path = self.history / "runs/train/dev-task/DirectPE/result.json"
        payload = copy.deepcopy(read_json(self.history / "runs/train/train-task/DirectPE/result.json"))
        payload["task"]["task_id"] = "dev-task"
        atomic_json(path, payload)
        backend = CountingVLM()
        result = prepare(settings_path=str(self.settings), source_history=str(self.history), backend=backend, dry_run=True)
        self.assertEqual(result["observations"], 2)
        self.assertEqual(len(result["excluded"]), 1)
        self.assertEqual(backend.calls, 0)

    def test_existing_principles_can_be_packaged_without_any_model_call(self):
        from harnessedit.memory.knowledge import load_snapshot
        first = prepare(settings_path=str(self.settings), source_history=str(self.history), backend=CountingVLM())
        backend = CountingVLM()
        second = prepare(settings_path=str(self.settings), source_history=str(self.history),
                         reuse_knowledge=first["snapshot"], backend=backend)
        self.assertEqual(backend.calls, 0)
        self.assertEqual(load_snapshot(second["snapshot"]).knowledge, load_snapshot(first["snapshot"]).knowledge)
        self.assertEqual(len(load_snapshot(second["snapshot"]).records), 2)

    def test_interrupted_publication_reuses_finished_distillation(self):
        from harnessedit.memory.knowledge import write_snapshot
        backend = CountingVLM()
        with patch("harnessedit.training.distilled.write_snapshot", side_effect=OSError("fixture interruption")):
            with self.assertRaisesRegex(OSError, "interruption"):
                prepare(settings_path=str(self.settings), source_history=str(self.history), backend=backend)
        calls = backend.calls
        with patch("harnessedit.training.distilled.write_snapshot", wraps=write_snapshot):
            resumed = prepare(settings_path=str(self.settings), source_history=str(self.history), backend=backend)
        self.assertEqual(backend.calls, calls)
        self.assertTrue(Path(resumed["snapshot"]).is_file())

    def _distillation_records(self, count=8):
        original, _ = import_history(self.root, self.history)
        records = []
        for index in range(count):
            for source in original:
                item = copy.deepcopy(source)
                item.update(task_id=f"task-{index}", instruction=f"Local recolor sample {index}",
                    input_hashes=[digest(f"input-{index}")],
                    trajectory_id=digest([source["trajectory_id"], index])[:24])
                records.append(item)
        return records

    def _legacy_extraction(self, records=None, count=12):
        records = records if records is not None else self._distillation_records(count)
        source = self.root / "memory/distilled/completed-extract"
        options = {"max_rules": 16, "max_rules_per_call": 2, "chunk_bytes": 1, "max_retries": 0}
        atomic_text(source / "trajectories.jsonl", "".join(json.dumps(row) + "\n" for row in records))
        atomic_json(source / "request.json", {"identity": "previous-implementation", "settings": options})
        entries = []
        for index, batch in enumerate(extraction_batches(records, options)):
            refs = sorted(row["trajectory_id"] for packet in batch for row in packet["observations"])
            draft = {"rule_id": f"legacy-{index:03}", "conditions": batch[0]["instruction"],
                "recommendation": "Recolor the target while retaining unrelated shapes.",
                "execution_guidance": "Bind the edit to its target and retain the original background.",
                "exceptions": "Other tasks were not compared.", "scope": "fixture generator and scoring context",
                "evidence_kind": "single_path_observation", "support_ids": refs, "counterexample_ids": []}
            entries.append({"key": f"old-{index}", "stage": f"extract-{index}", "valid": True,
                "trajectory_ids": refs, "rules": [draft], "worker": index % 6,
                "usage": {"prompt_tokens": 100, "completion_tokens": 10}})
        atomic_text(source / "distillation.jsonl", "".join(json.dumps(row) + "\n" for row in entries))
        return records, source, {**options, "chunk_bytes": 24000}

    def test_completed_legacy_extract_is_reused_and_merge_uses_six_vlms(self):
        records, source, options = self._legacy_extraction()
        before = {p.name: p.read_bytes() for p in source.iterdir()}
        extracted = reuse_extraction(source, records)
        barrier, lock, active = threading.Barrier(6, timeout=5), threading.Lock(), set()
        peak = 0
        case = self
        class Client(CountingVLM):
            def __init__(self, worker):
                super().__init__()
                self.worker, self.first = worker, True
            def think_json_messages(self, messages):
                nonlocal peak
                payload = json.loads(messages[1]["content"])
                case.assertNotIn("evidence", payload)
                with lock:
                    case.assertNotIn(self.worker, active)
                    active.add(self.worker)
                    peak = max(peak, len(active))
                try:
                    if self.first:
                        self.first = False
                        barrier.wait()
                    time.sleep(.002 * (6 - self.worker))
                    return super().think_json_messages(messages)
                finally:
                    with lock:
                        active.remove(self.worker)
        clients = {worker: Client(worker) for worker in range(6)}
        with patch("harnessedit.common.concurrency.load_pool", return_value=None):
            knowledge, metadata = distill(records, clients[0], self.root / "parallel-merge", options,
                extraction=extracted, backends=clients)
        self.assertEqual(peak, 6)
        self.assertEqual(len(knowledge["rules"]), 12)
        self.assertEqual(metadata["worker_groups"], list(range(6)))
        self.assertEqual(metadata["reused_extract_costs"]["input_tokens"], 1200)
        logs = [json.loads(line) for line in (self.root / "parallel-merge/distillation.jsonl").read_text().splitlines()]
        self.assertFalse(any(row["stage"].startswith("extract-") for row in logs))
        self.assertTrue(any(row["stage"].startswith("consolidate-") for row in logs))
        serial, _ = distill(records, CountingVLM(), self.root / "serial-merge", options, extraction=extracted)
        self.assertEqual(knowledge, serial)
        self.assertEqual(before, {p.name: p.read_bytes() for p in source.iterdir()})

    def test_reuse_extract_rejects_incomplete_or_different_training_records(self):
        records, source, _ = self._legacy_extraction(count=3)
        log = source / "distillation.jsonl"
        lines = log.read_text().splitlines()
        atomic_text(log, "\n".join(lines[:-1]) + "\n")
        with self.assertRaisesRegex(ValueError, "incomplete: 4/6 observations"):
            reuse_extraction(source, records)
        changed = copy.deepcopy(records)
        changed[0]["reward"] = .123
        with self.assertRaisesRegex(ValueError, "trajectories differ"):
            reuse_extraction(source, changed)
        atomic_text(log, "\n".join(lines) + "\n")
        entries = [json.loads(line) for line in lines]
        entries[0]["rules"][0]["support_ids"] = [records[-1]["trajectory_id"]]
        if records[-1]["trajectory_id"] in entries[0]["trajectory_ids"]:
            entries[0]["rules"][0]["support_ids"] = [records[0]["trajectory_id"]]
        atomic_text(log, "".join(json.dumps(row) + "\n" for row in entries))
        with self.assertRaisesRegex(ValueError, "references"):
            reuse_extraction(source, records)

    def test_prepare_reuses_old_extract_without_generation_or_extraction_calls(self):
        records, _ = import_history(self.root, self.history)
        _, source, _ = self._legacy_extraction(records)
        before = {p.name: p.read_bytes() for p in source.iterdir()}
        case = self
        class Client(CountingVLM):
            def think_json_messages(self, messages):
                case.assertNotIn("evidence", json.loads(messages[1]["content"]))
                return super().think_json_messages(messages)
        client = Client()
        result = prepare(settings_path=str(self.settings), source_history=str(self.history),
                         reuse_extract=str(source), backend=client)
        self.assertEqual(result["reused_extract_chunks"], 1)
        self.assertEqual(result["generator_calls"], 0)
        self.assertEqual(result["judge_calls"], 0)
        self.assertEqual(client.calls, 1)
        snapshot = Path(result["snapshot"])
        self.assertNotEqual(snapshot.parent, source)
        metadata = read_json(snapshot.with_name("manifest.json"))
        self.assertEqual(metadata["extract_source"]["chunks"], 1)
        self.assertEqual(metadata["reused_extract_costs"]["input_tokens"], 100)
        checkpoint = read_json(snapshot.with_name("extraction.json"))
        self.assertEqual(len(checkpoint["outputs"]), 1)
        repeated = prepare(settings_path=str(self.settings), source_history=str(self.history),
                           reuse_extract=str(source), backend=client)
        self.assertEqual(repeated["status"], "reused")
        self.assertEqual(client.calls, 1)
        self.assertEqual(before, {p.name: p.read_bytes() for p in source.iterdir()})
        class ReuseOnly(CountingVLM):
            def think_json_messages(self, messages):
                raise AssertionError("completed Merge should be reused through the training entry point")
        packed = prepare(settings_path=str(self.settings), source_history=str(self.history),
                         reuse_extract=str(snapshot.parent), backend=ReuseOnly())
        metadata = read_json(Path(packed["snapshot"]).with_name("manifest.json"))
        self.assertEqual(metadata["costs"]["vlm_calls"], 0)
        self.assertEqual(metadata["reused_merge_costs"]["vlm_calls"], 1)

    def test_merge_failure_resumes_finished_groups_without_repeating_extract(self):
        records, source, options = self._legacy_extraction()
        extracted, failing = reuse_extraction(source, records), True
        successful, lock, attempts = threading.Event(), threading.Lock(), Counter()
        case = self
        class Client(CountingVLM):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                case.assertNotIn("evidence", payload)
                key = digest(payload["candidate_rules"])
                with lock:
                    attempts[key] += 1
                if any(r["rule_id"] == "legacy-000" for r in payload["candidate_rules"]) and failing:
                    if not successful.wait(5):
                        raise AssertionError("parallel merges made no progress")
                    raise ValueError("fixture merge interruption")
                response = super().think_json_messages(messages)
                successful.set()
                return response
        folder = self.root / "interrupted-merge"
        with patch("harnessedit.common.concurrency.load_pool", return_value=None):
            clients = {group: Client() for group in range(6)}
            with self.assertRaisesRegex(ValueError, "fixture merge interruption"):
                distill(records, clients[0], folder, options, extraction=extracted, backends=clients)
            self.assertTrue((folder / "extraction.json").is_file())
            self.assertFalse((folder / "knowledge.json").is_file())
            previous, failing = attempts.copy(), False
            clients = {group: Client() for group in (2, 7)}
            knowledge, _ = distill(records, clients[2], folder, options, extraction=extracted, backends=clients)
        self.assertEqual(len(knowledge["rules"]), 12)
        self.assertTrue(any(attempts[key] == count for key, count in previous.items()))

    def test_initial_merge_consolidates_to_capacity_before_publication(self):
        records, source, options = self._legacy_extraction(count=20)
        options = {**options, "max_rules": 4, "max_rules_per_call": 2}
        extracted = reuse_extraction(source, records)
        knowledge, metadata = distill(records, CountingVLM(), self.root / "capacity", options, extraction=extracted)
        self.assertEqual(len(knowledge["rules"]), 4)
        logs = [json.loads(line) for line in (self.root / "capacity/distillation.jsonl").read_text().splitlines()]
        self.assertTrue(any(row["stage"].startswith("consolidate-2") for row in logs))
        self.assertEqual(metadata["costs"]["vlm_calls"], len(logs))

    def test_reused_checkpoint_integrity_is_checked(self):
        records, source, options = self._legacy_extraction(count=1)
        extracted = reuse_extraction(source, records)
        folder = self.root / "checkpoint"
        distill(records, CountingVLM(), folder, options, extraction=extracted)
        checkpoint = read_json(folder / "extraction.json")
        checkpoint["outputs"][0]["rules"][0]["recommendation"] = "altered"
        atomic_json(folder / "extraction.json", checkpoint)
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            reuse_extraction(folder, records)

    def test_previous_merge_responses_are_revalidated_without_repeating_model_calls(self):
        records, source, options = self._legacy_extraction(count=2)
        extraction = reuse_extraction(source, records)
        requests = []
        class Client(CountingVLM):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                requests.append(payload)
                self.calls += 1
                self.last_usage = {"prompt_tokens": 17, "completion_tokens": 9}
                candidates = payload["candidate_rules"]
                return {"rules": [{**candidates[0], "source_rule_ids": [r["rule_id"] for r in candidates]}],
                        "remove_rule_ids": [candidates[-1]["rule_id"]]}
        old = self.root / "old-merge"
        expected, _ = distill(records, Client(), old, options, extraction=extraction)
        entry = json.loads((old / "distillation.jsonl").read_text().splitlines()[0])
        payload = {key: value for key, value in requests[0].items()
                   if key not in {"removal_policy", "allowed_trajectory_ids", "previous_error", "previous_response"}}
        entry["key"] = digest({"identity": read_json(old / "request.json")["identity"],
                               "stage": "merge-0", "payload": payload})
        entry.update(valid=False, error="ValueError: remove_rule_ids must name supplied affected rules")
        for key in ("rules", "remove_rule_ids", "consumed_rule_ids"):
            entry.pop(key, None)
        atomic_text(old / "distillation.jsonl", json.dumps(entry) + "\n")
        before = {p.name: p.read_bytes() for p in old.iterdir()}
        class NoCalls(CountingVLM):
            def think_json_messages(self, messages):
                raise AssertionError("this old response should be valid without any new model call")
        target = self.root / "replayed-merge"
        actual, metadata = distill(records, NoCalls(), target, options,
            extraction=reuse_extraction(old, records), previous_run=reuse_merge_calls(old))
        self.assertEqual(actual, expected)
        self.assertEqual(metadata["costs"]["vlm_calls"], 0)
        self.assertEqual(metadata["reused_merge_costs"], {"vlm_calls": 1, "input_tokens": 17, "output_tokens": 9})
        imported = json.loads((target / "distillation.jsonl").read_text().splitlines()[0])
        self.assertTrue(imported["cached"])
        self.assertTrue(imported["consumed_rule_ids"])
        self.assertEqual(imported["remove_rule_ids"], [])
        self.assertEqual(before, {p.name: p.read_bytes() for p in old.iterdir()})

        entry["response"]["remove_rule_ids"] = ["unknown-rule"]
        atomic_text(old / "distillation.jsonl", json.dumps(entry) + "\n")
        client = Client()
        repaired, metadata = distill(records, client, self.root / "reject-invalid-cache", options,
            extraction=reuse_extraction(old, records), previous_run=reuse_merge_calls(old))
        self.assertEqual(repaired, expected)
        self.assertEqual(client.calls, 1)
        self.assertIn("unknown candidate rules", requests[-1]["previous_error"])
        self.assertEqual(metadata["costs"]["vlm_calls"], 1)
        self.assertEqual(metadata["reused_merge_costs"]["vlm_calls"], 0)

    def test_six_vlms_extract_and_reduce_in_parallel_with_ordered_results(self):
        records, usage, active = self._distillation_records(), [], set()
        lock, barrier = threading.Lock(), threading.Barrier(6, timeout=5)
        peak = 0
        case = self

        class Client(CountingVLM):
            def __init__(self, group):
                super().__init__()
                self.group, self.first = group, True

            def think_json_messages(self, messages):
                nonlocal peak
                with lock:
                    case.assertNotIn(self.group, active)
                    active.add(self.group)
                    peak = max(peak, len(active))
                try:
                    payload = json.loads(messages[1]["content"])
                    if "evidence" in payload and self.first:
                        self.first = False
                        barrier.wait()
                    time.sleep(.002 * (6 - self.group))
                    response = super().think_json_messages(messages)
                    self.last_usage = {"prompt_tokens": 100 + self.group, "completion_tokens": 10 + self.group}
                    with lock:
                        usage.append(dict(self.last_usage))
                    return response
                finally:
                    with lock:
                        active.remove(self.group)

        clients = {group: Client(group) for group in range(6)}
        settings = {"max_rules": 2, "chunk_bytes": 1, "max_retries": 0}
        folder = self.root / "parallel"
        with patch("harnessedit.common.concurrency.load_pool", return_value=None):
            knowledge, metadata = distill(records, clients[0], folder, settings, backends=clients)
        self.assertEqual(peak, 6)
        self.assertEqual(metadata["worker_groups"], list(range(6)))
        entries = [json.loads(line) for line in (folder / "distillation.jsonl").read_text().splitlines()]
        self.assertEqual(sum(e["stage"].startswith("extract-") for e in entries), 8)
        self.assertLess(len(entries), 13)  # Exact duplicate drafts need no repeated reduction.
        self.assertTrue(all(entry["valid"] for entry in entries))
        self.assertEqual(metadata["costs"], {"vlm_calls": len(usage),
            "input_tokens": sum(item["prompt_tokens"] for item in usage),
            "output_tokens": sum(item["completion_tokens"] for item in usage)})
        sequential, _ = distill(records, CountingVLM(), self.root / "serial", settings)
        self.assertEqual(knowledge, sequential)

    def test_parallel_resume_reuses_successful_chunks_with_fewer_vlms(self):
        records = self._distillation_records()
        attempts, lock, successful = Counter(), threading.Lock(), threading.Event()
        failing = True

        class Client(CountingVLM):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                if "evidence" in payload:
                    instruction = payload["evidence"][0]["instruction"]
                    with lock:
                        attempts[instruction] += 1
                    if instruction.endswith("sample 0") and failing:
                        if not successful.wait(5):
                            raise AssertionError("other VLMs did not make progress")
                        raise ValueError("fixture interrupted extraction")
                result = super().think_json_messages(messages)
                successful.set()
                return result

        settings = {"max_rules": 2, "chunk_bytes": 1, "max_retries": 0}
        folder = self.root / "resumable"
        clients = {group: Client() for group in range(6)}
        with patch("harnessedit.common.concurrency.load_pool", return_value=None):
            with self.assertRaisesRegex(ValueError, "interrupted extraction"):
                distill(records, clients[0], folder, settings, backends=clients)
            self.assertFalse((folder / "knowledge.json").exists())
            entries = [json.loads(line) for line in (folder / "distillation.jsonl").read_text().splitlines()]
            indexed = {r["trajectory_id"]: r["instruction"] for r in records}
            cached = {indexed[ref] for e in entries if e["valid"] and e["stage"].startswith("extract-")
                      for rule in e["rules"] for ref in rule["support_ids"]}
            self.assertTrue(cached)
            before, failing = attempts.copy(), False
            remaining = {2: Client(), 7: Client()}
            knowledge, metadata = distill(records, remaining[2], folder, settings, backends=remaining)
        for instruction in cached:
            self.assertEqual(attempts[instruction], before[instruction])
        self.assertEqual(attempts["Local recolor sample 0"], 2)
        entries = [json.loads(line) for line in (folder / "distillation.jsonl").read_text().splitlines()]
        self.assertEqual(metadata["costs"]["vlm_calls"], len(entries))
        idle = CountingVLM()
        reused, _ = distill(records, idle, folder, settings, backends={0: idle})
        self.assertEqual(reused, knowledge)
        self.assertEqual(idle.calls, 0)

    def test_partial_extract_can_resume_across_implementation_change_without_recollecting(self):
        records = self._distillation_records(count=3)
        options = {"max_rules_per_family": 4, "chunk_bytes": 1, "max_retries": 0}
        source = self.root / "old-partial-extract"
        atomic_text(source / "trajectories.jsonl", "".join(json.dumps(row) + "\n" for row in records))
        batches = extraction_batches(records, options)
        first_instruction = batches[0][0]["instruction"]
        failed_instruction = batches[1][0]["instruction"]
        class Interrupted(CountingVLM):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                if "evidence" in payload and payload["evidence"][0]["instruction"] == failed_instruction:
                    raise ValueError("fixture invalid reference interruption")
                return super().think_json_messages(messages)
        with self.assertRaisesRegex(ValueError, "fixture invalid reference interruption"):
            distill(records, Interrupted(), source, options)
        before = {p.name: p.read_bytes() for p in source.iterdir()}
        previous = reuse_distillation_calls(source, records)
        case = self
        class Resumed(CountingVLM):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                if "evidence" in payload:
                    case.assertNotEqual(payload["evidence"][0]["instruction"], first_instruction)
                return super().think_json_messages(messages)
        target = self.root / "fixed-partial-extract"
        with patch("harnessedit.memory.distillation.implementation", return_value="fixed-implementation"):
            knowledge, metadata = distill(records, Resumed(), target, options, previous_run=previous)
        self.assertTrue(knowledge["rules"])
        logs = [json.loads(line) for line in (target / "distillation.jsonl").read_text().splitlines()]
        cached = [row for row in logs if row.get("cached")]
        self.assertEqual([row["stage"] for row in cached], ["extract-0"])
        self.assertTrue(all(row["valid"] for row in logs))
        self.assertEqual(metadata["costs"]["vlm_calls"], len(logs) - 1)
        self.assertEqual(metadata["reused_extract_costs"]["vlm_calls"], 1)
        self.assertEqual(metadata["reused_merge_costs"]["vlm_calls"], 0)
        self.assertEqual(before, {p.name: p.read_bytes() for p in source.iterdir()})
        changed = copy.deepcopy(records)
        changed[0]["reward"] = 0
        with self.assertRaisesRegex(ValueError, "trajectories differ"):
            reuse_distillation_calls(source, changed)

    def test_prepare_resume_distill_reuses_extraction_after_interrupted_merge(self):
        class Interrupted(CountingVLM):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                if "candidate_rules" in payload:
                    raise ValueError("fixture merge interrupted")
                return super().think_json_messages(messages)
        with self.assertRaisesRegex(ValueError, "fixture merge interrupted"):
            prepare(settings_path=str(self.settings), source_history=str(self.history), backend=Interrupted())
        source = next(self.root.glob("memory/*/distilled/*/request.json")).parent
        before = {p.name: p.read_bytes() for p in source.iterdir()}
        class MergeOnly(CountingVLM):
            def think_json_messages(self, messages):
                if "evidence" in json.loads(messages[1]["content"]):
                    raise AssertionError("completed extraction must be revalidated without new calls")
                return super().think_json_messages(messages)
        backend = MergeOnly()
        result = prepare(settings_path=str(self.settings), source_history=str(self.history),
                         backend=backend, resume_distill=str(source))
        self.assertEqual(result["generator_calls"], 0)
        self.assertEqual(result["judge_calls"], 0)
        self.assertEqual(backend.calls, 1)
        self.assertNotEqual(Path(result["snapshot"]).parent, source)
        self.assertEqual(before, {p.name: p.read_bytes() for p in source.iterdir()})

    def test_prepare_auto_builds_one_client_per_vlm_and_keeps_cached_reuse(self):
        clients = {group: CountingVLM() for group in range(6)}
        for group, client in clients.items():
            client.spec = SimpleNamespace(base_url=f"http://127.0.0.1:{8011 + group * 10}/v1")
        with patch("harnessedit.training.distilled.resolve_vlm_groups", return_value=list(clients)) as resolve, \
             patch("harnessedit.training.distilled.distillation_backend", side_effect=lambda base, group, options: clients[group]) as factory, \
             patch("harnessedit.common.concurrency.load_pool", return_value=None), \
             patch("harnessedit.experiments.engine.execution.check_services", side_effect=AssertionError("no Generator check")):
            result = prepare(settings_path=str(self.settings), source_history=str(self.history))
            reused = prepare(settings_path=str(self.settings))
        self.assertEqual(resolve.call_args.args, ("auto",))
        self.assertTrue(resolve.call_args.kwargs["model"])
        self.assertEqual([c.args[1] for c in factory.call_args_list], list(clients))
        self.assertEqual(result["snapshot"], reused["snapshot"])
        self.assertEqual(reused["status"], "reused")
        self.assertEqual(result["generator_calls"], 0)

    def test_prepare_discovers_four_vlms_and_dispatches_independent_http_clients(self):
        records = self._distillation_records()
        _, audit = import_history(self.root, self.history)
        settings = read_json(self.settings)
        settings["distillation"].update(chunk_bytes=1, max_rules=2, max_retries=0)
        atomic_json(self.settings, settings)
        from harnessedit.config import load_project_config
        model = load_project_config(ROOT / "configs").default["signature_llm"]["model"]
        urls = [f"http://127.0.0.1:{8011 + group * 10}/v1" for group in range(4)]
        barrier, lock = threading.Barrier(4, timeout=5), threading.Lock()
        active, visited = set(), set()
        peak = 0
        class Health:
            status = 200
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self): return json.dumps({"model": model}).encode()
        class Opener:
            def open(self, url, **kwargs):
                if url.removesuffix("/health") + "/v1" not in urls:
                    raise OSError("not running")
                return Health()
        def transport(request, **kwargs):
            nonlocal peak
            url = request.full_url.removesuffix("/chat/completions")
            with lock:
                first = url not in visited
                visited.add(url)
                active.add(url)
                peak = max(peak, len(active))
            try:
                if first:
                    barrier.wait()
                client = CountingVLM()
                response = client.think_json_messages(json.loads(request.data)["messages"])
                return json.dumps({"choices": [{"message": {"content": json.dumps(response)}}],
                                   "usage": client.last_usage}).encode(), {}
            finally:
                with lock:
                    active.remove(url)
        with patch.dict(os.environ, {"EDITROUTER_SERVICE_MANIFEST": str(self.root / "missing-pool.json")}, clear=True), \
             patch("harnessedit.serving.pool.build_opener", return_value=Opener()), \
             patch("harnessedit.training.distilled.import_history", return_value=(records, audit)), \
             patch("harnessedit.backends.chat.urlopen_with_retry", side_effect=transport) as http:
            result = prepare(settings_path=str(self.settings), source_history=str(self.history))
            calls = http.call_count
            reused = prepare(settings_path=str(self.settings), service_groups="0,2,3")
            self.assertEqual(http.call_count, calls)
        self.assertEqual(visited, set(urls))
        self.assertEqual(peak, 4)
        self.assertEqual(result["snapshot"], reused["snapshot"])
        self.assertEqual(reused["status"], "reused")

    def test_input_analysis_is_shared_and_cold_uses_the_prior_anchor(self):
        runtime = build_runtime(self.root / "runtime")
        runtime.router.policy = "vlm_experience"
        backend = CountingVLM()
        runtime.profiler = TaskProfiler(backend, max_retries=0)
        runtime.router.proposals.backend = backend
        sample = request("anchored-choice")
        prepared = prepare_analysis(runtime, sample, self.root / "analysis", "method")
        runtime.router.routing["utility"]["objective"] = "quality"
        repeated = prepare_analysis(runtime, sample, self.root / "analysis", "method")
        self.assertEqual(backend.calls, 1)
        self.assertEqual(prepared[0].signature_result, repeated[0].signature_result)
        outcome = runtime.run(sample, output_dir=str(self.root / "runs"), prepared=repeated,
                              evaluate_outcome=False)
        self.assertEqual(outcome.route_decision.selected_workflow, outcome.route_decision.primary_workflow)
        self.assertEqual(outcome.workflow_result.status, "completed")
        self.assertEqual(backend.calls, 1)

    def test_unknown_rule_reference_is_rejected(self):
        records, _ = import_history(self.root, self.history)
        rule = {"rule_id": "bad", "conditions": "local edit", "recommendation": "use Reason",
            "scope": "fixture", "evidence_kind": "single_path_observation", "support_ids": ["invented"],
            "counterexample_ids": []}
        with self.assertRaisesRegex(ValueError, "references"):
            validate_rules([rule], records)

    def test_memory_reranks_after_shared_analysis_and_records_actual_references(self):
        for path in (self.history / "runs/train").glob("*/*/result.json"):
            payload = read_json(path)
            payload["task_analysis"]["reasoning_requirements"] = [{"kind": "causal_effect"}]
            atomic_json(path, payload)
        prepared = prepare(settings_path=str(self.settings), source_history=str(self.history), backend=CountingVLM())
        runtime = build_runtime(self.root / "examples/cases")
        runtime.router.policy = "vlm_experience"
        runtime.router.routing.setdefault("experience", {})["snapshot"] = prepared["snapshot"]
        backend = CountingVLM()
        backend.proposal_workflow = "ReasonedPE"
        original = backend.think_json_messages
        def inference(messages):
            raw = original(messages)
            if "one-shot task analyzer" in messages[0]["content"]:
                raw["task_analysis"]["reasoning_requirements"] = [{"goal_id": "g1", "kind": "causal_effect",
                    "required_conclusion": "infer the resulting target state", "evidence": "controlled inference fixture",
                    "allowed_changes": ["requested consequences"]}]
            return raw
        backend.think_json_messages = inference
        runtime.profiler = TaskProfiler(backend, max_retries=0)
        runtime.router.proposals.backend = backend
        sample = request("case-choice")
        profiled = prepare_analysis(runtime, sample, self.root / "analysis", "method")
        self.assertEqual(backend.calls, 1)
        outcome = runtime.run(sample, output_dir=str(self.root / "output"), prepared=profiled,
                              evaluate_outcome=False)
        self.assertEqual(backend.calls, 2)
        self.assertTrue(outcome.payload["route"]["matched_case_ids"])
        self.assertEqual(outcome.payload["route"]["selected_workflow"], "ReasonedPE")
        self.assertEqual(outcome.payload["costs"]["routing"]["vlm_calls"], 2)
        runtime.router.routing["experience"].update(use_cases=False, use_principles=False)
        self.assertEqual(runtime.router.proposals.context(sample)["prefix"], "")

    def test_dev_compares_anchor_empty_rerank_and_memory_without_modifying_k0(self):
        from harnessedit.training.distilled import validate_dev
        from harnessedit.testing import FakeGeneratorBackend
        from tests.test_training import ScoreBackend
        prepared = prepare(settings_path=str(self.settings), source_history=str(self.history), backend=CountingVLM())
        settings = read_json(self.settings)
        settings.update(seed=0, judge={}, dev={"objective": "full"})
        atomic_json(self.settings, settings)
        snapshot = Path(prepared["snapshot"])
        original = snapshot.read_bytes()
        with patch("harnessedit.experiments.engine.execution.check_services"), \
             patch("harnessedit.runtime.factory.build_signature_llm_backend", side_effect=lambda *args: CountingVLM()), \
             patch("harnessedit.runtime.factory.build_mllm_backend", side_effect=lambda *args: FakeVLMBackend()), \
             patch("harnessedit.runtime.factory.build_generator_backend", side_effect=lambda *args: FakeGeneratorBackend()), \
             patch("harnessedit.experiments.engine.execution.judge_backend", side_effect=lambda *args: ScoreBackend()):
            result = validate_dev(settings_path=str(self.settings), service_groups="0")
        self.assertEqual(result["records"], 2)
        self.assertEqual(snapshot.read_bytes(), original)
        policies = result["report"]["policies"]
        self.assertEqual(set(policies), {"cold-frozen", "warm-frozen"})
        self.assertTrue(all(p["valid_tasks"] == 1 for p in policies.values()))
        self.assertTrue((Path(result["validation"]) / "report/figures/dev/routing.png").is_file())

    def test_dev_can_compare_case_principle_and_joint_memory(self):
        from harnessedit.training.distilled import validate_dev
        from harnessedit.testing import FakeGeneratorBackend
        from tests.test_training import ScoreBackend
        prepare(settings_path=str(self.settings), source_history=str(self.history), backend=CountingVLM())
        settings = read_json(self.settings)
        settings.update(seed=0, judge={}, dev={"objective": "full", "memory_variants": ["cases", "principles", "both"]})
        atomic_json(self.settings, settings)
        with patch("harnessedit.experiments.engine.execution.check_services"), \
             patch("harnessedit.runtime.factory.build_signature_llm_backend", side_effect=lambda *args: CountingVLM()), \
             patch("harnessedit.runtime.factory.build_mllm_backend", side_effect=lambda *args: FakeVLMBackend()), \
             patch("harnessedit.runtime.factory.build_generator_backend", side_effect=lambda *args: FakeGeneratorBackend()), \
             patch("harnessedit.experiments.engine.execution.judge_backend", side_effect=lambda *args: ScoreBackend()):
            result = validate_dev(settings_path=str(self.settings), service_groups="0")
        self.assertEqual(result["records"], 4)
        self.assertEqual(set(result["report"]["paired_by_method"]), {"warm-cases", "warm-principles", "warm-frozen"})

    def test_native_runner_uses_frozen_batch_experience_and_resumes(self):
        self._native_online_run(probe_limit=0)

    def test_online_probe_is_comparable_excluded_from_main_cost_and_resumable(self):
        self._native_online_run(probe_limit=1)

    def test_online_commit_interruption_reuses_saved_probe_and_distillation(self):
        self._native_online_run(probe_limit=1, interrupt=True)

    def _native_online_run(self, probe_limit, interrupt=False):
        from harnessedit.config import load_mapping
        from harnessedit.experiments.engine.runner import run_experiment
        from harnessedit.benchmarks.risebench.prompts import NAMES
        from harnessedit.testing import FakeGeneratorBackend
        from tests.test_risebench import StubJudge
        for path in (self.history / "runs/train").glob("*/*/result.json"):
            payload = read_json(path)
            payload["task_analysis"]["reasoning_requirements"] = [{"kind": "state_prediction"}]
            atomic_json(path, payload)
        prepared = prepare(settings_path=str(self.settings), source_history=str(self.history), backend=CountingVLM())
        source = Path(prepared["snapshot"])
        benchmark = self.root / "benchmarks/RISEBench"
        (benchmark / "data").mkdir(parents=True)
        rows = []
        for index in range(4):
            (benchmark / f"data/{index}.png").write_bytes(image_bytes() + f"native-{index}".encode())
            rows.append({"index": str(index), "category": "temporal_reasoning", "subtask": "Life Progression",
                "image": f"{index}.png", "instruction": f"Draw the square {index} ten years later.", "reference": "private fixture"})
        atomic_json(benchmark / "datav2_total_w_subtask.json", rows)
        (benchmark / "utils.py").write_text("\n".join(f"{name} = 'Evaluate {{instruct}} {{reference}}'" for name in NAMES))
        settings = copy.deepcopy(load_mapping(ROOT / "configs/benchmarks/risebench.yaml"))
        settings["test_subset"] = {"fraction": 1.0, "seed": 0}
        settings["experiment"].update(feedback_batch_size=2, service_groups=[0], seeds=[0], online_probe_trials_per_batch=probe_limit)
        seen, generated = [], []
        class Generator(FakeGeneratorBackend):
            def generate(self, *args, **kwargs):
                generated.append(1)
                return super().generate(*args, **kwargs)
        class Analyzer(CountingVLM):
            proposal_workflow = "ConstrainedPE"

            def think_json_messages(self, messages):
                value = super().think_json_messages(messages)
                if "Explain how applicable experience helps" in messages[0]["content"]:
                    text = next(c["text"] for c in messages[1]["content"] if c.get("type") == "text")
                    seen.append(json.loads(text)["knowledge_id"])
                return value
        with tempfile.TemporaryDirectory(dir=ROOT / "data", prefix="test-distilled-") as output:
            experiment = Path(output) / "warm-online-quality"
            options = dict(mode="warm-online-quality", benchmark="risebench", benchmarks_override=str(benchmark.parent),
                experiment_root=experiment, experience_snapshot=str(source))
            with patch("harnessedit.experiments.engine.runner.load_mapping", return_value=settings), \
                 patch("harnessedit.experiments.engine.execution.check_services"), \
                 patch("harnessedit.runtime.factory.build_signature_llm_backend", side_effect=lambda *args: Analyzer()), \
                 patch("harnessedit.runtime.factory.build_mllm_backend", side_effect=lambda *args: FakeVLMBackend()), \
                 patch("harnessedit.runtime.factory.build_generator_backend", side_effect=lambda *args: Generator()), \
                 patch("harnessedit.experiments.engine.execution.judge_backend", side_effect=lambda *args: StubJudge()), \
                 patch("harnessedit.experiments.engine.learning.distillation_backend", return_value=CountingVLM()):
                if interrupt:
                    def interrupted_commit(*args, **kwargs):
                        commit_batch(*args, **kwargs)
                        raise RuntimeError("interrupted before cursor publication")
                    with patch("harnessedit.experiments.engine.learning.commit_batch", side_effect=interrupted_commit):
                        with self.assertRaisesRegex(RuntimeError, "cursor publication"):
                            run_experiment(**options)
                    saved = {p: p.read_bytes() for p in (experiment / "probes").rglob("final_image.png")}
                    self.assertEqual(len(saved), 1)
                result = run_experiment(**options)
                if interrupt:
                    self.assertEqual(saved, {p: p.read_bytes() for p in saved})
                self.assertEqual(result["valid_samples"], 4)
                self.assertEqual(len(seen), 4)
                from harnessedit.artifacts import expand_run_artifact
                paths = [*(experiment / "runs/seed-0").glob("*/result.json"),
                         *(experiment / "probes").rglob("result.json")]
                planned_calls = sum(expand_run_artifact(read_json(path), path)["route"]["selected_estimate"].get("generation_calls", 1)
                                    for path in paths)
                self.assertEqual(len(generated), planned_calls)
                self.assertEqual(len(set(seen[:2])), 1)
                self.assertEqual(seen[-2], seen[-1])
                self.assertNotEqual(seen[0], seen[-1])
                count = len(seen)
                run_experiment(**options)
                self.assertEqual(len(seen), count)
                self.assertEqual(len(generated), planned_calls)
            state = read_json(experiment / "memory/seed-0/online_state.json")
            self.assertEqual((state["next_index"], len(state["batches"])), (4, 2))
            observed = [json.loads(line) for line in (experiment / "memory/seed-0" / state["batches"][0] / "trajectories.jsonl").read_text().splitlines()]
            from harnessedit.benchmarks.risebench.scoring import PROTOCOL_ID
            self.assertTrue(all(r["protocol_id"] == PROTOCOL_ID and r["reward"] == 1 for r in observed))
            self.assertEqual(len(observed), 2 + probe_limit)
            batch = read_json(experiment / "memory/seed-0" / state["batches"][0] / "batch.json")
            final = read_json(experiment / "memory/seed-0" / state["batches"][-1] / "batch.json")
            self.assertEqual(len(batch["probes"]), probe_limit)
            self.assertFalse(batch["learning_cost_included"])
            self.assertGreater(batch["learning_seconds"], 0)
            self.assertEqual(final["probes"], [])
            self.assertEqual(final["costs"], {})
            self.assertTrue(final["final_batch"])
            primary = [read_json(p) for p in (experiment / "runs/seed-0").glob("*/sample.json")]
            self.assertEqual(len(primary), 4)
            self.assertTrue(all(r["cost_scope"] == "primary_method_only_learning_excluded" for r in primary))
            self.assertTrue(all(read_json(experiment / r["result_path"])["cost_scope"] == r["cost_scope"] for r in primary))
            self.assertTrue(all(r.get("adaptation_cost_share", 0) == 0 for r in primary))
            if probe_limit:
                from harnessedit.memory.trajectory_store import comparable_pairs
                self.assertEqual(len(comparable_pairs(observed)), 1)
                probe = read_json((experiment / batch["probes"][0]).with_name("sample.json"))
                self.assertEqual(probe["status"], "completed")
                self.assertGreater(batch["learning_seconds"], probe["method_seconds"])

    def test_batch_update_resume_and_cost_excludes_judge(self):
        prepared = prepare(settings_path=str(self.settings), source_history=str(self.history), backend=CountingVLM())
        source = Path(prepared["snapshot"])
        memory = self.root / "online-memory"
        experiment = self.root / "experiment"
        atomic_json(memory / "knowledge.json", load_knowledge(source))
        atomic_text(memory / "trajectories.jsonl", source.with_name("trajectories.jsonl").read_text())
        rows = []
        for index in range(2):
            path = experiment / f"runs/seed-0/native-{index}/result.json"
            payload = copy.deepcopy(read_json(self.history / "runs/train/train-task/ReasonedPE/result.json"))
            payload["task"]["task_id"] = f"native-{index}"
            atomic_json(path, payload)
            atomic_json(path.with_name("judge.json"), {"evaluation": {"valid": True, "score": 75,
                "learning_reward": .75, "evaluation_context_id": "native-benchmark", "metrics": {}}})
            rows.append({"sample_id": f"native-{index}", "seed": 0, "status": "completed", "judge_valid": True,
                "result_path": path.relative_to(experiment).as_posix(), "method_cost": .2, "method_calls": 2})
        from harnessedit.config import load_project_config
        backend, base = CountingVLM(), load_project_config(ROOT / "configs")
        with patch("harnessedit.experiments.engine.learning.distillation_backend", return_value=backend):
            checkpoint = commit_batch(rows, experiment=experiment, memory=memory, base=base,
                group=0, objective="quality", weights={"vlm_calls": .1})
            count, costs = backend.calls, [r["method_cost"] for r in rows]
            repeated = commit_batch(rows, experiment=experiment, memory=memory, base=base,
                group=0, objective="quality", weights={"vlm_calls": .1})
        self.assertEqual(checkpoint, repeated)
        self.assertEqual(backend.calls, count)
        self.assertEqual(costs, [r["method_cost"] for r in rows])
        self.assertAlmostEqual(sum(r["learning_calls_share"] for r in rows), count)
        self.assertGreater(sum(r["learning_seconds_share"] for r in rows), 0)
        self.assertEqual(load_knowledge(memory / "knowledge.json")["identity"], load_knowledge(source)["identity"])
        events = []
        def commit(wave):
            events.append([r["sample_id"] for r in wave])
            return {"snapshot": checkpoint["snapshot"]}
        state = memory / "cursor-fixture.json"
        run_batches(items=rows, groups=[0], policy={"mode": "batched", "batch_size": 2}, state_path=state,
            process=lambda item, group, index: item, save=lambda row: None, commit=commit,
            resolved=lambda row: True, verify_prefix=lambda items: None, verify_wave=lambda items: None)
        self.assertEqual(read_json(state), {"snapshot": checkpoint["snapshot"], "next_index": 2})
        self.assertEqual(len(events), 1)


if __name__ == "__main__":
    unittest.main()
