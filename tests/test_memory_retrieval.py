"""Behavioral checks for local retrieval, provenance and dual-memory publication."""
import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from harnessedit.common.paths import atomic_json, atomic_text, digest, read_json
from harnessedit.memory.distillation import distill, evidence_packet
from harnessedit.memory.knowledge import (
    MemorySnapshot,
    load_snapshot,
    render_context,
    validate_rules,
    write_snapshot,
)
from harnessedit.memory.retrieval import retrieve
from harnessedit.memory.trajectory_store import comparable_pairs, group_cases, observation
from harnessedit.testing import FakeVLMBackend

PROFILE = {"task_family": "object_edit", "operation_group": "replace_modify", "input_mode": "single_image"}
QUERY = {"profile": PROFILE, "analysis": {"preserve_mentions": ["background"]}}


def record(key, instruction, workflow="DirectPE", reward=.7):
    return {"trajectory_id": key, "task_id": key, "instruction": instruction,
        "input_hashes": [digest(instruction)], "analysis": {"preserve_mentions": ["background"]},
        "profile": dict(PROFILE), "signature": {}, "selected_workflow": workflow, "executed_workflow": workflow,
        "status": "completed", "valid": True, "score": reward * 100, "reward": reward,
        "evaluation_context_id": "harness", "protocol_id": "strict",
        "generation_context": {"seed": 0, "generator": "fixed", "source_execution": "method"},
        "costs": {"pe": {"vlm_calls": 2}, "evaluation": {"vlm_calls": 100}},
        "execution": {}, "judge_evidence": {}, "prompt": "Change the target, preserve background.",
        "input_strategy": {"prompt_excerpt": "Use the supplied reference only for target appearance."},
        "deliverables": {"reason": {"conclusion": "Preserve the current background"}}}


def rule(key, refs, condition="car replacement"):
    return {"rule_id": key, "conditions": condition, "recommendation": "Use a task-bound reference.",
        "execution_guidance": "Keep original background and bind reference to target.",
        "exceptions": "", "scope": "fixed editor", "support_ids": refs, "counterexample_ids": [],
        "evidence_kind": "single_path_observation"}


class DualMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.records = [record("a", "replace the car"), record("b", "replace the car", "EvidencePE", .8),
                        record("c", "recolor the shirt")]
        self.knowledge = {"memory_kind": "distilled_experience", "identity": "k0",
                          "rules": [rule("p", ["a", "b"])]}
        self.snapshot = MemorySnapshot("s0", self.records, self.knowledge)

    def publish(self):
        atomic_text(self.root / "trajectories.jsonl", "".join(json.dumps(row) + "\n" for row in self.records))
        atomic_json(self.root / "knowledge.json", self.knowledge)
        path = self.root / "snapshot.json"
        write_snapshot(path, trajectories=self.root / "trajectories.jsonl", knowledge=self.root / "knowledge.json")
        return path

    def test_groups_compare_workflows_on_the_same_case(self):
        cases = group_cases(self.records)
        self.assertEqual(len(cases), 2)
        car = next(row for row in cases if row["instruction"] == "replace the car")
        self.assertEqual({r["selected_workflow"] for r in car["observations"]}, {"DirectPE", "EvidencePE"})
        changed = copy.deepcopy(self.records[0])
        changed["input_hashes"].append("reference")
        self.assertEqual(len(group_cases([self.records[0], changed])), 2)

    def test_retrieval_is_deterministic_and_does_not_rank_by_outcome(self):
        result = retrieve(self.snapshot, "replace car", {}, **QUERY)
        self.assertEqual(result["cases"][0]["instruction"], "replace the car")
        altered = copy.deepcopy(self.records)
        for row in altered:
            row["reward"], row["score"], row["costs"] = 1 - row["reward"], 1, {}
        changed = retrieve(MemorySnapshot("s1", altered, self.knowledge), "replace car", {}, **QUERY)
        self.assertEqual([c["case_id"] for c in result["cases"]], [c["case_id"] for c in changed["cases"]])
        self.assertEqual(retrieve(self.snapshot, "replace car", {}), {"cases": [], "rules": []})
        self.assertEqual(retrieve(self.snapshot, "car", {"use_cases": False}, **QUERY)["cases"], [])
        self.assertEqual(retrieve(self.snapshot, "car", {"use_principles": False}, **QUERY)["rules"], [])

    def test_context_budget_keeps_concrete_methods_without_call_prices(self):
        settings = {"max_prefix_bytes": 12000}
        quality = render_context(self.snapshot, "car", settings, **QUERY)
        self.assertTrue(quality["case_ids"])
        self.assertTrue(quality["rule_ids"])
        self.assertNotIn("method_cost", quality["prefix"])
        self.assertIn("reference", quality["prefix"])
        self.assertNotIn("observed_total_cost", quality["prefix"])
        tiny = render_context(self.snapshot, "car", {"max_prefix_bytes": 20}, **QUERY)
        self.assertEqual(tiny["prefix"], "")
        self.assertEqual(tiny["case_ids"], [])
        self.assertGreater(tiny["omitted_items"], 0)

    def test_cases_change_snapshot_even_if_principles_do_not_change(self):
        parent = self.publish()
        folder = self.root / "updates/batch"
        extra = record("d", "replace another car")
        atomic_text(folder / "trajectories.jsonl", json.dumps(extra) + "\n")
        child = folder / "snapshot.json"
        write_snapshot(child, trajectories=folder / "trajectories.jsonl", parent=parent, root=self.root)
        before, after = load_snapshot(parent), load_snapshot(child, self.root)
        self.assertNotEqual(before.identity, after.identity)
        self.assertEqual(before.knowledge, after.knowledge)
        self.assertEqual(len(after.records), len(before.records) + 1)
        altered = read_json(folder / "snapshot.json")
        altered["trajectory_delta"]["path"] = "../../knowledge.json"
        atomic_json(child, altered)
        with self.assertRaisesRegex(ValueError, "identity"):
            load_snapshot(child, self.root)

    def test_case_card_keeps_workflow_coverage_across_execution_contexts(self):
        rows = []
        for index in range(9):
            item = copy.deepcopy(self.records[0])
            item["trajectory_id"] = "a" if index == 0 else f"direct-{index}"
            item["evaluation_context_id"] = f"protocol-{index}"
            rows.append(item)
        rows.append(self.records[1])
        context = render_context(MemorySnapshot("many-contexts", rows, self.knowledge), "car", {}, **QUERY)
        shown = json.loads(context["prefix"])["cases"][0]["observations"]
        self.assertEqual({row["selected_workflow"] for row in shown}, {"DirectPE", "EvidencePE"})

    def test_case_card_distinguishes_hybrid_recipes_and_shows_measured_comparison(self):
        left = record("hybrid-a", "arrange the car", "HybridPE", .6)
        right = record("hybrid-b", "arrange the car", "HybridPE", .8)
        left.update(recipe_id="ground-reason", planned_primitives=["GroundTarget", "Reason"])
        right.update(recipe_id="reason-structure", planned_primitives=["Reason", "ConstructStructure"])
        memory = MemorySnapshot("recipes", [left, right], {"rules": []})
        context = render_context(memory, "arrange the car", {}, **QUERY)
        case = json.loads(context["prefix"])["cases"][0]
        self.assertEqual({r["recipe_id"] for r in case["observations"]}, {"ground-reason", "reason-structure"})
        self.assertEqual(len(case["comparisons"]), 1)
        self.assertAlmostEqual(case["comparisons"][0]["reward_delta"], .2)

    def test_observed_methods_are_available_to_distillation_without_reanalysis(self):
        packets = evidence_packet(self.records)
        item = next(p for p in packets if p["instruction"] == "replace the car")
        self.assertEqual(len(item["comparisons"]), 1)
        self.assertIn("input_strategy", item["observations"][0])
        self.assertIn("reason", item["observations"][0]["deliverables"])
        payload = {"task": {"task_id": "case", "text_instruction": "replace car",
            "images": [{"sha256": "image"}]}, "route": {"selected_workflow": "EvidencePE"},
            "execution": {"status": "completed"},
            "generator": {"prompt": "Reference only changes the target.",
                "images": [{"image_id": "ref", "role": "appearance_reference"}]},
            "workflow_outputs": {"reason": {"answer": "target"}, "structure": {"guide_path": "guide.png"}}}
        imported = observation(payload, {"valid": False}, source="result.json", source_identity={})
        self.assertIn("Reference only", imported["input_strategy"]["prompt_excerpt"])
        self.assertEqual(imported["deliverables"]["structure"]["guide_path"], "guide.png")

    def test_incremental_distillation_preserves_unrelated_rules_and_counterexamples(self):
        old = rule("unrelated", ["c"], "shirt recolor")
        old["counterexample_ids"] = ["a"]
        parent = {"memory_kind": "distilled_experience", "identity": "parent", "rules": [old]}
        Client = FakeVLMBackend
        child, _ = distill(self.records, Client(), self.root / "distill",
                          {"max_rules": 64, "max_rules_per_call": 8}, parent=parent, observed=[self.records[1]])
        retained = next(r for r in child["rules"] if r["rule_id"] == "unrelated")
        self.assertEqual(retained["counterexample_ids"], ["a"])







    def test_pairing_uses_counterexamples_and_excludes_uncontrolled_comparisons(self):
        paired = {**rule("paired", ["b"]), "counterexample_ids": ["a"], "evidence_kind": "paired_comparison"}
        self.assertEqual(validate_rules([paired], self.records)[0]["comparison_count"], 1)
        for field, value in (("selected_workflow", "DirectPE"), ("input_hashes", ["other"]),
                             ("instruction", "another edit"), ("evaluation_context_id", "other-judge"),
                             ("generation_context", {"seed": None}),
                             ("generation_context", {**self.records[0]["generation_context"], "seed": 1}),
                             ("valid", False)):
            with self.subTest(field=field, value=value):
                changed = {**self.records[1], field: value}
                rows = [self.records[0], changed]
                self.assertEqual(comparable_pairs(rows), [])
                self.assertEqual(evidence_packet(rows)[0]["comparisons"], [])
        repeated = {**self.records[0], "trajectory_id": "repeat"}
        self.assertEqual(evidence_packet([self.records[0], repeated])[0]["comparisons"], [])


    def test_unscored_execution_does_not_become_quality_evidence(self):
        rows = [{**self.records[0], "valid": False, "reward": None, "score": None, "status": "failed"}]
        Client = FakeVLMBackend
        knowledge, _ = distill(rows, Client(), self.root / "unscored", {})
        result = knowledge["rules"][0]
        self.assertEqual(result["evidence_kind"], "execution_observation")
        self.assertEqual(result["comparison_count"], 0)
        self.assertIsNone(result["evidence_summary"][0]["mean_reward"])



    def test_oversized_evidence_keeps_exact_facts_and_marks_excerpts(self):
        rows = copy.deepcopy(self.records[:2])
        for row in rows:
            row["deliverables"]["structure"] = "<svg>" + "坐标" * 30000
            row["judge_evidence"] = {"reason": "analysis" * 30000}
        original = copy.deepcopy(rows)
        packets = evidence_packet(rows, max_bytes=6000)
        self.assertTrue(all(len(json.dumps(packet, ensure_ascii=False).encode()) <= 6000 for packet in packets))
        self.assertEqual({row["trajectory_id"] for p in packets for row in p["observations"]}, {"a", "b"})
        self.assertEqual(packets[0]["comparisons"], comparable_pairs(rows))
        self.assertTrue(packets[0]["observations"][0]["deliverables"]["structure"]["truncated"])
        self.assertEqual(rows, original)









    def test_online_summary_failure_still_commits_new_cases_and_counts_real_calls(self):
        from harnessedit.config import load_project_config
        from harnessedit.experiments.engine.learning import commit_batch
        from tests.helpers import ROOT
        self.publish()
        initial = load_snapshot(self.root / "snapshot.json", self.root).knowledge
        experiment = self.root / "experiment"
        path = experiment / "runs/new/result.json"
        payload = {"task": {"task_id": "new", "text_instruction": "replace new car",
            "images": [{"sha256": "new-input"}]}, "route": {"selected_workflow": "DirectPE"},
            "execution": {"status": "completed", "applied_primitives": ["Reason"]}, "generator": {}, "costs": {},
            "task_profile": PROFILE, "task_analysis": QUERY["analysis"]}
        atomic_json(path, payload)
        atomic_json(path.with_name("judge.json"), {"evaluation": {"valid": True, "score": 80,
            "learning_reward": .8, "evaluation_context_id": "native"}})
        rows = [{"sample_id": "new", "seed": 0, "result_path": path.relative_to(experiment).as_posix(),
                 "status": "completed", "judge_valid": True, "method_cost": .2, "method_calls": 1}]
        class Broken(FakeVLMBackend):
            def think_json_messages(self, messages):
                self.last_usage = {"prompt_tokens": 5}
                raise ValueError("fixture unavailable")
        with patch("harnessedit.experiments.engine.learning.distillation_backend", return_value=Broken()):
            result = commit_batch(rows, experiment=experiment, memory=self.root,
                base=load_project_config(ROOT / "configs"), group=0, objective="quality", weights={"vlm_calls": .1})
        child = load_snapshot(self.root / result["snapshot"], self.root)
        self.assertEqual(child.knowledge, initial)
        self.assertEqual(len(child.records), 4)
        self.assertEqual(rows[0]["adaptation_cost_share"], 0)
        self.assertGreater(rows[0]["learning_seconds_share"], 0)
        self.assertEqual(child.records[-1]["evaluation_context_id"], "native")
