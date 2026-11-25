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
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                self.last_usage = {"prompt_tokens": 3}
                if "evidence" in payload:
                    return {"rules": [rule("new", ["b"], "car replacement")]}
                return {"rules": payload["candidate_rules"], "remove_rule_ids": []}
        child, _ = distill(self.records, Client(), self.root / "distill",
                          {"max_rules": 64, "max_rules_per_call": 8}, parent=parent, observed=[self.records[1]])
        retained = next(r for r in child["rules"] if r["rule_id"] == "unrelated")
        self.assertEqual(retained["counterexample_ids"], ["a"])

    def test_distillation_normalizes_structured_conditions_without_inventing_text(self):
        draft = rule("draft", ["a"])
        draft.update(conditions=["car replacement", "keep background"],
                     scope={"generator": "fixed editor", "protocol": "strict"},
                     execution_guidance=["bind reference", "preserve background"],
                     support_ids="a", exceptions=None)
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                return {"rules": [draft] if "evidence" in payload else payload["candidate_rules"]}
        knowledge, metadata = distill(self.records, Client(), self.root / "structured", {})
        result = knowledge["rules"][0]
        self.assertEqual(result["conditions"], "car replacement; keep background")
        self.assertEqual(json.loads(result["scope"]), draft["scope"])
        self.assertEqual(result["support_ids"], ["a"])
        self.assertEqual(metadata["costs"]["vlm_calls"], 2)

    def test_missing_conditions_are_repaired_with_the_previous_response(self):
        for empty in (None, "", [], {}, ["  ", "\n"]):
            with self.subTest(conditions=empty):
                draft = rule("draft", ["a"])
                broken = {**draft, "conditions": empty}
                requests = []
                class Client(FakeVLMBackend):
                    def think_json_messages(self, messages):
                        payload = json.loads(messages[1]["content"])
                        requests.append(payload)
                        self.last_usage = {"prompt_tokens": 10}
                        if "evidence" in payload:
                            return {"rules": [draft if payload["previous_error"] else broken]}
                        return {"rules": payload["candidate_rules"]}
                folder = self.root / ("repair-" + digest(empty)[:8])
                knowledge, metadata = distill(self.records, Client(), folder, {"max_retries": 1})
                self.assertEqual(knowledge["rules"][0]["conditions"], draft["conditions"])
                self.assertEqual(requests[1]["previous_response"], {"rules": [broken]})
                self.assertIn("rules[0].conditions", requests[1]["previous_error"])
                self.assertEqual(metadata["costs"]["vlm_calls"], 3)
                self.assertEqual(metadata["costs"]["input_tokens"], 30)

    def test_unrepairable_conditions_keep_diagnostics_and_do_not_publish(self):
        broken = {**rule("draft", ["a"]), "conditions": ""}
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                return {"rules": [broken]}
        folder = self.root / "unrepairable"
        with self.assertRaisesRegex(ValueError, r"extract-0.*rules\[0\].conditions"):
            distill(self.records, Client(), folder, {"max_retries": 1})
        self.assertFalse((folder / "knowledge.json").exists())
        entries = [json.loads(line) for line in (folder / "distillation.jsonl").read_text().splitlines()]
        self.assertEqual(len(entries), 2)
        self.assertTrue(all(not entry["valid"] for entry in entries))
        self.assertEqual(entries[0]["response"], {"rules": [broken]})

    def test_text_normalization_still_rejects_invented_evidence(self):
        broken = {**rule("draft", ["invented"]), "conditions": ["car replacement"]}
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                return {"rules": [broken]}
        with self.assertRaisesRegex(ValueError, "references"):
            distill(self.records, Client(), self.root / "bad-evidence", {"max_retries": 0})

    def test_reference_retry_names_invalid_id_and_supplies_exact_allowed_ids(self):
        requests = []
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                requests.append(payload)
                if "evidence" not in payload:
                    return {"rules": payload["candidate_rules"]}
                refs = ["a"] if payload["previous_error"] else ["task-id-instead-of-trajectory-id"]
                return {"rules": [rule("draft", refs)]}
        knowledge, metadata = distill(self.records, Client(), self.root / "repair-reference", {"max_retries": 1})
        self.assertEqual(knowledge["rules"][0]["support_ids"], ["a"])
        self.assertEqual(requests[0]["allowed_trajectory_ids"], ["a", "b", "c"])
        self.assertIn("rules[0].support_ids", requests[1]["previous_error"])
        self.assertIn("task-id-instead-of-trajectory-id", requests[1]["previous_error"])
        self.assertIn("allowed_trajectory_ids", requests[1]["previous_error"])
        self.assertEqual(requests[1]["previous_response"]["rules"][0]["support_ids"],
                         ["task-id-instead-of-trajectory-id"])
        self.assertEqual(metadata["costs"]["vlm_calls"], 3)

    def test_empty_support_is_reported_without_assigning_arbitrary_evidence(self):
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                return {"rules": [rule("draft", [])]}
        folder = self.root / "empty-support"
        with self.assertRaisesRegex(ValueError, r"rules\[0\].support_ids requires non-empty"):
            distill(self.records, Client(), folder, {"max_retries": 0})
        self.assertFalse((folder / "knowledge.json").exists())
        entry = json.loads((folder / "distillation.jsonl").read_text().splitlines()[0])
        self.assertEqual(entry["response"]["rules"][0]["support_ids"], [])
        self.assertFalse(entry["valid"])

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

    def test_generated_evidence_type_is_derived_from_references(self):
        cases = [(["b"], ["a"], "paired_comparison"),
                 (["a", "c"], [], "single_path_observation"),
                 (["a"], [], "single_path_observation")]
        for refs, counter, expected in cases:
            with self.subTest(refs=refs):
                draft = {**rule("draft", refs), "counterexample_ids": counter, "evidence_kind": "paired_comparison"}
                class Client(FakeVLMBackend):
                    def think_json_messages(self, messages):
                        payload = json.loads(messages[1]["content"])
                        return {"rules": [draft] if "evidence" in payload else payload["candidate_rules"]}
                folder = self.root / digest([refs, counter])[:8]
                knowledge, metadata = distill(self.records, Client(), folder, {"max_retries": 0})
                self.assertEqual(knowledge["rules"][0]["evidence_kind"], expected)
                self.assertEqual(metadata["costs"]["vlm_calls"], 2)

    def test_unscored_execution_does_not_become_quality_evidence(self):
        rows = [{**self.records[0], "valid": False, "reward": None, "score": None, "status": "failed"}]
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                return {"rules": [rule("draft", ["a"])] if "evidence" in payload else payload["candidate_rules"]}
        knowledge, _ = distill(rows, Client(), self.root / "unscored", {})
        result = knowledge["rules"][0]
        self.assertEqual(result["evidence_kind"], "execution_observation")
        self.assertEqual(result["comparison_count"], 0)
        self.assertIsNone(result["evidence_summary"][0]["mean_reward"])

    def test_existing_but_unseen_references_cannot_leak_across_chunks(self):
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                visible = {r["trajectory_id"] for p in payload["evidence"] for r in p["observations"]}
                unseen = next(ref for ref in ("a", "c") if ref not in visible)
                return {"rules": [rule("draft", [unseen])]}
        folder = self.root / "unseen"
        with self.assertRaisesRegex(ValueError, "supplied trajectory references"):
            distill(self.records, Client(), folder, {"chunk_bytes": 1, "max_retries": 0})
        entry = json.loads((folder / "distillation.jsonl").read_text().splitlines()[0])
        self.assertNotIn(entry["response"]["rules"][0]["support_ids"][0], entry["trajectory_ids"])
        self.assertFalse((folder / "knowledge.json").exists())

    def test_malformed_reference_shapes_are_repaired_without_type_errors(self):
        for bad in (None, [{"id": "a"}], [1], [""], {"id": "a"}):
            with self.subTest(support=bad):
                requests = []
                class Client(FakeVLMBackend):
                    def think_json_messages(self, messages):
                        payload = json.loads(messages[1]["content"])
                        requests.append(payload)
                        if "evidence" in payload:
                            return {"rules": [{**rule("draft", ["a"]), "counterexample_ids": None,
                                "support_ids": ["a"] if payload["previous_error"] else bad}]}
                        return {"rules": payload["candidate_rules"]}
                knowledge, _ = distill(self.records, Client(), self.root / digest(bad)[:8], {"max_retries": 1})
                self.assertEqual(knowledge["rules"][0]["counterexample_ids"], [])
                self.assertIn("support_ids", requests[1]["previous_error"])
                self.assertNotIn("TypeError", requests[1]["previous_error"])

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
        self.assertTrue(packets[0]["observations"][0]["deliverables"]["truncated"])
        self.assertEqual(rows, original)

    def test_online_new_methods_are_not_forced_into_a_single_merge_group(self):
        old = {**rule("old", ["c"], "zebra"), "recommendation": "stripes",
               "execution_guidance": "", "exceptions": ""}
        rows = [record(str(i), f"cat pose {i}") for i in range(5)]
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                drafts = [rule("draft", [row["trajectory_id"]], p["instruction"])
                          for p in payload.get("evidence", []) for row in p["observations"]]
                return {"rules": drafts if "evidence" in payload else payload["candidate_rules"][:payload["max_rules"]]}
        knowledge, _ = distill([*self.records, *rows], Client(), self.root / "novel",
            {"chunk_bytes": 24000, "max_rules_per_call": 8}, parent={"rules": [old]}, observed=rows)
        self.assertEqual(len(knowledge["rules"]), 6)
        self.assertIn("old", {r["rule_id"] for r in knowledge["rules"]})

    def test_online_single_update_preserves_target_and_all_provenance(self):
        rows = [record(str(i), f"car replacement {i}") for i in range(5)]
        parent = copy.deepcopy(self.knowledge)
        before = copy.deepcopy(parent)
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                current = next(r for r in payload["candidate_rules"] if r["rule_id"] == "p")
                refs = [r["trajectory_id"] for p in payload["evidence"] for r in p["observations"]]
                return {"rules": [{**current, "support_ids": refs}]}
        knowledge, metadata = distill([*self.records, *rows], Client(), self.root / "update",
            {"chunk_bytes": 24000, "max_rules_per_call": 1}, parent=parent, observed=rows)
        retained = next(r for r in knowledge["rules"] if r["rule_id"] == "p")
        self.assertEqual(set(retained["support_ids"]), {"a", "b", *map(str, range(5))})
        self.assertEqual(parent, before)
        self.assertEqual(metadata["costs"]["vlm_calls"], 1)

    def test_large_rule_uses_representative_citations_without_losing_full_sources(self):
        rows = [record(f"source-{i:04}", f"replace car {i}") for i in range(40)]
        requests = []
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                requests.append(payload)
                if "evidence" in payload:
                    refs = [r["trajectory_id"] for p in payload["evidence"] for r in p["observations"]]
                    return {"rules": [rule("draft", refs)]}
                return {"rules": payload["candidate_rules"], "remove_rule_ids": None}
        knowledge, _ = distill(rows, Client(), self.root / "many-sources", {"chunk_bytes": 1})
        merge = next(p for p in requests if "candidate_rules" in p)
        self.assertLessEqual(len(merge["candidate_rules"][0]["support_ids"]), 8)
        self.assertEqual(len(knowledge["rules"][0]["support_ids"]), 40)
        self.assertEqual(knowledge["rules"][0]["evidence_summary"][0]["observations"], 40)
        self.assertNotIn("source_observations", knowledge["rules"][0])

    def test_budget_limited_reduction_can_finish_with_valid_model_responses(self):
        rows = [record(str(i), f"car replacement {i}") for i in range(10)]
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                if "evidence" in payload:
                    return {"rules": [{**rule("draft", [r["trajectory_id"]], p["instruction"]),
                        "execution_guidance": "method " * 170}
                        for p in payload["evidence"] for r in p["observations"]]}
                return {"rules": payload["candidate_rules"][:payload["max_rules"]]}
        knowledge, metadata = distill([*self.records, *rows], Client(), self.root / "small-reduction",
            {"chunk_bytes": 1, "max_rules_per_call": 8, "max_retries": 0},
            parent=self.knowledge, observed=rows)
        self.assertIn("p", {r["rule_id"] for r in knowledge["rules"]})
        self.assertLess(metadata["costs"]["vlm_calls"], 30)

    def test_merged_sources_inherit_full_evidence_beyond_visible_citations(self):
        rows = [record(f"source-{i:03}", f"replace car {i}") for i in range(40)]
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                if "evidence" in payload:
                    return {"rules": [rule("draft", [r["trajectory_id"]],
                        "car method " + str(int(r["trajectory_id"].split("-")[1]) % 2))
                        for p in payload["evidence"] for r in p["observations"]]}
                candidates = payload["candidate_rules"]
                return {"rules": [{**candidates[0], "rule_id": "combined", "conditions": "combined car method",
                                   "source_rule_ids": [r["rule_id"] for r in candidates]}]}
        knowledge, _ = distill(rows, Client(), self.root / "combined-sources", {"chunk_bytes": 24000})
        combined = knowledge["rules"][0]
        self.assertEqual(len(combined["support_ids"]), 40)
        self.assertEqual(combined["evidence_summary"][0]["observations"], 40)
        self.assertNotIn("source_rule_ids", combined)

    def test_warmup_merge_can_consume_input_candidates_without_deleting_memory(self):
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                if "evidence" in payload:
                    return {"rules": [rule("a", ["a"], "car target"), rule("b", ["b"], "car reference")]}
                candidates = payload["candidate_rules"]
                return {"rules": [{**candidates[0], "source_rule_ids": [r["rule_id"] for r in candidates]}],
                        "remove_rule_ids": candidates[1]["rule_id"]}
        folder = self.root / "consume"
        knowledge, metadata = distill(self.records, Client(), folder, {"max_retries": 0})
        self.assertEqual(set(knowledge["rules"][0]["support_ids"]), {"a", "b"})
        entries = [json.loads(line) for line in (folder / "distillation.jsonl").read_text().splitlines()]
        merge = next(row for row in entries if row["stage"] == "merge-0")
        self.assertEqual(merge["remove_rule_ids"], [])
        self.assertEqual(len(merge["consumed_rule_ids"]), 1)
        self.assertEqual(metadata["costs"]["vlm_calls"], 2)

    def test_online_removals_distinguish_affected_rules_and_temporary_candidates(self):
        self.records[2]["profile"]["task_family"] = "portrait_edit"
        extra = record("d", "car replacement")
        parent = copy.deepcopy(self.knowledge)
        parent["rules"].append(rule("unrelated", ["c"], "shirt recolor"))
        before = copy.deepcopy(parent)
        for action in ("consume", "delete", "outside"):
            with self.subTest(action=action):
                class Client(FakeVLMBackend):
                    def think_json_messages(self, messages):
                        payload = json.loads(messages[1]["content"])
                        candidates = payload["candidate_rules"]
                        old_id = payload["affected_rule_ids"][0]
                        if action == "consume":
                            return {"rules": [candidates[0]], "remove_rule_ids": []}
                        return {"rules": [], "remove_rule_ids": [old_id if action == "delete" else "unrelated"]}
                folder = self.root / action
                if action == "outside":
                    with self.assertRaisesRegex(ValueError, "unknown candidate rules"):
                        distill([*self.records, extra], Client(), folder, {"max_retries": 0},
                                parent=parent, observed=[extra])
                    self.assertFalse((folder / "knowledge.json").exists())
                else:
                    child, _ = distill([*self.records, extra], Client(), folder, {"max_retries": 0},
                                       parent=parent, observed=[extra])
                    ids = {r["rule_id"] for r in child["rules"]}
                    self.assertIn("unrelated", ids)
                    self.assertEqual("p" in ids, action == "consume")
                self.assertEqual(parent, before)

    def test_unknown_removals_are_repaired_with_supplied_rule_ids(self):
        requests = []
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                requests.append(payload)
                if "evidence" in payload:
                    return {"rules": [rule("new", ["a"])]}
                return {"rules": payload["candidate_rules"],
                        "remove_rule_ids": [] if payload["previous_error"] else ["unknown-rule"]}
        knowledge, metadata = distill(self.records, Client(), self.root / "repair-removal", {"max_retries": 1})
        self.assertTrue(knowledge["rules"])
        self.assertEqual(metadata["costs"]["vlm_calls"], 3)
        self.assertIn("unknown candidate rules", requests[-1]["previous_error"])
        self.assertEqual(requests[-1]["removal_policy"]["delete_persistent"], [])
        self.assertTrue(requests[-1]["removal_policy"]["consume_candidates"])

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
            "execution": {"status": "completed"}, "generator": {}, "costs": {},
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
