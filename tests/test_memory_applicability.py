"""Category boundaries, local learning and evidence-backed route changes."""
import copy
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from harnessedit.common.paths import atomic_json, atomic_text
from harnessedit.memory.applicability import (
    record_scope,
    record_features,
    scope_key,
    scope_match,
    match_level,
)
from harnessedit.memory.distillation import distill, extraction_batches, reuse_distillation_calls
from harnessedit.memory.knowledge import (
    MemorySnapshot,
    write_snapshot,
    render_context,
    load_snapshot,
    validate_rules,
)
from harnessedit.memory.retrieval import retrieve
from harnessedit.memory.preference import preference_table
from harnessedit.router.plans import WorkflowEstimate
from harnessedit.router.proposal import ProposalPolicy
from harnessedit.testing import FakeVLMBackend
from harnessedit.schemas import SIGNATURE_AXES
from tests.test_memory_retrieval import PROFILE, QUERY, record, rule
from tests.helpers import principle_response


class CategoryMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def snapshot(self, rows, rules=()):
        return MemorySnapshot("fixture", rows, {"rules": list(rules)})

    def test_case_retains_all_paths_despite_analysis_label_drift(self):
        base = record("base", "recolor this car")
        variants = []
        for field, value in (("task_family", "portrait_edit"), ("operation_group", "add_remove"),
                             ("input_mode", "multi_image_reference")):
            changed = copy.deepcopy(base)
            changed["trajectory_id"] = field
            changed["profile"][field] = value
            variants.append(changed)
        for kind in ("state_prediction", "causal_effect"):
            changed = copy.deepcopy(base)
            changed["trajectory_id"] = kind
            changed["analysis"]["reasoning_requirements"] = [{"kind": kind}]
            variants.append(changed)
        external = copy.deepcopy(base)
        external["trajectory_id"] = "external"
        external["analysis"]["unresolved_gaps"] = [{"modality": "image"}]
        variants.append(external)
        compound = copy.deepcopy(base)
        compound["trajectory_id"] = "compound"
        compound["analysis"]["atomic_goals"] = [{"operation": "modify"}, {"operation": "modify"}]
        variants.append(compound)
        result = retrieve(self.snapshot([base, *variants]), "recolor this car", {}, **QUERY)
        self.assertEqual(len(result["cases"]), 1)
        self.assertEqual({r["trajectory_id"] for r in result["cases"][0]["observations"]},
                         {row["trajectory_id"] for row in [base, *variants]})

    def test_operation_input_mode_and_demand_differences_are_soft_features(self):
        other = record("other", "recolor another car")
        other["profile"].update(operation_group="add_remove", input_mode="multi_image_reference")
        other["analysis"]["atomic_goals"] = [{"operation": "add"}, {"operation": "remove"}]
        signature = {axis: {"level": "medium", "confidence": 1, "rationale": "same requirement"}
                     for axis in SIGNATURE_AXES}
        other["signature"] = signature
        matched = retrieve(self.snapshot([other]), "recolor this car", {}, signature=signature, **QUERY)
        self.assertEqual(matched["cases"][0]["match_level"], "family")

    def test_workflow_coverage_prefers_complete_comparisons_and_deduplicates(self):
        rows = [record(str(i), "recolor this car") for i in range(4)]
        for index, row in enumerate(rows):
            row["input_hashes"] = [f"image-{index}"]
        compared = record("grounded", "recolor this car", "GroundedPE", .9)
        compared["input_hashes"] = rows[-1]["input_hashes"]
        context = render_context(self.snapshot([*rows, compared]), "recolor this car", {"max_cases": 1},
            candidates={"DirectPE": {}, "GroundedPE": {}}, **QUERY)
        content = json.loads(context["prefix"])
        self.assertEqual(len(content["cases"]), 1)
        case_id = content["cases"][0]["case_id"]
        self.assertEqual(content["workflow_evidence"]["GroundedPE"]["case_ids"], [case_id])
        self.assertEqual(context["retrieval_summary"]["covered_workflows"], ["DirectPE", "GroundedPE"])
        self.assertLessEqual(len(context["prefix"].encode()), 12000)

    def test_general_principle_is_execution_only_with_no_comparison_advantage(self):
        rows = [record("left", "rebuild the portrait"), record("right", "rebuild the portrait", "ReasonedPE", .9)]
        for row in rows:
            row["profile"]["task_family"] = "portrait_edit"
            row["analysis"]["reasoning_requirements"] = [{"kind": "state_prediction"}]
        principle = rule("general", ["left", "right"])
        principle["evidence_kind"] = "paired_comparison"
        validate_rules([principle], rows)
        context = render_context(self.snapshot(rows, [principle]), "rebuild the car", {},
            profile=PROFILE, analysis=rows[0]["analysis"], candidates={"ReasonedPE": {}})
        card = json.loads(context["prefix"])["principles"][0]
        self.assertEqual(card["match_level"], "general")
        self.assertEqual(card["purpose"], "execution")
        self.assertEqual(card["comparisons"], [])
        self.assertEqual(card["observed"], [])
        self.assertEqual(context["preferences"], {})
        self.assertEqual(context["case_ids"], [])

    def test_legacy_rule_scope_is_projected_without_rewriting_source_assets(self):
        rows = [record("a", "recolor this car")]
        old = rule("legacy", ["a"])
        old["applicability"] = {**PROFILE, "demands": ["old-label"]}
        atomic_text(self.root / "trajectories.jsonl", json.dumps(rows[0]) + "\n")
        path = self.root / "knowledge.json"
        atomic_json(path, {"memory_kind": "distilled_experience", "identity": "legacy", "rules": [old]})
        before = path.read_bytes()
        normalized = load_snapshot(path).knowledge["rules"][0]
        self.assertEqual(normalized["applicability"], {"task_family": "object_edit"})
        self.assertEqual(normalized["workflows"], ["DirectPE"])
        self.assertEqual(normalized["task_features"]["operation_groups"], ["replace_modify"])
        self.assertEqual(path.read_bytes(), before)

    def test_same_category_can_match_without_shared_instruction_words(self):
        result = retrieve(self.snapshot([record("case", "scarlet automobile")]), "red vehicle", {}, **QUERY)
        self.assertEqual(result["cases"][0]["observations"][0]["trajectory_id"], "case")
        self.assertGreater(result["cases"][0]["match_similarity"], .8)

    def test_support_links_and_legacy_mixed_rules_cannot_bypass_category(self):
        local = record("local", "recolor this car")
        foreign = record("foreign", "recolor this car", "GroundedPE", 1)
        foreign["input_hashes"] = ["other-image"]
        foreign["profile"]["task_family"] = "portrait_edit"
        rules = [rule("foreign-rule", ["foreign"], "recolor this car"),
                 rule("mixed-rule", ["local", "foreign"], "recolor this car")]
        result = retrieve(self.snapshot([local, foreign], rules), "recolor this car", {}, **QUERY)
        self.assertEqual(result["rules"], [])
        self.assertEqual([r["trajectory_id"] for c in result["cases"] for r in c["observations"]], ["local"])

    def test_operation_marks_match_level_without_creating_a_partition(self):
        left, right = record("a", "arrange chairs"), record("b", "add chairs")
        left["profile"]["operation_group"] = "rearrange"
        right["profile"]["operation_group"] = "add_remove"
        self.assertEqual(scope_match(record_scope(left), record_scope(right)), 1)
        self.assertEqual(match_level(record_features(left), record_features(right)), "family")
        self.assertEqual(match_level(record_features(left), record_features(left)), "family_operation")

    def test_more_relevant_family_case_outranks_an_unrelated_same_operation(self):
        related = record("related", "recolor the vehicle")
        related["profile"]["operation_group"] = "add_remove"
        unrelated = record("unrelated", "recolor this car")
        unrelated["analysis"] = {"requirements": {"counts": [{"count": 3}]}}
        result = retrieve(self.snapshot([related, unrelated]), "recolor this car", {"max_cases": 1}, **QUERY)
        self.assertEqual(result["cases"][0]["trajectory_ids"], ["related"])
        self.assertEqual(result["cases"][0]["match_level"], "family")

    def test_same_family_features_can_be_summarized_together(self):
        rows = [record("a", "remove a car"), record("b", "add a vehicle", "GroundedPE")]
        rows[1]["profile"].update(operation_group="add_remove", input_mode="multi_image_reference")
        rows[1]["analysis"]["atomic_goals"] = [{"operation": "add"}, {"operation": "modify"}]
        batches = extraction_batches(rows, {"chunk_bytes": 24000})
        self.assertEqual(len(batches), 1)
        knowledge, _ = distill(rows, FakeVLMBackend(), self.root / "soft-extract", {})
        principle = next(rule for rule in knowledge["rules"] if rule["method_scope"] == "Reason")
        self.assertEqual(principle["applicability"], {"task_family": "object_edit"})
        self.assertEqual(principle["task_features"]["operation_groups"], ["add_remove", "replace_modify"])
        self.assertEqual(principle["workflows"], ["DirectPE", "GroundedPE"])

    def test_legacy_operation_alias_uses_the_same_category(self):
        current, legacy = record("current", "recolor"), record("old", "recolor")
        legacy["profile"]["operation_group"] = "modify"
        self.assertEqual(record_scope(current), record_scope(legacy))

    def test_method_groups_and_capacity_are_per_category_and_reusable(self):
        rows = [record("object", "red target"), record("portrait", "red portrait")]
        rows[1]["profile"]["task_family"] = "portrait_edit"
        batches = extraction_batches(rows, {"chunk_bytes": 24000})
        self.assertEqual(len(batches), 2)
        self.assertTrue(all(len({scope_key(packet["applicability"]) for packet in batch}) == 1 for batch in batches))
        folder = self.root / "initial"
        atomic_text(folder / 'trajectories.jsonl', ''.join(json.dumps(r) + '\n' for r in rows))
        knowledge, metadata = distill(rows, FakeVLMBackend(), folder, {"max_rules_per_family": 1})
        self.assertEqual(len(knowledge["rules"]), 2)
        self.assertEqual(len(metadata["categories"]), 2)
        self.assertTrue(all(rule["purpose"] == "execution" for rule in knowledge["rules"]))
        for entry in folder.joinpath("distillation.jsonl").read_text().splitlines():
            refs = json.loads(entry)["trajectory_ids"]
            self.assertEqual(len({scope_key(record_scope(row)) for row in rows if row["trajectory_id"] in refs}), 1)
        previous = reuse_distillation_calls(folder, rows)
        class NoCalls(FakeVLMBackend):
            def think_json_messages(self, messages):
                raise AssertionError('completed compatible groups must be reused')
        reused, _ = distill(rows, NoCalls(), self.root / "reused",
                            {"max_rules_per_family": 1}, previous_run=previous)
        self.assertEqual(knowledge["rules"], reused["rules"])

    def test_online_preserves_other_category_content_even_at_capacity(self):
        rows = [record("object", "red target"), record("portrait", "red portrait")]
        rows[1]["profile"]["task_family"] = "portrait_edit"
        parent, _ = distill(rows, FakeVLMBackend(), self.root / "initial", {})
        original = copy.deepcopy(parent)
        foreign = next(rule for rule in parent["rules"] if rule["applicability"]["task_family"] == "portrait_edit")
        extra = record("new", "another object")
        visible = []
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                if 'candidates' in payload:
                    return super().think_json_messages(messages)
                visible.extend(row['evidence_key'] for case in payload['evidence']
                               for row in case['observations'])
                method = 'DirectPE' if 'DirectPE' in payload['method_catalog'] else payload['method_catalog'][0]
                return {'principles': [principle_response(payload, method, {
                        'conditions': 'The base defines scene geometry and target roles are bound.',
                        'guidance': 'Use the existing target bindings to preserve the base geometry.',
                        'exceptions': ''})]}
        child, _ = distill([*rows, extra], Client(), self.root / "online", {},
                          parent=parent, observed=[extra])
        self.assertTrue(visible)
        self.assertEqual(len(visible), 2)  # The affected family's old Case remains visible.
        self.assertEqual(next(rule for rule in child["rules"] if rule["rule_id"] == foreign["rule_id"]), foreign)
        self.assertEqual(parent, original)
        self.assertEqual(len(child["rules"]), 3)
        local = next(rule for rule in child["rules"] if "new" in rule["support_ids"])
        self.assertIn("new", local["support_ids"])

    def test_online_empty_response_cannot_delete_existing_rules(self):
        rows = [record(str(index), "local task " + str(index)) for index in range(4)]
        rules = [rule("rule-" + str(index), [row["trajectory_id"]], "car" if index < 2 else "boat")
                 for index, row in enumerate(rows)]
        extra, selected = record("new", "car"), []
        class Client(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = json.loads(messages[1]["content"])
                assert 'candidate_rules' not in payload
                selected.extend(row['evidence_key'] for case in payload['evidence']
                                for row in case['observations'])
                return {'principles': []}
        child, _ = distill([*rows, extra], Client(), self.root / "candidate-budget", {}, parent={"rules": rules}, observed=[extra])
        self.assertEqual(len(selected), 5)
        self.assertEqual({r['rule_id'] for r in child['rules']}, {r['rule_id'] for r in rules})

    def policy(self, rows):
        folder = self.root / "policy"
        atomic_text(folder / "trajectories.jsonl", "".join(json.dumps(row) + "\n" for row in rows))
        atomic_json(folder / "knowledge.json", {"memory_kind": "distilled_experience", "identity": "fixture", "rules": []})
        path = folder / "snapshot.json"
        write_snapshot(path, trajectories=folder / "trajectories.jsonl", knowledge=folder / "knowledge.json")
        class Client(FakeVLMBackend):
            proposal_workflow = "GroundedPE"
            calls = 0
            def think_json_messages(self, messages):
                self.calls += 1
                return super().think_json_messages(messages)
        client = Client()
        return ProposalPolicy({"experience": {"snapshot": str(path)}}, client), client

    def decide(self, policy, profile=PROFILE):
        request = SimpleNamespace(text_instruction="red target", images=[])
        analysis = SimpleNamespace(to_dict=lambda: QUERY["analysis"], atomic_goals=[])
        plans = {"DirectPE": {"recipe_id": "direct"}, "GroundedPE": {"recipe_id": "grounded"}}
        context = policy.context(request, analysis, SimpleNamespace(to_dict=lambda: profile), candidates=plans, anchor="DirectPE")
        choices = [WorkflowEstimate("DirectPE", plan={"recipe_id": "direct"}),
                   WorkflowEstimate("GroundedPE", plan={"recipe_id": "grounded"})]
        choices = [replace(e, selection_utility=context["preferences"].get(e.workflow, {}).get("correction", 0)) for e in choices]
        return policy.choose(request, analysis, SimpleNamespace(to_dict=lambda: {}), choices, "DirectPE", context)

    def test_no_relevant_memory_preserves_prior_without_a_rerank_call(self):
        policy, client = self.policy([record("a", "red target")])
        result = self.decide(policy, {**PROFILE, "task_family": "portrait_edit"})
        self.assertEqual(result["selected_workflow"], "DirectPE")
        self.assertEqual(client.calls, 0)

    def test_single_high_scoring_path_cannot_change_route(self):
        policy, client = self.policy([record("a", "red target", "GroundedPE", 1)])
        result = self.decide(policy)
        self.assertEqual(result["selected_workflow"], "DirectPE")
        self.assertEqual(client.calls, 0)

    def test_category_matched_positive_comparison_can_change_route(self):
        left, right = record("a", "red target", reward=.5), record("b", "red target", "GroundedPE", .9)
        left["recipe_id"], right["recipe_id"] = "direct", "grounded"
        policy, client = self.policy([left, right])
        result = self.decide(policy)
        self.assertEqual(result["selected_workflow"], "GroundedPE")
        self.assertTrue(result["matched_case_ids"])
        self.assertEqual(client.calls, 1)

    def test_failed_support_check_cannot_publish_a_validated_but_unsupported_choice(self):
        class Client:
            last_usage = {}
            def think_json_messages(self, messages):
                return {"selected_workflow": "GroundedPE", "decision_reason": "wrong citation",
                        "matched_case_ids": ["unrelated"], "matched_rule_ids": [], "decision_basis": "experience"}
        context = {"prefix": "evidence", "objective": "quality", "case_ids": ["support", "unrelated"],
                   "rule_ids": [], "route_support": {"support": ["grounded"]}}
        policy = ProposalPolicy({}, Client())
        choices = [WorkflowEstimate("DirectPE", plan={"recipe_id": "direct"}),
                   WorkflowEstimate("GroundedPE", plan={"recipe_id": "grounded"})]
        result = policy.choose(SimpleNamespace(text_instruction="red car", images=[]),
            SimpleNamespace(to_dict=lambda: {}), SimpleNamespace(to_dict=lambda: {}), choices, "DirectPE", context)
        self.assertEqual(result["selected_workflow"], "DirectPE")
        self.assertEqual(result["matched_case_ids"], [])
        self.assertEqual(result["routing_cost"], {})
        self.assertIn("prior", result["decision_reason"])

    def test_quality_and_full_preserve_their_different_objectives(self):
        left, right = record("a", "red target", reward=.5), record("b", "red target", "GroundedPE", .6)
        left["recipe_id"], right["recipe_id"] = "direct", "grounded"
        left["costs"], right["costs"] = {"pe": {"vlm_calls": 1}}, {"pe": {"vlm_calls": 20}}
        plans = {"DirectPE": {"recipe_id": "direct"}, "GroundedPE": {"recipe_id": "grounded"}}
        cases = [{"match_similarity": 1., "observations": [left, right]}]
        before = preference_table(cases, plans, "DirectPE", {})
        right["costs"]["evaluation"] = {"vlm_calls": 10000}
        after = preference_table(cases, plans, "DirectPE", {})
        self.assertEqual(before, after)
        self.assertGreater(before["GroundedPE"]["correction"], 0)
