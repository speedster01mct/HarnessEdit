from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from harnessedit.backends.chat import _json_payload
from harnessedit.primitives._base import capture_attempt_costs
from harnessedit.primitives.assemble_input import _bind_image_roles, _generator_image_roles
from harnessedit.primitives.constrain import Constrain, _list
from harnessedit.primitives.reason import Reason, _parse_reason_result
from harnessedit.primitives.search import (
    SearchEvidence,
    SearchPlan,
    _image_evidence,
    _search_plans,
    _select_best,
    _validation_rows,
)
from harnessedit.profile import TaskProfiler
from harnessedit.schemas import Need, AtomicGoal, EvidenceItem, InformationGap, InputItem
from harnessedit.testing import FakeSearchBackend, FakeVLMBackend
from harnessedit.workflows.base import WorkflowBudgetExceeded
from tests.helpers import image_bytes, request


class _InvalidThenValidReasonBackend:
    name = "invalid_then_valid_reason"

    def __init__(self, *, always_invalid: bool = False) -> None:
        self.always_invalid = always_invalid
        self.calls = 0
        self.last_usage = {"prompt_tokens": 10, "completion_tokens": 5}

    def think_json_messages(self, messages):
        del messages
        self.calls += 1
        if self.calls == 1 or self.always_invalid:
            return {"response": "not structured JSON"}
        return {
            "necessary_effects": [],
            "assumptions": [],
            "rejected_speculation": ["No extra effects are required."],
        }


class _EmptyConstrainBackend:
    name = "empty_constrain"
    last_usage = {"prompt_tokens": 10, "completion_tokens": 5}

    def think_json_messages(self, messages):
        del messages
        return {
            "require": [],
            "preserve": [],
            "free": [],
            "forbidden_changes": [],
            "conflicts": [],
        }


class _SearchVerdictBackend:
    name = "search_verdict_fixture"
    last_usage = {"prompt_tokens": 10, "completion_tokens": 5}

    def __init__(self, *responses):
        self.responses = responses
        self.messages = []

    def think_json_messages(self, messages):
        self.messages.append(messages)
        return self.responses[min(len(self.messages) - 1, len(self.responses) - 1)]


class _RetrySearchBackend:
    name = "retry_search_fixture"
    last_tool_calls = 1

    def __init__(self) -> None:
        self.queries = []

    def text(self, query, *, top_k):
        self.queries.append(query)
        if len(self.queries) == 1:
            return []
        return [
            {
                "title": "Authoritative event page",
                "snippet": "The event host city is Example City.",
                "source": "official.example",
                "source_url": "https://official.example/event",
            }
        ][:top_k]

    def image(self, query, *, top_k):
        del query, top_k
        return []


class ReasonAndSearchTests(unittest.TestCase):
    def _search_case(self):
        return (
            SearchPlan("condition_1", "event host city", "text", "unresolved_gap:fact"),
            [
                EvidenceItem(
                    "text", "The host city is Example City.", "external_context"
                )
            ],
            {
                "index": 0,
                "relevant": True,
                "confidence": 0.95,
                "supported_text": "Example City",
            },
        )

    def _reason_state(self):
        task = request("reason-retry")
        profiled = TaskProfiler(FakeVLMBackend(), max_retries=0).profile(task)
        return SimpleNamespace(
            execution_guidance="",
            request=task,
            task_analysis=profiled.task_analysis,
            task_signature=replace(profiled.signature_result, signature=replace(profiled.signature_result.signature, constraint_need=Need("high", "test complex boundaries", 1.0))),
            target_bindings=None,
            evidence_items=[],
            skill_guidance=[],
        )

    def _search_state(self, run_dir: str):
        return SimpleNamespace(
            execution_guidance="",
            run_dir=run_dir,
            request=SimpleNamespace(
                text_instruction="Write the verified event host city.",
                images=[],
            ),
            task_profile=SimpleNamespace(task_family="text_graphics"),
            task_analysis=SimpleNamespace(
                unresolved_gaps=[
                    InformationGap("fact", "event host city", "g1", modality="text")
                ],
                atomic_goals=[
                    AtomicGoal("g1", "add", "caption", "write the verified host city")
                ],
            ),
        )

    def test_reason_normalizes_single_effect_object(self) -> None:
        result = _parse_reason_result(
            {
                "necessary_effects": {
                    "effect": "Preserve the original shadow direction.",
                    "rationale": "Only the target color changes.",
                },
                "assumptions": [],
                "rejected_speculation": [],
            }
        )
        self.assertEqual(len(result.necessary_effects), 1)

    def test_reason_retries_invalid_shape_once(self) -> None:
        backend = _InvalidThenValidReasonBackend()
        result, trace, cost = Reason(backend)(self._reason_state())
        self.assertEqual(backend.calls, 2)
        self.assertFalse(trace.details["fallback_used"])
        self.assertEqual(len(trace.details["attempts"]), 2)
        self.assertEqual(result.necessary_effects, [])
        self.assertEqual(cost.vlm_calls, 2)

    def test_reason_receives_search_pixels_once_with_explicit_image_bindings(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            state = self._reason_state()
            reference = Path(temp) / "reference.png"
            data = image_bytes()
            reference.write_bytes(data)
            state.evidence_items = [
                EvidenceItem("image", "requested identity", "evidence_reference", local_path=str(reference)),
                EvidenceItem("image", "same image for another goal", "evidence_reference", local_path=str(reference)),
                EvidenceItem("image", "unavailable reference", "evidence_reference", local_path=str(reference.with_name("missing.png"))),
                EvidenceItem("text", "A supported fact", "factual_evidence"),
            ]
            backend = _SearchVerdictBackend({"necessary_effects": [], "assumptions": [], "rejected_speculation": []})
            _, _, cost = Reason(backend)(state)
            content = backend.messages[0][1]["content"]
            images = [item for item in content if item["type"] == "image_url"]
            context = json.loads(next(item["text"] for item in content if item["type"] == "text").split("Context: ", 1)[1])
            self.assertEqual(len(images), len(state.request.images) + 1)
            self.assertEqual([row["image_number"] for row in context["evidence"]], [2, 2, None, None])
            self.assertEqual(context["image_manifest"][0]["image_id"], "img_0")
            import base64
            self.assertEqual(base64.b64decode(images[-1]["image_url"]["url"].split(",", 1)[1]), data)
            self.assertEqual(cost.vlm_calls, 1)

    def test_reason_uses_conservative_fallback_after_retry(self) -> None:
        backend = _InvalidThenValidReasonBackend(always_invalid=True)
        result, trace, _ = Reason(backend)(self._reason_state())
        self.assertEqual(backend.calls, 2)
        self.assertTrue(trace.details["fallback_used"])
        self.assertEqual(result.necessary_effects, [])

    def test_factual_text_goal_uses_text_only_query(self) -> None:
        state = SimpleNamespace(
            execution_guidance="",
            task_profile=SimpleNamespace(task_family="text_graphics"),
            task_analysis=SimpleNamespace(
                unresolved_gaps=[
                    InformationGap(
                        "fact", "aaai2027 rebuttal开始的时间", "g1", modality="text"
                    )
                ],
                atomic_goals=[
                    AtomicGoal(
                        "g1",
                        "add",
                        "the car",
                        "add text reading 'aaai2027 rebuttal开始的时间' on the car",
                    )
                ],
            ),
            request=SimpleNamespace(text_instruction="在汽车上写上 aaai2027 rebuttal 开始的时间"),
        )
        plan = _search_plans(state)[0]
        self.assertEqual(plan.modality, "text")
        self.assertIn("aaai2027", plan.query.casefold())
        self.assertNotIn("the car", plan.query.casefold())

    def test_visual_model_goal_uses_image_query(self) -> None:
        state = SimpleNamespace(
            execution_guidance="",
            task_profile=SimpleNamespace(task_family="object_edit"),
            task_analysis=SimpleNamespace(
                unresolved_gaps=[
                    InformationGap(
                        "visual_identity",
                        "red Xiaomi YU7 model",
                        "g1",
                        entity="Xiaomi YU7",
                        modality="image",
                    )
                ],
                atomic_goals=[
                    AtomicGoal(
                        "g1", "modify", "car", "change to a red Xiaomi YU7 model"
                    )
                ],
            ),
            request=SimpleNamespace(text_instruction="把汽车改成红色小米 YU7"),
        )
        plan = _search_plans(state)[0]
        self.assertEqual(plan.modality, "image")
        self.assertIn("official image", plan.query.casefold())

    def test_unresolved_gap_takes_priority(self) -> None:
        state = SimpleNamespace(
            execution_guidance="",
            task_profile=SimpleNamespace(task_family="text_graphics"),
            task_analysis=SimpleNamespace(
                unresolved_gaps=[
                    InformationGap(
                        "current_fact",
                        "AAAI-27 rebuttal start time",
                        "text to render",
                    )
                ],
                atomic_goals=[AtomicGoal("g1", "add", "car", "add the verified time")],
            ),
            request=SimpleNamespace(text_instruction="write the rebuttal start time"),
        )
        plan = _search_plans(state)[0]
        self.assertEqual(plan.modality, "text")
        self.assertEqual(plan.reason, "unresolved_gap:current_fact")

    def test_search_uses_vlm_analysis_before_retrieval(self) -> None:
        planner_and_validator = _SearchVerdictBackend(
            {
                "plans": [
                    {
                        "gap_index": 0,
                        "query": "official event host city",
                        "modality": "text",
                        "entity": "event",
                        "reason": "retrieve the exact host city",
                    }
                ]
            },
            {
                "candidates": [
                    {
                        "index": 0,
                        "relevant": True,
                        "confidence": 0.95,
                        "supported_text": "Reference context",
                    }
                ]
            },
        )
        config = {
            "default_params": {
                "analyze_before_search": True,
                "planner_uses_images": False,
                "semantic_validation": True,
                "max_query_attempts": 1,
            }
        }
        with tempfile.TemporaryDirectory() as temp:
            items, trace, cost = SearchEvidence(
                FakeSearchBackend(), config, planner_and_validator
            )(self._search_state(temp))
            manifest = json.loads(Path(trace.details["manifest_path"]).read_text())
        self.assertEqual(len(items), 1)
        self.assertEqual(manifest["planning"]["mode"], "vlm")
        self.assertIn("official event host city", manifest["queries"][0])
        self.assertEqual((cost.search_calls, cost.llm_calls), (1, 2))

    def test_search_retries_a_broader_query_after_zero_results(self) -> None:
        backend = _RetrySearchBackend()
        config = {
            "default_params": {
                "semantic_validation": False,
                "max_query_attempts": 2,
            }
        }
        with tempfile.TemporaryDirectory() as temp:
            items, trace, cost = SearchEvidence(backend, config)(
                self._search_state(temp)
            )
            manifest = json.loads(Path(trace.details["manifest_path"]).read_text())
        self.assertEqual(len(items), 1)
        self.assertEqual(len(backend.queries), 2)
        self.assertEqual(cost.search_calls, 2)
        self.assertEqual(
            [item["status"] for item in manifest["search_attempts"]],
            ["rejected", "accepted"],
        )

    def test_constrain_recovers_empty_require_from_atomic_goals(self) -> None:
        state = self._reason_state()
        state.reason_result = None
        value, trace, _ = Constrain(_EmptyConstrainBackend())(state)
        self.assertEqual(value.require, ["change it to red"])
        self.assertTrue(value.preserve)
        self.assertEqual(
            trace.details["normalization"]["require_fallback"],
            "task_analysis.atomic_goals",
        )

    def test_constrain_normalizes_object_requirement(self) -> None:
        payload = {
            "require": [
                {
                    "operation": "replace",
                    "target": "car",
                    "description": "Replace the car with a red Xiaomi YU7.",
                }
            ]
        }
        self.assertEqual(
            _list(payload, "require"),
            ["Replace the car with a red Xiaomi YU7."],
        )

    def test_generator_prompt_binds_search_reference_to_image_number(self) -> None:
        images = [
            InputItem("img_0", "edit_base", data=b"source", producer="user"),
            InputItem(
                "pe_evidence_0",
                "evidence_reference",
                path="search_image_0.jpg",
                producer="SearchEvidence",
                provenance={"title": "Official red Xiaomi YU7 exterior reference"},
            ),
        ]
        lines = _generator_image_roles(images)
        prompt = _bind_image_roles("Replace the car.", lines)
        self.assertTrue(prompt.startswith("Replace the car."))
        self.assertIn("Use Image 2 for the appearance", prompt)
        self.assertIn("red Xiaomi YU7", prompt)
        self.assertNotIn("IMAGE ROLE BINDING", prompt)

    def test_search_condition_selects_only_highest_quality_image(self) -> None:
        plan = SearchPlan(
            "condition_1",
            "red Xiaomi YU7 official image visual reference",
            "image",
            "atomic_goal:g1",
        )
        candidates = _image_evidence(
            [
                {
                    "title": "small social image",
                    "source": "social.example",
                    "source_url": "https://social.example/yu7",
                    "local_path": "/tmp/small.jpg",
                    "width": 240,
                    "height": 180,
                    "quality_score": -1,
                    "result_rank": 0,
                },
                {
                    "title": "official high-resolution Xiaomi YU7",
                    "source": "official.example",
                    "source_url": "https://official.example/yu7",
                    "local_path": "/tmp/large.jpg",
                    "width": 1600,
                    "height": 900,
                    "quality_score": 8,
                    "result_rank": 1,
                },
            ],
            plan=plan,
            backend="fake_search",
        )
        selected = _select_best(candidates)
        self.assertIsNotNone(selected)
        self.assertEqual(selected.local_path, "/tmp/large.jpg")
        self.assertEqual(selected.provenance["condition_id"], "condition_1")

    def test_search_json_parser_keeps_outer_response_and_excludes_reasoning(self):
        _, _, row = self._search_case()
        rows = [row, {**row, "index": 1}]
        raw = "Result:\n" + json.dumps(rows) + "\nDone."
        self.assertEqual(_json_payload(raw), {"items": rows})
        final = {"candidates": [row]}
        raw = '<think>Example: {"candidates":[]}</think>\n' + json.dumps(final)
        self.assertEqual(_json_payload(raw), final)
        for raw in ("Result: [" + json.dumps(row), "<think>" + json.dumps(final)):
            self.assertEqual(_json_payload(raw), {"response": raw})

    def test_search_verdict_envelopes_preserve_indices_and_strict_types(self):
        _, items, row = self._search_case()
        wrappers = (
            "candidates",
            "items",
            "results",
            "evaluations",
            "data",
            "validation",
        )
        payloads = [{key: [row]} for key in wrappers] + [
            {"result": {"candidates": [row]}},
            {"response": {"candidates": [row]}},
            {"response": "```json\n" + json.dumps([row]) + "\n```"},
            {"candidates": row},
            {"selected_candidate": row},
            {"best_candidate": row},
            row,
        ]
        for payload in payloads:
            with self.subTest(payload=payload):
                self.assertEqual(_validation_rows(payload, items)[0], [row])
        partial = {**row, "index": 1}
        self.assertEqual(_validation_rows(partial, items * 2)[0], [partial])
        invalid = [
            {**row, key: value}
            for key, value in (
                ("index", True),
                ("index", "0"),
                ("index", 3),
                ("relevant", "true"),
                ("confidence", "0.95"),
                ("confidence", float("nan")),
                ("confidence", True),
                ("confidence", 95),
            )
        ]
        for payload in [
            *({"candidates": [value]} for value in invalid),
            {"candidates": [row, row]},
            {"candidates": None, "items": [row]},
            {"relevant": True, "confidence": 0.9},
        ]:
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                _validation_rows(payload, items)

    def test_search_schema_correction_is_shared_bounded_and_fully_counted(self):
        plan, items, row = self._search_case()
        backend = _SearchVerdictBackend({"bad": True}, {"items": [row]}, {"bad": True})
        primitive = SearchEvidence(None, selector_backend=backend)
        report = {"candidates": []}
        with capture_attempt_costs() as costs:
            accepted, cost = primitive._validate_candidates(plan, items, report)
            with self.assertRaisesRegex(ValueError, "condition_2"):
                primitive._validate_candidates(
                    replace(plan, condition_id="condition_2"), items, report
                )
        self.assertEqual(len(accepted), 1)
        self.assertEqual((cost.llm_calls, cost.input_tokens), (2, 20))
        self.assertEqual(sum(value.llm_calls for value in costs), 3)
        self.assertEqual(report["semantic_retries_used"], 1)
        self.assertEqual(report["candidates"][0]["accepted_indices"], [0])
        self.assertIn("schema error", backend.messages[1][0]["content"])
        self.assertIn('"bad": true', str(backend.messages[1][1]["content"]))
        backend = _SearchVerdictBackend({"bad": True})
        primitive = SearchEvidence(
            None, {"default_params": {"semantic_validation_retries": 0}}, backend
        )
        with self.assertRaises(ValueError):
            primitive._validate_candidates(plan, items, {"candidates": []})
        self.assertEqual(len(backend.messages), 1)

    def test_search_rejection_is_never_retried_into_acceptance(self):
        plan, items, row = self._search_case()
        for rows in (
            [],
            [{"index": 0, "relevant": False}],
            [{**row, "confidence": 0.2}],
            [{**row, "supported_text": "invented"}],
        ):
            backend = _SearchVerdictBackend({"data": rows})
            accepted, cost = SearchEvidence(
                None, selector_backend=backend
            )._validate_candidates(plan, items, {"candidates": []})
            self.assertEqual(accepted, [])
            self.assertEqual(cost.llm_calls, 1)
            self.assertEqual(len(backend.messages), 1)

    def test_search_correction_obeys_the_workflow_time_budget(self):
        plan, items, row = self._search_case()
        backend = _SearchVerdictBackend({"bad": True}, {"candidates": [row]})
        checks = []

        def check_budget():
            checks.append(True)
            if len(checks) > 1:
                raise WorkflowBudgetExceeded("time budget exceeded")

        with capture_attempt_costs() as costs, self.assertRaises(
            WorkflowBudgetExceeded
        ):
            SearchEvidence(None, selector_backend=backend)._validate_candidates(
                plan, items, {"candidates": []}, check_budget=check_budget
            )
        self.assertEqual(len(backend.messages), 1)
        self.assertEqual(sum(value.llm_calls for value in costs), 1)

    def test_search_image_verdict_uses_vision_and_explicit_image_number(self):
        plan, _, row = self._search_case()
        with tempfile.TemporaryDirectory() as temp:
            image_path = Path(temp) / "reference.png"
            image_path.write_bytes(image_bytes())
            backend = _SearchVerdictBackend({"items": [{**row, "supported_text": ""}]})
            item = EvidenceItem(
                "image", "reference", "evidence_reference", local_path=str(image_path)
            )
            accepted, cost = SearchEvidence(
                None, selector_backend=backend
            )._validate_candidates(
                replace(plan, modality="image"), [item], {"candidates": []}
            )
            self.assertEqual(len(accepted), 1)
            self.assertEqual(cost.vlm_calls, 1)
            content = backend.messages[0][1]["content"]
            prompt = next(part["text"] for part in content if part["type"] == "text")
            self.assertIn('"image_number": 1', prompt)

    def test_search_artifacts_keep_verdicts_and_bounded_failure_details(self):
        _, _, row = self._search_case()
        for failed in (False, True):
            responses = [{"response": "x" * 9000}]
            if not failed:
                responses.append(
                    {"data": [{**row, "supported_text": "Reference context"}]}
                )
            primitive = SearchEvidence(
                FakeSearchBackend(), selector_backend=_SearchVerdictBackend(*responses)
            )
            with self.subTest(failed=failed), tempfile.TemporaryDirectory() as temp:
                state = SimpleNamespace(
                    execution_guidance="",
                    run_dir=temp,
                    request=SimpleNamespace(
                        text_instruction="Write the verified host city."
                    ),
                    task_profile=SimpleNamespace(task_family="text_graphics"),
                    task_analysis=SimpleNamespace(
                        unresolved_gaps=[
                            InformationGap(
                                "fact", "event host city", "g1", modality="text"
                            )
                        ]
                    ),
                )
                with capture_attempt_costs() as costs:
                    if failed:
                        items, trace, cost = primitive(state)
                        self.assertEqual(items, [])
                        self.assertEqual(trace.status, "unavailable")
                        self.assertEqual((cost.search_calls, cost.llm_calls), (1, 2))
                        path = Path(trace.details["manifest_path"])
                    else:
                        items, trace, cost = primitive(state)
                        self.assertEqual(len(items), 1)
                        self.assertEqual((cost.search_calls, cost.llm_calls), (1, 2))
                        self.assertEqual(
                            set(trace.details),
                            {
                                "manifest_path",
                                "planning_mode",
                                "condition_count",
                                "bundle_count",
                                "query_attempt_count",
                                "coverage",
                            },
                        )
                        path = Path(trace.details["manifest_path"])
                report = json.loads(path.read_text())
                record = report["candidate_validation"][0]
                self.assertEqual(len(record["attempts"]), 2)
                self.assertTrue(record["items"])
                self.assertLessEqual(
                    len(record["attempts"][0]["response_excerpt"]), 8192
                )
                self.assertTrue(record["attempts"][0]["response_truncated"])
                if not failed:
                    self.assertEqual(record["accepted_indices"], [0])
                    self.assertNotIn("response_excerpt", record["attempts"][1])
                self.assertEqual(sum(value.search_calls for value in costs), 1)
                self.assertEqual(sum(value.llm_calls for value in costs), 2)


if __name__ == "__main__":
    unittest.main()
