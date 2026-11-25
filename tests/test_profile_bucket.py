from __future__ import annotations

import json
import unittest

from harnessedit.profile import ProfileBucketizer, ProfileValidationError, TaskProfiler
from harnessedit.schemas import (
    SIGNATURE_AXES,
    SignatureResult,
    TaskProfile,
    TaskAnalysis,
    OPERATION_GROUP_ALIASES,
)
from harnessedit.testing import FakeVLMBackend
from tests.helpers import request


class ProfileBucketTests(unittest.TestCase):
    def test_atomic_goals_require_unique_ids_and_acyclic_known_dependencies(self) -> None:
        analysis = TaskProfiler(FakeVLMBackend(), max_retries=0).profile(request()).task_analysis.to_dict()
        first = analysis["atomic_goals"][0]
        for goals, message in (
            ([], "non-empty atomic_goals"),
            ([first, dict(first)], "unique goal_id"),
            ([{**first, "depends_on": ["missing"]}], "unknown goal ids"),
            ([{**first, "depends_on": [first["goal_id"]]}], "cycles"),
            ([{**first, "depends_on": ["g2"]}, {**first, "goal_id": "g2", "depends_on": [first["goal_id"]]}], "cycles"),
        ):
            with self.subTest(goals=goals), self.assertRaisesRegex(ValueError, message):
                TaskAnalysis.from_dict({**analysis, "atomic_goals": goals}, ["img_0"])
        valid = TaskAnalysis.from_dict({**analysis, "atomic_goals": [first,
            {**first, "goal_id": "g2", "depends_on": [first["goal_id"]]}]}, ["img_0"])
        self.assertEqual(len(valid.atomic_goals), 2)


    def test_operation_aliases_are_normalized_before_strict_validation(self) -> None:
        base = (
            TaskProfiler(FakeVLMBackend(), max_retries=0)
            .profile(request())
            .task_profile.to_dict()
        )
        for alias, group in OPERATION_GROUP_ALIASES.items():
            with self.subTest(alias=alias):
                profile = TaskProfile.from_dict({**base, "operation_group": alias}, 1)
                self.assertEqual(profile.operation_group, group)
        for value in (" REPLACE-MODIFY ", "Replace/Modify", "replace modify"):
            self.assertEqual(
                TaskProfile.from_dict(
                    {**base, "operation_group": value}, 1
                ).operation_group,
                "replace_modify",
            )
        for value in ("unknown_action", "modify|remove", None, [], 7):
            with self.subTest(value=value), self.assertRaises(ValueError):
                TaskProfile.from_dict({**base, "operation_group": value}, 1)

    def test_modify_and_remove_do_not_consume_analyzer_retries(self) -> None:
        class ActionAlias(FakeVLMBackend):
            def __init__(self, action):
                super().__init__()
                self.action, self.calls = action, 0

            def think_json_messages(self, messages):
                self.calls += 1
                payload = super().think_json_messages(messages)
                payload["task_profile"]["operation_group"] = self.action
                payload["task_analysis"]["atomic_goals"][0]["operation"] = self.action
                return payload

        for action, expected in (
            ("modify", "replace_modify"),
            ("remove", "add_remove"),
        ):
            with self.subTest(action=action):
                backend = ActionAlias(action)
                output = TaskProfiler(backend).profile(request())
                self.assertEqual(output.task_profile.operation_group, expected)
                self.assertEqual(backend.calls, 1)
                self.assertEqual(
                    output.trace.details["profile_normalization"]["operation_group"],
                    {"from": action, "to": expected},
                )

    def test_valid_one_shot_compact_profile_analysis_and_signature(self) -> None:
        output = TaskProfiler(FakeVLMBackend(), max_retries=0).profile(request())
        self.assertEqual(output.task_profile.task_family, "object_edit")
        self.assertEqual(output.task_profile.operation_group, "replace_modify")
        self.assertEqual(output.task_profile.input_mode, "single_image")
        self.assertEqual(set(output.signature_result.signature.to_dict()), set(SIGNATURE_AXES))
        self.assertEqual(len(output.task_analysis.atomic_goals), 1)
        serialized = json.dumps(output.task_analysis.to_dict())
        self.assertNotIn("base64", serialized.casefold())

    def test_signature_rejects_invalid_need_contract(self) -> None:
        valid = {
            axis: {"level": "low", "rationale": "needed", "confidence": 1.0}
            for axis in SIGNATURE_AXES
        }
        valid["verification_need"]["focus"] = ["visual_quality"]
        missing = dict(valid)
        missing.pop("reasoning_need")
        with self.assertRaises(ValueError):
            SignatureResult.from_profiler_dict(missing)
        invalid_level = {key: dict(value) for key, value in valid.items()}
        invalid_level["target_grounding_need"]["level"] = "extreme"
        with self.assertRaises(ValueError):
            SignatureResult.from_profiler_dict(invalid_level)
        invalid_focus = {key: dict(value) for key, value in valid.items()}
        invalid_focus["verification_need"]["focus"] = ["unknown_focus"]
        with self.assertRaises(ValueError):
            SignatureResult.from_profiler_dict(invalid_focus)

    def test_retry_is_bounded(self) -> None:
        class Invalid:
            name = "invalid"
            last_usage = {}
            calls = 0

            def think_json_messages(self, messages):
                del messages
                self.calls += 1
                return {}

        backend = Invalid()
        with self.assertRaises(ProfileValidationError):
            TaskProfiler(backend, max_retries=2, recover_on_failure=False).profile(request())
        self.assertEqual(backend.calls, 3)

    def test_bucket_has_only_three_deterministic_keys(self) -> None:
        output = TaskProfiler(FakeVLMBackend(), max_retries=0).profile(request())
        bucketizer = ProfileBucketizer()
        first = bucketizer.bucketize(output.task_profile)
        second = bucketizer.bucketize(output.task_profile)
        self.assertEqual(first, second)
        self.assertEqual(
            first.keys(),
            {
                "family_operation": "family_operation.object_edit.replace_modify",
                "family": "family.object_edit",
                "global": "global.*",
            },
        )
        self.assertNotIn("recolor", first.family_operation)

    def test_multi_image_missing_edit_base_records_fallback_ambiguity(self) -> None:
        class MissingBase(FakeVLMBackend):
            def think_json_messages(self, messages):
                payload = super().think_json_messages(messages)
                system = str(messages[0].get("content") or "")
                if "one-shot task analyzer" in system:
                    for role in payload["task_analysis"]["image_roles"]:
                        role["role"] = "appearance_reference"
                return payload

        output = TaskProfiler(MissingBase(), max_retries=0).profile(
            request("multi-role-fallback", image_count=2)
        )
        base = next(
            item for item in output.task_analysis.image_roles if item.role == "edit_base"
        )
        self.assertEqual(base.image_id, "img_0")
        self.assertEqual(base.confidence, 0.25)
        self.assertTrue(
            any(item.kind == "image_role" for item in output.task_analysis.ambiguities)
        )


if __name__ == "__main__":
    unittest.main()
