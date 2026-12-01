from __future__ import annotations

import io
from typing import Any


class FakeVLMBackend:
    """Deterministic backend for offline demos and unit-test fixtures."""

    name = "deterministic_fake_vlm"

    def __init__(self, *, verify_pass: bool = True) -> None:
        self.verify_pass = verify_pass
        self.evidence_gap = ""
        self.last_usage = {"prompt_tokens": 32, "completion_tokens": 24, "total_tokens": 56}

    def think_json_messages(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        self.last_usage = {"prompt_tokens": 32, "completion_tokens": 24, "total_tokens": 56}
        system = str(messages[0].get("content") or "") if messages else ""
        if "Jointly distill the supplied task-family evidence" in system:
            import json
            payload = json.loads(messages[1]["content"])
            guidance = {
                "Reason": "Use the saved solved goal results to specify the target state; retain unresolved goals explicitly.",
                "GroundTarget": "Use the confirmed image role and target binding; retain ambiguity when binding is uncertain.",
                "AssembleInput": "Keep the established edit base and use the reference only for its assigned target properties.",
                "ConsultSkill": "Bind the observed skill instructions to the matching task risk and preserve its stated boundaries.",
                "Constrain": "Apply the observed change while retaining the stated preservation boundaries.",
                "ConstructStructure": "Use the delivered structure only for its resolved layout relations.",
                "Verify": "Check the known target state and repair only within the existing budget.",
            }
            principles = []
            for method in payload.get("method_catalog", []):
                if method not in guidance:
                    continue
                principles.append({"method": method,
                    "required_methods": [method],
                    "evidence_keys": payload["method_evidence"][method],
                    "counterexample_keys": [],
                    "comparison_keys": [pair["comparison_key"] for case in payload["evidence"]
                        for pair in case["comparisons"] if pair["left"] in payload["method_evidence"][method]
                        or pair["right"] in payload["method_evidence"][method]],
                    "conditions": "The case contains an observed method artifact and identifiable input roles.",
                    "guidance": guidance[method],
                    "exceptions": "Do not apply when the required artifact or input role is missing."})
                if len(principles) >= payload.get("max_principles", 8):
                    break
            return {"principles": principles}
        if "Consolidate similar principles from one task family" in system:
            import json
            payload = json.loads(messages[1]["content"])
            candidates = payload.get("candidates", [])
            if not candidates:
                return {"principles": []}
            first = candidates[0]
            return {"principles": [{"source_candidates": [row["candidate_key"] for row in candidates],
                "conditions": first["conditions"], "guidance": first["guidance"],
                "exceptions": first["exceptions"]}]}
        if "one-shot task analyzer" in system:
            user_content = messages[1].get("content", []) if len(messages) > 1 else []
            image_count = sum(
                isinstance(item, dict) and item.get("type") == "image_url"
                for item in (user_content if isinstance(user_content, list) else [])
            )
            image_count = max(1, image_count)
            roles = [
                {
                    "image_id": f"img_{index}",
                    "role": "edit_base" if index == 0 else "appearance_reference",
                    "description": "the image to edit" if index == 0 else "ordered reference image",
                    "confidence": 1.0,
                }
                for index in range(image_count)
            ]
            payload = {
                "task_profile": {
                    "task_family": "object_edit",
                    "operation_group": "replace_modify",
                    "input_mode": "single_image"
                    if image_count == 1
                    else "multi_image_reference",
                    "confidence": {
                        "task_family": 1.0,
                        "operation_group": 1.0,
                        "input_mode": 1.0,
                    },
                    "open_set_reason": None,
                },
                "task_analysis": {
                    "atomic_goals": [
                        {
                            "goal_id": "g1",
                            "operation": "modify",
                            "target": "left blue square",
                            "desired_change": "change it to red",
                            "depends_on": [],
                        }
                    ],
                    "target_mentions": ["left blue square"],
                    "explicit_constraints": ["keep position and size unchanged"],
                    "preserve_mentions": ["right green circle", "white background"],
                    "ambiguities": [],
                    "risk_notes": ["avoid changing the right shape"],
                    "unresolved_gaps": (
                        [
                            {
                                "kind": "fact",
                                "description": self.evidence_gap,
                                "required_for": "g1",
                                "modality": "text",
                            }
                        ]
                        if self.evidence_gap
                        else []
                    ),
                    "image_roles": roles,
                    "reasoning_requirements": [],
                },
                "task_signature": {
                    "target_grounding_need": _need(
                        "low", "The target is spatially explicit."
                    ),
                    "reasoning_need": _need(
                        "medium", "A local-edit consequence check helps."
                    ),
                    "constraint_need": _need(
                        "medium", "Non-target content must be preserved."
                    ),
                    "external_evidence_need": _need(
                        "none", "No outside facts are needed."
                    ),
                    "domain_guidance_need": _need(
                        "medium", "Attribute binding is useful."
                    ),
                    "region_control_need": _need(
                        "high", "The edit is spatially local."
                    ),
                    "structure_control_need": _need(
                        "medium", "A simple geometric guide can help."
                    ),
                    "verification_need": {
                        **_need(
                            "medium",
                            "The recolor and preservation are directly checkable.",
                        ),
                        "focus": [
                            "instruction_following",
                            "non_target_preservation",
                            "visual_quality",
                        ],
                    },
                },
            }
            return payload

        if "Explain how applicable experience helps" in system:
            import json
            context = json.loads(next(item["text"] for item in messages[1]["content"] if item.get("type") == "text"))
            memory = json.loads(context.get("memory") or "{}")
            return {"decision_reason": "fixture applicable editing method",
                "matched_case_ids": [row["case_id"] for row in memory.get("cases", [])][:1],
                "matched_rule_ids": [row["rule_id"] for row in memory.get("principles", [])][:1],
                "execution_guidance": ""}
        if "Select an image-editing workflow" in system:
            import json
            value = messages[1]["content"]
            context = json.loads(next(item["text"] for item in value if item.get("type") == "text"))
            names = {row["name"] for row in context["candidates"]}
            name = getattr(self, "proposal_workflow", context["prior_recommendation"])
            return {"selected_workflow": name if name in names else context["prior_recommendation"],
                "decision_basis": "mixed" if context["case_ids"] or context["rule_ids"] else "task",
                "decision_reason": "fixture observed editing method", "matched_rule_ids": context["rule_ids"][:1],
                "matched_case_ids": context["case_ids"][:1], "execution_guidance": ""}
        if "Plan internet retrieval" in system:
            import json

            content = messages[1]["content"]
            text = (
                content
                if isinstance(content, str)
                else next(
                    item["text"] for item in content if item.get("type") == "text"
                )
            )
            context = json.loads(text)
            return {
                "plans": [
                    {
                        "gap_index": index,
                        "query": " ".join(
                            value
                            for value in (gap.get("entity", ""), gap["description"])
                            if value
                        ),
                        "modality": gap.get("suggested_modality") or "text",
                        "entity": gap.get("entity", ""),
                        "reason": "close the explicit analyzer gap",
                    }
                    for index, gap in enumerate(context["unresolved_gaps"])
                ]
            }
        if "Validate search evidence" in system:
            import json

            content = messages[1]["content"]
            text = (
                content
                if isinstance(content, str)
                else next(
                    item["text"] for item in content if item.get("type") == "text"
                )
            )
            rows = json.loads(text.split("Candidates: ", 1)[1])
            return {
                "candidates": [
                    {
                        "index": row["index"],
                        "relevant": True,
                        "confidence": 0.99,
                        "supported_text": row["content"],
                        "reason": "deterministic fake",
                    }
                    for row in rows
                ]
            }
        if "Ground image-edit targets" in system:
            return {
                "bindings": [
                    {
                        "goal_id": "g1",
                        "image_id": "img_0",
                        "target": "left blue square",
                        "region_description": "left half, centered vertically",
                        "bbox": [0.1, 0.25, 0.4, 0.75],
                        "point": [0.25, 0.5],
                        "confidence": 0.98,
                    }
                ],
                "unbound_goal_ids": [],
            }
        if "Solve the requested image-edit target" in system:
            import json
            content = messages[1]["content"]
            text = next(item["text"] for item in content if item.get("type") == "text")
            context = json.loads(text.split("Context: ", 1)[1])
            return {
                "goal_results": [{"goal_id": goal_id, "status": "unresolved",
                                  "conclusion": "Offline fixture does not solve this visual problem.",
                                  "required_changes": [], "requirements": {}}
                                 for goal_id in sorted({item["goal_id"] for item in context["task_analysis"].get("reasoning_requirements", [])})],
                "necessary_effects": [],
                "assumptions": [],
                "rejected_speculation": ["No lighting or geometry rewrite is needed."],
            }
        if "Build an image-edit ConstraintSet" in system:
            return {
                "require": ["Change only the left blue square to red."],
                "preserve": [
                    "Keep the right green circle, geometry, positions, sizes, and white background unchanged."
                ],
                "free": ["Minor antialiasing at the edited boundary."],
                "forbidden_changes": ["Do not move, resize, add, remove, or restyle other content."],
                "conflicts": [],
            }
        if "Select editing skills from the supplied manifest" in system:
            import json

            context = json.loads(messages[1]["content"])
            analysis = context["task_analysis"]
            requirements = analysis.get("requirements", {})
            kinds = {item["kind"] for item in analysis.get("reasoning_requirements", [])}
            if "view_transform" in kinds:
                name = "viewpoint_geometry"
            elif "part_assembly" in kinds:
                name = "component_assembly"
            elif "rule_solution" in kinds:
                name = "rule_solution"
            elif kinds & {"state_prediction", "causal_effect"}:
                name = "state_evolution"
            elif requirements.get("text_changes"):
                name = "text_rendering"
            elif requirements.get("counts"):
                name = "quantity_counting"
            elif requirements.get("relations"):
                name = "spatial_layout"
            elif context["task_profile"]["task_family"] == "portrait_edit":
                name = "identity_form_preservation"
            elif context["task_profile"]["task_family"] == "appearance_style":
                name = "style_appearance_consistency"
            else:
                name = "attribute_binding"
            available = {item["skill_id"] for item in context["manifest"]}
            return {
                "skills": [name] if name in available else [],
                "rationale": "prevent edit attributes from leaking to preserved content",
            }
        if "Assemble a concise instruction" in system:
            import json

            content = messages[1]["content"]
            text = next(item["text"] for item in content if item.get("type") == "text")
            context = json.loads(text)
            parts = [context["instruction"], "Edit Image 1 only; preserve all unrequested content."]
            for item in context.get("evidence", []):
                if item["kind"] == "text":
                    parts.append(item["content"])
            if context.get("structure"):
                parts.append(context["structure"]["render_prompt"])
            parts.extend(context.get("verified_corrections", []))
            return {
                "rewritten_prompt": " ".join(parts),
                "negative_prompt": "over-editing, moved objects, resized objects, changed background",
            }
        if "Verify one image-edit execution" in system:
            import json

            passed = self.verify_pass
            context = json.loads(next(item["text"] for item in messages[1]["content"] if item.get("type") == "text"))
            return {
                "checks": [
                    {
                        "check_id": item["check_id"],
                        "passed": passed if item["check_id"].startswith("goal:") else True,
                        "confidence": 1.0,
                        "rationale": "deterministic fake",
                    }
                    for item in context["checklist"]
                ],
                "summary": "passed" if passed else "target color did not change",
                "edit_instruction": "Preserve the current correct edit and all unrelated content." if passed
                                    else "Correct the target color while preserving all other current content.",
            }
        if "Evaluate one image edit" in system:
            return {
                "edit_success": 0.95,
                "preservation": 0.98,
                "visual_quality": 0.96,
                "task_specific_scores": {"target_identity": 0.98},
                "evaluator_confidence": 0.99,
                "failure_tags": [],
                "failure_stage": None,
                "rationale": "The local color edit succeeded and non-target content stayed stable.",
            }
        raise ValueError(f"fake VLM received unknown system prompt: {system[:160]}")

    def think_json_schema_messages(self, messages, schema, *, name):
        return self.think_json_messages(messages)


class FakeGeneratorBackend:
    name = "qwen_image2.1"
    supports_reference = True
    supports_multi_image = True
    last_retry_count = 0

    def generate(
        self,
        prompt: str,
        source_image: bytes,
        references: list[str] | None = None,
        seed: int | None = None,
        params: dict[str, Any] | None = None,
    ) -> bytes:
        del prompt, references, seed, params
        from PIL import Image, ImageDraw

        with Image.open(io.BytesIO(source_image)) as opened:
            image = opened.convert("RGB")
        draw = ImageDraw.Draw(image)
        width, height = image.size
        draw.rectangle(
            (int(width * 0.10), int(height * 0.25), int(width * 0.40), int(height * 0.75)),
            fill=(220, 35, 35),
        )
        output = io.BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()


class FakeSearchBackend:
    name = "deterministic_fake_search"

    def text(self, query: str, *, top_k: int) -> list[dict[str, str]]:
        return [
            {
                "title": "Deterministic evidence",
                "snippet": f"Reference context for: {query[:80]}",
                "source": self.name,
                "source_url": "https://example.invalid/evidence",
            }
        ][:top_k]

    def image(self, query: str, *, top_k: int) -> list[dict[str, str]]:
        del query, top_k
        return []


class FakeStructureBackend:
    name = "deterministic_fake_structure"
    last_usage = {"prompt_tokens": 16, "completion_tokens": 32, "total_tokens": 48}

    def think_json(
        self, prompt: str, images: list[bytes] | None = None
    ) -> dict[str, Any]:
        from PIL import Image

        if "sparse LayoutSpec" in prompt:
            import json
            spec, _ = json.JSONDecoder().raw_decode(prompt.split("EDIT CONTEXT:\n", 1)[1])
            nodes = []
            for goal in spec["goals"]:
                count = spec["required_instance_counts"].get(goal["goal_id"], 1)
                texts = [t["new_text"] for t in spec["requirements"]["text_changes"]
                         if t["goal_id"] == goal["goal_id"] and t.get("new_text")]
                if texts:
                    nodes.extend({"goal_id": goal["goal_id"], "kind": "text", "name": goal["target"],
                        "box": [.1, .1 + index * .15, .8, .1], "exact_text": text}
                        for index, text in enumerate(texts))
                else:
                    nodes.extend({"goal_id": goal["goal_id"], "kind": "ellipse", "name": goal["target"],
                        "box": [.05 + index * .9 / count, .25, .8 / count, .4]}
                        for index in range(count))
            return {"layout_spec": {"nodes": nodes}}

        if not images:
            raise ValueError("fake structure backend requires the edit base")
        with Image.open(io.BytesIO(images[0])) as opened:
            width, height = opened.size
        code = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
            f'<rect x="{width * 0.1:.2f}" y="{height * 0.25:.2f}" '
            f'width="{width * 0.3:.2f}" height="{height * 0.5:.2f}" '
            'fill="none" stroke="#ff0000" stroke-width="3"/></svg>'
        )
        return {
            "reasoning": ["Represent the requested edit with one aligned box."],
            "sketch_type": "svg",
            "records": [
                {
                    "id": "g1",
                    "kind": "entity",
                    "name": "edited target",
                    "count": 1,
                    "details": "left target region",
                }
            ],
            "code": code,
            "render_prompt": "Follow the box for the requested target layout only.",
        }


def _need(level: str, rationale: str) -> dict[str, Any]:
    return {"level": level, "rationale": rationale, "confidence": 1.0}
