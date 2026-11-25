"""Input-grounded consistency checks for the eight capability needs."""
from __future__ import annotations

import re
from dataclasses import replace

from harnessedit.schemas import (
    Ambiguity,
    InformationGap,
    Need,
    ReasoningRequirement,
    SignatureResult,
    TaskAnalysis,
    TaskProfile,
    TaskRequest,
    VerificationNeed,
)


def calibrate_needs(
    request: TaskRequest,
    profile: TaskProfile,
    analysis: TaskAnalysis,
    signature: SignatureResult,
) -> tuple[TaskAnalysis, SignatureResult]:
    """Raise concrete omitted risks, never from benchmark labels or reference answers.

    Rules are deliberately narrow. They do not discover visual facts or invent
    geometry, and a model's memory is not treated as supplied task evidence.
    """
    original = signature.signature
    updates: dict[str, Need] = {}
    focus = list(original.verification_need.focus)

    def raise_need(axis: str, reason: str, level: str = "medium") -> None:
        need = updates.get(axis, getattr(original, axis))
        if need.value >= {"medium": 2, "high": 3}[level]:
            return
        updates[axis] = Need(level, reason, max(.65, min(.9, need.confidence)))

    text = request.text_instruction
    analysis = _reasoning_requirements(text, analysis)
    kinds_of_reasoning = analysis.reasoning_kinds
    if kinds_of_reasoning:
        raise_need("reasoning_need", "Target result must be inferred: " + ", ".join(sorted(kinds_of_reasoning)))
        if kinds_of_reasoning & {"relation_arrangement", "part_assembly", "rule_solution"}:
            focus.append("spatial_relation" if "rule_solution" not in kinds_of_reasoning else "instruction_following")
    unquoted = re.sub(r'["\'“‘][^"\'”’]*["\'”’]', "", text)
    risk_text = " ".join(
        [
            text,
            *analysis.risk_notes,
            *(item.description for item in analysis.ambiguities),
        ]
    )
    kinds = {item.kind.casefold() for item in analysis.ambiguities}
    explicit_instance = re.search(
        r"\b(third|fourth|leftmost|rightmost|second from|one behind|among identical)\b|第[二三四五六]|最左|最右|相同.+(?:其中|那个)",
        unquoted, re.I)
    if kinds.intersection(
        {"target", "instance", "attribute_binding", "reference"}
    ) or explicit_instance:
        raise_need(
            "target_grounding_need",
            "Explicit instance/relational or attribute-binding ambiguity.",
        )
        focus.append("target_identity")
        if explicit_instance and not kinds.intersection({"target", "instance", "attribute_binding", "reference"}):
            analysis = replace(analysis, ambiguities=[*analysis.ambiguities,
                Ambiguity("instance", "Explicit instance selection: " + explicit_instance.group(0),
                          [g.goal_id for g in analysis.atomic_goals])])

    # Generic risk prose is not evidence of a requested physical consequence.
    effect_text = re.split(r"\b(?:keep|preserve|maintain)\b|保持", unquoted, maxsplit=1, flags=re.I)[0]
    if not effect_text.strip():
        effect_text = unquoted
    physical = bool(
        re.search(
            r"\b(shadows?|reflections?|occlusions?|contacts?|cast light|background fill|exposed background)\b|阴影|倒影|反射|遮挡|接触|补全背景",
            effect_text,
            re.I,
        )
    )
    removal = profile.task_family in {
        "object_edit",
        "portrait_edit",
        "scene_environment",
    } and any(
        goal.operation.casefold() in {"remove", "delete", "erase"}
        for goal in analysis.atomic_goals
    )
    physical = physical or bool(removal and re.search(
        r"\b(shadows?|reflections?|occlusions?)\b|阴影|反射|遮挡", text, re.I))
    if physical or any(goal.depends_on for goal in analysis.atomic_goals):
        raise_need(
            "reasoning_need",
            "Physical side effects, background completion or explicit goal dependencies.",
        )
        focus.append("scene_logic")
    if physical:
        raise_need("domain_guidance_need", "Explicit physical-consistency risk.")
    if (not analysis.reasoning_requirements and not physical and analysis.atomic_goals
            and all(g.operation.casefold() in {"modify", "recolor", "remove", "delete", "erase", "add", "replace"}
                    for g in analysis.atomic_goals)):
        updates["reasoning_need"] = Need("low", "The explicit edit already specifies the final state.", .8)

    sensitive_identity = bool(analysis.preserve_mentions) and bool(
        re.search(
            r"\b(identity|facial features|same face|anatomy)\b|身份|五官|同一张脸|面部特征",
            risk_text,
            re.I,
        )
    )
    binding = (
        len(analysis.atomic_goals) > 1
        and updates.get("target_grounding_need", original.target_grounding_need).value
        >= 2
    )
    if sensitive_identity or binding:
        raise_need(
            "constraint_need",
            "Multiple explicit preservation boundaries or sensitive identity/attribute binding.",
        )
    if sensitive_identity or binding:
        raise_need(
            "domain_guidance_need",
            "Identity/form preservation or cross-target attribute-binding risk.",
        )
        focus.append("target_identity")
    if analysis.preserve_mentions and re.search(
        r"\b(watercolor|oil painting|metallic|marble|wooden|material|artistic style)\b|水彩|油画|金属|木纹|材质|画风",
        risk_text,
        re.I,
    ):
        raise_need(
            "domain_guidance_need",
            "Appearance/material change with explicit content-preservation risk.",
        )
        focus.extend(["style", "material"])
    if kinds.intersection({"region", "locality", "small_target"}) or re.search(
        r"\b(tiny target|small target|adjacent objects|narrow region)\b|微小目标|相邻物体|狭窄区域",
        risk_text,
        re.I,
    ):
        raise_need(
            "region_control_need",
            "Explicit small/adjacent-region preservation risk; no geometry inferred.",
        )
    elif original.region_control_need.value >= 2:
        updates["region_control_need"] = Need("low", "Local editing alone does not require extra region control.", .8)

    requirements = analysis.requirements
    changes = requirements.get("text_changes", [])
    counts = requirements.get("counts", [])
    relations = requirements.get("relations", [])
    from harnessedit.router.candidate_policy import structure_needed
    layout = structure_needed(analysis, unquoted)
    if layout:
        raise_need(
            "structure_control_need",
            "Explicit complex text layout, alignment, path or multi-object geometry.",
            "high",
        )
    elif original.structure_control_need.value >= 2:
        updates["structure_control_need"] = Need("low", "No precise multi-object or text-layout deliverable.", .8)
    if changes:
        focus.append("text_accuracy")
    if counts:
        focus.append("count")
    if relations or layout:
        focus.append("spatial_relation")

    gaps = list(analysis.unresolved_gaps)
    fact = re.search(
        r"\b(host city of|date (?:of|when)|date [^.;!?]{0,120}(?:landed|launched|released|founded|started)|(?:start|end|release|launch|landing) (?:date|time)|name of .{0,100}(?:launched|discovered)|(?:who|when|where) (?:is|was|did|will)|latest (?:price|schedule|specification))\b|主办城市|举办城市|何时|什么时候|截止日期|开始时间|发射日期|登陆日期|最新价格",
        unquoted,
        re.I,
    )
    if fact:
        # A remembered answer must not become a mandatory literal before Search.
        unsupported = [
            item
            for item in changes
            if item.get("new_text")
            and item["new_text"].casefold() not in text.casefold()
        ]
        if unsupported:
            analysis = replace(
                analysis,
                requirements={
                    **requirements,
                    "text_changes": [
                        item for item in changes if item not in unsupported
                    ],
                },
            )
            if len(analysis.atomic_goals) == 1:
                analysis = replace(
                    analysis,
                    atomic_goals=[
                        replace(analysis.atomic_goals[0], desired_change=text)
                    ],
                )
    if fact and not gaps:
        goal_id = (
            analysis.atomic_goals[0].goal_id if len(analysis.atomic_goals) == 1 else ""
        )
        gaps.append(
            InformationGap(
                "fact",
                "Verify the requested fact from a reliable external source: "
                + unquoted.strip(),
                goal_id,
                "",
                "text",
            )
        )
    # Only NEW named entities, not recoloring an already visible named object.
    entity = re.search(
        r"\b(?:replace|swap|change)\b.+?\b(?:with|into)\s+(.+)|\badd\s+(.+)|(?:替换为|换成|改成|添加)\s*(.+)",
        text,
        re.I,
    )
    if entity and not gaps and profile.task_family != "text_graphics":
        operation_prefix = re.split(
            r"\b(?:with|into)\b", entity.group(0), maxsplit=1, flags=re.I
        )[0]
        literal_edit = bool(changes) and bool(
            re.search(
                r"\b(text|word|caption|title|slogan|letters)\b|文字|文本|字样",
                operation_prefix,
                re.I,
            )
        )
        phrase = next(value for value in entity.groups() if value)
        phrase = re.split(
            r"\.(?=\s*(?:Keep|Preserve|Maintain)\b|$)|[。；\n]|\b(?:Keep|Preserve|Maintain)\b",
            phrase,
            maxsplit=1,
            flags=re.I,
        )[0].strip()
        phrase = re.split(
            r"\b(?:on|in|at|with its|with their)\b", phrase, maxsplit=1, flags=re.I
        )[0].strip()
        named = re.findall(
            r"(?<![A-Za-z0-9])(?:[A-Z][a-z]+|[A-Za-z]+\d[\w-]*|[A-Z]{2,})(?![A-Za-z0-9])",
            phrase,
        )
        ordinary = {
            "red",
            "blue",
            "green",
            "white",
            "black",
            "yellow",
            "rgb",
            "suv",
            "png",
            "jpeg",
            "svg",
            "pdf",
            "text",
            "a",
            "an",
            "circle",
            "square",
            "triangle",
            "rectangle",
            "cup",
            "bottle",
            "tree",
            "flower",
            "bird",
            "cat",
            "dog",
            "book",
        }
        named = [word for word in named if word.casefold() not in ordinary]
        if literal_edit:
            named = []
        references = [
            role
            for role in analysis.image_roles
            if role.role
            in {"appearance_reference", "identity_reference", "content_source"}
        ]
        supplied = any(
            any(word.casefold() in role.description.casefold() for word in named)
            for role in references
        )
        if (
            not supplied
            and references
            and len(analysis.atomic_goals) == 1
            and re.search(r"reference image|参考图", text, re.I)
        ):
            supplied = True
        if named and not supplied:
            goal_id = (
                analysis.atomic_goals[0].goal_id
                if len(analysis.atomic_goals) == 1
                else ""
            )
            gaps.append(
                InformationGap(
                    "visual_reference",
                    "Obtain a recognizable visual reference for the requested new named entity.",
                    goal_id,
                    phrase,
                    "image",
                )
            )
    internal = {"target", "location", "coordinates", "geometry", "rule_solution", "reasoning", "perception"}
    internal_only = bool(gaps) and all(gap.kind.casefold() in internal for gap in gaps)
    gaps = [gap for gap in gaps if gap.kind.casefold() not in internal]
    analysis = replace(analysis, unresolved_gaps=gaps)
    # The model audits general knowledge dependencies; this only repairs a missing
    # typed gap when its own Evidence assessment, or an explicit specialist cue,
    # identifies a checkable dependency. Never insert a remembered answer.
    specialist = re.search(
        r"\b(?:chemical reaction|acid|alkali|pH|litmus|sodium|scientific principle|cultural tradition|"
        r"religious custom|traditional festival|medical condition|species characteristic)\b|"
        r"化学反应|酸碱|指示剂|文化习俗|传统节日|医学病症|物种特征", unquoted, re.I)
    supplied = bool(re.search(r"\b(?:provided explanation|supplied facts|the answer is|use exactly)\b|"
                             r"已提供的说明|答案是|严格使用", text, re.I))
    if not gaps and not supplied and not internal_only and (original.external_evidence_need.value >= 2 or specialist):
        kind = "domain_principle" if specialist else "fact"
        gaps.append(InformationGap(kind, "Verify the task-dependent external premise: " + unquoted.strip(),
                                   analysis.atomic_goals[0].goal_id, "", "text"))
        if original.external_evidence_need.value >= 2:
            focus.append("instruction_following")
    if gaps:
        analysis = replace(analysis, unresolved_gaps=gaps)
        critical = any(gap.kind in {"fact", "current_fact", "visual_reference", "entity_reference"} for gap in gaps)
        raise_need(
            "external_evidence_need",
            "Required external fact/entity appearance is not supplied by task inputs.",
            "high" if critical else "medium",
        )
    elif original.external_evidence_need.value >= 2:
        updates["external_evidence_need"] = Need("low", "The premise is supplied, or the gap is input-internal rather than external.", .8)
        analysis = replace(analysis, unresolved_gaps=[])

    if (
        any(need.value >= 2 for need in updates.values())
        or changes
        or counts
        or relations
    ):
        verification = original.verification_need
        updates["verification_need"] = VerificationNeed(
            verification.level if verification.value >= 2 else "medium",
            verification.rationale
            if verification.value >= 2
            else "Independently check explicit task requirements and preservation boundaries.",
            verification.confidence,
            list(dict.fromkeys(focus)),
        )
    elif set(focus) != set(original.verification_need.focus):
        updates["verification_need"] = replace(
            original.verification_need, focus=list(dict.fromkeys(focus))
        )
    return analysis, SignatureResult(replace(original, **updates))


def _reasoning_requirements(text: str, analysis: TaskAnalysis) -> TaskAnalysis:
    """Backstop explicit inference requests; never infer an answer or benchmark label."""
    patterns = {
        "state_prediction": (r"\b(?:years?|months?|hours?|days?|minutes?) (?:later|ago)\b|\bafter (?:being |a |an |one |two |three |ten |\d)[^.;!?]{0,90}\b(?:years?|months?|hours?|days?)\b|多年后|年后|小时后|进化|老化", ["requested state and its necessary visible consequences"]),
        "causal_effect": (r"\b(?:after|if|when)[^.;!?]{0,70}\b(?:bitten|roasted|burned|crumpled|broken|melted|cut in half|hits|washed)\b|燃烧后|融化后|压扁|切成两半", ["requested causal effects"]),
        "view_transform": (r"\b(?:top|left|right|front|back|rear|side|bottom)[ -]view\b|\bview (?:from above|from below)\b|俯视|仰视|左视图|右视图|正视图|后视图", ["viewpoint", "visible surfaces", "resulting occlusion"]),
        "part_assembly": (r"\b(?:assemble[ds]?|assembling|fully assembled|combining these shapes|combine these parts)\b|组装|拼装|组合这些部件", ["requested part connections and arrangement"]),
        "relation_arrangement": (r"\b(?:stacks?|stacking|arrange[ds]?)\b[^.;!?]{0,120}\b(?:order|layers|bottom|top|largest|smallest)\b|按.+顺序|从大到小|从下到上", ["requested arrangement and necessary occlusion"]),
        "rule_solution": (r"\b(?:solve|solution|shortest path|maze|correct answer|satisfy the equation|question mark|complete the pattern)\b|解迷宫|最短路径|正确答案|满足等式|问号|解题", ["solution marks or requested answer"]),
    }
    reasoning = list(analysis.reasoning_requirements)
    existing = {(item.goal_id, item.kind) for item in reasoning}
    for goal in analysis.atomic_goals:
        source = text if len(analysis.atomic_goals) == 1 else goal.desired_change
        unquoted = re.sub(r'["\'“‘][^"\'”’]*["\'”’]', "", source)
        for kind, (pattern, changes) in patterns.items():
            match = re.search(pattern, unquoted, re.I)
            if match and (goal.goal_id, kind) not in existing:
                reasoning.append(ReasoningRequirement(goal.goal_id, kind,
                    "Infer the requested final state or solution: " + goal.desired_change,
                    "Explicit input: " + match.group(0), changes))
                existing.add((goal.goal_id, kind))
    return replace(analysis, reasoning_requirements=reasoning)
