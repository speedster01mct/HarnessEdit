"""Task requirements shared by analysis, input assembly and independent evaluation."""
from __future__ import annotations

import re
from typing import AbstractSet, Any


_QUOTE = r'["\'“‘]([^"\'”’\n]+)["\'”’]'
LITERAL_TEXT = re.compile(r'''"[^"\n]*"|(?<!\w)'[^'\n]*'(?!\w)|“[^”\n]*”|‘[^’\n]*’''')
_NUMBERS = {
    name: index
    for index, name in enumerate(
        ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"),
        1,
    )
}
_NUMBERS.update({"一": 1, "两": 2, "二": 2, "三": 3, "四": 4, "五": 5})


def effective_requirements(analysis: Any, reason: Any = None) -> dict[str, Any]:
    """User requirements win; solver-derived requirements remain separate facts."""
    result = normalize_requirements(analysis.requirements)
    for goal in resolved_goals(reason, analysis):
        for key, rows in normalize_requirements(goal.requirements, {goal.goal_id}).items():
            protected = {_requirement_identity(key, row) for row in result[key]}
            result[key].extend(row for row in rows if _requirement_identity(key, row) not in protected and row not in result[key])
    return result


def _requirement_identity(key: str, row: dict[str, Any]) -> Any:
    if key == "counts":
        return row["goal_id"], row["scope"], row["target"].casefold()
    if key == "relations":
        return row["goal_id"], tuple(sorted((row["target"].casefold(), row["reference"].casefold())))
    return row["goal_id"]


def resolved_goals(reason: Any, analysis: Any = None) -> list[Any]:
    """One source of truth for usable solver answers across all PE consumers."""
    explicit = normalize_requirements(analysis.requirements if analysis else {})

    def conflicts(goal: Any) -> bool:
        for key, rows in normalize_requirements(goal.requirements, {goal.goal_id}).items():
            for row in rows:
                if any(_requirement_identity(key, row) == _requirement_identity(key, user) and row != user
                       for user in explicit[key]):
                    return True
        return False

    return [goal for goal in getattr(reason, "goal_results", []) if goal.status == "solved" and not conflicts(goal)]


def solution_lines(reason: Any, analysis: Any = None) -> list[str]:
    return [f"Goal {goal.goal_id}: {goal.conclusion}. " + "; ".join(goal.required_changes)
            for goal in resolved_goals(reason, analysis)]


def constraint_model_needed(analysis: Any, constraint_need: int = 2, *, remaining: list[Any] | None = None,
                            solved_goal_ids: AbstractSet[str] = frozenset()) -> bool:
    """Spend a model call on ambiguous boundaries and inference, not transcription."""
    return analysis is None or constraint_need >= 3 or bool(
        analysis.ambiguities or any(item.goal_id not in solved_goal_ids for item in analysis.reasoning_requirements)
        or (analysis.unresolved_gaps if remaining is None else remaining)
    )


def simple_constraint_assembly(analysis: Any, constraint_need: int) -> bool:
    return bool(analysis and len(analysis.image_roles) == 1 and
                not constraint_model_needed(analysis, constraint_need))


def remaining_information_gaps(analysis: Any, evidence: list[Any]) -> list[Any]:
    available: dict[int, set[str]] = {}
    for item in evidence:
        for index in item.provenance.get("gap_indices", []):
            available.setdefault(index, set()).add(item.kind)
    return [gap for index, gap in enumerate(analysis.unresolved_gaps)
            if not available.get(index) or (gap.modality == "mixed" and available[index] != {"text", "image"})]


def structure_blocked_goals(analysis: Any, reason: Any = None, evidence=()) -> set[str]:
    """Geometry may compile supported target states; it must never solve missing facts."""
    solved = {goal.goal_id for goal in resolved_goals(reason, analysis)}
    blocked = {item.goal_id for item in analysis.reasoning_requirements if item.goal_id not in solved}
    all_goals = {goal.goal_id for goal in analysis.atomic_goals}
    for gap in remaining_information_gaps(analysis, evidence):
        blocked.update({gap.required_for} if gap.required_for else all_goals)
    blocked.update(goal.goal_id for goal in getattr(reason, "goal_results", []) if goal.status == "unresolved")
    while True:
        dependent = {goal.goal_id for goal in analysis.atomic_goals if blocked.intersection(goal.depends_on)}
        if dependent <= blocked:
            return blocked
        blocked.update(dependent)


def retrieval_only(analysis: Any) -> bool:
    """Retrieval can directly supply these goals; explicit inference still needs Reason."""
    return bool(analysis and analysis.unresolved_gaps) and not (
        analysis.reasoning_requirements or analysis.ambiguities
    ) and all(gap.kind in {"fact", "knowledge", "visual_reference", "appearance"}
              for gap in analysis.unresolved_gaps)


def unique_clauses(values: list[str]) -> list[str]:
    result, seen = [], set()
    for value in values:
        raw = str(value).strip()
        pieces, position = [], 0
        for match in LITERAL_TEXT.finditer(raw):
            pieces.extend((re.sub(r"\s+", " ", raw[position:match.start()]), match[0]))
            position = match.end()
        pieces.append(re.sub(r"\s+", " ", raw[position:]))
        text = "".join(pieces)
        literals = LITERAL_TEXT.findall(text)
        prose = LITERAL_TEXT.sub("<literal>", text)
        key = (re.sub(r"[\s.,;:!，。；：！]+", "", prose).casefold(), tuple(literals))
        if text and key not in seen:
            result.append(text)
            seen.add(key)
    return result


def requirement_sentences(requirements: dict[str, Any]) -> list[str]:
    """Human instructions without internal goal IDs; exact literal strings survive."""
    return [line.split(": ", 1)[1] if ": " in line else line for line in requirement_lines(requirements)]


def compatible_preservation(analysis: Any, clauses: list[str]) -> list[str]:
    """Discard model-added generic restrictions on explicitly allowed transformations."""
    tokens = set()
    if "view_transform" in analysis.reasoning_kinds:
        tokens.update({"camera", "viewpoint", "perspective", "composition", "framing", "occlusion"})
    if analysis.reasoning_kinds & {"part_assembly", "relation_arrangement"}:
        tokens.update({"positions", "geometry", "layout", "occlusion"})
    chinese = []
    if "view_transform" in analysis.reasoning_kinds:
        chinese.extend(["相机", "视角", "镜头", "构图", "遮挡"])
    if analysis.reasoning_kinds & {"part_assembly", "relation_arrangement"}:
        chinese.extend(["位置", "几何", "布局", "遮挡"])
    return [clause for clause in clauses if not any(re.search(r"\b" + token + r"\b", clause, re.I) for token in tokens)
            and not any(token in clause for token in chinese)]


def normalize_requirements(
    value: Any, goal_ids: set[str] | None = None
) -> dict[str, list[dict[str, Any]]]:
    if value is None:
        value = {}
    if not isinstance(value, dict):
        raise ValueError("requirements must be an object")
    result: dict[str, list[dict[str, Any]]] = {}
    for key in ("text_changes", "counts", "relations"):
        rows = value.get(key, [])
        if not isinstance(rows, list):
            raise ValueError(f"requirements.{key} must be a list")
        result[key] = []
        for raw in rows:
            if not isinstance(raw, dict):
                raise ValueError(f"requirements.{key} items must be objects")
            goal_id = str(raw.get("goal_id") or "").strip()
            if goal_ids is not None and goal_id not in goal_ids:
                raise ValueError(f"requirements unknown goal_id: {goal_id}")
            row: dict[str, Any] = {"goal_id": goal_id}
            if key == "text_changes":
                operation = str(raw.get("operation") or "replace").strip().lower()
                if operation not in {"add", "remove", "replace"}:
                    raise ValueError("text change operation must be add/remove/replace")
                row.update(
                    operation=operation,
                    old_text=str(raw.get("old_text") or ""),
                    new_text=str(raw.get("new_text") or ""),
                    layout=str(raw.get("layout") or ""),
                )
                if (
                    operation == "remove"
                    and not row["old_text"]
                    or operation != "remove"
                    and not row["new_text"]
                ):
                    raise ValueError(
                        "text change requires its requested old/new string"
                    )
            elif key == "counts":
                count = raw.get("value")
                scope = str(raw.get("scope") or "final")
                if (
                    isinstance(count, bool)
                    or not isinstance(count, int)
                    or not 0 <= count <= 100
                ):
                    raise ValueError("count value must be an integer in [0,100]")
                if scope not in {"final", "add", "remove"}:
                    raise ValueError("count scope must be final/add/remove")
                row.update(
                    value=count, scope=scope, target=str(raw.get("target") or "objects")
                )
            else:
                row.update(
                    relation=str(raw.get("relation") or "").strip(),
                    target=str(raw.get("target") or "").strip(),
                    reference=str(raw.get("reference") or "").strip(),
                )
                if not row["relation"]:
                    raise ValueError("spatial relation must not be empty")
            if row not in result[key]:
                result[key].append(row)
    return result


def infer_requirements(
    instruction: str, goals: list[Any]
) -> dict[str, list[dict[str, Any]]]:
    """Extract only explicit strings/counts; this is not an annotation or truth oracle."""
    result: dict[str, list[dict[str, Any]]] = {
        "text_changes": [],
        "counts": [],
        "relations": [],
    }
    if not goals:
        return result
    # Single-goal instructions are safe to bind; multi-goal requirements use each goal's own text.
    for goal in goals:
        text = instruction if len(goals) == 1 else str(goal.desired_change)
        quoted = list(re.finditer(_QUOTE, text))
        text_context = bool(re.search(
            r"\b(text|word|words|letters|caption|title|label|sign|slogan|characters|write|reading)\b|文字|文本|标题|标语|写|汉字|字符|字样",
            text + " " + str(goal.target), re.I,
        ))
        if quoted and text_context:
            prefix = text[: quoted[0].start()].casefold()
            old, new, operation = "", "", "add"
            if re.search(r"\b(remove|delete|erase)\b|删除|移除|去掉", prefix):
                old, operation = quoted[0].group(1), "remove"
            elif len(quoted) >= 2 and re.search(
                r"\b(replace|change|modify|switch)\b|替换|改成|改为|换成|修改", text.casefold()
            ):
                old, new, operation = quoted[0].group(1), quoted[1].group(1), "replace"
            elif re.search(
                r"\b(add|write|insert|text|change|replace)\b|文字|文本|写|添加|改成|替换",
                text.casefold(),
            ):
                new = quoted[-1].group(1)
            if old or new:
                layout = (
                    "two lines" if re.search(r"two lines|两行|二行", text, re.I) else ""
                )
                result["text_changes"].append(
                    dict(
                        goal_id=goal.goal_id,
                        operation=operation,
                        old_text=old,
                        new_text=new,
                        layout=layout,
                    )
                )
        number = r"\d{1,2}|" + "|".join(_NUMBERS)
        match = re.search(
            rf"\b(add|insert|remove|delete)\s+(?:exactly\s+)?({number})\s+([^,;.!]+)", text, re.I
        )
        if match:
            raw_number = match.group(2).lower()
            count = int(raw_number) if raw_number.isdigit() else _NUMBERS[raw_number]
            target = re.split(
                r"\s+(?:on|above|below|to|at|in|between)\s+", match.group(3), maxsplit=1
            )[0]
            scope = (
                "remove" if match.group(1).lower() in {"remove", "delete"} else "add"
            )
            result["counts"].append(
                dict(
                    goal_id=goal.goal_id,
                    value=count,
                    scope=scope,
                    target=target.strip(),
                )
            )
        else:
            match = re.search(
                rf"(添加|增加|移除|删除|总共|恰好|保留)\s*({number})\s*(?:个|只|张|块)?\s*([^，。；]+)", text
            )
            if match:
                raw_number = match.group(2)
                count = (
                    int(raw_number) if raw_number.isdigit() else _NUMBERS[raw_number]
                )
                scope = (
                    "add"
                    if match.group(1) in {"添加", "增加"}
                    else "remove"
                    if match.group(1) in {"移除", "删除"}
                    else "final"
                )
                result["counts"].append(
                    dict(
                        goal_id=goal.goal_id,
                        value=count,
                        scope=scope,
                        target=match.group(3).strip(),
                    )
                )
    return result


def merge_requirements(
    primary: dict[str, Any], inferred: dict[str, Any]
) -> dict[str, Any]:
    result = normalize_requirements(primary)
    for key, rows in inferred.items():
        # Explicit literal requirements override conflicting model interpretations of the same goal.
        identities = {row["goal_id"] for row in rows}
        if key == "text_changes":
            result[key] = [
                row for row in result[key] if row["goal_id"] not in identities
            ]
        if key == "counts":
            known = {
                (row["goal_id"], row["scope"], row["target"].casefold()) for row in rows
            }
            result[key] = [
                row
                for row in result[key]
                if (row["goal_id"], row["scope"], row["target"].casefold()) not in known
            ]
        for row in rows:
            if row not in result[key]:
                result[key].append(row)
    return result


def requirement_lines(requirements: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    for item in requirements.get("text_changes", []):
        if item["operation"] == "remove":
            lines.append(
                f"{item['goal_id']}: remove visible text {item['old_text']!r}."
            )
        elif item["operation"] == "replace":
            lines.append(
                f"{item['goal_id']}: replace {item['old_text']!r} with exactly {item['new_text']!r}; do not retain the old text in the edited region."
            )
        else:
            lines.append(
                f"{item['goal_id']}: add exactly the text {item['new_text']!r}."
            )
        if item.get("layout"):
            lines.append(f"{item['goal_id']}: text layout {item['layout']}.")
    for item in requirements.get("counts", []):
        action = {"final": "final total must be", "add": "add", "remove": "remove"}[
            item["scope"]
        ]
        lines.append(
            f"{item['goal_id']}: {action} exactly {item['value']} {item['target']}."
        )
    for item in requirements.get("relations", []):
        lines.append(
            f"{item['goal_id']}: {item['target']} {item['relation']} {item['reference']}."
        )
    return lines
