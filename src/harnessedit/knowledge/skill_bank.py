from __future__ import annotations

import re
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path
from harnessedit.common.paths import project_path
from typing import Any


@dataclass(frozen=True)
class Skill:
    name: str
    version: str
    stage: str
    description: str
    instructions: str
    source_path: str


class SkillBank:
    """Editing skill documents and a lightweight manifest for model selection."""

    def __init__(
        self,
        skills: dict[str, Skill],
        *,
        max_guidance_skills: int = 1,
        guidance_enabled: bool = True,
    ) -> None:
        self.skills = dict(skills)
        self.max_guidance_skills = max(0, min(2, int(max_guidance_skills)))
        self.guidance_enabled = guidance_enabled

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "SkillBank":
        guidance = dict(config.get("guidance_skills", {}) or {})
        enabled = bool(guidance.get("enabled", True))
        items = dict(guidance.get("items", {}) or {}) if enabled else {}
        skills: dict[str, Skill] = {}
        for name, raw in items.items():
            values = dict(raw or {})
            path = Path(str(values.get("source_path") or ""))
            if not path.is_absolute():
                path = project_path(path)
            if not path.is_file():
                raise FileNotFoundError(f"configured editing skill not found: {path}")
            stat = path.stat()
            content = _skill_text(str(path), stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
            instructions = _markdown_section(content, "Instructions")
            description = _markdown_section(content, "Description") or str(
                values.get("description") or ""
            ).strip()
            if not instructions or not description:
                raise ValueError(f"editing skill requires Description and Instructions: {path}")
            skills[str(name)] = Skill(
                name=str(name),
                version=str(values.get("version") or "1.0"),
                stage=str(values.get("stage") or "guidance"),
                description=description,
                instructions=instructions,
                source_path=str(path),
            )
        return cls(
            skills,
            max_guidance_skills=int(guidance.get("max_skills", 1)),
            guidance_enabled=enabled,
        )

    def available(self, stage: str | None = None) -> list[str]:
        return sorted(
            name for name, skill in self.skills.items()
            if stage is None or skill.stage == stage
        )

    def get(self, name: str) -> Skill | None:
        return self.skills.get(name)

    def manifest(self) -> list[dict[str, str]]:
        return [
            {"skill_id": name, "description": self.skills[name].description}
            for name in self.available("guidance")
        ]

    def select(self, names: list[str], stage: str = "guidance") -> list[Skill]:
        if not self.guidance_enabled:
            return []
        selected: list[Skill] = []
        for name in dict.fromkeys(names):
            skill = self.get(name)
            if skill and skill.stage == stage and len(selected) < self.max_guidance_skills:
                selected.append(skill)
        return selected

    def infer_names(self, instruction: str, profile: Any, analysis: Any, signature: Any) -> list[str]:
        """Bind a concrete method from task facts; Need strength affects ranking."""
        if not self.guidance_enabled or self.max_guidance_skills == 0:
            return []
        focus = set(signature.signature.verification_need.focus)
        text = " ".join([instruction, *analysis.target_mentions, *analysis.risk_notes]).casefold()
        requirements = analysis.requirements
        rationale = signature.signature.domain_guidance_need.rationale.casefold()
        candidates = [name for name in self.skills
                      if re.search(r"(?<!\w)" + re.escape(name.casefold()) + r"(?!\w)", rationale)]
        kinds = analysis.reasoning_kinds
        if kinds & {"state_prediction", "causal_effect"}:
            candidates.append("state_evolution")
        if "view_transform" in kinds:
            candidates.append("viewpoint_geometry")
        if "part_assembly" in kinds:
            candidates.append("component_assembly")
        if "rule_solution" in kinds:
            candidates.append("rule_solution")
        if (
            requirements.get("text_changes")
            or profile.task_family == "text_graphics"
            or focus.intersection({"text_accuracy", "typography"})
        ):
            candidates.append("text_rendering")
        if requirements.get("counts") or "count" in focus:
            candidates.append("quantity_counting")
        if (
            requirements.get("relations")
            or profile.task_family == "layout_structure"
            or "spatial_relation" in focus
        ):
            candidates.append("spatial_layout")
        if "target_identity" in focus or re.search(r"identity|facial features|same face|身份|五官", rationale):
            candidates.append("identity_form_preservation")
        if (
            re.search(r"\b(shadow|reflection|occlusion|contact)\b|阴影|反射|遮挡|接触", text)
        ):
            candidates.append("physical_effect_consistency")
        if (
            any(a.kind in {"attribute_binding", "instance", "reference"} for a in analysis.ambiguities)
        ):
            candidates.append("attribute_binding")
        if profile.task_family == "appearance_style" or "style" in focus:
            candidates.append("style_appearance_consistency")
        return [
            name for name in dict.fromkeys(candidates) if name in self.skills
        ][:self.max_guidance_skills]


def _markdown_section(content: str, heading: str) -> str:
    marker = f"## {heading}"
    if marker not in content:
        return ""
    section = content.split(marker, 1)[1]
    if "\n## " in section:
        section = section.split("\n## ", 1)[0]
    return section.strip()


@lru_cache(maxsize=64)
def _skill_text(path, modified, changed, size):
    return Path(path).read_text(encoding="utf-8")
