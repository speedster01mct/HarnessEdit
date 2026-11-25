"""Load the editing method bound by the input-only candidate builder."""
from dataclasses import replace
from pathlib import Path
import json

from harnessedit.primitives._base import passive_trace
from harnessedit.schemas import SkillGuidance


class ConsultSkill:
    name = "ConsultSkill"

    def __init__(self, skill_bank):
        self.skill_bank = skill_bank

    def __call__(self, state):
        name = state.selected_skill_id
        names = [name] if name else self.skill_bank.infer_names(state.request.text_instruction,
            state.task_profile, state.task_analysis, state.task_signature)[:1]
        skills = self.skill_bank.select(names)
        guidance = [SkillGuidance(skill.name, skill.version, skill.stage, skill.instructions,
            "bound to the current task risk", skill.source_path, skill.description) for skill in skills]
        folder = Path(state.run_dir) / "pe"
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "skill_selection.json"
        selected = [{k: v for k, v in item.to_dict().items() if k != "instructions"} for item in guidance]
        path.write_text(json.dumps({"selection_mode": "bound_method", "selected": selected},
                                  ensure_ascii=False, indent=2) + "\n")
        trace, cost = passive_trace(self.name, input_summary=state.request.text_instruction[:160],
            output_summary=", ".join(s.skill_id for s in guidance) or "no applicable editing method",
            details={"selected": selected, "selection_mode": "bound_method", "selection_path": str(path)})
        return guidance, replace(trace, status="completed" if guidance else "no_op"), cost
