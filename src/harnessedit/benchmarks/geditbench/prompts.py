"""Read only the four official VIEScore text constants; never execute upstream code."""
import ast

from harnessedit.common.paths import digest

NAMES = ("_context_no_delimit", "_prompts_0shot_two_image_edit_rule",
         "_prompts_0shot_tie_rule_SC", "_prompts_0shot_rule_PQ")


def load_prompts(path):
    constants = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in NAMES:
                    if target.id in constants:
                        raise ValueError(f"Duplicate GEdit rubric constant: {target.id}")
                    value = ast.literal_eval(node.value)
                    if not isinstance(value, str) or not value.strip():
                        raise ValueError(f"Invalid GEdit rubric constant: {target.id}")
                    constants[target.id] = value
    if set(constants) != set(NAMES) or "<instruction>" not in constants[NAMES[2]]:
        raise ValueError("GEdit rubric must contain the four official tie constants and instruction placeholder")
    context, images, sc, pq = (constants[name] for name in NAMES)
    return {"SC": "\n".join((context, images, sc)), "PQ": "\n".join((context, pq))}, digest(path.read_bytes())
