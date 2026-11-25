"""Read official task rubrics without changing their scoring anchors."""
import re

from harnessedit.benchmarks.imgedit.scoring import CATEGORIES
from harnessedit.common.paths import digest, read_json


def axes(prompt):
    example = prompt.split("Example Response Format:", 1)[1]
    names = re.findall(r"^([^\n:]+): A number from 1 to 5\.", example, re.MULTILINE)
    if len(names) != 3:
        raise ValueError("ImgEdit rubric must name exactly three score axes")
    return names


def load_prompts(path):
    prompts = read_json(path)
    if not isinstance(prompts, dict) or set(prompts) != set(CATEGORIES):
        raise ValueError("ImgEdit Basic requires the nine official task rubrics")
    for name, prompt in prompts.items():
        if not isinstance(prompt, str) or "<edit_prompt>" not in prompt:
            raise ValueError(f"ImgEdit rubric {name} lacks the editing instruction placeholder")
        axes(prompt)
        if "second and third score should no higher than first score" not in prompt:
            raise ValueError(f"ImgEdit rubric {name} lacks the official score relationship")
    return prompts, digest(path.read_bytes())
