"""One independent, cached two-image call per Basic sample."""
import json

from harnessedit.benchmarks.imgedit.prompts import axes
from harnessedit.benchmarks.imgedit.scoring import PATCHES, PROTOCOL_ID, score
from harnessedit.judging.cache import CachedJudge


def parse_scores(answer):
    text = answer.strip()
    if text.startswith("<think>"):
        if "</think>" not in text:
            raise ValueError("ImgEdit Judge reasoning has no final answer")
        text = text.split("</think>", 1)[1].strip()
    if text.startswith("```json") and text.endswith("```"):
        text = text[7:-3].strip()

    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"duplicate ImgEdit Judge field: {key}")
            value[key] = item
        return value

    payload = json.loads(text, object_pairs_hook=unique)
    if not isinstance(payload, dict):
        raise ValueError("ImgEdit Judge must return one JSON object")
    score(payload.get("scores"))
    return {"scores": payload["scores"], "reason": payload.get("reason") or ""}


class ImgEditJudge(CachedJudge):
    benchmark = "imgedit"
    protocol_id = PROTOCOL_ID
    patches = PATCHES

    def inputs(self, sample, output):
        category = sample.evaluation_context["category"]
        original = self.prompts[category]
        rubric = original.split("Example Response Format:", 1)[0]
        if category == "style":
            rubric = rubric.replace("an input image, a reference style, and the styled result",
                                    "a source image and the edited result; the requested style is in the instruction")
            rubric = rubric.replace("the exemplar", "the requested style")
        elif category == "extract":
            rubric = rubric.replace("an image with the object extracted on a white background",
                                    "a source image and an edited image with the object extracted on a white background")
        rubric = rubric.replace("<edit_prompt>", sample.instruction)
        prompt = rubric + (
            "\nEditing instruction: " + sample.instruction +
            "\nImage 1 is the original source; Image 2 is the final edited result. "
            "There is no third reference image. Return only one JSON object: "
            '{"scores":[1,1,1],"reason":"brief visual evidence"}. '
            "The scores array must contain three integers in [1,5], in this axis order: "
            + json.dumps(axes(original)) + ". Preserve all scoring anchors and score relationships above."
        )
        return {"basic": {"prompt_name": category, "prompt": prompt,
                          "images": [*sample.images, output], "labels": ["Source image:", "Edited image:"]}}

    def retry_prompt(self, value, error):
        return value["prompt"] + f"\nCorrect the previous response: {error}. Return the complete JSON score object."

    def parse_answer(self, answer, sample, value):
        return parse_scores(answer)

    def summarize(self, sample, raw):
        result = score(raw["basic"]["scores"])
        result["axes"] = axes(self.prompts[sample.evaluation_context["category"]])
        return result
