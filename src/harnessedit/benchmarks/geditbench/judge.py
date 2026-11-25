"""Independent two-image SC and result-only PQ requests, cached per dimension."""
import base64
import io
import json
import math

from PIL import Image

from harnessedit.benchmarks.geditbench.scoring import PATCHES, PROTOCOL_ID, score, validate_scores
from harnessedit.judging.cache import CachedJudge


def parse_scores(answer):
    text = answer.strip()
    if text.startswith("<think>"):
        if "</think>" not in text:
            raise ValueError("GEdit Judge reasoning has no final answer")
        text = text.split("</think>", 1)[1].strip()
    if text.startswith("```") and text.endswith("```"):
        text = text[text.index("\n") + 1:-3].strip()

    def unique(pairs):
        value = {}
        for key, item in pairs:
            if key in value:
                raise ValueError(f"Duplicate GEdit Judge field: {key}")
            value[key] = item
        return value

    payload = json.loads(text, object_pairs_hook=unique)
    if not isinstance(payload, dict):
        raise ValueError("GEdit Judge must return one JSON object")
    return {"score": validate_scores(payload.get("score")), "reasoning": payload.get("reasoning") or ""}


class GEditBenchJudge(CachedJudge):
    benchmark = "geditbench"
    protocol_id = PROTOCOL_ID
    patches = PATCHES

    def __init__(self, backend, prompts, prompt_digest, config):
        config = {"image_area": 512 * 512, **config}
        area = config["image_area"]
        if type(area) is not int or area < 1:
            raise ValueError("GEdit Judge image_area must be a positive integer")
        super().__init__(backend, prompts, prompt_digest, config)

    def inputs(self, sample, output):
        shape = '\nReturn only one JSON object with exactly two integer scores in [0,10]: {"score":[0,0],"reasoning":"brief visual evidence"}.'
        return {
            "SC": {"prompt_name": "tie_SC", "prompt": self.prompts["SC"].replace("<instruction>", sample.instruction)
                   + "\nImage 1 is the original source; Image 2 is its final edited result." + shape,
                   "images": [sample.images[0], output], "labels": ["Source image:", "Edited image:"]},
            "PQ": {"prompt_name": "PQ", "prompt": self.prompts["PQ"]
                   + "\nThe single image is the final edited result." + shape,
                   "images": [output], "labels": ["Edited image:"]},
        }

    def image_url(self, path):
        with Image.open(path) as original:
            image = original.convert("RGB")
            ratio = image.width / image.height
            area = self.config["image_area"]
            width = max(1, int(math.sqrt(area * ratio)))
            height = max(1, int(math.sqrt(area * ratio) / ratio))
            image = image.resize((width, height))
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
        return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    def retry_prompt(self, value, error):
        return value["prompt"] + f"\nCorrect the previous response: {error}. Return the complete JSON object."

    def parse_answer(self, answer, sample, value):
        return parse_scores(answer)

    def summarize(self, sample, raw):
        return score(raw["SC"]["score"], raw["PQ"]["score"])
