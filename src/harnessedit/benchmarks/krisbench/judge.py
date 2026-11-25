"""Official five image-role protocols scored by the dedicated Judge pool."""
from __future__ import annotations

import json
import re

from harnessedit.judging.cache import CachedJudge
from harnessedit.benchmarks.krisbench.scoring import PATCHES, PROTOCOL_ID, protocol, score

FIELDS = {"VC": "consistency_score", "IF": "instruction_score",
          "VQ": "quality_score", "KP": "knowledge_score"}


def parse_scores(answer, expected):
    """Read explicit score fields only; never extract a score from numbered prose."""
    text = answer.strip()
    if text.casefold().startswith("<think>"):
        if "</think>" not in text.casefold():
            raise ValueError("unfinished Judge reasoning without final scores")
        text = text[text.casefold().index("</think>") + len("</think>"):]

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate Judge field: {key}")
            result[key] = value
        return result

    decoder, candidates = json.JSONDecoder(object_pairs_hook=unique), []
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict) and any(field in value for field in FIELDS.values()):
            candidates.append(value)
    if len(candidates) != 1:
        raise ValueError("KRISBench Judge requires exactly one JSON score object")
    value = candidates[0]
    present = {key for key, field in FIELDS.items() if field in value}
    if present != set(expected):
        raise ValueError(f"KRISBench Judge expected scores {sorted(expected)}, got {sorted(present)}")
    result = {key: value[FIELDS[key]] for key in expected}
    if any(type(item) is not int or not 1 <= item <= 5 for item in result.values()):
        raise ValueError("KRISBench Judge scores must be integers from 1 to 5")
    return result


def dimension_inputs(sample, output, prompts):
    context = sample.evaluation_context
    kind = protocol(context)
    instruction = context.get("original_instruction", sample.instruction)
    args = {"instruct": instruction, "explanation": context.get("explanation", ""),
            "N": context.get("predicted_frame")}
    paths = [*sample.images, output]
    labels = [f"Reference Image {index + 1}:" for index in range(len(sample.images))] + ["Predicted Image:"]
    vc, instruction_prompt = "prompt_consist", "prompt_instruction_following"
    if kind == "temporal":
        frames = context["frame_numbers"]
        combined = [(frame, path, "Reference") for frame, path in zip(frames, sample.images)]
        combined.append((context["predicted_frame"], output, "Generated"))
        combined.sort(key=lambda item: item[0])
        paths = [item[1] for item in combined]
        labels = [f"Frame {frame} ({role}):" for frame, _, role in combined]
        vc, instruction_prompt = "prompt_consist_temporal", "prompt_instruction_temporal"
    elif kind == "multi":
        vc, instruction_prompt = "prompt_consist_multi", "prompt_instruction_multi"
    elif kind == "view":
        instruction_prompt = "prompt_view_instruction_following"
    elif context["source_task"] == "anomaly_correction":
        instruction_prompt = "prompt_abnormal_instruction_following"

    def job(name, fields, images, image_labels):
        contract = {FIELDS[key]: "integer from 1 to 5" for key in fields}
        contract["reasoning"] = "brief visual evidence supporting the scores"
        values = {**args, "explanation": args["explanation"] if name in {
            "prompt_dual_evaluation", "prompt_abnormal_instruction_following"} else ""}
        prompt = prompts[name].format(**values) + (
            "\nOutput contract: return exactly one valid JSON object, with no prose outside it. "
            "Score fields must be JSON integers, not strings. Preserve the rubric above. "
            "Use these fields: " + json.dumps(contract) + "."
        )
        return {"prompt_name": name, "prompt": prompt, "images": images,
                "labels": image_labels, "score_fields": fields}

    jobs = {"VC": job(vc, ("VC",), paths, labels)}
    if kind == "knowledge":
        jobs["IF_KP"] = job("prompt_dual_evaluation", ("IF", "KP"), paths, labels)
    elif kind == "view":
        gt = context.get("ground_truth")
        if gt is None:
            raise ValueError("KRISBench viewpoint Judge requires a GT image")
        jobs["IF"] = job(instruction_prompt, ("IF",), [*paths, gt], [*labels, "Ground Truth Image:"])
    else:
        jobs["IF"] = job(instruction_prompt, ("IF",), paths, labels)
    jobs["VQ"] = job("prompt_quality", ("VQ",), [output], ["Image A (generated):"])
    return jobs


class KRISBenchJudge(CachedJudge):
    benchmark = "krisbench"
    protocol_id = PROTOCOL_ID
    patches = PATCHES

    def inputs(self, sample, output):
        return dimension_inputs(sample, output, self.prompts)

    def parse_answer(self, answer, sample, value):
        return parse_scores(answer, value["score_fields"])

    def summarize(self, sample, raw):
        scores = {}
        for values in raw.values():
            if scores.keys() & values.keys():
                raise ValueError("duplicate metrics in KRISBench Judge cache")
            scores.update(values)
        return score(sample.evaluation_context, scores)
