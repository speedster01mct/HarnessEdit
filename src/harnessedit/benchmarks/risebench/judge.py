"""Dimension-wise local Judge, with resumable, content-addressed judgements."""
from __future__ import annotations

import re
import json
from pathlib import Path

from harnessedit.common.samples import BenchmarkSample
from harnessedit.judging.cache import CachedJudge
from harnessedit.benchmarks.risebench.scoring import PATCHES, PROTOCOL_ID, applicable, score


SCORE_FORMAT = ("Give a brief explanation grounded in visible evidence, without quoting scoring examples. "
                "End with exactly one line 'Final Score: N', using a single integer N and no other Final Score labels.")


PARSER_ID = "explicit-final-score"


def score_field(answer: str, logical: bool) -> tuple[int, str]:
    if not isinstance(answer, str):
        raise ValueError("Judge answer must be text")
    text = answer.strip()
    if len(re.findall(r"<think>", text, re.I)) != len(re.findall(r"</think>", text, re.I)):
        raise ValueError("unfinished reasoning, no final score")
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.I | re.S).strip()
    text = "\n".join(line for line in text.splitlines()
                     if not line.lstrip().startswith(">") and not re.match(r"\s*(?:example|示例)\s*[:：]", line, re.I))
    text = text.replace("**", "").replace("`", "").strip()
    allowed = {0, 1} if logical else {1, 2, 3, 4, 5}
    labels = re.findall(r"Final\s+Scores?\s*[:：=]\s*([^\r\n]+)", text, flags=re.I)
    method = "final_score_field"
    if not labels:
        body = re.sub(r"^json\s*", "", text, flags=re.I)
        try:
            value = json.loads(body, object_pairs_hook=lambda pairs: pairs)
        except ValueError:
            value = None
        if body.startswith("{") and isinstance(value, list):
            labels = [str(v) for k, v in value if k.casefold().replace(" ", "_") in {"final_score", "score"}]
            method = "json_final_score"
        elif re.fullmatch(r"[0-5]", text):
            labels, method = [text], "integer_only"
    if not labels:
        raise ValueError("expected an explicit Final Score field or one integer")
    values = []
    for token in labels:
        token = token.strip().rstrip(".!").strip()
        for left, right in (("[[", "]]"), ("[", "]"), ("(", ")")):
            if token.startswith(left) and token.endswith(right):
                token = token[len(left):-len(right)].strip()
                break
        match = re.fullmatch(r"([0-5])(?:\s*/\s*([15]))?", token)
        if (match is None or int(match[1]) not in allowed
                or (match[2] is not None and int(match[2]) != (1 if logical else 5))):
            raise ValueError(f"Final Score must be an integer in {sorted(allowed)}")
        values.append(int(match[1]))
    if len(set(values)) != 1:
        raise ValueError("conflicting Final Score values")
    return values[0], method


def parse_score(answer: str, logical: bool) -> int:
    return score_field(answer, logical)[0]


def dimension_inputs(sample: BenchmarkSample, output: Path, prompts: dict) -> dict:
    context = sample.evaluation_context
    category = context["category"]
    source = sample.images[0]
    reference_image = context.get("reference_image")
    args = {"instruct": sample.instruction,
            "reference": context.get("reference_txt") or context.get("reference") or ""}
    if category in {"temporal_reasoning", "causal_reasoning"}:
        ac, vp = "prompt_consist", "prompt_generation"
        reasoning = "prompt_reasoning_w_input" if context["reasoning_img"] else "prompt_reasoning"
        reasoning_images = [source, output] if context["reasoning_img"] else [output]
        consistency_image = source
    elif category == "spatial_reasoning":
        ac, vp = "prompt_spatial_cons", "prompt_spatial_qual"
        consistency_image = reference_image or source  # Official reference-branch compatibility.
        if reference_image:
            reasoning, reasoning_images = "prompt_spatial_ref_img", [reference_image, output]
        elif context["reasoning_img"]:
            reasoning, reasoning_images = "prompt_spatial_ref_w_input", [source, output]
        else:
            reasoning, reasoning_images = "prompt_spatial_ref", [output]
    elif context.get("reference_txt"):
        ac, vp = "prompt_logical_cons_ans", None
        consistency_image = source
        reasoning, reasoning_images = "prompt_logical_txt", [output]
    else:
        ac, vp = "prompt_logical_cons", None
        consistency_image = reference_image  # Keep official behaviour explicit, not silently corrected.
        reasoning = "prompt_logical_img_wo_q" if context["reasoning_wo_ins"] else "prompt_logical_img"
        reasoning_images = [reference_image, output]
    values = {"AC": (ac, [consistency_image, output]), "R": (reasoning, reasoning_images),
              "VP": (vp, [output])}
    allowed = "0 or 1" if category == "logical_reasoning" else "1, 2, 3, 4 or 5"
    return {name: {"prompt": prompts[values[name][0]].format(**args) + "\n" + f"For this dimension N must be {allowed}. " + SCORE_FORMAT,
                   "images": values[name][1], "prompt_name": values[name][0]}
            for name in applicable(context)}


class RISEBenchJudge(CachedJudge):
    benchmark = "risebench"
    protocol_id = PROTOCOL_ID
    patches = PATCHES

    def identity_extensions(self):
        return {"reference_image_ac": "preserve_upstream_image_roles", "score_format": SCORE_FORMAT}

    def inputs(self, sample, output):
        return dimension_inputs(sample, output, self.prompts)

    def parse_answer(self, answer, sample, value):
        return parse_score(answer, sample.evaluation_context["category"] == "logical_reasoning")

    parser_identity = PARSER_ID

    def retry_prompt(self, value, error):
        return value["prompt"] + "\nYour previous response had a format error: " + error + (
            "\nKeep the same rubric. Give a brief reason and exactly one final integer score; "
            "do not quote examples or give alternatives. End with Final Score: N.")

    def recover_dimension(self, dimension, sample, value):
        logical = sample.evaluation_context["category"] == "logical_reasoning"
        return recover_dimension(dimension, logical)

    def summarize(self, sample, raw):
        return score(sample.evaluation_context, raw)


def recover_dimension(dimension, logical):
    parsed = []
    for index, attempt in enumerate(dimension.get("attempts", [])):
        try:
            number, method = score_field(attempt.get("answer", ""), logical)
        except ValueError:
            continue
        parsed.append((number, method, index))
    if parsed and len({row[0] for row in parsed}) == 1:
        number, method, index = parsed[0]
        dimension.update(raw_score=number, parsing={"parser": PARSER_ID, "method": method, "attempt": index + 1})
        return True
    return False
