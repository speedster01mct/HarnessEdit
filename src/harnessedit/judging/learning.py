"""Independent multi-image Harness scores for Train and Dev only.

Online experiments deliberately learn from their native benchmark Judge. Harness
observations retain this protocol when explicitly imported as initial experience.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from harnessedit.backends.chat import _json_payload
from harnessedit.judging.contracts import BenchmarkEvaluation
from harnessedit.judging.cache import CachedJudge
from harnessedit.common.paths import atomic_json, digest, read_json
from harnessedit.judging.rubric import SCORE_DIMENSIONS, STRICT_RUBRIC, calibrate_scores


@dataclass(frozen=True)
class LearningEvaluation(BenchmarkEvaluation):
    def memory_outcome(self):
        outcome = super().memory_outcome()
        outcome["metrics"] = {**self.metrics["scores"], "quality": self.score}
        return outcome

    def __post_init__(self):
        super().__post_init__()
        if self.valid and (not 20 <= self.score <= 100 or not .2 <= self.learning_reward <= 1):
            raise ValueError("valid Harness scores must be 20–100, rewards .2–1")


SCORE_PROMPT = """You independently assess an image edit, using only the request, ordered
user images, output and supplied evaluation facts. Never grade a workflow or infer
success from an intended prompt. User references are actual task inputs; they are
not desired backgrounds. Inspect every frozen check before assigning each score.
Return one JSON object: instruction_following, visual_consistency, visual_quality
(integer 1–5); score_reasons (concrete visible evidence for each of these keys);
checks [{check_id,passed:boolean,confidence:number 0–1,reason:string}]. Include every
check exactly once. Dimensions and core flags are fixed by the spec. Return
unverifiable:[check_id] if an essential fact cannot be checked from the supplied
inputs/independent facts or reliable visual knowledge. Do not invent facts.
A failed core check caps its dimension at 2 and total quality at 40/100.
Uncertain core visual evidence caps its dimension at 3 and total quality at 60/100.
""" + STRICT_RUBRIC

COMPILE_PROMPT = """Prepare independent atomic evaluation checks for an image-edit request.
Read only the verbatim instruction, actual input images and independent source spec.
Split compound change/preservation requirements. Preserve every literal, entity,
count, relation and protected attribute. Do not add guessed requirements, preferred
workflows or facts. Return JSON {checks:[{check_id,description,core:true,dimension}]},
with distinct IDs and dimensions instruction_following, visual_consistency or
visual_quality. Changes belong to instruction_following; explicit preservation
belongs to visual_consistency. This prepares evaluation, not an editing plan.
"""


def learning_settings(base, settings=None):
    return {"protocol": "strict-atomic-scorecard", "use_reference_targets": False,
            "transport_retries": 1, "format_retries": 1, "temperature": 0,
            "max_tokens": 4096, "enable_thinking": False, "image_max_side": 768,
            "detail": "high", "timeout_seconds": 600, **(settings or {}),
            "model": base.default["evaluator"]["model"]}


def _checks(raw):
    if not isinstance(raw, list) or not raw:
        raise ValueError("Harness spec requires nonempty independent checks")
    seen = set()
    for item in raw:
        if (not isinstance(item, dict) or not isinstance(item.get("check_id"), str)
                or not item["check_id"] or item["check_id"] in seen
                or not isinstance(item.get("description"), str) or not item["description"].strip()
                or type(item.get("core")) is not bool or item.get("dimension") not in SCORE_DIMENSIONS):
            raise ValueError("invalid or duplicate independent Harness check")
        seen.add(item["check_id"])
    return raw


def mechanical_checks(source, instruction):
    """Split explicit imperative conjunctions; leave ambiguous clauses for the compiler."""
    requirements = source.get("independent_checks") or [{"requirement": instruction}]
    checks, ambiguous = [], False
    preserve = re.compile(r"^(?:keep|preserve|retain|leave|maintain|do not|without changing|保持|保留|不要)", re.I)
    for item in requirements:
        text = item["requirement"].strip()
        clauses = re.split(r"\s+(?:and|while)\s+(?=(?:keep|preserve|retain|leave|maintain|make|add|remove|replace|change|turn|show|ensure|move|convert)\b)|[;；]", text, flags=re.I)
        for clause in clauses:
            clause = clause.strip(" .")
            if not clause:
                continue
            protected = bool(preserve.match(clause))
            preservation = re.search(r"\b(?:keep(?:ing)?|preserv(?:e|ing)|retain(?:ing)?|leave|maintain)\b|保持|保留", clause, re.I)
            change = re.search(r"\b(?:chang(?:e|ing)|mak(?:e|ing)|add(?:ing)?|remov(?:e|ing)|replac(?:e|ing)|mov(?:e|ing)|put|create|render|adjust|set)\b|添加|更换|替换", clause, re.I)
            ambiguous |= bool(preservation and ((not protected) or (change and re.search(r"\band\b|\bwhile\b|，|并", clause, re.I))))
            checks.append({"check_id": f"check-{len(checks) + 1}", "description": clause, "core": True,
                           "dimension": "visual_consistency" if protected else "instruction_following"})
    return _checks(checks), ambiguous


def compile_spec(sample, path, judge):
    """Freeze input-only checks once, before any path is generated."""
    source = sample.evaluation_context["judge_spec"]
    identity = digest({"sample": sample.provenance["sample_digest"], "compiler": COMPILE_PROMPT,
                       "judge": judge.context_id})
    if path.is_file():
        saved = read_json(path)
        if saved["identity"] != identity:
            raise ValueError("compiled Judge spec identity changed")
        _checks(saved["spec"]["checks"])
        return saved["spec"]
    checks, ambiguous = ((_checks(source["checks"]), False) if source.get("checks")
                         else mechanical_checks(source, sample.instruction))
    preparation = {"compiler_calls": 0}
    if ambiguous:
        prompt = COMPILE_PROMPT + "\n" + json.dumps({"instruction": sample.instruction, "source": source}, ensure_ascii=False)
        messages = judge._messages(prompt, list(sample.images), sample.evaluation_context["image_roles"])
        attempts, format_failures, transport_failures = [], 0, 0
        while True:
            received = False
            try:
                answer = judge.backend.think_messages(messages)
                received = True
                checks = _checks(_json_payload(answer)["checks"])
            except Exception as exc:
                attempts.append({"error": f"{type(exc).__name__}: {exc}", "received": received})
                format_failures += int(received)
                transport_failures += int(not received)
                if (format_failures > judge.config.get("format_retries", 1)
                        or transport_failures > judge.config.get("transport_retries", 1)):
                    raise
            else:
                attempts.append({"usage": dict(getattr(judge.backend, "last_usage", {}))})
                break
        preparation = {"compiler_calls": len(attempts), "attempts": attempts}
    spec = {"instruction": sample.instruction, "checks": checks, "facts": source.get("facts", []),
            "notes": source.get("notes", []), "image_roles": sample.evaluation_context["image_roles"]}
    atomic_json(path, {"identity": identity, "spec": spec, "preparation": preparation})
    return spec


class HarnessJudge(CachedJudge):
    benchmark = "harness"
    protocol_id = "harness-strict-atomic"
    result_type = LearningEvaluation

    def __init__(self, backend, config):
        identity = {**config, "reference_policy": "all_user_inputs;targets_off_by_default",
                    "reward": "min(20*(.5*IF+.3*P+.2*VQ),core_ceiling)/100"}
        super().__init__(backend, {}, digest({"rubric": SCORE_PROMPT, "compiler": COMPILE_PROMPT,
            "implementation": digest(Path(__file__).read_bytes()),
            "calibration": digest(Path(__file__).with_name("rubric.py").read_bytes())}), identity)

    def inputs(self, sample, output):
        spec = sample.evaluation_context["compiled_spec"]
        _checks(spec["checks"])
        paths = [*sample.images, output]
        labels = [f"User image {i + 1} ({role}):" for i, role in enumerate(spec["image_roles"])] + ["Edited result:"]
        if self.config.get("use_reference_targets") and sample.evaluation_context.get("reference_target"):
            paths.append(sample.evaluation_context["reference_target"])
            labels.append("Independently verified target (Judge only):")
        return {"scorecard": {"prompt_name": self.protocol_id,
                  "prompt": SCORE_PROMPT + "\n" + json.dumps(spec, ensure_ascii=False),
                  "images": paths, "labels": labels}}

    def parse_answer(self, answer, sample, value):
        payload = _json_payload(answer)
        scores = {key: payload.get(key) for key in SCORE_DIMENSIONS}
        if any(type(v) is not int or not 1 <= v <= 5 for v in scores.values()):
            raise ValueError("Harness dimensions require integer scores 1–5")
        reasons = payload.get("score_reasons")
        if not isinstance(reasons, dict) or any(not isinstance(reasons.get(k), str) or not reasons[k].strip() for k in scores):
            raise ValueError("Harness Judge requires concrete dimension-level evidence")
        expected = sample.evaluation_context["compiled_spec"]["checks"]
        observed = payload.get("checks")
        if not isinstance(observed, list) or any(not isinstance(c, dict) for c in observed):
            raise ValueError("Harness Judge must return all independent checks")
        mapped = {c.get("check_id"): c for c in observed}
        if len(mapped) != len(observed) or set(mapped) != {c["check_id"] for c in expected}:
            raise ValueError("Harness Judge check IDs must match frozen checks")
        if payload.get("unverifiable"):
            raise ValueError("essential requirements lack independent evaluation evidence: " + str(payload["unverifiable"]))
        checks = []
        for frozen in expected:
            check = mapped[frozen["check_id"]]
            if (type(check.get("passed")) is not bool or type(check.get("confidence")) not in (int, float)
                    or not 0 <= check["confidence"] <= 1
                    or not isinstance(check.get("reason"), str) or not check["reason"].strip()):
                raise ValueError("Harness check requires passed, confidence and visible evidence")
            checks.append({**check, **frozen})
        adjusted, caps = calibrate_scores(scores, checks=checks)
        base = round(20 * sum(w * adjusted[k] for w, k in zip((.5, .3, .2), SCORE_DIMENSIONS)), 4)
        core = [c for c in checks if c["core"]]
        ceiling = (40 if any(not c["passed"] and c["confidence"] >= .70 for c in core)
                   else 60 if any(c["confidence"] < .70 for c in core) else 100)
        quality = min(base, ceiling)
        return {"scores": adjusted, "score_reasons": reasons, "checks": checks,
                "score_adjustments": caps, "base_quality": base, "core_ceiling": ceiling, "quality": quality}

    def summarize(self, sample, raw):
        card = raw["scorecard"]
        return {**card, "score_percentage": card["quality"], "learning_reward": card["quality"] / 100}
