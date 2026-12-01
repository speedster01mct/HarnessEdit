"""Fit complete evidence views to the serving tokenizer before generation."""
import copy
import json

from harnessedit.memory.evidence import summarize


class DistillInputBudgetError(ValueError):
    """Even a compact view cannot fit without dropping Cases or candidates."""


def _model_view(payload, text_limit=None):
    view = copy.deepcopy(payload)
    # Python has already checked source compatibility. Repeated runtime hashes,
    # parameters and call costs are not evidence for an execution principle.
    view.pop("scope", None)
    for case in view.get("evidence", []):
        for pair in case["comparisons"]:
            for field in ("left_workflow", "right_workflow", "left_recipe", "right_recipe"):
                pair.pop(field, None)
        for row in case["observations"]:
            for field in ("generation_context", "evaluation_context_id", "protocol_id", "costs"):
                row.pop(field, None)
            if text_limit is not None:
                for field in ("execution", "judge_evidence", "input_strategy", "deliverables", "generation_stages"):
                    if field in row:
                        row[field] = summarize(row[field], text_limit)
        if text_limit is not None:
            for field in ("instruction", "analysis", "profile"):
                case[field] = summarize(case[field], text_limit)
    for candidate in view.get("candidates", []):
        if text_limit is not None:
            candidate["evidence"] = summarize(candidate["evidence"], text_limit)
    if "previous_response" in view:
        previous = json.dumps(view["previous_response"], ensure_ascii=False, separators=(",", ":"))
        if len(previous.encode()) > 4096:
            view["previous_response"] = {"invalid_response_excerpt": summarize(previous, 1200)}
    return view


def think_principles(client, system, payload, schema, name, settings, diagnostics):
    counter = getattr(client, "count_json_schema_tokens", None)
    diagnostics["generated"] = False
    # Lightweight test backends need not implement the local serving extension.
    for text_limit in (None, 600, 240, 100, 40):
        view = _model_view(payload, text_limit)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": json.dumps(view, ensure_ascii=False, separators=(",", ":"))}]
        if counter is not None:
            measured = counter(messages, schema, name=name)
            budget = int(settings.get("max_input_tokens", 16384))
            if measured.get("input_token_budget") is not None:
                budget = min(budget, measured["input_token_budget"])
            diagnostics.update(input_tokens=measured["input_tokens"], input_token_budget=budget,
                               input_view="full" if text_limit is None else f"summary_{text_limit}",
                               token_checks=diagnostics.get("token_checks", 0) + 1)
            if measured["input_tokens"] > budget:
                continue
        request = getattr(client, "think_json_schema_messages", None)
        diagnostics["generated"] = True
        return request(messages, schema, name=name) if request else client.think_json_messages(messages)
    raise DistillInputBudgetError(
        f"complete evidence requires {diagnostics['input_tokens']} tokens after compaction; "
        f"input budget={diagnostics['input_token_budget']}; no Case, workflow or merge candidate was dropped")
