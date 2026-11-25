"""Validate framework, scoring and fixed Generator identities independently."""
from pathlib import Path
from harnessedit.serving.pool import check_services as check_model_services

def check_services(base, groups, *, judge_model=None):
    """Check every replica once, including the separate scoring pool."""
    model = base.default.get("mllm", {}).get("model")
    scoring = base.default.get("evaluator", {}).get("model", model)
    if judge_model and Path(judge_model).name != Path(scoring or "").name:
        raise ValueError("Benchmark Judge must use the configured evaluator model")
    check_model_services(
        groups, vlm_model=model, judge_model=scoring if scoring != model else None,
        judge_base_url=getattr(base, "judge_pool_url", None) or base.default.get("evaluator", {}).get("base_url", "http://127.0.0.1:8051/v1"),
        generator_model=base.generators.get(base.default.get("generator", {}).get("name"), {}).get("model"),
        generator_id=base.default.get("generator", {}).get("name"))

