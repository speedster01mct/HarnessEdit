"""Validate the worker VLM and fixed Generator identities."""
from pathlib import Path
from harnessedit.serving.pool import check_services as check_model_services

def check_services(base, groups, *, judge_model=None):
    """Check every model replica once; judging shares the framework VLM pool."""
    model = base.default.get("mllm", {}).get("model")
    if judge_model and Path(judge_model).name != Path(model or "").name:
        raise ValueError("Benchmark Judge must use the worker VLM model")
    check_model_services(
        groups, vlm_model=model,
        generator_model=base.generators.get(base.default.get("generator", {}).get("name"), {}).get("model"),
        generator_id=base.default.get("generator", {}).get("name"))

