"""Construct the configured distillation client without invoking training."""
import copy
from harnessedit.backends.chat import build_signature_llm_backend
from harnessedit.config import with_service_group

def _backend_config(base, settings):
    config = copy.deepcopy(base.default["signature_llm"])
    params = config.setdefault("default_params", {})
    params.update(temperature=0, enable_thinking=False, max_tokens=settings.get("max_tokens", 4096),
                  max_input_tokens=settings.get("max_input_tokens", 16384),
                  timeout=settings.get("timeout_seconds", 600), max_retries=1)
    return config


def distillation_backend(base, group, settings):
    return build_signature_llm_backend({"signature_llm": _backend_config(with_service_group(base, group), settings)})

