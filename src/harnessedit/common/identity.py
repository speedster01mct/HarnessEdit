from __future__ import annotations
import copy
from harnessedit.common.code_identity import implementation_identity, policy_identity, generator_implementation, execution_policy_identity


def method_configuration(config, single_pass: bool = False) -> dict:
    """Semantic Warm-up identity, independent of paths, devices and credentials."""
    default, workflows = copy.deepcopy(config.default), copy.deepcopy(config.workflows)
    for key in ("paths", "configs", "evaluation_single_pass"):
        default.pop(key, None)
    if single_pass:
        for name, values in workflows.items():
            if name == "VerifyPE":
                values["enabled"] = False
            else:
                values.update(max_generator_calls=1, max_repairs=0, verify_policy="never")
    def semantic(value):
        if isinstance(value, dict):
            return {key: semantic(item) for key, item in value.items()
                    if key not in {"base_url", "base_urls", "use_service_group", "api_key", "api_key_env", "device", "device_map", "snapshot_root", "model_path", "code_root",
                                   "checkpoint", "encoder_path", "feature_cache", "encoder_device", "cpu_threads"}}
        if isinstance(value, list):
            return [semantic(item) for item in value]
        return value
    selected = default["generator"]["name"]
    return semantic({"implementation": implementation_identity(),
                     "generator_implementation": generator_implementation(config.generators[selected].get("provider", "qwen_image_edit")), "policy_implementation": policy_identity(),
                     "default": default, "workflows": workflows, "generators": {default["generator"]["name"]: config.generators[default["generator"]["name"]]},
                     "skills": config.skills, "taxonomy": config.taxonomy})


def execution_configuration(config, single_pass: bool = False) -> dict:
    """Only settings that can change a task's analysis, PE or generated image."""
    values = method_configuration(config, single_pass)
    values.pop("policy_implementation", None)
    values["execution_policy_implementation"] = execution_policy_identity()
    for key in ("routing", "exploration", "warmup", "evaluator", "benchmark_seed"):
        values["default"].pop(key, None)
    return values
