from __future__ import annotations

import json
import copy
import os
import re
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from harnessedit.schemas import INPUT_MODES, OPEN_SET_REASONS, OPERATION_GROUPS, TASK_FAMILIES
from harnessedit.serving.pool import load_pool, service_group_urls
from harnessedit.common.generators import generator_id


class ConfigError(ValueError):
    """Raised when an EditRouter configuration file is invalid."""


@dataclass(frozen=True)
class ProjectConfig:
    default: dict[str, Any]
    workflows: dict[str, dict[str, Any]]
    generators: dict[str, dict[str, Any]]
    skills: dict[str, Any]
    taxonomy: dict[str, Any]
    config_dir: Path
    # Preserve the configured pool origin when binding a config more than once.
    judge_pool_url: str | None = None


def load_mapping(path: str | Path, *, _stack=()) -> dict[str, Any]:
    config_path = Path(path)
    if not config_path.is_file():
        from harnessedit.common.paths import project_path
        config_path = project_path(config_path)
    if config_path.resolve() in _stack:
        raise ConfigError("service presets cannot contain a reference cycle")
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    raw = config_path.read_text(encoding="utf-8")

    try:
        import yaml  # type: ignore

        loaded = yaml.safe_load(raw)
    except ModuleNotFoundError:
        loaded = _load_json_like(raw)

    if not isinstance(loaded, Mapping):
        raise ConfigError(f"Config must be a mapping: {config_path}")
    loaded = dict(loaded)
    services = loaded.get("services")
    if isinstance(services, dict) and "preset" in services:
        from harnessedit.common.paths import project_path
        preset = project_path(services["preset"])
        if preset.resolve() == config_path.resolve():
            raise ConfigError("service preset cannot reference itself")
        values = load_mapping(preset, _stack=(*_stack, config_path.resolve()))
        loaded["services"] = {**values, **{k: v for k, v in services.items() if k != "preset"}}
    return _machine_paths(loaded)


def machine_config() -> dict:
    """One optional machine file; scientific settings cannot be overridden here."""
    from harnessedit.common.paths import project_path
    path = project_path(os.environ.get("HARNESS_EDIT_LOCAL_CONFIG", "configs/local.yaml"))
    if not path.is_file():
        return {}
    import yaml
    value = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict) or set(value) - {"paths", "default", "generators"}:
        raise ConfigError("local config accepts paths, default endpoints and generator deployment fields")
    paths = value.get("paths", {})
    if not isinstance(paths, dict) or set(paths) - {"models_root", "benchmarks_root", "warmup_root"}:
        raise ConfigError("local paths accept models_root, benchmarks_root and warmup_root")
    if any(not isinstance(v, str) or not v.strip() for v in paths.values()):
        raise ConfigError("local paths must be nonempty strings")
    if any(not isinstance(value.get(k, {}), dict) for k in ("default", "generators")):
        raise ConfigError("local default and generators sections must be mappings")
    for section, settings in value.get("default", {}).items():
        if section not in {"mllm", "signature_llm", "evaluator", "structure"} or not isinstance(settings, dict) or set(settings) - {"base_url", "api_key_env"}:
            raise ConfigError("local default sections can only override service endpoints and authentication variables")
    for name, settings in value.get("generators", {}).items():
        if not isinstance(settings, dict) or set(settings) - {"base_url", "model_path", "code_root", "api_key_env"}:
            raise ConfigError(f"invalid local deployment fields for {name}")
    return value


def _machine_paths(value):
    paths = machine_config().get("paths", {})
    if not paths:
        return value
    def visit(item):
        if isinstance(item, dict):
            result = {k: visit(v) for k, v in item.items()}
            for key in ("model_path", "encoder_path", "code_root"):
                configured = result.get(key)
                if isinstance(configured, str) and configured.startswith("../models/") and paths.get("models_root"):
                    result[key] = str(Path(paths["models_root"]) / configured.removeprefix("../models/"))
            if "benchmarks_root" in result and paths.get("benchmarks_root"):
                result["benchmarks_root"] = paths["benchmarks_root"]
            for key in ("warmup_root", "dataset_root"):
                if key in result and paths.get("warmup_root"):
                    result[key] = paths["warmup_root"]
            if "mlp" in result and "root" in result and paths.get("warmup_root"):
                result["root"] = paths["warmup_root"]
            return result
        return [visit(v) for v in item] if isinstance(item, list) else item
    return visit(value)


def _load_json_like(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(re.sub(r",(\s*[}\]])", r"\1", raw))


def load_project_config(config_dir: str | Path = "configs", *, generator: str | None = None) -> ProjectConfig:
    from harnessedit.common.paths import project_path
    root = project_path(config_dir)
    if (root / "runtime/default.yaml").is_file():
        root = root / "runtime"
    default = load_mapping(root / "default.yaml")
    config_paths = (
        dict(default.get("configs", {}))
        if isinstance(default.get("configs"), Mapping)
        else {}
    )

    workflows_path = _resolve_config_reference(
        root, config_paths.get("workflows"), "workflows.yaml"
    )
    generators_path = _resolve_config_reference(
        root, config_paths.get("generators"), "generators.yaml"
    )
    skills_path = _resolve_config_reference(
        root, config_paths.get("skills"), "skills.yaml"
    )
    taxonomy_path = _resolve_config_reference(
        root, config_paths.get("taxonomy"), "taxonomy.yaml"
    )

    workflows = load_mapping(workflows_path)
    generators = {generator_id(k): v for k, v in load_mapping(generators_path).items()}
    skills = load_mapping(skills_path)
    taxonomy = load_mapping(taxonomy_path)
    profiles = load_mapping(_resolve_config_reference(root, config_paths.get("routing_priors"), "routing_priors.yaml"))
    profiles = {key: dict.fromkeys(value, 1.0) if isinstance(value, list) else value
                for key, value in profiles.items()}
    routing = default.setdefault("routing", {})
    from harnessedit.registries import WORKFLOW_NAMES
    if any(not isinstance(weights, dict) or any(name not in WORKFLOW_NAMES
           or type(weight) not in (int, float) or not math.isfinite(weight) or weight < 0
           for name, weight in weights.items()) for weights in profiles.values()):
        raise ConfigError("routing priors require registered workflows with finite nonnegative weights")
    routing["prior_profiles"] = profiles
    if routing.get("prior_profile", "auto") not in {"auto", *profiles}:
        raise ConfigError("unknown routing.prior_profile")
    strength = routing.get("prior_strength", .01)
    if type(strength) not in (int, float) or not math.isfinite(strength) or strength < 0:
        raise ConfigError("routing.prior_strength must be finite and nonnegative")
    _validate_taxonomy(taxonomy)
    selected = generator_id(generator or default.get("generator", {}).get("name"))
    if selected not in generators or not generators[selected].get("enabled", True):
        raise ConfigError(f"generator is not enabled: {selected}")
    default.setdefault("generator", {})["name"] = selected
    local = machine_config()
    for section, settings in local.get("default", {}).items():
        default.setdefault(section, {}).update(settings)
    for name, settings in local.get("generators", {}).items():
        name = generator_id(name)
        if name not in generators:
            raise ConfigError(f"unknown local Generator: {name}")
        generators[name].update(settings)
    for key, value in default.get("paths", {}).items():
        if isinstance(value, str):
            default["paths"][key] = value.replace("{generator}", selected)
    judge_pool_url = default.get("evaluator", {}).get("base_url")
    _apply_service_endpoint_overrides(default, generators)
    return ProjectConfig(
        default=default,
        workflows={
            str(k): dict(v) for k, v in workflows.items() if isinstance(v, Mapping)
        },
        generators={
            str(k): dict(v) for k, v in generators.items() if isinstance(v, Mapping)
        },
        skills=skills,
        taxonomy=taxonomy,
        config_dir=root,
        judge_pool_url=judge_pool_url,
    )


def _apply_service_endpoint_overrides(
    default: dict[str, Any],
    generators: dict[str, Any],
) -> None:
    """Point one process at a service group without copying YAML configs."""
    vlm_url = os.environ.get("EDITROUTER_VLM_BASE_URL", "").strip().rstrip("/")
    judge_url = os.environ.get("EDITROUTER_JUDGE_BASE_URL", "").strip().rstrip("/")
    generator_url = (
        os.environ.get("EDITROUTER_GENERATOR_BASE_URL", "").strip().rstrip("/")
    )
    group = os.environ.get("EDITROUTER_SERVICE_GROUP", "").strip()
    # Each role's override is independent; overriding the framework URL must not
    # discard the Judge endpoints registered in a manifest.
    pool = load_pool()
    if group or (not vlm_url and not generator_url and pool):
        group = group or str(pool["groups"][0]["group_id"] if "groups" in pool else 0)
        if not group.isdigit():
            raise ConfigError("EDITROUTER_SERVICE_GROUP must be a non-negative integer")
        try:
            resolved_vlm, resolved_generator = service_group_urls(int(group))
        except ValueError as exc:
            raise ConfigError(str(exc)) from exc
        vlm_url = vlm_url or resolved_vlm
        generator_url = generator_url or resolved_generator
    if (group or pool or os.environ.get("EDITROUTER_JUDGE_BASE_PORT")) and default.get("evaluator", {}).get("model"):
        from harnessedit.serving.pool import judge_service_url
        judge_url = judge_url or judge_service_url(int(group or 0), default_url=default["evaluator"]["base_url"])
    _set_service_endpoints(default, generators, vlm_url, generator_url, judge_url)


def _set_service_endpoints(
    default: dict, generators: dict, vlm_url: str, generator_url: str, judge_url: str = ""
) -> None:
    if vlm_url:
        for section in ("signature_llm", "mllm", "structure"):
            values = default.get(section)
            if isinstance(values, dict):
                values["base_url"] = vlm_url

    evaluator = default.get("evaluator")
    if isinstance(evaluator, dict):
        # Legacy configs with no scoring identity still inherit their worker.
        # An explicit Judge identity must never be replaced by the framework model.
        if not evaluator.get("model"):
            mllm = default.get("mllm", {})
            for key in ("base_url", "model", "api_key_env"):
                evaluator[key] = mllm.get(key, "")
        if vlm_url and evaluator.get("model") == default.get("mllm", {}).get("model"):
            evaluator["base_url"] = vlm_url
        if judge_url:
            evaluator["base_url"] = judge_url
        for key in ("base_urls", "use_service_group"):
            evaluator.pop(key, None)

    if generator_url:
        for values in generators.values():
            if isinstance(values, dict) and values.get("provider") in {"qwen_image_edit", "flux2_klein", "bagel"}:
                values["base_url"] = generator_url


def with_service_group(config: ProjectConfig, group: int) -> ProjectConfig:
    default, generators = copy.deepcopy(config.default), copy.deepcopy(
        config.generators
    )
    from harnessedit.serving.pool import judge_service_url
    evaluator = default.get("evaluator", {})
    dedicated = evaluator.get("model") != default.get("mllm", {}).get("model")
    origin = config.judge_pool_url or evaluator.get("base_url", "http://127.0.0.1:8051/v1")
    judge_url = judge_service_url(group, default_url=origin) if dedicated else ""
    _set_service_endpoints(default, generators, *service_group_urls(group), judge_url)
    return replace(config, default=default, generators=generators, judge_pool_url=origin)


def with_router(config: ProjectConfig, strategy="harness", *, settings_path="configs/training/router.yaml",
                checkpoint=None, selection_only=False):
    """Bind one selector without changing the shared workflow library."""
    from harnessedit.common.paths import project_path, digest
    if strategy not in {"harness", "llm", "mlp"}:
        raise ConfigError("router strategy must be harness, llm or mlp")
    default = copy.deepcopy(config.default)
    routing = default["routing"]
    routing.update(strategy=strategy, execution_guidance=not selection_only)
    if strategy != "harness":
        settings = load_mapping(project_path(settings_path))
        routing.setdefault("experience", {})["snapshot"] = None
        if strategy == "llm":
            from harnessedit.router.llm import SYSTEM, DESCRIPTIONS
            routing["baseline"] = {**settings.get("llm", {}), "prompt_sha256": digest([SYSTEM, DESCRIPTIONS])}
        else:
            if not checkpoint:
                raise ConfigError("MLP routing requires --router-checkpoint")
            from harnessedit.router.mlp import load_manifest
            folder, metadata = load_manifest(checkpoint)
            if metadata.get("use_signature") and metadata.get("signature_protocol") != "historical_schema_compatible":
                if metadata["signature_protocol"] != signature_protocol(config):
                    raise ConfigError("Task Signature protocol changed; retrain the MLP with current input signatures")
            opts = settings["mlp"]
            routing["baseline"] = {"checkpoint": str(folder), "encoder_path": opts["encoder_path"],
                "encoder_device": opts.get("encoder_device", "cpu"), "cpu_threads": opts.get("cpu_threads", 2),
                "feature_cache": str(project_path(opts.get("feature_cache",
                    f"outputs/cache/router_features/{default['generator']['name']}"))),
                "router_id": metadata["router_id"], "checkpoint_sha256": metadata["checkpoint_sha256"],
                "encoder_identity": metadata["encoder_identity"]}
    return replace(config, default=default)


def signature_protocol(config):
    from harnessedit.common.paths import digest
    from harnessedit.profile.task_profiler import PROFILER_SYSTEM_PROMPT
    from harnessedit.knowledge.skill_bank import SkillBank
    backend = {k: v for k, v in config.default["signature_llm"].items()
               if k not in {"base_url", "base_urls", "api_key", "api_key_env"}}
    return digest({"prompt": PROFILER_SYSTEM_PROMPT, "backend": backend,
                   "code": {p.name: p.read_text() for p in sorted((Path(__file__).resolve().parent / "profile").glob("*.py"))},
                   "skills": SkillBank.from_config(config.skills).manifest()})


def _validate_taxonomy(taxonomy: Mapping[str, Any]) -> None:
    checks = {
        "task_families": TASK_FAMILIES,
        "operation_groups": OPERATION_GROUPS,
        "input_modes": INPUT_MODES,
    }
    for field, expected in checks.items():
        raw = taxonomy.get(field)
        if not isinstance(raw, Mapping) or set(map(str, raw)) != set(expected):
            raise ConfigError(
                f"taxonomy.{field} must contain exactly {sorted(expected)}"
            )
    reasons = taxonomy.get("open_set_reasons")
    if not isinstance(reasons, list) or set(map(str, reasons)) != set(OPEN_SET_REASONS):
        raise ConfigError(
            f"taxonomy.open_set_reasons must contain exactly {sorted(OPEN_SET_REASONS)}"
        )


def _resolve_config_reference(root: Path, value: Any, fallback_name: str) -> Path:
    if value is None:
        return root / fallback_name
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    # The bundled default uses repository-root-relative values such as
    # ``configs/runtime/workflows.yaml``; custom config directories commonly use a
    # sibling name such as ``workflows.yaml``. Support both deterministically.
    if path.parts and path.parts[0] == root.name:
        return root.parent / path
    return root / path
