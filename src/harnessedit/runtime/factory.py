"""One runtime factory shared by the editing CLI and evaluation workers."""
from __future__ import annotations
import copy
import os
from pathlib import Path
from harnessedit.common.paths import project_root
from typing import Any
from harnessedit.backends.chat import build_mllm_backend, build_signature_llm_backend
from harnessedit.backends.generator import build_generator_backend
from harnessedit.backends.search import build_search_backend
from harnessedit.config import ProjectConfig
from harnessedit.judging import OutcomeEvaluator
from harnessedit.knowledge.skill_bank import SkillBank
from harnessedit.profile import ProfileBucketizer, TaskProfiler
from harnessedit.registries import (
    build_generator_registry,
    build_workflow_registry,
    validate_fixed_generator,
)
from harnessedit.router import EditRouter
from harnessedit.runtime.generator_node import GeneratorNode
from harnessedit.runtime.orchestrator import EditRuntime

ROOT = project_root()


def build_runtime(
    config: ProjectConfig, *, requested_workflow: str = "", evaluation_context_id: str | None = None,
    backends: dict[str, Any] | None = None,
) -> EditRuntime:
    backends = backends or {}
    unknown = set(backends) - {"analyzer", "mllm", "evaluator", "generator", "search", "structure"}
    if unknown:
        raise ValueError(f"unknown runtime backend overrides: {sorted(unknown)}")
    workflows = build_workflow_registry(config.workflows)
    generators = build_generator_registry(config.generators)
    generator_name = str(dict(config.default.get("generator", {})).get("name") or "")
    generator_spec = validate_fixed_generator(generators, generator_name, workflows)

    analyzer = backends["analyzer"] if "analyzer" in backends else build_signature_llm_backend(config.default)
    mllm = backends["mllm"] if "mllm" in backends else build_mllm_backend(dict(config.default.get("mllm", {})))
    evaluator_config = dict(config.default.get("evaluator", {}))
    evaluator_backend = backends["evaluator"] if "evaluator" in backends else build_mllm_backend(evaluator_config)
    skill_bank = SkillBank.from_config(config.skills)

    search_config = _resolved_search_config(dict(config.default.get("search", {})))
    search_backend = None
    if "search" in backends:
        search_backend = backends["search"]
    elif _configured_with_key(search_config):
        search_backend = build_search_backend(search_config)
    elif requested_workflow == "EvidencePE":
        env_name = str(search_config.get("api_key_env") or "SERPER_API_KEY")
        raise ValueError(
            "EvidencePE unavailable: requires internet Search; enable it and configure "
            f"search.api_key in configs/runtime/default.yaml or set {env_name}"
        )
    structure_config = dict(config.default.get("structure", {}))
    structure_backend = None
    if "structure" in backends:
        structure_backend = backends["structure"]
    elif _configured_structure(structure_config):
        backend_config = {
            "default": str(structure_config.get("backend") or "structure_backend"),
            "base_url": str(structure_config.get("base_url") or ""),
            "model": str(structure_config.get("model") or ""),
            "api_key_env": str(structure_config.get("api_key_env") or ""),
            "default_params": {
                "temperature": float(structure_config.get("temperature", 0.0)),
                "max_tokens": int(structure_config.get("max_tokens", 4096)),
                "enable_thinking": bool(
                    structure_config.get("enable_thinking", False)
                ),
                "timeout": float(structure_config.get("timeout", 180)),
                "max_retries": int(structure_config.get("max_retries", 1)),
            },
        }
        structure_backend = build_mllm_backend(backend_config)
    availability = {
        "generator_multi_image": bool(generator_spec.supports_multi_image),
        "search": search_backend is not None,
        "guidance_skills": bool(
            skill_bank.guidance_enabled
            and skill_bank.max_guidance_skills > 0
            and skill_bank.available("guidance")
        ),
        "structure": structure_backend is not None,
        "renderer": bool(structure_config.get("renderer_enabled", True)),
    }

    routing = dict(config.default.get("routing", {}))
    from harnessedit.common.identity import execution_configuration
    from harnessedit.common.paths import digest
    routing["execution_context"] = {"generator": config.generators[generator_name].get("model"),
                                    "vlm": config.default.get("mllm", {}).get("model"),
                                    "generator_revision": generator_spec.revision,
                                    "method": digest(execution_configuration(config))}
    routing["experience"] = dict(routing.get("experience", {}))
    if routing["experience"].get("snapshot"):
        routing["experience"]["snapshot"] = str(_project_path(routing["experience"]["snapshot"]))
    decision_backend = analyzer
    if routing.get("strategy") == "llm":
        values = copy.deepcopy(config.default["signature_llm"])
        values.setdefault("default_params", {}).pop("system_prompt", None)
        values["default_params"].update(temperature=0, enable_thinking=False, max_tokens=512, max_retries=1)
        decision_backend = build_signature_llm_backend({"signature_llm": values})
    router = EditRouter(workflows, fixed_generator=generator_name,
        routing_config=routing, available_backends=availability,
        skill_bank=skill_bank, decision_backend=decision_backend)
    runtime = EditRuntime(
        profiler=TaskProfiler(
            analyzer,
            skill_manifest=skill_bank.manifest(),
            recover_on_failure=bool(config.default.get("profiler", {}).get("recover_on_failure", True)),
            max_retries=int(
                dict(config.default.get("profiler", {})).get("max_retries", 2)
            ),
        ),
        bucketizer=ProfileBucketizer(),
        router=router,
        workflows=workflows,
        skill_bank=skill_bank,
        mllm=mllm,
        generator_node=GeneratorNode(backends["generator"] if "generator" in backends else build_generator_backend(generator_spec)),
        evaluator=OutcomeEvaluator(
            evaluator_backend,
            quality_weights=dict(
                dict(routing.get("utility", {})).get("quality_weights", {})
            ),
            max_retries=int(evaluator_config.get("max_retries", 1)),
        ),
        available_backends=availability,
        search_backend=search_backend,
        structure_backend=structure_backend,
        search_config=search_config,
        structure_config=structure_config,
    )
    return runtime


def _project_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _resolved_search_config(config: dict[str, Any]) -> dict[str, Any]:
    config = dict(config)
    defaults = dict(config.get("default_params", {}) or {})
    download_dir = Path(
        str(defaults.get("download_dir", "outputs/cache/search"))
    ).expanduser()
    defaults["download_dir"] = str(
        download_dir.resolve()
        if download_dir.is_absolute()
        else (ROOT / download_dir).resolve()
    )
    config["default_params"] = defaults
    return config


def _configured_with_key(config: dict[str, Any]) -> bool:
    if not bool(config.get("enabled", False)):
        return False
    env_name = str(config.get("api_key_env") or "").strip()
    env_key = (os.environ.get(env_name) or "").strip() if env_name else ""
    config_key = str(config.get("api_key") or "").strip()
    return bool(env_key or config_key)


def _configured_structure(config: dict[str, Any]) -> bool:
    if not bool(config.get("enabled", False)):
        return False
    if not str(config.get("backend") or "").strip():
        return False
    if (
        not str(config.get("base_url") or "").strip()
        or not str(config.get("model") or "").strip()
    ):
        return False
    env_name = str(config.get("api_key_env") or "").strip()
    return not env_name or bool((os.environ.get(env_name) or "").strip())
