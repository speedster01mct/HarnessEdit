from __future__ import annotations

from dataclasses import dataclass, field
from typing import Generic, Iterable, TypeVar

from harnessedit.schemas import GENERATION_MODES, ExecutionConfig, GeneratorSpec


T = TypeVar("T")
WORKFLOW_IDS = {
    "DirectPE": "W0",
    "GroundedPE": "W1",
    "ReasonedPE": "W2",
    "ConstrainedPE": "W3",
    "EvidencePE": "W4",
    "SkillGuidedPE": "W5",
    "StructurePE": "W7",
    "HybridPE": "W8",
    "VerifyPE": "W9",
}
WORKFLOW_NAMES = frozenset(WORKFLOW_IDS)
_MIN_PE_CALLS = {
    "DirectPE": 1,
    "GroundedPE": 2,
    "ReasonedPE": 2,
    "ConstrainedPE": 2,
    "EvidencePE": 2,
    "SkillGuidedPE": 2,
    "StructurePE": 2,
    "HybridPE": 3,
    "VerifyPE": 2,
}


class Registry(Generic[T]):
    def __init__(self, items: Iterable[T], name_attr: str = "name") -> None:
        self._items = {str(getattr(item, name_attr)): item for item in items}

    def get(self, name: str) -> T:
        return self._items[name]

    def names(self) -> list[str]:
        return sorted(self._items)

    def values(self) -> list[T]:
        return [self._items[name] for name in self.names()]

    def __contains__(self, name: str) -> bool:
        return name in self._items

    def __len__(self) -> int:
        return len(self._items)


@dataclass(frozen=True)
class WorkflowSpec:
    name: str
    workflow_id: str
    config: ExecutionConfig
    required_generation_mode: str = "image2image"
    required_backends: list[str] = field(default_factory=list)


def build_workflow_registry(config: dict[str, dict]) -> Registry[WorkflowSpec]:
    unexpected = sorted(set(config) - WORKFLOW_NAMES)
    missing = sorted(WORKFLOW_NAMES - set(config))
    if unexpected or missing:
        raise ValueError(
            f"workflow config mismatch; unexpected={unexpected}, missing={missing}"
        )
    workflows: list[WorkflowSpec] = []
    for name, values in config.items():
        if not bool(values.get("enabled", True)):
            continue
        _validate_workflow(name, values)
        workflows.append(
            WorkflowSpec(
                name=name,
                workflow_id=str(values.get("workflow_id") or ""),
                config=ExecutionConfig.from_config(values),
                required_generation_mode=str(values.get("required_generation_mode") or "image2image"),
                required_backends=[str(item) for item in values.get("required_backends", [])],
            )
        )
    if not workflows:
        raise ValueError("EditRouter requires at least one enabled workflow")
    return Registry(workflows)


def _validate_workflow(name: str, values: dict) -> None:
    if str(values.get("workflow_id") or "") != WORKFLOW_IDS[name]:
        raise ValueError(f"{name}.workflow_id must be {WORKFLOW_IDS[name]}")
    mode = str(values.get("required_generation_mode") or "")
    if mode not in GENERATION_MODES:
        raise ValueError(f"unknown generation mode: {mode}")
    max_pe = int(values.get("max_pe_calls", 0))
    max_gen = int(values.get("max_generator_calls", 0))
    max_repairs = int(values.get("max_repairs", 0))
    verify_policy = str(values.get("verify_policy") or "")
    if name == "VerifyPE" and (max_gen != 2 or max_repairs != 0 or verify_policy != "never"):
        raise ValueError("VerifyPE requires two generations and its own Verify, without public repair")
    minimum = _MIN_PE_CALLS[name] + int(verify_policy == "required")
    if max_pe < minimum:
        raise ValueError(f"{name}.max_pe_calls={max_pe} is below mandatory topology")
    if max_gen < 1 or max_gen > 2:
        raise ValueError(f"{name}.max_generator_calls must be 1 or 2")
    if max_repairs not in {0, 1}:
        raise ValueError(f"{name}.max_repairs must be 0 or 1")
    if max_repairs and max_gen < 2:
        raise ValueError(f"{name} repair requires max_generator_calls=2")
    if verify_policy not in {"never", "auto", "required"}:
        raise ValueError(f"{name}.verify_policy is invalid")


def build_generator_registry(config: dict[str, dict]) -> Registry[GeneratorSpec]:
    return Registry(
        GeneratorSpec.from_config(name, values)
        for name, values in config.items()
        if bool(values.get("enabled", True))
    )


def validate_fixed_generator(
    generators: Registry[GeneratorSpec],
    fixed_name: str,
    workflows: Registry[WorkflowSpec],
) -> GeneratorSpec:
    if not fixed_name or fixed_name not in generators:
        raise ValueError(f"fixed generator is not enabled: {fixed_name}")
    generator = generators.get(fixed_name)
    incompatible = [
        workflow.name
        for workflow in workflows.values()
        if workflow.required_generation_mode not in generator.generation_modes
    ]
    if incompatible:
        raise ValueError(
            f"fixed generator '{fixed_name}' is incompatible with: {', '.join(incompatible)}"
        )
    return generator
