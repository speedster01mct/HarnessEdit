from __future__ import annotations

from typing import Any

from harnessedit.knowledge.skill_bank import SkillBank
from harnessedit.primitives import (
    AssembleInput,
    Constrain,
    ConstructStructure,
    ConsultSkill,
    GroundTarget,
    Reason,
    SearchEvidence,
    Verify,
)
from harnessedit.runtime.generator_node import GeneratorNode
from harnessedit.workflows import (
    ConstrainedPEWorkflow,
    DirectPEWorkflow,
    EvidencePEWorkflow,
    GroundedPEWorkflow,
    HybridPEWorkflow,
    ReasonedPEWorkflow,
    SkillGuidedPEWorkflow,
    StructurePEWorkflow,
    VerifyPEWorkflow,
)


WORKFLOW_CLASSES = {
    "DirectPE": DirectPEWorkflow,
    "GroundedPE": GroundedPEWorkflow,
    "ReasonedPE": ReasonedPEWorkflow,
    "ConstrainedPE": ConstrainedPEWorkflow,
    "EvidencePE": EvidencePEWorkflow,
    "SkillGuidedPE": SkillGuidedPEWorkflow,
    "StructurePE": StructurePEWorkflow,
    "HybridPE": HybridPEWorkflow,
    "VerifyPE": VerifyPEWorkflow,
}


def build_workflow(
    name: str,
    skill_bank: SkillBank,
    *,
    mllm: Any,
    generator_node: GeneratorNode,
    config: dict[str, Any],
    search_backend: Any | None = None,
    structure_backend: Any | None = None,
    search_config: dict[str, Any] | None = None,
    structure_config: dict[str, Any] | None = None,
):
    if name not in WORKFLOW_CLASSES:
        raise KeyError(f"Unknown EditRouter workflow: {name}")
    return WORKFLOW_CLASSES[name](
        ground_target=GroundTarget(mllm),
        reason=Reason(mllm),
        constrain=Constrain(mllm),
        search_evidence=SearchEvidence(
            search_backend, search_config, selector_backend=mllm
        ),
        consult_skill=ConsultSkill(skill_bank),
        construct_structure=ConstructStructure(
            structure_backend, structure_config or {}
        ),
        assemble_input=AssembleInput(mllm),
        verify=Verify(mllm),
        generator_node=generator_node,
        config=config,
    )
