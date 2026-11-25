from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any


GENERATION_MODES = frozenset({"image2image"})
_SAFE_TASK_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def validate_task_id(task_id: str) -> None:
    if not isinstance(task_id, str) or not _SAFE_TASK_ID.fullmatch(task_id):
        raise ValueError(
            "task_id must start alphanumeric and contain only letters, digits, '.', '_' or '-'"
        )


TASK_FAMILIES = frozenset(
    {
        "object_edit",
        "portrait_edit",
        "text_graphics",
        "layout_structure",
        "scene_environment",
        "appearance_style",
        "restoration_enhancement",
        "open_set",
    }
)
OPERATION_GROUPS = frozenset(
    {
        "add_remove",
        "replace_modify",
        "rearrange",
        "global_transform",
        "restore_extend",
        "mixed",
        "open_set",
    }
)
OPERATION_GROUP_ALIASES = {
    alias: group
    for group, aliases in {
        "add_remove": (
            "add",
            "insert",
            "remove",
            "delete",
            "erase",
            "addition",
            "removal",
        ),
        "replace_modify": (
            "replace",
            "modify",
            "change",
            "recolor",
            "retouch",
            "replacement",
            "modification",
        ),
        "rearrange": ("move", "resize", "align", "reorder", "duplicate", "reposition"),
        "global_transform": ("restyle", "relight", "global_color", "style_transfer"),
        "restore_extend": (
            "restore",
            "enhance",
            "outpaint",
            "repair",
            "extend",
            "denoise",
            "sharpen",
            "upscale",
            "colorize",
        ),
    }.items()
    for alias in aliases
}


def normalize_operation_group(value: Any) -> str:
    """Normalize explicit action aliases without accepting arbitrary classifications."""
    if not isinstance(value, str):
        raise ValueError("task_profile.operation_group must be a string")
    token = re.sub(r"[\s/-]+", "_", value.strip().casefold())
    return OPERATION_GROUP_ALIASES.get(token, token)


INPUT_MODES = frozenset(
    {"single_image", "multi_image_reference", "multi_image_composition", "open_set"}
)
OPEN_SET_REASONS = frozenset(
    {
        "unknown_task_family",
        "unknown_operation_group",
        "unknown_multi_image_relation",
        "insufficient_visual_evidence",
    }
)
SIGNATURE_AXES = (
    "target_grounding_need",
    "reasoning_need",
    "constraint_need",
    "external_evidence_need",
    "domain_guidance_need",
    "region_control_need",
    "structure_control_need",
    "verification_need",
)
NEED_LEVEL_VALUE = {"none": 0, "low": 1, "medium": 2, "high": 3}
VERIFICATION_FOCUS = frozenset(
    {
        "instruction_following",
        "target_identity",
        "count",
        "text_accuracy",
        "typography",
        "spatial_relation",
        "material",
        "style",
        "scene_logic",
        "non_target_preservation",
        "visual_quality",
        "guide_leakage",
    }
)
FAILURE_CODES = frozenset(
    {
        "wrong_target",
        "missing_requirement",
        "over_edit",
        "reasoning_error",
        "evidence_error",
        "region_error",
        "structure_error",
        "text_error",
        "input_assembly_error",
        "generator_artifact",
    }
)
TARGET_BINDING_STATUSES = frozenset({"bound", "ambiguous", "not_found"})


def _unit_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be numeric")
    result = float(value)
    if not 0.0 <= result <= 1.0:
        raise ValueError(f"{field_name} must be in [0,1]")
    return result


def _string_list(value: Any, field_name: str = "value") -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list")
    return [str(item).strip() for item in value if str(item).strip()]


def _json_safe(value: Any) -> Any:
    if isinstance(value, bytes):
        return {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


@dataclass(frozen=True)
class ImageItem:
    image_id: str
    data: bytes = field(repr=False, compare=False)
    source_path: str
    sha256: str
    width: int
    height: int

    def __post_init__(self) -> None:
        if not self.image_id.strip():
            raise ValueError("image_id must not be empty")
        if not isinstance(self.data, bytes) or not self.data:
            raise ValueError(f"{self.image_id}.data must contain non-empty bytes")
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"{self.image_id} requires positive width and height")
        digest = hashlib.sha256(self.data).hexdigest()
        if self.sha256 != digest:
            raise ValueError(f"{self.image_id}.sha256 does not match image bytes")

    def metadata(self) -> dict[str, Any]:
        return {
            "image_id": self.image_id,
            "source_path": self.source_path,
            "sha256": self.sha256,
            "width": self.width,
            "height": self.height,
            "bytes": len(self.data),
        }


@dataclass(frozen=True)
class TaskRequest:
    task_id: str
    text_instruction: str
    images: list[ImageItem]
    image_roles: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        validate_task_id(self.task_id)
        if not self.text_instruction.strip():
            raise ValueError("text_instruction must not be empty")
        if not self.images:
            raise ValueError("TaskRequest requires at least one image")
        if self.image_roles and (len(self.image_roles) != len(self.images)
                or any(not isinstance(role, str) or not role.strip() for role in self.image_roles)):
            raise ValueError("declared roles must describe every input image")
        expected = [f"img_{index}" for index in range(len(self.images))]
        actual = [image.image_id for image in self.images]
        if actual != expected:
            raise ValueError(
                f"images must be ordered and named {expected!r}; got {actual!r}"
            )

    def metadata(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "text_instruction": self.text_instruction,
            "images": [image.metadata() for image in self.images],
            **({"input_roles": list(self.image_roles)} if self.image_roles else {}),
        }


@dataclass(frozen=True)
class AtomicGoal:
    goal_id: str
    operation: str
    target: str
    desired_change: str
    depends_on: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any], index: int = 0) -> "AtomicGoal":
        goal = cls(
            str(data.get("goal_id") or f"g{index + 1}").strip(),
            str(data.get("operation") or "modify").strip(),
            str(data.get("target") or "").strip(),
            str(data.get("desired_change") or "").strip(),
            _string_list(data.get("depends_on", []), "depends_on"),
        )
        if not goal.target or not goal.desired_change:
            raise ValueError("atomic goal requires target and desired_change")
        return goal


@dataclass(frozen=True)
class Ambiguity:
    kind: str
    description: str
    affected_goal_ids: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Ambiguity":
        value = cls(
            str(data.get("kind") or "unspecified").strip(),
            str(data.get("description") or "").strip(),
            _string_list(data.get("affected_goal_ids", []), "affected_goal_ids"),
        )
        if not value.description:
            raise ValueError("ambiguity requires description")
        return value


@dataclass(frozen=True)
class InformationGap:
    kind: str
    description: str
    required_for: str = ""
    entity: str = ""
    modality: str = ""

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InformationGap":
        value = cls(
            str(data.get("kind") or "unspecified").strip(),
            str(data.get("description") or "").strip(),
            str(data.get("required_for") or "").strip(),
            str(data.get("entity") or "").strip(),
            str(data.get("modality") or "").strip(),
        )
        if not value.description:
            raise ValueError("information gap requires description")
        if value.modality not in {"", "text", "image", "mixed"}:
            raise ValueError("information gap modality must be text/image/mixed")
        return value


@dataclass(frozen=True)
class ImageRoleBinding:
    image_id: str
    role: str
    description: str
    confidence: float

    def __post_init__(self) -> None:
        _unit_float(self.confidence, "image role confidence")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ImageRoleBinding":
        confidence = _unit_float(data.get("confidence"), "image role confidence")
        value = cls(
            str(data.get("image_id") or "").strip(),
            str(data.get("role") or "").strip(),
            str(data.get("description") or "").strip(),
            confidence,
        )
        if not value.image_id or not value.role:
            raise ValueError("image role requires image_id and role")
        return value

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TaskProfile:
    task_family: str
    operation_group: str
    input_mode: str
    confidence: dict[str, float]
    open_set_reason: str | None = None

    def __post_init__(self) -> None:
        if self.task_family not in TASK_FAMILIES:
            raise ValueError(f"invalid task_family: {self.task_family}")
        if self.operation_group not in OPERATION_GROUPS:
            raise ValueError(f"invalid operation_group: {self.operation_group}")
        if self.input_mode not in INPUT_MODES:
            raise ValueError(f"invalid input_mode: {self.input_mode}")
        required = {"task_family", "operation_group", "input_mode"}
        if set(self.confidence) != required:
            raise ValueError(f"profile confidence must contain exactly {sorted(required)}")
        for key, value in self.confidence.items():
            _unit_float(value, f"profile confidence for {key}")
        if (
            self.task_family == "open_set"
            or self.operation_group == "open_set"
            or self.input_mode == "open_set"
        ) and not self.open_set_reason:
            raise ValueError("open_set profile requires open_set_reason")
        if self.open_set_reason and self.open_set_reason not in OPEN_SET_REASONS:
            raise ValueError(f"invalid open_set_reason: {self.open_set_reason}")

    @classmethod
    def from_dict(cls, data: dict[str, Any], image_count: int) -> "TaskProfile":
        confidence = data.get("confidence")
        if not isinstance(confidence, dict):
            raise ValueError("task_profile.confidence must be an object")
        input_mode = "single_image" if image_count == 1 else str(data.get("input_mode") or "").strip()
        if image_count > 1 and input_mode == "single_image":
            raise ValueError("multi-image task_profile cannot use input_mode=single_image")
        return cls(
            str(data.get("task_family") or "").strip(),
            normalize_operation_group(data.get("operation_group")),
            input_mode,
            {
                str(key): _unit_float(value, f"task_profile.confidence.{key}")
                for key, value in confidence.items()
            },
            str(data.get("open_set_reason") or "").strip() or None,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


REASONING_KINDS = frozenset({
    "state_prediction", "causal_effect", "view_transform", "part_assembly",
    "relation_arrangement", "rule_solution",
})


@dataclass(frozen=True)
class ReasoningRequirement:
    goal_id: str
    kind: str
    required_conclusion: str
    evidence: str
    allowed_changes: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, raw: dict, goal_ids: set[str]) -> "ReasoningRequirement":
        if not isinstance(raw, dict) or raw.get("goal_id") not in goal_ids:
            raise ValueError("reasoning requirement must reference a known goal_id")
        if raw.get("kind") not in REASONING_KINDS:
            raise ValueError("unknown reasoning requirement kind")
        for key in ("required_conclusion", "evidence"):
            if not isinstance(raw.get(key), str) or not raw[key].strip():
                raise ValueError(f"reasoning requirement requires {key}")
        return cls(raw["goal_id"], raw["kind"], raw["required_conclusion"].strip(),
                   raw["evidence"].strip(), _string_list(raw.get("allowed_changes", []), "allowed_changes"))


@dataclass(frozen=True)
class TaskAnalysis:
    atomic_goals: list[AtomicGoal]
    target_mentions: list[str]
    explicit_constraints: list[str]
    preserve_mentions: list[str]
    ambiguities: list[Ambiguity]
    risk_notes: list[str]
    unresolved_gaps: list[InformationGap]
    image_roles: list[ImageRoleBinding]
    requirements: dict[str, Any] = field(default_factory=dict)
    reasoning_requirements: list[ReasoningRequirement] = field(default_factory=list)

    @classmethod
    def from_dict(cls, data: dict[str, Any], image_ids: list[str]) -> "TaskAnalysis":
        fields = (
            "atomic_goals", "target_mentions", "explicit_constraints", "preserve_mentions",
            "ambiguities", "risk_notes", "unresolved_gaps", "image_roles",
        )
        missing = [key for key in fields if key not in data]
        if missing:
            raise ValueError(f"task_analysis missing fields: {', '.join(missing)}")
        if any(not isinstance(data[key], list) for key in fields):
            raise ValueError("all task_analysis fields must be lists")
        goals = [
            AtomicGoal.from_dict(item, index)
            for index, item in enumerate(data["atomic_goals"])
        ]
        goal_ids = {goal.goal_id for goal in goals}
        if not goals or len(goal_ids) != len(goals):
            raise ValueError("task_analysis requires non-empty atomic_goals with unique goal_id values")
        dependencies = {goal.goal_id: set(goal.depends_on) for goal in goals}
        unknown_dependencies = set().union(*dependencies.values()) - goal_ids
        if unknown_dependencies:
            raise ValueError(f"atomic goals depend on unknown goal ids: {sorted(unknown_dependencies)}")
        while dependencies:
            ready = {key for key, values in dependencies.items() if not values}
            if not ready:
                raise ValueError("atomic goal dependencies must not contain cycles or self-dependencies")
            dependencies = {key: values - ready for key, values in dependencies.items() if key not in ready}
        roles = [ImageRoleBinding.from_dict(item) for item in data["image_roles"]]
        role_ids = [role.image_id for role in roles]
        if len(role_ids) != len(set(role_ids)):
            raise ValueError("task_analysis.image_roles must bind each image at most once")
        ambiguities = [Ambiguity.from_dict(item) for item in data["ambiguities"]]
        unknown = sorted({role.image_id for role in roles} - set(image_ids))
        if unknown:
            raise ValueError(f"task_analysis contains unknown image ids: {unknown}")
        if len(image_ids) == 1:
            roles = [ImageRoleBinding(image_ids[0], "edit_base", "only input image", 1.0)]
        elif set(role_ids) != set(image_ids):
            raise ValueError("multi-image task_analysis must bind every input image")
        elif sum(role.role == "edit_base" for role in roles) > 1:
            raise ValueError("multi-image task_analysis must not declare multiple edit_base roles")
        elif not any(role.role == "edit_base" for role in roles):
            roles = [
                ImageRoleBinding(
                    image_ids[0],
                    "edit_base",
                    "fallback first image; role ambiguous",
                    0.25,
                )
                if role.image_id == image_ids[0]
                else role
                for role in roles
            ]
            ambiguities.append(
                Ambiguity(
                    "image_role",
                    "No input was confidently identified as edit_base; img_0 was selected as the deterministic fallback.",
                    [item.goal_id for item in goals],
                )
            )
        from harnessedit.requirements import normalize_requirements

        reasoning = data.get("reasoning_requirements", [])
        if not isinstance(reasoning, list):
            raise ValueError("reasoning_requirements must be a list")
        reasoning = [ReasoningRequirement.from_dict(item, goal_ids) for item in reasoning]
        if len({(item.goal_id, item.kind) for item in reasoning}) != len(reasoning):
            raise ValueError("duplicate reasoning goal_id/kind")

        return cls(
            goals,
            _string_list(data["target_mentions"], "target_mentions"),
            _string_list(data["explicit_constraints"], "explicit_constraints"),
            _string_list(data["preserve_mentions"], "preserve_mentions"),
            ambiguities,
            _string_list(data["risk_notes"], "risk_notes"),
            [InformationGap.from_dict(item) for item in data["unresolved_gaps"]],
            roles,
            normalize_requirements(
                data.get("requirements"), {goal.goal_id for goal in goals}
            ),
            reasoning,
        )

    @property
    def reasoning_kinds(self) -> set[str]:
        return {item.kind for item in self.reasoning_requirements}

    @property
    def allowed_changes(self) -> list[str]:
        return list(dict.fromkeys(change for item in self.reasoning_requirements for change in item.allowed_changes))

    def edit_base_id(self) -> str:
        binding = next((item for item in self.image_roles if item.role == "edit_base"), self.image_roles[0])
        return binding.image_id

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Need:
    level: str
    rationale: str
    confidence: float

    def __post_init__(self) -> None:
        if self.level not in NEED_LEVEL_VALUE:
            raise ValueError(f"invalid need level: {self.level}")
        if not self.rationale.strip():
            raise ValueError("need rationale must not be empty")
        _unit_float(self.confidence, "need confidence")

    @property
    def value(self) -> int:
        return NEED_LEVEL_VALUE[self.level]

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Need":
        if not isinstance(data, dict):
            raise ValueError("need must be an object")
        return cls(
            str(data.get("level") or "").strip(),
            str(data.get("rationale") or "").strip(),
            _unit_float(data.get("confidence"), "need confidence"),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VerificationNeed(Need):
    focus: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        super().__post_init__()
        unknown = sorted(set(self.focus) - VERIFICATION_FOCUS)
        if unknown:
            raise ValueError(f"invalid verification focus: {unknown}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "VerificationNeed":
        if not isinstance(data, dict):
            raise ValueError("verification_need must be an object")
        return cls(
            str(data.get("level") or "").strip(),
            str(data.get("rationale") or "").strip(),
            _unit_float(data.get("confidence"), "verification_need.confidence"),
            _string_list(data.get("focus", []), "verification_need.focus"),
        )


@dataclass(frozen=True)
class TaskSignature:
    target_grounding_need: Need
    reasoning_need: Need
    constraint_need: Need
    external_evidence_need: Need
    domain_guidance_need: Need
    region_control_need: Need
    structure_control_need: Need
    verification_need: VerificationNeed

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskSignature":
        missing = [axis for axis in SIGNATURE_AXES if axis not in data]
        if missing:
            raise ValueError(f"task_signature missing fields: {', '.join(missing)}")
        needs = {axis: Need.from_dict(data[axis]) for axis in SIGNATURE_AXES[:-1]}
        return cls(**needs, verification_need=VerificationNeed.from_dict(data["verification_need"]))

    def values(self) -> dict[str, int]:
        return {axis: getattr(self, axis).value for axis in SIGNATURE_AXES}

    def levels(self) -> dict[str, str]:
        return {axis: getattr(self, axis).level for axis in SIGNATURE_AXES}

    def to_dict(self) -> dict[str, Any]:
        return {axis: getattr(self, axis).to_dict() for axis in SIGNATURE_AXES}


@dataclass(frozen=True)
class SignatureResult:
    signature: TaskSignature

    @property
    def rationale(self) -> dict[str, str]:
        return {axis: getattr(self.signature, axis).rationale for axis in SIGNATURE_AXES}

    @property
    def confidence(self) -> dict[str, float]:
        return {axis: float(getattr(self.signature, axis).confidence) for axis in SIGNATURE_AXES}

    @classmethod
    def from_profiler_dict(cls, data: dict[str, Any]) -> "SignatureResult":
        return cls(TaskSignature.from_dict(data))

    def to_dict(self) -> dict[str, Any]:
        return {
            "needs": self.signature.to_dict(),
            "values": self.signature.values(),
            "verification_focus": list(self.signature.verification_need.focus),
        }


@dataclass(frozen=True)
class ProfileBuckets:
    family_operation: str
    family: str
    global_key: str

    def keys(self) -> dict[str, str]:
        return {"family_operation": self.family_operation, "family": self.family, "global": self.global_key}

    def to_dict(self) -> dict[str, Any]:
        return {"keys": self.keys()}


@dataclass(frozen=True)
class TargetBinding:
    goal_id: str
    image_id: str
    target: str
    region_description: str
    bbox: list[float] = field(default_factory=list)
    point: list[float] = field(default_factory=list)
    confidence: float = 0.0
    status: str = "bound"
    resolution_reason: str = ""
    geometry_confidence: float | None = None
    geometry_error: str = ""

    def __post_init__(self) -> None:
        if self.status not in TARGET_BINDING_STATUSES:
            raise ValueError(f"invalid target binding status: {self.status}")
        if not self.goal_id.strip():
            raise ValueError("target binding requires goal_id")
        _unit_float(self.confidence, "target binding confidence")
        if self.geometry_confidence is not None:
            _unit_float(self.geometry_confidence, "target geometry confidence")
        if self.status == "bound" and (not self.image_id.strip() or not self.target.strip()):
            raise ValueError("bound target binding requires image_id and target")
        if self.status != "bound" and (self.bbox or self.point):
            raise ValueError("ambiguous/not_found target bindings cannot contain coordinates")

    @property
    def is_bound(self) -> bool:
        return self.status == "bound"


@dataclass(frozen=True)
class TargetBindings:
    bindings: list[TargetBinding]
    unbound_goal_ids: list[str] = field(default_factory=list)

    def reliable(self, min_confidence: float = 0.0) -> list[TargetBinding]:
        return [
            item
            for item in self.bindings
            if item.is_bound and item.confidence >= min_confidence
        ]

    def unresolved(self) -> list[TargetBinding]:
        return [item for item in self.bindings if not item.is_bound]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["status_summary"] = {
            status: sum(item.status == status for item in self.bindings)
            for status in sorted(TARGET_BINDING_STATUSES)
        }
        return payload


@dataclass(frozen=True)
class ReasonedEffect:
    effect: str
    rationale: str = ""


@dataclass(frozen=True)
class GoalResult:
    goal_id: str
    status: str
    conclusion: str
    required_changes: list[str] = field(default_factory=list)
    requirements: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: dict) -> "GoalResult":
        from harnessedit.requirements import normalize_requirements

        if not isinstance(raw, dict) or not isinstance(raw.get("goal_id"), str) or not raw["goal_id"].strip():
            raise ValueError("Reason goal result requires goal_id")
        if raw.get("status") not in {"solved", "unresolved"}:
            raise ValueError("Reason goal status must be solved/unresolved")
        conclusion = raw.get("conclusion")
        if not isinstance(conclusion, str) or not conclusion.strip():
            raise ValueError("Reason goal result requires a conclusion or unresolved reason")
        requirements_raw = raw.get("requirements") or {}
        if not isinstance(requirements_raw, dict):
            raise ValueError("Reason derived requirements must be an object")
        requirements_raw = {key: [{"goal_id": raw["goal_id"], **row} if isinstance(row, dict) else row for row in rows]
                            if isinstance(rows, list) else rows for key, rows in requirements_raw.items()}
        requirements = normalize_requirements(requirements_raw, {raw["goal_id"]})
        changes = _string_list(raw.get("required_changes", []), "required_changes")
        if raw["status"] == "unresolved" and (changes or any(requirements.values())):
            raise ValueError("unresolved Reason goal must not supply executable answers")
        return cls(raw["goal_id"], raw["status"], conclusion.strip(), changes, requirements)


@dataclass(frozen=True)
class ReasonResult:
    necessary_effects: list[ReasonedEffect]
    assumptions: list[str] = field(default_factory=list)
    rejected_speculation: list[str] = field(default_factory=list)
    goal_results: list[GoalResult] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ConstraintSet:
    require: list[str]
    preserve: list[str]
    free: list[str]
    forbidden_changes: list[str]
    conflicts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class EvidenceItem:
    kind: str
    content: str
    role: str
    source: str = ""
    source_url: str = ""
    local_path: str = ""
    confidence: float = 0.0
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SkillGuidance:
    skill_id: str
    version: str
    stage: str
    instructions: str
    selection_reason: str
    source_path: str = ""
    risk_reduced: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PEImage:
    image_id: str
    role: str
    producer: str
    path: str
    sha256: str
    width: int
    height: int
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class StructureCondition:
    sketch_type: str
    code_path: str
    image: PEImage
    backend: str
    records: list[dict[str, Any]] = field(default_factory=list)
    render_prompt: str = ""
    reasoning: list[str] = field(default_factory=list)
    spec: dict[str, Any] = field(default_factory=dict)
    validation: dict[str, Any] = field(default_factory=dict)
    repair_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class InputItem:
    image_id: str
    role: str
    data: bytes | None = field(default=None, repr=False, compare=False)
    path: str = ""
    producer: str = "user"
    provenance: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        metadata = {
            "image_id": self.image_id, "role": self.role, "path": self.path,
            "producer": self.producer, "provenance": _json_safe(self.provenance),
        }
        if self.data:
            metadata.update({"bytes": len(self.data), "sha256": hashlib.sha256(self.data).hexdigest()})
        return metadata


@dataclass(frozen=True)
class GeneratorInput:
    prompt: str
    images: list[InputItem]
    negative_prompt: str = ""
    generation_parameters: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, list[str]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.prompt.strip():
            raise ValueError("GeneratorInput.prompt must not be empty")
        if not self.images or self.images[0].role != "edit_base" or not self.images[0].data:
            raise ValueError("GeneratorInput.images[0] must be an edit_base with bytes")

    @property
    def source_image(self) -> bytes:
        return self.images[0].data or b""

    @property
    def reference_paths(self) -> list[str]:
        return [item.path for item in self.images[1:] if item.path]

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "images": [item.to_dict() for item in self.images],
            "generation_parameters": _json_safe(self.generation_parameters),
            "provenance": {key: list(values) for key, values in self.provenance.items()},
        }


@dataclass(frozen=True)
class VerificationCheck:
    item: str
    category: str
    passed: bool
    confidence: float
    rationale: str
    check_id: str = ""
    goal_id: str = ""
    weight: float = 1.0


@dataclass(frozen=True)
class VerificationReport:
    checks: list[VerificationCheck]
    failure_codes: list[str]
    summary: str
    confidence: float
    edit_instruction: str = ""

    def __post_init__(self) -> None:
        unknown = sorted(set(self.failure_codes) - FAILURE_CODES)
        if unknown:
            raise ValueError(f"invalid verification failure codes: {unknown}")

    @property
    def passed(self) -> bool:
        return all(item.passed for item in self.checks) and not self.failure_codes

    @property
    def score(self) -> float:
        total = sum(item.weight for item in self.checks)
        return sum(item.weight for item in self.checks if item.passed) / total if total else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "passed": self.passed, "score": self.score}


@dataclass(frozen=True)
class RoutingCost:
    vlm_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "RoutingCost") -> "RoutingCost":
        return RoutingCost(**{key: getattr(self, key) + getattr(other, key) for key in asdict(self)})

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class PECost:
    llm_calls: int = 0
    vlm_calls: int = 0
    search_calls: int = 0
    vision_tool_calls: int = 0
    structure_model_calls: int = 0
    renderer_calls: int = 0
    verify_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def __add__(self, other: "PECost") -> "PECost":
        return PECost(**{key: getattr(self, key) + getattr(other, key) for key in asdict(self)})

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class GeneratorCost:
    edit_calls: int = 0
    samples: int = 0
    steps: int = 0
    pixels: int = 0
    retries: int = 0

    def __add__(self, other: "GeneratorCost") -> "GeneratorCost":
        return GeneratorCost(**{key: getattr(self, key) + getattr(other, key) for key in asdict(self)})

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


@dataclass(frozen=True)
class LatencyRecord:
    """method_seconds excludes queue_seconds; end_to_end_seconds is wall time."""
    method_seconds: float = 0.0
    queue_seconds: float = 0.0
    profiling_seconds: float = 0.0
    router_seconds: float = 0.0
    workflow_pe_seconds: float = 0.0
    generator_seconds: float = 0.0
    evaluation_seconds: float = 0.0
    end_to_end_seconds: float = 0.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class OutcomeEvaluation:
    edit_success: float
    preservation: float
    visual_quality: float
    overall_quality: float
    failure_tags: list[str]
    failure_stage: str | None
    rationale: str
    valid: bool = True
    task_specific_scores: dict[str, float] = field(default_factory=dict)
    evaluator_confidence: float = 0.0

    def __post_init__(self) -> None:
        for name in ("edit_success", "preservation", "visual_quality", "overall_quality", "evaluator_confidence"):
            if not 0.0 <= float(getattr(self, name)) <= 1.0:
                raise ValueError(f"{name} must be in [0,1]")
        for name, value in self.task_specific_scores.items():
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"task_specific_scores.{name} must be in [0,1]")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PrimitiveTrace:
    primitive: str
    backend: str
    stage: str = "primitive"
    input_summary: str = ""
    output_summary: str = ""
    details: dict[str, Any] = field(default_factory=dict)
    token_usage: dict[str, int] = field(default_factory=dict)
    tool_calls: int = 0
    cost: float = 0.0
    latency: float = 0.0
    status: str = "completed"
    error: str = ""
    attempt_index: int = 0

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


@dataclass(frozen=True)
class GeneratorTrace:
    backend: str
    input_summary: str
    output_summary: str
    parameters: dict[str, Any]
    image_count: int
    latency: float
    status: str = "completed"
    error: str = ""
    attempt_index: int = 0
    stage: str = "generator"
    request: dict[str, Any] = field(default_factory=dict)
    timing: dict[str, float] = field(default_factory=dict)

    @property
    def reference_count(self) -> int:
        return max(0, self.image_count - 1)

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


@dataclass(frozen=True)
class EvaluationTrace:
    backend: str
    input_summary: str
    output_summary: str
    token_usage: dict[str, int]
    latency: float
    status: str = "completed"
    error: str = ""
    stage: str = "evaluator"

    def to_dict(self) -> dict[str, Any]:
        return _json_safe(asdict(self))


@dataclass(frozen=True)
class GeneratorInvocationResult:
    image: bytes = field(repr=False, compare=False)
    trace: GeneratorTrace
    cost: GeneratorCost


@dataclass(frozen=True)
class HybridPlan:
    selected_primitives: list[str]
    rationale: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EditState:
    request: TaskRequest
    task_profile: TaskProfile
    task_analysis: TaskAnalysis
    task_signature: SignatureResult
    profile_buckets: ProfileBuckets
    run_dir: str = ""
    execution_guidance: str = ""
    selected_skill_id: str | None = None
    target_bindings: TargetBindings | None = None
    reason_result: ReasonResult | None = None
    constraint_set: ConstraintSet | None = None
    evidence_items: list[EvidenceItem] = field(default_factory=list)
    skill_guidance: list[SkillGuidance] = field(default_factory=list)
    structure_condition: StructureCondition | None = None
    generator_input: GeneratorInput | None = None
    generator_output: bytes | None = field(default=None, repr=False)
    verification: VerificationReport | None = None
    hybrid_plan: HybridPlan | None = None
    history: list[Any] = field(default_factory=list)
    routing_cost: RoutingCost = field(default_factory=RoutingCost)
    pe_cost: PECost = field(default_factory=PECost)
    generator_cost: GeneratorCost = field(default_factory=GeneratorCost)

@dataclass(frozen=True)
class ProfilerOutput:
    task_profile: TaskProfile
    task_analysis: TaskAnalysis
    signature_result: SignatureResult
    trace: PrimitiveTrace
    routing_cost: RoutingCost
    latency: float

@dataclass(frozen=True)
class WorkflowResult:
    task_id: str
    workflow: str
    generator: str
    final_prompt: str
    final_image: bytes = field(default=b"", repr=False, compare=False)
    final_image_path: str = ""
    generator_input: GeneratorInput | None = None
    target_bindings: TargetBindings | None = None
    constraint_set: ConstraintSet | None = None
    evidence_items: list[EvidenceItem] = field(default_factory=list)
    verification: VerificationReport | None = None
    hybrid_plan: HybridPlan | None = None
    structure_condition: StructureCondition | None = None
    trace: list[Any] = field(default_factory=list)
    generator_traces: list[GeneratorTrace] = field(default_factory=list)
    pe_cost: PECost = field(default_factory=PECost)
    generator_cost: GeneratorCost = field(default_factory=GeneratorCost)
    latency_record: LatencyRecord = field(default_factory=LatencyRecord)
    repair_count: int = 0
    status: str = "completed"
    error: str = ""
    requested_workflow: str = ""
    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "workflow": self.workflow,
            "requested_workflow": self.requested_workflow or self.workflow,
            "fixed_generator": self.generator,
            "final_prompt": self.final_prompt,
            "final_image_path": self.final_image_path,
            "generator_input": self.generator_input.to_dict()
            if self.generator_input
            else None,
            "target_bindings": self.target_bindings.to_dict()
            if self.target_bindings
            else None,
            "constraint_set": self.constraint_set.to_dict()
            if self.constraint_set
            else None,
            "evidence_items": [item.to_dict() for item in self.evidence_items],
            "verification": self.verification.to_dict() if self.verification else None,
            "hybrid_plan": self.hybrid_plan.to_dict() if self.hybrid_plan else None,
            "structure_condition": self.structure_condition.to_dict()
            if self.structure_condition
            else None,
            "trace": [_json_safe(item) for item in self.trace],
            "pe_cost": self.pe_cost.to_dict(),
            "generator_cost": self.generator_cost.to_dict(),
            "latency": self.latency_record.to_dict(),
            "repair_count": self.repair_count,
            "status": self.status,
            "error": self.error,
        }


def parse_generation_modes(value: Any) -> list[str]:
    modes = _string_list(value, "generation_modes")
    unknown = sorted(set(modes) - GENERATION_MODES)
    if unknown:
        raise ValueError(f"unknown generation mode: {', '.join(unknown)}")
    if not modes:
        raise ValueError("generator requires at least one generation mode")
    return modes


@dataclass(frozen=True)
class GeneratorSpec:
    name: str
    provider: str = "qwen_image_edit"
    base_url: str = ""
    model: str = ""
    model_path: str = ""
    revision: str = "local"
    code_root: str = ""
    generation_modes: list[str] = field(default_factory=list)
    default_params: dict[str, Any] = field(default_factory=dict)
    supports_multi_image: bool = True

    @property
    def supports_reference(self) -> bool:
        return self.supports_multi_image and "image2image" in self.generation_modes

    @classmethod
    def from_config(cls, name: str, data: dict[str, Any]) -> "GeneratorSpec":
        return cls(
            name=name,
            provider=str(data.get("provider", "qwen_image_edit")),
            base_url=str(data.get("base_url", "")),
            model=str(data.get("model", "")),
            model_path=str(data.get("model_path", "")),
            revision=str(data.get("revision", "local")),
            code_root=str(data.get("code_root", "")),
            generation_modes=parse_generation_modes(data.get("generation_modes")),
            default_params=dict(data.get("default_params", {}) or {}),
            supports_multi_image=bool(data.get("supports_multi_image", True)),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ExecutionConfig:
    values: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, data: dict[str, Any]) -> "ExecutionConfig":
        return cls(dict(data))

    def get(self, key: str, default: Any = None) -> Any:
        return self.values.get(key, default)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.values)
