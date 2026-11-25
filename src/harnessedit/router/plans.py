from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class WorkflowEstimate:
    workflow: str
    prior_utility: float | None = None
    reasons: list[str] = field(default_factory=list)
    prior_breakdown: dict[str, float] = field(default_factory=dict)
    relevant: bool = True
    plan: dict = field(default_factory=dict)
    predicted_quality_gain: float = 0.0
    predicted_incremental_cost: float = 0.0
    predicted_quality: float | None = None
    selection_utility: float | None = None
    experience_correction: float = 0.0

    def to_dict(self) -> dict:
        if self.prior_utility is None:
            value = {"workflow": self.workflow, "plan": self.plan, "reasons": self.reasons}
            if self.predicted_quality is not None:
                value.update(predicted_quality=self.predicted_quality,
                             estimated_incremental_cost=self.predicted_incremental_cost,
                             selection_utility=self.selection_utility)
            return value
        return {key: value for key, value in asdict(self).items() if value is not None}
