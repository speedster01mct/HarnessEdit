from __future__ import annotations
import math
from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class BenchmarkEvaluation:
    benchmark: str
    protocol_id: str
    evaluation_context_id: str
    valid: bool
    metrics: dict[str, Any]
    score: float | None
    learning_reward: float | None
    completion: bool | None
    judge_identity: dict[str, Any]
    error: str = ""

    def __post_init__(self) -> None:
        if self.valid and (self.score is None or self.learning_reward is None):
            raise ValueError("valid benchmark evaluation requires score and reward")
        if not self.valid and (self.score is not None or self.learning_reward is not None):
            raise ValueError("invalid benchmark evaluation must not fabricate scores")
        if self.score is not None and not math.isfinite(self.score):
            raise ValueError("benchmark score must be finite")
        if self.learning_reward is not None and (
            not math.isfinite(self.learning_reward) or not 0 <= self.learning_reward <= 1
        ):
            raise ValueError("learning_reward must be finite and in [0,1]")

    def to_dict(self) -> dict:
        return asdict(self)

    def memory_outcome(self) -> dict:
        if not self.valid:
            raise ValueError("invalid Judge cannot enter scoring Memory")
        return {"valid": True, "learning_reward": self.learning_reward,
                "evaluation_context_id": self.evaluation_context_id,
                "benchmark": self.benchmark, "protocol_id": self.protocol_id,
                "metrics": self.metrics, "failure_tags": [], "failure_stage": None}
