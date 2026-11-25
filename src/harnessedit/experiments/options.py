"""Explicit overrides for new studies; legacy runs keep their original contract."""
from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class StudyRunOptions:
    sample_ids: tuple[str, ...]
    order_seed: int = 0
    generation_seed: int = 0
    effective_lambda: float = 0.03
    latency_reference: dict | None = None
    memory_kind: str = "train"
    read_only_audit: bool = False
    flush_principles: bool = False
    global_m0: str | None = None
    max_in_flight: int = 12

    def __post_init__(self):
        if not self.sample_ids or len(set(self.sample_ids)) != len(self.sample_ids):
            raise ValueError("study selection must contain unique sample IDs")
        if any(type(v) is not int for v in (self.order_seed, self.generation_seed)):
            raise ValueError("study seeds must be integers")
        if type(self.effective_lambda) not in (float, int) or not math.isfinite(self.effective_lambda) or self.effective_lambda < 0:
            raise ValueError("effective lambda must be finite and nonnegative")
        if self.memory_kind not in {"train", "deployment", "none"}:
            raise ValueError("unknown study memory role")
        if self.read_only_audit and self.flush_principles:
            raise ValueError("audit cannot update principles")
        if type(self.max_in_flight) is not int or self.max_in_flight < 1:
            raise ValueError("max_in_flight must be a positive integer")

    def configure(self, base, settings):
        settings["experiment"]["routing_cost_scale"] = 1.0
        routing = base.default["routing"]
        routing["utility"]["latency_weight"] = self.effective_lambda
        routing.setdefault("latency", {}).update(observe=False, reuse_analysis=False)
        if self.latency_reference is not None:
            routing["latency"]["reference"] = self.latency_reference

    def select(self, samples):
        index = {s.sample_id: s for s in samples}
        if len(index) != len(samples) or set(self.sample_ids) - set(index):
            raise ValueError("study selection differs from native sample pool")
        return [index[key] for key in self.sample_ids]

    def metadata(self):
        import json
        return json.loads(json.dumps(asdict(self)))
