from __future__ import annotations
from dataclasses import dataclass, asdict
from harnessedit.common.paths import digest


@dataclass(frozen=True)
class ExperimentSpec:
    benchmark: str
    generator: str
    mode: str
    objective: str
    memory_source_generator: str | None
    snapshot_sha256: str | None
    seed: int
    data_identity: str
    sample_ids: tuple[str, ...]
    method_identity: str
    judge_identity: str
    online: tuple = ()
    router: tuple = ()

    @property
    def identity(self):
        return digest(asdict(self))[:24]
