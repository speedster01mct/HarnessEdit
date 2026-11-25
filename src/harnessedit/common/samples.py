from __future__ import annotations
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any
from harnessedit.backends.image_payloads import image_metadata
from harnessedit.schemas import ImageItem, TaskRequest
from harnessedit.common.paths import digest


@dataclass(frozen=True)
class BenchmarkSample:
    sample_id: str
    source_id: str
    instruction: str
    images: tuple[Path, ...]
    evaluation_context: dict[str, Any] = field(repr=False)
    provenance: dict[str, Any] = field(default_factory=dict)

    def request(self) -> TaskRequest:
        images = []
        for index, path in enumerate(self.images):
            data = path.read_bytes()
            meta = image_metadata(data)
            images.append(ImageItem(f"img_{index}", data, str(path), digest(data), meta["width"], meta["height"]))
        return TaskRequest(self.sample_id, self.instruction, images)
