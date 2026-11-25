"""Reuse input analysis across test settings, never a route or Judge answer."""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from harnessedit.common.paths import atomic_json, digest, read_json
from harnessedit.profile import ProfileBucketizer
from harnessedit.schemas import (
    ProfilerOutput,
    PrimitiveTrace,
    RoutingCost,
    SignatureResult,
    TaskAnalysis,
    TaskProfile,
)
from harnessedit.serving.pool import file_lease


def prepare_analysis(runtime, request, root: Path, method_fingerprint: str):
    task = request.metadata()
    identity = {"method": method_fingerprint, "instruction": request.text_instruction,
                "images": [[image.image_id, image.sha256] for image in request.images],
                "input_roles": list(request.image_roles)}
    key = digest(identity)
    root.mkdir(parents=True, exist_ok=True)
    path = root / f"{key}.json"
    # Per-input locks keep unrelated requests parallel; no model call under a global lock.
    with file_lease(root / ".locks" / key, label="shared task analysis", blocking=True):
        if path.is_file():
            raw = read_json(path)
            if raw["identity"] != identity:
                raise ValueError("analysis cache identity mismatch")
            profile = TaskProfile.from_dict(raw["profile"], len(request.images))
            analysis = TaskAnalysis.from_dict(raw["analysis"], [image.image_id for image in request.images])
            signature = SignatureResult.from_profiler_dict(raw["signature"])
            trace = PrimitiveTrace(**raw["trace"])
            trace = replace(trace, status="reused", details={**trace.details, "task": task,
                            "analysis_cache": str(path), "analysis_accounting": "same_workload"})
            profiled = ProfilerOutput(profile, analysis, signature, trace,
                                      RoutingCost(**raw["routing_cost"]), raw["latency"])
            return profiled, ProfileBucketizer().bucketize(profile)
        profiled, buckets = runtime.analyze(request)
        profiled = replace(profiled, trace=replace(profiled.trace, details={**profiled.trace.details, "task": task}))
        atomic_json(path, {"identity": identity, "profile": profiled.task_profile.to_dict(),
                    "analysis": profiled.task_analysis.to_dict(), "signature": profiled.signature_result.signature.to_dict(),
                    "trace": profiled.trace.to_dict(), "routing_cost": profiled.routing_cost.to_dict(),
                    "latency": profiled.latency})
        return profiled, buckets
