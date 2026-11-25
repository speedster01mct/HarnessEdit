"""Local measured stage times; no call-price-to-seconds conversion."""
from __future__ import annotations

import json
import math
import socket
from pathlib import Path

from harnessedit.common.paths import atomic_json, digest, project_path, read_json
from harnessedit.serving.pool import file_lease, load_pool
from harnessedit.timing import CLOCK, active_seconds


def measured_seconds(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) and value > 0 else None


def missing_stages(reference, required):
    """One validation rule before collection, after collection and on resume."""
    stages = reference.get('stages', {})
    return [key for key in required if key not in stages
            or type(stages[key].get('count')) is not int or stages[key]['count'] <= 0
            or measured_seconds(stages[key].get('total')) is None]


def reference_seconds(reference):
    """Read measured means first; explicit estimates never become observations."""
    values = {key: row['total'] / row['count']
              for key, row in reference.get('stages', {}).items()
              if not missing_stages(reference, [key])}
    for key, row in reference.get('estimated_stages', {}).items():
        value = measured_seconds(row.get('seconds'))
        if key not in values and value is not None:
            values[key] = value
    return values


def measured_trace_events(run_dir, *, legacy_stages=False):
    """Return actual timed attempts, including diagnostics for rejected/no-op paths."""
    path = Path(run_dir) / 'trace.jsonl'
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.is_file() else []
    result = []
    for event in events:
        if event.get('stage') in {'evaluator', 'evaluation', 'benchmark_judge'}:
            continue
        guidance = event.get('guidance_timing')
        if guidance:
            event = {**event, 'action': 'RouteGuidance', 'latency': guidance['latency'],
                     'timing': {'queue_seconds': guidance['queue_seconds']}}
        stage = event.get('action') or event.get('primitive') or (
            'GenerateImage' if event.get('stage') == 'generator' else None)
        if not stage or (stage == 'TaskAnalyzer' and not legacy_stages):
            continue
        seconds = event.get('latency_seconds', event.get('latency'))
        timing = event.get('timing') or event.get('details', {}).get('timing', {})
        queue = timing.get('queue_seconds', 0)
        valid_queue = type(queue) in (int, float) and math.isfinite(queue) and queue >= 0
        active = max(0., seconds - queue) if measured_seconds(seconds) and valid_queue else None
        result.append({'stage': stage, 'status': event.get('status', 'completed'),
                       'active_seconds': active, 'error': event.get('error', ''),
                       'summary': event.get('summary', event.get('output_summary', ''))})
    return result


class LatencyModel:
    def __init__(self, routing, context=None):
        options = routing.get("latency", {})
        self.options = options
        self.weight = float(routing.get("utility", {}).get("latency_weight", .03))
        self.context = context or routing.get("execution_context", {})
        self.reference = options.get("reference")
        self.observation_enabled = options.get("observe", True)
        pool = load_pool() or {}
        key = digest({"clock": CLOCK, "host": socket.gethostname(), "generator": self.context.get("generator"),
                      "revision": self.context.get("generator_revision"), "vlm": self.context.get("vlm"),
                      "execution": self.context.get("method"),
                      "timing_profile": options.get("profile", "default"),
                      "pool_sizes": [len(pool.get(role, pool.get("groups", []))) for role in ("vlm", "judge", "generator", "prompt_enhancer")]})[:24]
        self.path = project_path(options.get("directory", "outputs/cache/latency")) / (key + ".json")

    def table(self):
        return read_json(self.path) if self.path.is_file() else {"stages": {}}

    def observe(self, samples, *, direct_seconds=None, observation_id=None):
        if not self.observation_enabled:
            return
        values = {key: [value for value in (seconds if isinstance(seconds, list) else [seconds])
                        if measured_seconds(value)] for key, seconds in samples.items()}
        if measured_seconds(direct_seconds):
            values["Direct"] = [direct_seconds]
        if not any(values.values()):
            return
        with file_lease(self.path.with_suffix(".lock"), label="latency observations", blocking=True):
            table = self.table()
            if observation_id and observation_id in table.get("observed_runs", []):
                return
            for key, seconds in values.items():
                if not seconds:
                    continue
                item = table["stages"].setdefault(key, {"total": 0., "count": 0})
                item["total"] += sum(seconds)
                item["count"] += len(seconds)
            if observation_id:
                table.setdefault("observed_runs", []).append(observation_id)
            atomic_json(self.path, table)

    def observe_run(self, payload, run_dir, *, legacy_stages=False):
        if not self.observation_enabled:
            return
        latency = payload.get("latency", {})
        if latency.get("clock") not in {CLOCK, "editing_wall"} and not legacy_stages:
            return
        path = Path(run_dir) / "trace.jsonl"
        stages = measured_trace_events(run_dir, legacy_stages=legacy_stages)
        samples = {}
        for event in stages:
            if event['status'] == 'completed' and measured_seconds(event['active_seconds']):
                samples.setdefault(event['stage'], []).append(event['active_seconds'])
        direct = None
        if payload.get("route", {}).get("selected_by") == "direct_baseline":
            direct = active_seconds(latency)
        elif legacy_stages and payload.get("route", {}).get("selected_workflow") == "DirectPE":
            direct = latency.get("generator_seconds")
        # Final judging appends to trace.jsonl. It must not create a second timing
        # observation for the same edit when calibration imports it after Judge.
        observation_id = digest([str(path.resolve()), stages])
        if observation_id in self.table().get('observed_runs', []):
            return
        # Recognize traces already imported by the previous full-trace hash scheme.
        if path.is_file():
            raw = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
            before_judge = [e for e in raw if e.get('stage') not in {'evaluator', 'evaluation', 'benchmark_judge'}]
            old_ids = {digest([str(path.resolve()), raw]), digest([str(path.resolve()), before_judge])}
            if old_ids.intersection(self.table().get('observed_runs', [])):
                return
        self.observe(samples, direct_seconds=direct, observation_id=observation_id)

    def incremental(self, plan, baseline, *, guidance=False):
        table = self.reference if self.reference is not None else self.table()
        means = reference_seconds(table)
        fallback = {"Direct": 20., "TaskAnalyzer": 2., "SearchEvidence": 20., "ConstructStructure": 10.,
                    **self.options.get("fallback_seconds", {})}
        missing, estimated = [], []
        def seconds(stage):
            if stage in means:
                if missing_stages(table, [stage]):
                    estimated.append(stage)
                return means[stage]
            missing.append(stage)
            if self.options.get("missing_policy", "estimate") == "error":
                raise ValueError("missing routing timing reference: " + stage)
            estimated.append(stage)
            # Explicit seconds estimates, never inferred from token/call prices.
            return float(fallback.get(stage, means.get("TaskAnalyzer", fallback["TaskAnalyzer"])))
        reference = seconds("Direct")
        if not math.isfinite(reference) or reference <= 0:
            raise ValueError("Direct timing reference must be positive")
        stages = getattr(plan, "model_stages", plan.primitives)
        incremental = 0.
        for stage in plan.primitives:
            if stage == "ConsultSkill" or stage not in stages:
                continue
            if stage == "AssembleInput" and (plan == baseline or
                    getattr(plan, "refinement_base", "original") == "previous_output"):
                continue
            incremental += seconds(stage)
        if guidance:
            incremental += seconds("RouteGuidance")
        extra = plan.generation_calls - baseline.generation_calls
        if extra:
            incremental += extra * (seconds("GenerateImage") if "GenerateImage" in means else reference)
        relative = incremental / reference
        return self.weight * relative, {"estimated_incremental_seconds": incremental,
            "estimated_latency_ratio": 1 + relative, "latency_reference_seconds": reference,
            "latency_calibrated": not missing and not estimated, "unmeasured_stages": sorted(set(missing)),
            "estimated_stages": sorted(set(estimated)), "latency_reference_complete": not missing,
            "timing_source": "explicit_estimate" if estimated else "measured", "guidance_included": guidance}
