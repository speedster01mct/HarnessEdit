"""Content-addressed native Judge calls with bounded retries and per-call resume."""
from __future__ import annotations

import base64
import io
import time
from pathlib import Path

from PIL import Image

from harnessedit.judging.contracts import BenchmarkEvaluation
from harnessedit.common.samples import BenchmarkSample
from harnessedit.common.paths import atomic_json, digest, read_json


class CachedJudge:
    benchmark = ""
    protocol_id = ""
    patches = ()
    result_type = BenchmarkEvaluation

    def inputs(self, sample, output):
        raise NotImplementedError

    def parse_answer(self, answer, sample, value):
        raise NotImplementedError

    def summarize(self, sample, raw):
        raise NotImplementedError

    def identity_extensions(self):
        return {}

    def retry_prompt(self, value, error):
        return value["prompt"]

    def recover_dimension(self, dimension, sample, value):
        return False

    def __init__(self, backend, prompts: dict, prompt_digest: str, config: dict):
        self.backend, self.prompts, self.config = backend, prompts, dict(config)
        self.identity = {"model": config["model"], "checkpoint_id": config.get("checkpoint_id") or config["model"],
                         "prompts_sha256": prompt_digest,
                         "parameters": {key: value for key, value in config.items() if key != "base_url"},
                         "protocol_id": self.protocol_id, "compatibility_patches": list(self.patches),
                         **self.identity_extensions()}
        self.context_id = digest(self.identity)

    def image_url(self, path):
        with Image.open(path) as original:
            image = original.convert("RGB")
            image.thumbnail((int(self.config.get("image_max_side", 768)),) * 2)
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG")
        return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")

    def _messages(self, prompt: str, paths: list[Path], labels: list[str] | None = None) -> list[dict]:
        content = [{"type": "text", "text": prompt}]
        if labels is not None and len(labels) != len(paths):
            raise ValueError("Judge image labels do not match image inputs")
        for index, path in enumerate(paths):
            if labels is not None:
                content.append({"type": "text", "text": labels[index]})
            content.append({"type": "image_url", "image_url": {
                "url": self.image_url(path),
                "detail": self.config.get("detail", "high")}})
        return [{"role": "user", "content": content}]

    def fingerprint(self, sample, output):
        inputs = self.inputs(sample, output)
        return digest({"context": self.context_id, "sample": sample.provenance["sample_digest"],
                              "output": digest(output.read_bytes()), "dimensions": {
                                  key: {"prompt": value["prompt"],
                                        "images": [digest(path.read_bytes()) for path in value["images"]],
                                        **({"labels": value["labels"]} if "labels" in value else {})}
                                  for key, value in inputs.items()}})
    def evaluate(self, sample: BenchmarkSample, output: Path, judge_path: Path) -> BenchmarkEvaluation:
        inputs = self.inputs(sample, output)
        fingerprint = self.fingerprint(sample, output)
        record = read_json(judge_path) if judge_path.is_file() else {}
        if record and record.get("fingerprint") != fingerprint:
            raise ValueError("Judge cache belongs to another output/protocol; use a new experiment")
        record.update(fingerprint=fingerprint, judge_identity=self.identity, dimensions=record.get("dimensions", {}))
        if getattr(self, "parser_identity", None):
            record["parser_identity"] = self.parser_identity
        for name, value in inputs.items():
            dimension = record["dimensions"].setdefault(name, {"attempts": []})
            if "raw_score" in dimension:
                continue
            if self.recover_dimension(dimension, sample, value):
                atomic_json(judge_path, record)
                continue
            # Retry budgets are per invocation; successful dimensions survive restarts.
            format_failures = transport_failures = 0
            while True:
                started, answer, received = time.perf_counter(), "", False
                attempt = {"prompt_name": value["prompt_name"],
                           "request_sent": False,
                           "image_roles": value.get("labels") or [
                               "result" if p == output else "reference" if p == sample.evaluation_context.get("reference_image")
                               else "source" for p in value["images"]]}
                try:
                    self.backend.last_usage = {}
                    prompt = (self.retry_prompt(value, dimension["attempts"][-1]["error"])
                              if format_failures else value["prompt"])
                    messages = self._messages(prompt, value["images"], value.get("labels"))
                    attempt["request_sent"] = True
                    answer = self.backend.think_messages(messages)
                    received = True
                    raw_score = self.parse_answer(answer, sample, value)
                except Exception as exc:
                    attempt.update(error=f"{type(exc).__name__}: {exc}")
                    is_format = received
                    attempt["error_type"] = "format" if is_format else "transport_or_input"
                    format_failures += int(is_format)
                    transport_failures += int(not is_format)
                    exhausted = (format_failures > int(self.config.get("format_retries", 1)) or
                                 transport_failures > int(self.config.get("transport_retries", 1)))
                else:
                    dimension["raw_score"] = raw_score
                    if getattr(self, "parser_identity", None):
                        attempt["parser_identity"] = self.parser_identity
                    exhausted = False
                attempt.update(answer=answer, usage=dict(getattr(self.backend, "last_usage", {})),
                               service_url=getattr(self.backend, "last_base_url", None),
                               latency_seconds=time.perf_counter() - started)
                dimension["attempts"].append(attempt)
                atomic_json(judge_path, record)
                if "raw_score" in dimension:
                    break
                if exhausted:
                    evaluation = self.result_type(self.benchmark, self.protocol_id, self.context_id, False, {},
                                                     None, None, None, self.identity, attempt["error"])
                    record["evaluation"] = evaluation.to_dict()
                    atomic_json(judge_path, record)
                    return evaluation
        metrics = self.summarize(sample, {name: value["raw_score"] for name, value in record["dimensions"].items()})
        evaluation = self.result_type(self.benchmark, self.protocol_id, self.context_id, True, metrics,
                                         metrics["score_percentage"], metrics["learning_reward"],
                                         metrics.get("completion"), self.identity)
        record["evaluation"] = evaluation.to_dict()
        atomic_json(judge_path, record)
        return evaluation
