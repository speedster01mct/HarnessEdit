"""Training histories, readiness and atomic publication of reusable Train memory."""
from __future__ import annotations

import shutil
import json

from harnessedit.artifacts import expand_run_artifact
from harnessedit.memory.layout import model_folder
import harnessedit.experiments.engine.execution as execution
from harnessedit.common.identity import execution_configuration
from harnessedit.judging.learning import LearningEvaluation
from harnessedit.common.paths import atomic_json, digest, project_path, read_json
from harnessedit.training.planning import WarmupPlan, WARMUP_POLICY
from harnessedit.common.sampling import matches_task
from harnessedit.memory.trajectory_store import observation


def training_root(settings, override=None):
    return project_path(override or settings["dataset_root"])


def identities(data, base, settings, judge, single_pass=False):
    executor = digest(execution_configuration(base, single_pass))
    collection = {"strategy": WARMUP_POLICY, "seed": settings["seed"],
                  "collection": settings["collection"], "dev": settings["dev"],
                  "coverage": base.default.get("warmup", {}).get("coverage", {})}
    reusable = {"dataset": data, "execution_fingerprint": executor, "collection": collection}
    name = base.default["generator"]["name"]
    identity = {**reusable, "learning_context_id": judge.context_id, "generator_id": name,
                "generator": {"id": name, "model": base.generators[name]["model"],
                              "revision": base.generators[name].get("revision", "local")}}
    return digest(identity)[:20], {**identity, "reuse_fingerprint": digest(reusable)}


def reuse_generations(root, history, identity):
    """A changed Judge reuses compatible images, never old scores or writable hardlinks."""
    if (history / "plans").exists():
        return
    candidates = sorted(history.parent.glob("*/manifest.json"))
    for manifest in candidates:
        saved = read_json(manifest)
        if manifest.parent == history or saved.get("reuse_fingerprint") != identity["reuse_fingerprint"]:
            continue
        if not (manifest.parent / "plans/train").is_dir():
            continue
        for folder in ("plans/train", "analysis", "runs/train"):
            source = manifest.parent / folder
            if source.is_dir():
                shutil.copytree(source, history / folder,
                                ignore=shutil.ignore_patterns("judge.json", "sample.json", ".*"))
        return


def records_from_history(root, history, samples, context_id):
    """Only valid Train observations; paths stay portable with the dataset package."""
    records = []
    for sample in samples:
        plan_path = history / "plans/train" / f"{sample.sample_id}.json"
        if not plan_path.is_file() or read_json(plan_path).get("status") == "failed":
            continue
        plan = WarmupPlan.from_dict(read_json(plan_path), sample.request())
        for workflow in plan.workflows:
            run = history / "runs/train" / sample.sample_id / workflow
            if not (run / "judge.json").is_file() or not (run / "result.json").is_file():
                continue
            evaluation = LearningEvaluation(**read_json(run / "judge.json")["evaluation"])
            if evaluation.evaluation_context_id != context_id:
                raise ValueError("training judgement belongs to another scoring protocol")
            payload = expand_run_artifact(read_json(run / "result.json"), run / "result.json")
            if payload["execution"]["status"] != "completed" or not evaluation.valid:
                continue
            if not matches_task(sample, payload["task"]) or execution.final_image(payload, run) is None:
                raise ValueError("scored training result is missing or belongs to another task")
            record = observation(payload, read_json(run / "judge.json")["evaluation"],
                source=(run / "result.json").relative_to(history).as_posix(),
                source_identity={"training_id": history.name}, seed=read_json(plan_path)["seed"],
                judge_record=read_json(run / "judge.json"))
            records.append(record)
    return records


def inspect_history(root, history, splits, context_id, settings, memory):
    pending, ignored, valid, failures, planned = [], [], {}, [], 0
    entries = [("train", splits["train"])]
    if settings["dev"]["enabled"]:
        from harnessedit.training.dev import METHODS
        entries += [(f"dev/{method}", splits["dev"]) for method in METHODS]
    snapshot = history / "trajectories.jsonl"
    checksum = digest(snapshot.read_bytes()) if snapshot.is_file() else None
    for split, samples in entries:
        for sample in samples:
            label = f"{split}/{sample.sample_id}"
            path = history / f"plans/{split}" / f"{sample.sample_id}.json"
            if not path.is_file():
                pending.append(label + ": missing plan")
                continue
            raw = read_json(path)
            if raw.get("seed") != settings["seed"] or raw.get("sample_digest") != sample.provenance["sample_digest"]:
                raise ValueError("training plan seed or sample identity changed")
            if raw.get("status") == "failed" and raw.get("error"):
                failures.append(label + ": " + raw["error"])
                planned += int(split != "train")
                continue
            plan = WarmupPlan.from_dict(raw, sample.request())
            if raw.get("status") != "planned":
                pending.append(label + ": plan not frozen")
                continue
            if split.startswith("dev/") and raw.get("memory_sha256") != (checksum if split == "dev/warm-frozen" else None):
                raise ValueError("Dev selection belongs to a different frozen Memory")
            for workflow in plan.workflows:
                planned += 1
                trial = label + "/" + workflow
                run = history / "runs" / split / sample.sample_id
                if split == "train":
                    run /= workflow
                if not (run / "sample.json").is_file():
                    pending.append(trial + ": missing terminal record")
                    continue
                row = read_json(run / "sample.json")
                if (row.get("sample_id") != sample.sample_id or row.get("seed") != settings["seed"]
                        or row.get("requested_workflow") != workflow
                        or row.get("plan_sha256") != digest(next(e.plan for e in plan.route.estimates if e.workflow == workflow))):
                    raise ValueError("training trial does not match its frozen execution plan")
                if row.get("status") in {"failed", "unavailable", "budget_exhausted"} and row.get("error"):
                    if not ((run / "result.json").is_file() or (run / "failure.json").is_file()):
                        pending.append(trial + ": failure lacks diagnostic")
                    else:
                        failures.append(trial)
                    continue
                if row.get("status") != "completed" or not (run / "judge.json").is_file():
                    pending.append(trial + ": incomplete generation or judgement")
                    continue
                evaluation = LearningEvaluation(**read_json(run / "judge.json")["evaluation"])
                result = run / "result.json"
                payload = expand_run_artifact(read_json(result), result)
                image = execution.final_image(payload, run)
                if (not matches_task(sample, payload["task"]) or image is None
                        or not (run / "trace.jsonl").is_file()):
                    pending.append(trial + ": inconsistent image/task artifacts")
                    continue
                if evaluation.evaluation_context_id != context_id:
                    raise ValueError("training Judge context mismatch")
                if evaluation.valid != bool(row.get("judge_valid")):
                    pending.append(trial + ": judgement/index mismatch")
                elif evaluation.valid:
                    cache = read_json(run / "judge.json")
                    # The cache fingerprint binds the output bytes; validate it on reuse.
                    spec = read_json(history / "judge_specs" / split.split("/")[0] / f"{sample.sample_id}.json")["spec"]
                    from dataclasses import replace
                    from harnessedit.judging.learning import HarnessJudge
                    private = replace(sample, evaluation_context={**sample.evaluation_context, "compiled_spec": spec})
                    judge = HarnessJudge(None, settings["resolved_judge"])
                    if cache["fingerprint"] != judge.fingerprint(private, image):
                        pending.append(trial + ": output or Judge inputs changed")
                        continue
                    valid[(split, sample.sample_id, workflow)] = evaluation.learning_reward
                else:
                    ignored.append(trial)
    expected = {(sample, workflow): reward for (split, sample, workflow), reward in valid.items() if split == "train"}
    records = [json.loads(line) for line in snapshot.read_text().splitlines() if line.strip()] if snapshot.is_file() else []
    actual = {(r["task_id"], r["selected_workflow"]): r["reward"] for r in records if r["valid"]}
    if actual != expected:
        pending.append("Train Memory does not match valid Train judgements")
    covered = 0
    for sample in splits["train"]:
        direct = ("train", sample.sample_id, "DirectPE") in valid
        plan_path = history / "plans/train" / f"{sample.sample_id}.json"
        names = read_json(plan_path).get("workflows", []) if plan_path.is_file() else []
        enhanced = [n for n in names if n != "DirectPE"]
        if direct and (not enhanced or any(("train", sample.sample_id, n) in valid for n in enhanced)):
            covered += 1
    fraction = covered / len(splits["train"])
    if not actual:
        pending.append("no valid Train Memory")
    if fraction < settings["readiness"]["min_valid_task_fraction"]:
        pending.append(f"Train valid task coverage {fraction:.1%} is below the configured minimum")
    unscored_train = sum(label.startswith("train/") for label in ignored)
    if unscored_train > settings["readiness"]["max_unscored_trials"]:
        pending.append(f"{unscored_train} unscored Train trials exceed the configured limit")
    return {"complete": not pending and not ignored and not failures, "usable": not pending,
            "planned_trials": planned, "judged_trials": len(valid), "train_records": len(actual),
            "train_valid_tasks": covered, "train_task_fraction": fraction,
            "failures": failures, "ignored_judgements": ignored, "pending": pending}


def publish(root, history, memory, manifest, status, policy=None):
    """Publish collection readiness; distilled experience has its own pointer."""
    atomic_json(history / "readiness.json", status)
    if status["usable"]:
        atomic_json(model_folder(root, "memory", manifest["generator_id"]) / "collection_active.json",
                    {"history": history.relative_to(root).as_posix(), "training_id": manifest["training_id"]})
