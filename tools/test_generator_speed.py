#!/usr/bin/env python3
"""Compare three native editors on the same tasks and GPU, without VLM or Judge."""
from __future__ import annotations

import argparse
import csv
import io
import json
import math
import os
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from contextlib import contextmanager
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

from harnessedit.backends.image_payloads import first_json_image, image_data_url, normalize_png
from harnessedit.config import load_mapping
from harnessedit.common.paths import atomic_json, atomic_text, digest, project_path, read_json
from harnessedit.common.sampling import order_samples, select_test_subset
from harnessedit.serving.pool import file_lease, stop_service_groups

GENERATORS = ("flux2_klein_9b", "qwen_image_edit_local", "bagel_7b_mot")
LABELS = ("FLUX.2-klein-9B", "Qwen-Image-2.1", "BAGEL-7B-MoT")


def prepare(args):
    config_dir = project_path(args.config_dir)
    config = load_mapping(config_dir / "evaluation" / f"{args.benchmark}.yaml")
    dataset = import_module(f"harnessedit.benchmarks.{args.benchmark}.dataset")
    samples, identity, _ = dataset.load_dataset(config, args.benchmarks_root)
    samples, _ = select_test_subset(samples, {"test_subset": {"count": args.count, "seed": args.seed}},
                                    stratify_tasks=args.benchmark == "krisbench")
    samples = order_samples(samples, args.seed)
    generators = load_mapping(config_dir / "generators.yaml")
    specs = {name: generators[name] for name in GENERATORS}
    qwen_path = os.environ.get("QWEN_IMAGE_EDIT_MODEL_PATH")
    if qwen_path:
        specs["qwen_image_edit_local"]["model_path"] = qwen_path
    for spec in specs.values():
        spec["model_path"] = str(project_path(spec["model_path"]))
        if spec.get("code_root"):
            spec["code_root"] = str(project_path(spec["code_root"]))
    definition = {"benchmark": args.benchmark, "dataset_sha256": identity["dataset_sha256"],
        "seed": args.seed, "warmup_requests": args.warmup, "dtype": args.dtype,
        "timing": "server service_seconds; load, warmup, queue, network and judge excluded",
        "generators": {name: {key: value for key, value in spec.items() if key != "base_url"}
                       for name, spec in specs.items()},
        "implementation": {str(path.relative_to(ROOT)): digest(path.read_bytes()) for path in
            [Path(__file__), ROOT / "src/harnessedit/serving/image_edit.py",
             *sorted((ROOT / "src/harnessedit/serving/generator_adapters").glob("*.py"))]},
        "tasks": [{"sample_id": s.sample_id, "instruction": s.instruction,
                   "images": [str(p) for p in s.images],
                   "image_sha256s": [digest(p.read_bytes()) for p in s.images],
                   "category": s.evaluation_context["category"]} for s in samples]}
    root = project_path(args.output_dir)
    manifest = root / "manifest.json"
    if manifest.exists() and read_json(manifest) != definition:
        raise ValueError("speed test tasks or settings changed; choose a new --output-dir")
    atomic_json(manifest, definition)
    return root, definition, specs


def select_gpu(requested):
    if requested != "auto":
        if "," in requested:
            raise ValueError("use one GPU for all three models")
        return requested
    result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.used,utilization.gpu",
                             "--format=csv,noheader,nounits"],
                            check=True, capture_output=True, text=True)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = {value.strip() for value in visible.split(",")} if visible is not None else None
    for row in csv.reader(result.stdout.splitlines(), skipinitialspace=True):
        index, uuid, used, utilization = [value.strip() for value in row]
        if allowed is not None and index not in allowed and uuid not in allowed:
            continue
        if int(used) <= 1024 and int(utilization) <= 10:
            return index
    raise ValueError("no idle GPU found; free one GPU or specify --gpu explicitly")


def python_command(name, bagel_env):
    command = [sys.executable]
    if name == "bagel_7b_mot" and bagel_env:
        conda = os.environ.get("CONDA_EXE") or shutil.which("conda")
        if not conda or not Path(conda).is_file():
            raise ValueError("BAGEL needs Conda; set CONDA_EXE or use --bagel-env '' for the current environment")
        command = [conda, "run", "--no-capture-output", "-n", bagel_env, "python"]
    # Match serve.sh: prefer the selected environment's nvJitLink over system CUDA.
    code = ("import sysconfig; from pathlib import Path; "
            "p=Path(sysconfig.get_path('purelib'))/'nvidia/nvjitlink/lib'; "
            "print(p if (p/'libnvJitLink.so.12').is_file() else '')")
    library = subprocess.check_output([*command, "-c", code], text=True).strip()
    if library:
        command = ["env", f"LD_LIBRARY_PATH={library}" +
                   (":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""), *command]
    return command


def http_json(url, *, payload=None, timeout=5):
    request = urllib.request.Request(url,
        data=json.dumps(payload, ensure_ascii=False).encode() if payload is not None else None,
        headers={"Content-Type": "application/json"})
    # Owned loopback services never need the user's internet proxy.
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(request, timeout=timeout) as response:
        return json.load(response)


@contextmanager
def model_service(name, spec, args, gpu, root, command):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    folder = root / name
    folder.mkdir(parents=True, exist_ok=True)
    log_path = folder / "service.log"
    env = {key: value for key, value in os.environ.items()
           if key not in {"EDITROUTER_SERVICE_GROUP", "EDITROUTER_VLM_BASE_URL", "EDITROUTER_GENERATOR_BASE_URL"}}
    env["EDITROUTER_SERVICE_MANIFEST"] = str(root / ".private_service_pool.json")
    command = [*command, "-m", "harnessedit.serving.image_edit", "--generator", name,
               "--config-dir", str(project_path(args.config_dir)), "--model-path", spec["model_path"],
               "--visible-devices", gpu, "--load-mode", "single", "--dtype", args.dtype,
               "--host", "127.0.0.1", "--port", str(port)]
    if spec.get("code_root"):
        command += ["--code-root", spec["code_root"]]
    print(f"[speed/load] generator={name} gpu={gpu} log={log_path}", flush=True)
    with log_path.open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            deadline = time.monotonic() + args.load_timeout
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"{name} exited ({process.returncode}); inspect {log_path}")
                try:
                    health = http_json(url + "/health")
                    if health.get("generator_id") != name:
                        raise ValueError("speed-test service has the wrong generator identity")
                    break
                except (urllib.error.URLError, TimeoutError, ConnectionError):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"{name} load timed out; inspect {log_path}")
                    time.sleep(2)
            atomic_json(folder / "service.json", health)
            yield url
        finally:
            stop_service_groups([process.pid])
            process.wait(timeout=5)


def edit(url, task, spec, seed):
    internal = {"timeout", "max_retries", "max_reference_size", "max_input_images"}
    params = {key: value for key, value in spec.get("default_params", {}).items() if key not in internal}
    payload = {**params, "model": spec["model"], "prompt": task["instruction"], "seed": seed,
               "images": [image_data_url(Path(path).read_bytes()) for path in task["images"]],
               "n": 1, "response_format": "b64_json"}
    started = time.perf_counter()
    response = http_json(url + "/v1/images/edits", payload=payload,
                         timeout=float(spec.get("default_params", {}).get("timeout", 1800)))
    wall = time.perf_counter() - started
    execution = response["execution"]
    seconds = execution["service_seconds"]
    if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("generator did not return valid service_seconds")
    output = first_json_image(response)
    if output is None:
        raise ValueError("generator did not return an edited image")
    return normalize_png(output), {"status": "completed", "seconds": seconds,
                                   "wall_seconds": wall, "execution": execution}


def completed(root, name, task):
    folder = root / name / task["sample_id"]
    path = folder / "timing.json"
    return path.is_file() and (folder / "output.png").is_file() and read_json(path)["status"] == "completed"


def collect(root, name, spec, args, gpu, command, tasks):
    pending = [(index, task) for index, task in enumerate(tasks, 1) if not completed(root, name, task)]
    if not pending:
        print(f"[speed/resume] generator={name} completed={len(tasks)}/{len(tasks)}", flush=True)
        return
    with model_service(name, spec, args, gpu, root, command) as url:
        for index in range(args.warmup):
            _, value = edit(url, tasks[0], spec, args.seed)
            print(f"[speed/warmup {index + 1}/{args.warmup}] generator={name} excluded=true", flush=True)
            atomic_json(root / name / f"warmup-{index + 1}.json", value)
        for index, task in pending:
            folder = root / name / task["sample_id"]
            folder.mkdir(parents=True, exist_ok=True)
            try:
                image, value = edit(url, task, spec, args.seed)
                (folder / "output.png").write_bytes(image)
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, ValueError, KeyError) as exc:
                detail = exc.read().decode(errors="replace") if isinstance(exc, urllib.error.HTTPError) else str(exc)
                value = {"status": "failed", "error": f"{type(exc).__name__}: {detail}"}
            atomic_json(folder / "timing.json", value)
            elapsed = f" seconds={value['seconds']:.2f}" if value["status"] == "completed" else f" error={value['error']}"
            print(f"[speed {index}/{len(tasks)}] generator={name} sample={task['sample_id']} status={value['status']}{elapsed}", flush=True)
            if value["status"] == "failed" and value["error"].startswith(("TimeoutError:", "URLError:")):
                # A timed-out edit may still be running. Stop this service before any new request.
                break


def summarize(root, tasks):
    matched = [task for task in tasks if all(completed(root, name, task) for name in GENERATORS)]
    rows, means = [], {}
    print(f"\n[speed/summary] common_success={len(matched)}/{len(tasks)}; server editing time; warmup/load/queue excluded", flush=True)
    for name in GENERATORS:
        times = [read_json(root / name / task["sample_id"] / "timing.json")["seconds"] for task in matched]
        means[name] = statistics.mean(times) if times else None
    for name, label in zip(GENERATORS, LABELS):
        mean = means[name]
        row = {"generator": name, "successful_tasks": sum(completed(root, name, task) for task in tasks),
               "matched_tasks": len(matched), "mean_seconds": mean,
               "ratio_to_flux": mean / means[GENERATORS[0]] if mean is not None else None}
        rows.append(row)
        timing = f"mean={mean:.3f}s  ratio_to_flux={row['ratio_to_flux']:.3f}" if mean is not None else "mean=N/A"
        print(f"{label:<20} success={row['successful_tasks']}/{len(tasks)}  {timing}", flush=True)
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_text(root / "summary.csv", stream.getvalue())
    atomic_json(root / "summary.json", {"common_sample_ids": [task["sample_id"] for task in matched], "models": rows})
    if matched:
        ratio = {row["generator"]: row["ratio_to_flux"] for row in rows}
        print(f"\nEditing time ratio BAGEL : FLUX : Qwen = {ratio[GENERATORS[2]]:.3f} : 1.000 : {ratio[GENERATORS[1]]:.3f}", flush=True)
    else:
        print("No shared successful tasks; no ratio is reported.", flush=True)
    print(f"Results: {root / 'summary.csv'}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=("imgedit", "geditbench", "risebench", "krisbench"), default="imgedit")
    parser.add_argument("--count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", default="auto", help="One physical GPU index/UUID; auto selects an idle visible GPU")
    parser.add_argument("--bagel-env", default="bagel", help="BAGEL Conda environment; pass '' to use the current Python")
    parser.add_argument("--config-dir", default="configs")
    parser.add_argument("--benchmarks-root")
    parser.add_argument("--output-dir", default="data/generator_speed")
    parser.add_argument("--warmup", type=int, default=1, help="Unmeasured edits per freshly loaded model")
    parser.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    parser.add_argument("--load-timeout", type=float, default=1800)
    parser.add_argument("--dry-run", action="store_true", help="Freeze tasks and display parameters without loading models")
    parser.add_argument("--report-only", action="store_true", help="Summarize existing measurements without loading models")
    args = parser.parse_args(argv)
    if args.count < 1 or args.warmup < 0 or not math.isfinite(args.load_timeout) or args.load_timeout <= 0:
        parser.error("count/load-timeout must be positive; warmup must be nonnegative")
    root = project_path(args.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    with file_lease(root / ".speed.lock", label="generator speed test"):
        if args.report_only:
            summarize(root, read_json(root / "manifest.json")["tasks"])
            return
        root, manifest, specs = prepare(args)
        tasks = manifest["tasks"]
        print(f"[speed/plan] benchmark={args.benchmark} tasks={len(tasks)} seed={args.seed} categories={dict(Counter(t['category'] for t in tasks))}", flush=True)
        for name, spec in specs.items():
            print(f"[speed/params] generator={name} params={json.dumps(spec.get('default_params', {}), ensure_ascii=False)}", flush=True)
        if args.dry_run:
            return
        pending = [name for name in GENERATORS if not all(completed(root, name, task) for task in tasks)]
        commands = {}
        for name in pending:
            if not Path(specs[name]["model_path"]).is_dir():
                raise FileNotFoundError(f"{name} weights not found: {specs[name]['model_path']}")
            if name == "bagel_7b_mot" and not (Path(specs[name]["code_root"]) / "inferencer.py").is_file():
                raise FileNotFoundError(f"BAGEL official code not found: {specs[name]['code_root']}")
            commands[name] = python_command(name, args.bagel_env)
        if pending:
            gpu = select_gpu(args.gpu)
            print(f"[speed/device] gpu={gpu}; sequential models; no framework services required", flush=True)
            for name in pending:
                collect(root, name, specs[name], args, gpu, commands[name], tasks)
        summarize(root, tasks)


if __name__ == "__main__":
    def interrupt(_signum, _frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    try:
        main()
    except KeyboardInterrupt:
        print("\nSpeed test interrupted; completed edits are saved.", file=sys.stderr)
        sys.exit(130)
