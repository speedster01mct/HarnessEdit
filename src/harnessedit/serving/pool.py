"""Independent model pools, request leases and owned Linux service processes."""
from __future__ import annotations
from harnessedit.common.generators import generator_id as canonical_generator

import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import signal
import tempfile
import time
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
from contextvars import ContextVar
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

from harnessedit.diagnostics import detail

from harnessedit.common.paths import project_root

PROJECT_ROOT = project_root()
_QUEUE_SECONDS = ContextVar("model_queue_seconds", default=0.0)
_TASK_LEASES = ContextVar("vlm_task_leases", default=frozenset())
_POOLED_VLM_REQUESTS = ContextVar("pooled_vlm_requests", default=False)
_ENDPOINT_ENV = ("EDITROUTER_SERVICE_HOST", "EDITROUTER_VLM_BASE_PORT",
                 "EDITROUTER_GENERATOR_BASE_PORT", "EDITROUTER_SERVICE_PORT_STRIDE")
_DISCOVERED_POOL = None


def model_queue_seconds() -> float:
    return _QUEUE_SECONDS.get()


def record_server_queue(seconds: float) -> None:
    _QUEUE_SECONDS.set(_QUEUE_SECONDS.get() + max(0., float(seconds)))


@contextmanager
def pooled_vlm_requests(enabled=True):
    """Borrow VLMs per request, releasing the card while an edit waits for generation."""
    token = _POOLED_VLM_REQUESTS.set(enabled)
    try:
        yield
    finally:
        _POOLED_VLM_REQUESTS.reset(token)


@contextmanager
def model_lease(base_url: str, *, generator: str | None = None):
    """Use the task's VLM or borrow an idle Judge/Generator/prompt enhancer.

    Locks work across threads and processes, including MiniBench CLI children.
    Waiting happens before HTTP and is excluded from method execution budgets.
    Legacy paired pools and unregistered explicit URLs retain endpoint affinity.
    """
    base_url = base_url.rstrip("/")
    pool = load_pool() or {}
    candidates = [base_url]
    if _POOLED_VLM_REQUESTS.get() and any(
            item["base_url"].rstrip("/") == base_url for item in pool.get("vlm", [])):
        candidates = [item["base_url"].rstrip("/") for item in pool["vlm"]]
    for role in ("judge", "generator", "prompt_enhancer"):
        entries = pool.get(role, [])
        matching = next((item for item in entries if item["base_url"].rstrip("/") == base_url), None)
        if matching is not None:
            candidates = [item["base_url"].rstrip("/") for item in entries
                          if (role != "generator" or not generator or canonical_generator(item.get("generator_id", generator)) == canonical_generator(generator))
                          and (role != "judge" or item.get("model") == matching.get("model"))
                          and (role != "prompt_enhancer" or (item["model"], item["method"]) == (matching["model"], matching["method"]))]
            if not candidates:
                raise ValueError(f"service pool has no replicas for generator {generator}")
            break
    resources = _model_resources(pool)
    random.SystemRandom().shuffle(candidates)
    handles = []
    acquired = None
    started = time.perf_counter()
    try:
        for url in candidates:
            key = hashlib.sha256(resources.get(url, url).encode()).hexdigest()[:16]
            path = pool_path().parent / "service_locks" / f"model-{key}.lock"
            path.parent.mkdir(parents=True, exist_ok=True)
            handles.append((url, path.open("a+")))
        while acquired is None:
            for url, handle in handles:
                try:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                acquired = handle
                _QUEUE_SECONDS.set(_QUEUE_SECONDS.get() + time.perf_counter() - started)
                yield url
                return
            time.sleep(.02)
    finally:
        if acquired is not None:
            fcntl.flock(acquired.fileno(), fcntl.LOCK_UN)
        for _, handle in handles:
            handle.close()


def _model_resources(pool: dict) -> dict[str, str]:
    """Endpoints with overlapping GPU assignments must share a request lock."""
    entries = [item for role in ("vlm", "judge", "generator", "prompt_enhancer") for item in pool.get(role, [])]
    if not entries:
        entries = [{"base_url": group[f"{role}_base_url"], "devices": group.get(f"{role}_devices", "")}
                   for group in pool.get("groups", []) for role in ("vlm", "generator")]
    components = []
    for item in entries:
        urls = {item["base_url"].rstrip("/")}
        devices = set(item.get("devices", "").split(",")) - {""}
        for index in range(len(components) - 1, -1, -1):
            other_urls, other_devices = components[index]
            if urls & other_urls or devices & other_devices:
                components.pop(index)
                urls.update(other_urls)
                devices.update(other_devices)
        components.append((urls, devices))
    return {url: ("shared-gpu:" + "|".join(sorted(urls)) if len(urls) > 1 else url)
            for urls, _ in components for url in urls}


def pool_path() -> Path:
    path = Path(os.environ.get("EDITROUTER_SERVICE_MANIFEST", "outputs/services/default/pool.json"))
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_pool() -> dict | None:
    path = pool_path()
    if not path.is_file():
        return _DISCOVERED_POOL[1] if _DISCOVERED_POOL and _DISCOVERED_POOL[0] == _pool_key() else None
    pool = json.loads(path.read_text(encoding="utf-8"))
    _validate_pool(pool)
    return pool


def _pool_key():
    return (pool_path().resolve(), *(os.environ.get(name) for name in
            (*_ENDPOINT_ENV, "EDITROUTER_JUDGE_BASE_URL", "EDITROUTER_JUDGE_BASE_PORT")))


def _probe_services(role: str, model: str | None = None):
    opener = build_opener(ProxyHandler({}))

    def probe(index):
        port_name, default_port = {"vlm": ("VLM", 8011), "judge": ("JUDGE", 8051),
                                   "generator": ("GENERATOR", 8008)}[role]
        port = int(os.environ.get(f"EDITROUTER_{port_name}_BASE_PORT", default_port))
        stride = int(os.environ.get("EDITROUTER_SERVICE_PORT_STRIDE", "10"))
        url = (_base_url(os.environ.get("EDITROUTER_SERVICE_HOST", "127.0.0.1"), port + index * stride)
               if role != "judge" else judge_service_url(index))
        try:
            with opener.open(url.removesuffix("/v1") + "/health", timeout=1) as response:
                health = json.loads(response.read())
                actual = health.get("model") or health.get("model_path", "")
                if response.status != 200 or not actual or (model and Path(actual).name != Path(model).name):
                    return None
                entry = {"base_url": url, "devices": health.get("visible_devices") or "", "model": actual}
                if role == "generator" and health.get("generator_id"):
                    entry["generator_id"] = health["generator_id"]
                return index, entry
        except (OSError, ValueError):
            return None

    with ThreadPoolExecutor(max_workers=8) as workers:
        # Dedicated ports 8051/8061 must never be discovered as framework replicas.
        count = {"vlm": 4, "judge": 2, "generator": 2}[role]
        if role == "judge" and os.environ.get("EDITROUTER_JUDGE_BASE_URL"):
            count = 1
        return [item for item in workers.map(probe, range(count)) if item is not None]


def _discover_pool():
    """Keep discovered replicas process-local; never overwrite the launcher's manifest."""
    global _DISCOVERED_POOL
    pool = {role: [entry for _, entry in _probe_services(role)] for role in ("vlm", "generator")}
    judges = [entry for _, entry in _probe_services("judge")]
    if judges:
        pool["judge"] = judges
    for role in ("vlm", "generator"):
        if not pool[role]:
            raise RuntimeError(f"No {role} replicas found; check serve.sh or set EDITROUTER_SERVICE_MANIFEST "
                               f"to its service_pool.json (currently {pool_path()})")
    _validate_pool(pool)
    pool["discovered"] = True
    _DISCOVERED_POOL = (_pool_key(), pool)
    return pool


def _validate_pool(pool: dict) -> None:
    if "vlm" in pool or "generator" in pool:
        urls = []
        roles = ("vlm", "generator", *(role for role in ("judge", "prompt_enhancer") if role in pool))
        for role in roles:
            entries = pool.get(role)
            if not isinstance(entries, list) or not entries:
                raise ValueError(f"service pool requires a nonempty {role} pool")
            for item in entries:
                if not isinstance(item, dict) or not isinstance(item.get("devices", ""), str):
                    raise ValueError(f"invalid {role} pool entry")
                if role == "prompt_enhancer" and (not item.get("model") or not item.get("method")):
                    raise ValueError("prompt enhancer requires model and method identities")
                urls.append(item.get("base_url"))
        if any(not isinstance(url, str) or not url.startswith(("http://", "https://")) for url in urls):
            raise ValueError("invalid model-pool endpoint")
        if len(urls) != len({url.rstrip('/') for url in urls}):
            raise ValueError("duplicate model-pool endpoint")
        return
    groups = pool.get("groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("invalid service pool: no model pools or legacy groups")
    ids = [group.get("group_id") for group in groups]
    endpoints = [
        group.get(key)
        for group in groups
        for key in ("vlm_base_url", "generator_base_url")
    ]
    if any(type(group) is not int or group < 0 for group in ids) or len(ids) != len(
        set(ids)
    ):
        raise ValueError("invalid or duplicate service-group IDs")
    if any(
        not isinstance(url, str) or not url.startswith(("http://", "https://"))
        for url in endpoints
    ) or len(endpoints) != len(set(endpoints)):
        raise ValueError("invalid or duplicate service-group endpoints")


def worker_ids(pool: dict) -> list[int]:
    """One task entrance per VLM; Generator replicas are shared by all entrances."""
    if "vlm" in pool:
        return list(range(len(pool["vlm"])))
    return [item["group_id"] for item in pool["groups"]]


def parse_group_ids(value: str) -> list[int]:
    parts = [item.strip() for item in value.split(",")]
    if not parts or any(not item.isdigit() for item in parts):
        raise ValueError(
            "service groups must be auto or comma-separated integers, e.g. 0,1,2,3"
        )
    groups = list(map(int, parts))
    if len(groups) != len(set(groups)):
        raise ValueError("duplicate service groups")
    return groups


def resolve_groups(value: str | list[int] | None = None) -> list[int]:
    value = (
        value
        if value is not None
        else (
            os.environ.get("MINIBENCH_SERVICE_GROUPS")
            or os.environ.get("EDITROUTER_SERVICE_GROUP")
            or "auto"
        )
    )
    if value == "auto":
        return worker_ids(load_pool() or _discover_pool())
    groups = parse_group_ids(value) if isinstance(value, str) else list(value)
    if (
        not groups
        or any(type(group) is not int or group < 0 for group in groups)
        or len(groups) != len(set(groups))
    ):
        raise ValueError("service groups must be distinct non-negative integers")
    return groups


def resolve_vlm_groups(value="auto", *, model: str) -> list[int]:
    """Discover VLM replicas for distillation without requiring Generators."""
    if value != "auto" or load_pool():
        return resolve_groups(value)
    groups = [index for index, _ in _probe_services("vlm", model)]
    if not groups:
        raise RuntimeError(f"No VLM replicas found; set EDITROUTER_SERVICE_MANIFEST to the serve.sh manifest "
                           f"(currently {pool_path()}) or specify --service-groups")
    return groups


def _base_url(host: str, port: int) -> str:
    host = "127.0.0.1" if host == "0.0.0.0" else "::1" if host == "::" else host
    return f"http://{'[' + host + ']' if ':' in host else host}:{port}/v1"


def service_group_urls(group: int) -> tuple[str, str]:
    if type(group) is not int or group < 0:
        raise ValueError("service group must be a non-negative integer")
    pool = load_pool()
    if pool and (pool.get("discovered") or not any(os.environ.get(name) for name in _ENDPOINT_ENV)):
        if "vlm" in pool:
            if group not in worker_ids(pool):
                raise ValueError(f"worker {group} is not registered in {pool_path()}")
            return pool["vlm"][group]["base_url"], pool["generator"][group % len(pool["generator"])]["base_url"]
        for item in pool["groups"]:
            if item["group_id"] == group:
                return item["vlm_base_url"], item["generator_base_url"]
        raise ValueError(f"group {group} is not registered in {pool_path()}")
    host = os.environ.get("EDITROUTER_SERVICE_HOST", "127.0.0.1").strip()
    vlm = int(os.environ.get("EDITROUTER_VLM_BASE_PORT", "8011"))
    generator = int(os.environ.get("EDITROUTER_GENERATOR_BASE_PORT", "8008"))
    stride = int(os.environ.get("EDITROUTER_SERVICE_PORT_STRIDE", "10"))
    ports = (vlm + group * stride, generator + (group % 2) * stride)
    if (
        not host
        or stride <= 0
        or any(not 1 <= port <= 65535 for port in ports)
        or ports[0] == ports[1]
    ):
        raise ValueError("invalid service host, ports or stride")
    return tuple(_base_url(host, port) for port in ports)


def judge_service_url(group: int, *, default_url: str = "http://127.0.0.1:8051/v1") -> str:
    """Map task entrances to a separate scoring pool, never to a framework VLM."""
    from urllib.parse import urlsplit, urlunsplit
    if type(group) is not int or group < 0:
        raise ValueError("service group must be a non-negative integer")
    explicit = os.environ.get("EDITROUTER_JUDGE_BASE_URL", "").strip().rstrip("/")
    pool = load_pool() or {}
    if not explicit and not any(os.environ.get(name) for name in
            ("EDITROUTER_JUDGE_BASE_PORT", "EDITROUTER_SERVICE_HOST", "EDITROUTER_SERVICE_PORT_STRIDE")) and pool.get("judge"):
        entries = pool["judge"]
        return entries[group % len(entries)]["base_url"]
    if explicit:
        return explicit
    url = urlsplit(default_url)
    host = os.environ.get("EDITROUTER_SERVICE_HOST", url.hostname or "127.0.0.1")
    port = int(os.environ.get("EDITROUTER_JUDGE_BASE_PORT", url.port or 8051))
    stride = int(os.environ.get("EDITROUTER_SERVICE_PORT_STRIDE", "10"))
    port += (group % 2) * stride
    if not host or stride <= 0 or not 1 <= port <= 65535:
        raise ValueError("invalid Judge host, port or stride")
    return urlunsplit((url.scheme or "http", f"{host}:{port}", url.path or "/v1", "", ""))


def check_services(groups: list[int], *, vlm_model: str | None = None, judge_model: str | None = None,
                   judge_base_url: str = "http://127.0.0.1:8051/v1",
                   generator_model: str | None = None, generator_id: str | None = None) -> None:
    """Only /health requests, never inference or public Internet access."""
    opener = build_opener(ProxyHandler({}))
    failures = []
    pool = load_pool() or {}
    if generator_id and canonical_generator(pool.get("generator_id", generator_id)) != canonical_generator(generator_id):
        raise ValueError(f"service pool serves {pool['generator_id']}, selected {generator_id}")
    targets = ([(f"{role} {index}", item["base_url"]) for role in ("vlm", "generator")
                for index, item in enumerate(pool[role])] if "vlm" in pool else
               [(f"group {group} {role}", url) for group in groups
                for role, url in zip(("VLM", "Generator"), service_group_urls(group))])
    if judge_model:
        targets += [(f"judge {index}", url) for index, url in enumerate(dict.fromkeys(
            [item["base_url"] for item in pool["judge"]] if pool.get("judge") else
            [judge_service_url(group, default_url=judge_base_url) for group in groups]))]
    for role, url in targets:
        try:
            with opener.open(url.removesuffix("/v1") + "/health", timeout=3) as response:
                if response.status != 200:
                    raise ValueError(f"HTTP {response.status}")
                expected = (judge_model if role.startswith("judge ") else
                            vlm_model if role.startswith("vlm ") or role.endswith(" VLM") else generator_model)
                if expected:
                    raw = response.read()
                    health = json.loads(raw) if raw else {}
                    actual = health.get("model") or Path(health.get("model_path", "")).name
                    if not actual:
                        raise ValueError(f"health response has no model identity; expected {expected!r}")
                    if Path(actual).name != Path(expected).name:
                        raise ValueError(f"loaded model {actual!r}, expected {expected!r}")
        except Exception as exc:
            failures.append(f"{role}: {exc}")
    if failures:
        raise RuntimeError(
            "services not ready; wait for model loading or select existing groups: "
            + "; ".join(failures)
        )


@contextmanager
def file_lease(path: Path, *, label: str, blocking: bool = False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+", encoding="utf-8") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not blocking:
                raise RuntimeError(f"{label} already has an active writer") from None
            detail(f"Waiting for {label}")
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def group_lease(group: int, endpoints: tuple[str, str] | None = None):
    independent = "vlm" in (load_pool() or {})
    endpoints = endpoints or service_group_urls(group)
    resource = "vlm-task:" + endpoints[0] if independent else "|".join(endpoints)
    key = hashlib.sha256(resource.encode()).hexdigest()[:16]
    held = _TASK_LEASES.get()
    if key in held:
        yield  # MiniBench and CLI wrappers may already own this entrance.
        return
    with file_lease(
        pool_path().parent / "service_locks" / f"{key}.lock",
        label=f"VLM worker {group}" if independent else f"service group {group}",
        blocking=True,
    ):
        token = _TASK_LEASES.set(held | {key})
        try:
            yield
        finally:
            _TASK_LEASES.reset(token)


def _live_groups(groups: set[int]) -> set[int]:
    """Ignore zombies: the launcher, not this helper, owns/reaps service children."""
    live = set()
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            group = int(fields[2])
            if group in groups and fields[0] not in {"Z", "X"}:
                live.add(group)
        except (OSError, ValueError, IndexError):
            continue  # A process can exit between directory listing and stat.
    return live


def stop_service_groups(pids: list[int], *, grace_seconds: float = 15.0) -> None:
    """Stop only the isolated process groups created by this serve.sh invocation."""
    groups = set(pids)
    if (any(type(pid) is not int or pid <= 1 for pid in groups)
            or os.getpgrp() in groups
            or not math.isfinite(grace_seconds) or grace_seconds < 0):
        raise ValueError("invalid owned service groups or shutdown timeout")
    # Ctrl+C can arrive before setsid has created a new group. Stop those tracked
    # direct children as well; never signal the launcher's shared terminal group.
    for pid in groups:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    for sig, delay in ((signal.SIGTERM, grace_seconds), (signal.SIGKILL, 2.0)):
        live = _live_groups(groups)
        if not live:
            return
        for group in live:
            try:
                os.killpg(group, sig)
            except ProcessLookupError:
                pass
        deadline = time.monotonic() + delay
        while _live_groups(live):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(0.2, remaining))
    remaining = _live_groups(groups)
    if remaining:
        raise RuntimeError(f"service process groups still alive after SIGKILL: {sorted(remaining)}")


def wait_for_pool(pool, pids, timeout):
    """Publish only after all owned workers answer with the expected identity."""
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("service startup timeout must be positive seconds")
    pending = {(role, index): item for role in ("vlm", "judge", "generator", "prompt_enhancer")
               for index, item in enumerate(pool.get(role, []))}
    opener = build_opener(ProxyHandler({}))
    deadline, last_notice = time.monotonic() + timeout, 0.
    while pending:
        for pid in pids:
            try:
                state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
            except FileNotFoundError:
                state = "X"
            if state in {"Z", "X"}:
                raise RuntimeError(f"model worker {pid} exited while loading; inspect service logs")
        for key, item in list(pending.items()):
            try:
                with opener.open(item["base_url"].removesuffix("/v1") + "/health", timeout=1) as response:
                    health = json.loads(response.read())
                    if response.status != 200 or health.get("status") != "ok":
                        continue
            except OSError:
                continue  # The owned process is still loading and has not opened HTTP yet.
            if item.get("model") and Path(health.get("model", "")).name != Path(item["model"]).name:
                raise RuntimeError(f"{key}: health model differs from {item['model']!r}")
            if item.get("generator_id") and canonical_generator(health.get("generator_id")) != canonical_generator(item["generator_id"]):
                raise RuntimeError(f"{key}: health generator differs from {item['generator_id']!r}")
            pending.pop(key)
        if pending:
            if time.monotonic() >= deadline:
                raise TimeoutError(f"service startup timed out; still loading: {list(pending)}")
            if time.monotonic() - last_notice >= 30:
                print(f"Models loading: {list(pending)}", flush=True)
                last_notice = time.monotonic()
            time.sleep(min(2., max(0., deadline - time.monotonic())))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    publish = sub.add_parser("publish")
    publish.add_argument("--owner-pid", type=int, required=True)
    publish.add_argument("--generator-id", default="")
    publish.add_argument("--pair", action="append", default=[])
    publish.add_argument("--vlm-devices", action="append", default=[])
    publish.add_argument("--judge-devices", action="append", default=[])
    publish.add_argument("--vlm-model", default="")
    publish.add_argument("--judge-model", default="")
    publish.add_argument("--judge-base-port", type=int, default=8051)
    publish.add_argument("--generator-devices", action="append", default=[])
    publish.add_argument("--pe-devices", action="append", default=[])
    publish.add_argument("--pe-method", default="")
    publish.add_argument("--pe-model", default="")
    publish.add_argument("--pe-base-port", type=int, default=8079)
    publish.add_argument("--host", required=True)
    publish.add_argument("--vlm-base-port", type=int, required=True)
    publish.add_argument("--generator-base-port", type=int, required=True)
    publish.add_argument("--port-stride", type=int, required=True)
    publish.add_argument("--wait", action="store_true")
    publish.add_argument("--pid", type=int, action="append", default=[])
    publish.add_argument("--startup-timeout", type=float, default=1800.)
    remove = sub.add_parser("remove")
    remove.add_argument("--owner-pid", type=int, required=True)
    stop = sub.add_parser("stop")
    stop.add_argument("--pid", type=int, action="append", required=True)
    stop.add_argument("--grace-seconds", type=float, default=15.0)
    args = parser.parse_args()
    if args.command == "stop":
        stop_service_groups(args.pid, grace_seconds=args.grace_seconds)
        return
    path = pool_path()
    if args.command == "remove":
        if path.is_file() and load_pool().get("owner_pid") == args.owner_pid:
            path.unlink()
        return
    if args.pair and (args.vlm_devices or args.generator_devices or args.judge_devices or args.pe_devices):
        parser.error("paired and independent model pools cannot be combined")
    groups = []
    for index, pair in enumerate(args.pair):
        vlm, generator = pair.split(":", 1)
        groups.append(
            {
                "group_id": index,
                "vlm_devices": vlm,
                "generator_devices": generator,
                "vlm_base_url": _base_url(
                    args.host, args.vlm_base_port + index * args.port_stride
                ),
                "generator_base_url": _base_url(
                    args.host, args.generator_base_port + index * args.port_stride
                ),
            }
        )
    pool = {"owner_pid": args.owner_pid, "groups": groups}
    if args.vlm_devices or args.generator_devices:
        pool = {"owner_pid": args.owner_pid, **{
            role: [{"devices": devices, "base_url": _base_url(args.host, port + index * args.port_stride)}
                   for index, devices in enumerate(assignments)]
            for role, assignments, port in (("vlm", args.vlm_devices, args.vlm_base_port),
                                             ("generator", args.generator_devices, args.generator_base_port))}}
    if args.judge_devices:
        pool["judge"] = [{"devices": devices, "base_url": _base_url(args.host, args.judge_base_port + index * args.port_stride)}
                         for index, devices in enumerate(args.judge_devices)]
    for role, model in (("vlm", args.vlm_model), ("judge", args.judge_model)):
        if model:
            for item in pool.get(role, []):
                item["model"] = model
    if args.generator_id:
        pool["generator_id"] = args.generator_id
        for item in pool.get("generator", []):
            item["generator_id"] = args.generator_id
    if args.pe_devices:
        pool["prompt_enhancer"] = [{"devices": devices, "base_url": _base_url(args.host, args.pe_base_port + index * args.port_stride),
            "method": args.pe_method, "model": args.pe_model} for index, devices in enumerate(args.pe_devices)]
    _validate_pool(pool)
    if args.wait:
        wait_for_pool(pool, args.pid, args.startup_timeout)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=".pool-", delete=False
    ) as handle:
        temporary = Path(handle.name)
        try:
            json.dump(pool, handle, indent=2)
            handle.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Service pool: {path}", flush=True)


if __name__ == "__main__":
    main()
