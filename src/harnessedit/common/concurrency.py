"""Bounded shared work queue, reusable by editing, training and experiments."""
from __future__ import annotations
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from harnessedit.serving.pool import group_lease, load_pool, pooled_vlm_requests

def parallel_samples(items, groups, process, *, one_per_worker: bool = False, max_in_flight=None):
    """Persistent task slots pull a shared FIFO; no per-worker sample quota.

    A bounded producer decouples streaming input from completed results. Workers
    refill without waiting for the caller to save/print previous results. Online
    callers supply only the current wave, so its feedback barrier stays intact.

    Explicit max_in_flight enables request-scoped VLM pooling on independent
    pools: a task waiting for either Generator does not reserve a VLM card.
    Legacy callers continue to use one task lease per VLM entrance.
    """
    if not groups:
        raise ValueError("parallel execution requires VLM task entrances")
    if max_in_flight is not None and (type(max_in_flight) is not int or max_in_flight < 1):
        raise ValueError("max_in_flight must be a positive integer")
    independent = "vlm" in (load_pool() or {})
    pooled = independent and max_in_flight is not None and not one_per_worker
    slots = ([groups[index % len(groups)] for index in range(max_in_flight)]
             if pooled else list(groups))
    capacity = len(slots)
    if one_per_worker and len(items) > capacity:
        raise ValueError("one-per-worker dispatch requires at most one item per slot")
    pinned_workers = independent and not pooled
    jobs, results = queue.Queue(maxsize=capacity), queue.Queue(maxsize=capacity)
    errors = queue.SimpleQueue()
    stopped, ready = threading.Event(), threading.Event()
    end = object()

    def put(target, value):
        while not stopped.is_set():
            try:
                target.put(value, timeout=.1)
                return True
            except queue.Full:
                pass
        return False

    def fail(exc):
        errors.put(exc)
        stopped.set()

    def produce():
        source = None
        try:
            source = iter(items)
            for index, item in enumerate(source):
                if not put(jobs, (index, item)):
                    break
            else:
                for _ in slots:
                    if not put(jobs, end):
                        break
        except BaseException as exc:
            fail(exc)
        finally:
            if hasattr(source, "close"):
                try:
                    source.close()
                except BaseException as exc:
                    fail(exc)

    def worker(group):
        ready.wait()
        try:
            while not stopped.is_set():
                try:
                    job = jobs.get(timeout=.1)
                except queue.Empty:
                    continue
                if job is end:
                    break
                index, item = job
                if not stopped.is_set():
                    with pooled_vlm_requests(pooled):
                        with group_lease(group) if pinned_workers else nullcontext():
                            value = process(item, group, index)
                    if not put(results, ("result", index, value)) or one_per_worker:
                        break
        except BaseException as exc:
            fail(exc)
        finally:
            put(results, ("done", None, None))

    producer = threading.Thread(target=produce, name="evaluation-input", daemon=True)
    pool = ThreadPoolExecutor(max_workers=capacity, thread_name_prefix="evaluation-slot")
    producer.start()
    try:
        for group in slots:
            pool.submit(worker, group)
        ready.set()
        remaining = capacity
        while remaining:
            if not errors.empty():
                raise errors.get()
            try:
                kind, index, value = results.get(timeout=.1)
            except queue.Empty:
                continue
            if kind == "done":
                remaining -= 1
            else:
                yield index, value
        producer.join()
        if not errors.empty():
            raise errors.get()
    finally:
        stopped.set()
        ready.set()
        producer.join()
        pool.shutdown(wait=True, cancel_futures=True)

