"""Shared work queue and deterministic round feedback for benchmark runners."""
from __future__ import annotations

from pathlib import Path
from harnessedit.common.concurrency import parallel_samples

from harnessedit.common.paths import atomic_json, read_json


def feedback_policy(groups: list[int], previous: dict | None, *, has_history: bool,
                    batch_size: int | str | None = None) -> dict:
    if not groups:
        raise ValueError("at least one VLM task entrance is required")
    if previous is None:
        if has_history:
            raise ValueError("existing Online results use sequential/unknown feedback; choose a new experiment directory")
        if batch_size == "auto":
            batch_size = None
        if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
            raise ValueError("experiment.feedback_batch_size must be auto or a positive integer")
        return {"mode": "batched", "batch_size": batch_size or len(groups)}
    if (not isinstance(previous, dict) or previous.get("mode") != "batched" or type(previous.get("batch_size")) is not int
            or previous["batch_size"] < 1):
        raise ValueError("invalid Online feedback policy")
    return previous




def run_batches(*, items, groups, policy, state_path: Path, process, save, commit,
                resolved, verify_prefix, verify_wave, stage: str = "online", max_in_flight=None, progress=None) -> None:
    """Never write feedback while tasks in the same wave can still route.

    A crashed commit is replayed idempotently before advancing the checkpoint.
    Fewer available GPUs on resume change concurrency, not the saved wave boundaries.
    """
    width = feedback_policy(groups, policy, has_history=False)["batch_size"]
    start = read_json(state_path).get("next_index") if state_path.is_file() else 0
    if (type(start) is not int or not 0 <= start <= len(items)
            or (start != len(items) and start % width)):
        raise ValueError("invalid Online checkpoint; do not overwrite existing history")
    verify_prefix(items[:start])
    for offset in range(start, len(items), width):
        wave = items[offset:offset + width]
        verify_wave(wave)
        round_number = offset // width + 1
        round_total = (len(items) + width - 1) // width
        if progress:
            progress('stage', message=f'batch={round_number}/{round_total}, committed={offset}/{len(items)}, '
                                     f'editing {len(wave)} requests')
        else:
            print(f"[{stage}] round={round_number}/{round_total} processed={offset}/{len(items)} "
                  f"tasks={len(wave)} workers={len(groups)} start", flush=True)
        ordered = [None] * len(wave)
        for index, row in parallel_samples(wave, groups,
                lambda item, group, index: process(item, group, offset + index), max_in_flight=max_in_flight):
            ordered[index] = row
            save(row)
        if not all(resolved(row) for row in ordered):
            if progress:
                progress('stage', message=f'batch={round_number}/{round_total}: waiting for valid results; feedback not committed')
            else:
                print(f"[{stage}] round={round_number}/{round_total} waiting_for_judge; feedback not committed", flush=True)
            return  # Preserve all images; no partial feedback and no next wave.
        checkpoint = commit(ordered) or {}
        atomic_json(state_path, {**checkpoint, "next_index": offset + len(wave)})
        if progress:
            progress('stage', message=f'batch={round_number}/{round_total}: feedback committed, '
                                     f'committed={offset + len(wave)}/{len(items)}')
        else:
            print(f"[{stage}] round={round_number}/{round_total} processed={offset + len(wave)}/{len(items)} "
                  "feedback committed", flush=True)
