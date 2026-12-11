"""Resumable, spawn-safe sweep driver shared by the experiment scripts.

Every sweep in this project obeys the same three rules:

1. **Resumable.** One job = one file under ``results/raw/``. A job whose file
   already exists is skipped, so a sweep can be interrupted and restarted.
2. **Chunkable.** The sandbox kills a command after 300 s and keeps no
   background processes, so a long sweep must be runnable as a sequence of
   short commands. ``--chunk N`` runs at most ``N`` still-missing jobs and then
   exits with code 3 ("more work left"); ``--chunk 0`` (the default) runs
   everything.
3. **Parallel but spawn-safe.** ``--workers N`` uses a ``spawn`` context, so the
   worker function must be a module-level function and its arguments must be
   picklable. ``--workers 1`` runs in-process (no pickling, clean per-run
   timing: that is the mode used to produce the timing CSVs). The default is
   ``max(1, cpu_count - 1)`` so the user's Windows machine keeps one core free.

Exit-code convention for a chunked sweep:
``0`` everything done, ``3`` the chunk is finished but jobs remain.
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from typing import Any, Callable, Iterable, Sequence

__all__ = [
    "MORE_WORK_EXIT_CODE",
    "add_sweep_args",
    "resolve_workers",
    "pending_jobs",
    "run_jobs",
]

MORE_WORK_EXIT_CODE = 3


def add_sweep_args(parser: argparse.ArgumentParser, *, default_workers: int | None = None) -> argparse.ArgumentParser:
    """Add ``--workers``, ``--chunk`` and ``--runs-only`` to an experiment parser."""
    parser.add_argument(
        "--workers", type=int, default=default_workers,
        help="parallel workers (default: cpu_count - 1; 1 = in-process, used for timing)",
    )
    parser.add_argument(
        "--chunk", type=int, default=0,
        help=f"run at most N missing jobs, then exit {MORE_WORK_EXIT_CODE} if work remains (0 = no limit)",
    )
    parser.add_argument(
        "--runs-only", action="store_true",
        help="produce raw runs only; skip the tables and figures (use while chunking)",
    )
    parser.add_argument(
        "--allow-modified", action="store_true",
        help="permit eval seeds 0-29 after a freeze mismatch; stamps outputs and needs ISSUES.md",
    )
    return parser


def resolve_workers(requested: int | None) -> int:
    """``None`` -> ``cpu_count - 1``; otherwise clamp to at least 1."""
    if requested is None:
        return max(1, int(os.cpu_count() or 1) - 1)
    return max(1, int(requested))


def pending_jobs(jobs: Sequence[Any], is_done: Callable[[Any], bool] | None) -> list[Any]:
    """Jobs whose output file does not exist yet, in the given order."""
    if is_done is None:
        return list(jobs)
    return [job for job in jobs if not is_done(job)]


def run_jobs(
    job_fn: Callable[[Any], Any],
    jobs: Sequence[Any],
    *,
    workers: int = 1,
    chunk: int = 0,
    is_done: Callable[[Any], bool] | None = None,
    label: str = "job",
    progress: bool = True,
    allow_modified: bool = False,
) -> tuple[list[Any], bool]:
    """Run ``job_fn`` over ``jobs``; return ``(results, work_remains)``.

    ``job_fn`` must be importable by name (module-level) when ``workers > 1``.
    Only the still-missing jobs are executed; with ``chunk > 0`` at most
    ``chunk`` of them run and ``work_remains`` is True if more are left.
    """
    if allow_modified:
        stamped: list[Any] = []
        for job in jobs:
            if isinstance(job, dict):
                item = dict(job)
                item["allow_modified"] = True
                stamped.append(item)
            else:
                stamped.append(job)
        jobs = stamped
    todo = pending_jobs(jobs, is_done)
    remaining = False
    if chunk and len(todo) > chunk:
        todo, remaining = todo[:chunk], True
    cpu = os.cpu_count()
    if progress:
        print(
            f"cpu_count {cpu}; workers {workers}; "
            f"{len(jobs)} {label}s total, {len(todo)} to run now"
            + (f", {len(pending_jobs(jobs, is_done)) - len(todo)} left after this chunk" if remaining else ""),
            flush=True,
        )
    results: list[Any] = []
    started = time.perf_counter()
    if workers > 1 and todo:
        with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
            for k, out in enumerate(pool.map(job_fn, todo), 1):
                results.append(out)
                if progress:
                    print(f"  [{k:4d}/{len(todo)}] {out}", flush=True)
    else:
        for k, job in enumerate(todo, 1):
            out = job_fn(job)
            results.append(out)
            if progress:
                print(f"  [{k:4d}/{len(todo)}] {out}", flush=True)
    if progress:
        print(f"{len(todo)} {label}s in {time.perf_counter() - started:.1f}s", flush=True)
    return results, remaining


def iter_grid(**axes: Iterable[Any]):
    """Cartesian product of named axes as dicts, in declaration order."""
    import itertools

    keys = list(axes)
    for combo in itertools.product(*(list(axes[k]) for k in keys)):
        yield dict(zip(keys, combo))
