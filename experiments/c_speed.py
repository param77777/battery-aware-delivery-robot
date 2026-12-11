#!/usr/bin/env python
"""Stage C4: short serial ST-Dyna vs Dyna-Q+ training cost.

    python experiments/c_speed.py --workers 1

A few hundred S0 episodes, workers 1. Writes ``results/tables/c_timing.csv``.
This is bookkeeping for the compute plan. It is not the 10,000-episode
feasibility sweep and it is not a scientific result.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.agents.runner import run_learning  # noqa: E402
from rlbot.agents.sweep import add_sweep_args, resolve_workers, run_jobs  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.paths import RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402

# Bookkeeping sample only. Do not point this at scenarios.total_episodes.
SHORT_EPISODES = 300


def _path(algo: str, seed: int, episodes: int) -> Path:
    return RAW_DIR / "stagec" / "speed" / f"{algo}__seed{seed}__ep{episodes}.npz"


def _job(args: tuple) -> str:
    import numpy as np

    algo, seed, episodes, eval_every = args
    path = _path(algo, seed, episodes)
    if path.exists():
        return f"{path.name} (cached)"
    t0 = time.perf_counter()
    res = run_learning(algo, {"n_planning": 20, "epsilon": 0.1, "epsilon_schedule": "fixed"},
                       "S0", seed, episodes, eval_every)
    wall = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        eval_episode=res["eval_episode"],
        eval_rho=res["eval_rho"],
        lengths=res["lengths"],
        real_steps=res["real_steps"],
        train_seconds=res["train_seconds"],
        eval_seconds=res["eval_seconds"],
        wall=wall,
        episodes_run=res["episodes_run"],
        planning_updates=res["planning_updates"],
    )
    return f"{path.name} {wall:7.1f}s"


def _done(args: tuple) -> bool:
    algo, seed, episodes, _eval_every = args
    return _path(algo, seed, episodes).exists()


def main(argv: list[str] | None = None) -> int:
    import numpy as np

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sweep_args(parser)
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    episodes = SHORT_EPISODES
    eval_every = int(cfg.metrics.eval_every_episodes)
    seeds = [100]
    workers = resolve_workers(args.workers if args.workers is not None else 1)
    jobs = [(algo, seed, episodes, eval_every) for algo in ("dynaplus", "stdyna") for seed in seeds]
    print(
        f"Stage C4 short serial timing: {len(jobs)} S0 runs, {episodes} episodes, workers {workers}",
        flush=True,
    )
    _, remaining = run_jobs(_job, jobs, workers=workers, chunk=args.chunk, is_done=_done, label="run")
    if remaining or args.runs_only:
        return 3 if remaining else 0

    rows = []
    print("algo seed train_s eval_s wall_s ms_per_ep real_steps")
    for algo, seed, ep, _ee in jobs:
        data = np.load(_path(algo, seed, ep))
        train = float(data["train_seconds"])
        eval_s = float(data["eval_seconds"])
        wall = float(data["wall"])
        n = int(data["episodes_run"])
        real = int(data["real_steps"])
        print(f"{algo:8s} {seed:4d} {train:8.3f} {eval_s:7.3f} {wall:7.3f} {1000*train/n:8.3f} {real:9d}")
        rows.append({
            "algo": algo,
            "schedule": "fixed",
            "seed": seed,
            "episodes_run": n,
            "real_steps": real,
            "planning_updates": int(data["planning_updates"]),
            "train_seconds": f"{train:.6f}",
            "eval_seconds": f"{eval_s:.6f}",
            "wall": f"{wall:.6f}",
            "ms_per_episode": f"{1000.0 * train / n:.6f}",
        })
    by = {row["algo"]: row for row in rows}
    dyna = by["dynaplus"]
    st = by["stdyna"]
    extra = (float(st["train_seconds"]) - float(dyna["train_seconds"])) / max(1, int(st["real_steps"]))
    print(f"per-step bookkeeping (ST-Dyna train minus Dyna-Q+ train) / ST-Dyna real_steps: {extra:.9f} s")
    out = TABLES_DIR / "c_timing.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
