#!/usr/bin/env python
"""Part 2.4: measure seconds/run and project Stage E wall-clock.

    python -u experiments/e_compute.py --workers 1
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.agents.runner import run_learning  # noqa: E402
from rlbot.agents.sweep import add_sweep_args, resolve_workers  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.paths import TABLES_DIR, ensure_dirs  # noqa: E402

SHORT = 300
BASE = {"n_planning": 20, "epsilon": 0.1, "epsilon_schedule": "fixed", "alpha": 0.1, "initial_q": 0.0}


def _scale(train300: float, eval300: float, episodes: int, eval_every: int) -> float:
    n_eval = episodes / eval_every
    n_eval300 = SHORT / 5
    train = train300 * (episodes / SHORT)
    ev = eval300 * (n_eval / max(n_eval300, 1e-9))
    return train + ev


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_sweep_args(parser)
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    cpu = int(os.cpu_count() or 1)
    # Samples stay serial so the seconds/run are uncontended. The 12-hour rule
    # uses the sweep default (cpu_count - 1), not the sample worker count.
    sweep_workers = resolve_workers(None)
    print(f"cpu_count {cpu}; sample workers 1; sweep workers {sweep_workers}", flush=True)
    samples = [
        ("mc", "e2", 100, BASE),
        ("sarsa", "e2", 100, BASE),
        ("qlearn", "e2", 100, BASE),
        ("nstep", "e2", 100, {**BASE, "n_step": 4}),
        ("dyna", "e2", 100, BASE),
        ("dyna", "e3_ucb", 100, {**BASE, "exploration": "ucb", "ucb_c": 5.0}),
        ("dynaplus", "e3", 100, {**BASE, "kappa": 0.0001}),
        ("qlearn", "e4", 5, BASE),
        ("dyna", "e4", 5, BASE),
        ("dynaplus", "e4", 5, {**BASE, "kappa": 0.0001}),
        ("stdyna", "e4", 5, {**BASE, "theta": 0.8, "kappa": 0.01, "local_radius": 0}),
        ("stdyna", "e6_oracle", 5, {**BASE, "oracle_trigger": True, "theta": 0.8, "kappa": 0.01, "local_radius": 0}),
    ]
    rows = []
    for algo, tag, every, ov in samples:
        t0 = time.perf_counter()
        res = run_learning(algo, ov, "S0", 100, SHORT, 5)
        wall = time.perf_counter() - t0
        s10000_5 = _scale(res["train_seconds"], res["eval_seconds"], 10000, 5)
        s10000_100 = _scale(res["train_seconds"], res["eval_seconds"], 10000, 100)
        s5000_100 = _scale(res["train_seconds"], res["eval_seconds"], 5000, 100)
        rows.append({
            "algo": algo, "tag": tag, "sample_episodes": SHORT, "sample_eval_every": 5,
            "train_seconds": f"{res['train_seconds']:.6f}",
            "eval_seconds": f"{res['eval_seconds']:.6f}",
            "wall_sample": f"{wall:.6f}",
            "s_per_run_10000_every5": f"{s10000_5:.3f}",
            "s_per_run_10000_every100": f"{s10000_100:.3f}",
            "s_per_run_5000_every100": f"{s5000_100:.3f}",
        })
        print(f"{algo:10s} {tag:12s} sample {wall:.2f}s  10k@5={s10000_5:.1f}s  10k@100={s10000_100:.1f}s", flush=True)

    by_tag = {row["tag"]: row for row in rows}
    plan = [
        ("tuning", 12 * 10 * 4, float(by_tag["e2"]["s_per_run_5000_every100"]) if False else None),
    ]
    # explicit planned run counts
    sec = {r["tag"] + "/" + r["algo"]: float(r["s_per_run_10000_every5"]) for r in rows}
    s_e2 = {
        "mc": float(next(r["s_per_run_10000_every100"] for r in rows if r["algo"]=="mc")),
        "sarsa": float(next(r["s_per_run_10000_every100"] for r in rows if r["algo"]=="sarsa")),
        "qlearn": float(next(r["s_per_run_10000_every100"] for r in rows if r["algo"]=="qlearn" and r["tag"]=="e2")),
        "nstep": float(next(r["s_per_run_10000_every100"] for r in rows if r["algo"]=="nstep")),
        "dyna": float(next(r["s_per_run_10000_every100"] for r in rows if r["algo"]=="dyna" and r["tag"]=="e2")),
    }
    s_tune = {k: float(next(r["s_per_run_5000_every100"] for r in rows if r["algo"]==k)) for k in ("mc","sarsa","qlearn","nstep","dyna")}
    s_e4 = {
        "qlearn": float(next(r["s_per_run_10000_every5"] for r in rows if r["algo"]=="qlearn" and r["tag"]=="e4")),
        "dyna": float(next(r["s_per_run_10000_every5"] for r in rows if r["algo"]=="dyna" and r["tag"]=="e4")),
        "dynaplus": float(next(r["s_per_run_10000_every5"] for r in rows if r["algo"]=="dynaplus" and r["tag"]=="e4")),
        "stdyna": float(next(r["s_per_run_10000_every5"] for r in rows if r["algo"]=="stdyna" and r["tag"]=="e4")),
    }
    s_e6 = float(next(r["s_per_run_10000_every5"] for r in rows if r["tag"]=="e6_oracle"))
    # counts
    tune_runs = 9*10 + 11*10 + 11*10  # mc/sarsa/q 9; nstep 11; dyna 11
    e2_runs = 5 * 30
    e3_select = 10 * 10
    e3_eval = 10 * 30
    e4_runs = (4 + 2) * 5 * 30  # q,dyna,dynaplus0001,stdyna + two extra kappas
    e5_runs = 4 * 30
    e6_30 = (7 * 3 + 1 * 5) * 30
    e6_20 = (7 * 3 + 1 * 5) * 20
    core_tune = tune_runs * np.mean(list(s_tune.values()))
    core_e2 = 30 * sum(s_e2.values())
    core_e3 = e3_eval * s_e2["dyna"]
    core_e4 = 5 * 30 * (s_e4["qlearn"] + s_e4["dyna"] + s_e4["dynaplus"] + s_e4["stdyna"] + 2 * s_e4["dynaplus"])
    core_e5 = e5_runs * np.mean([s_e4["qlearn"], s_e4["dyna"], s_e4["dynaplus"], s_e4["stdyna"]])
    core_e6_30 = e6_30 * s_e6
    core_e6_20 = e6_20 * s_e6
    total30 = core_tune + core_e2 + core_e3 + core_e4 + core_e5 + core_e6_30
    wall30 = total30 / max(sweep_workers, 1) / 3600.0
    wall20 = (total30 - core_e6_30 + core_e6_20) / max(sweep_workers, 1) / 3600.0
    rule = "E6 uses 20 seeds (0-19); E4/E5 keep 30" if wall30 > 12.0 else "E6 uses 30 seeds (0-29)"
    print(f"core-hours total (E6=30): {total30/3600:.3f}", flush=True)
    print(f"projected wall-h @ {sweep_workers} workers (E6=30): {wall30:.3f}", flush=True)
    print(f"projected wall-h @ {sweep_workers} workers (E6=20): {wall20:.3f}", flush=True)
    print(f"DECISION: {rule}", flush=True)
    plan_rows = [
        {"sweep": "tuning", "runs": tune_runs, "core_seconds": f"{core_tune:.1f}"},
        {"sweep": "E2", "runs": e2_runs, "core_seconds": f"{core_e2:.1f}"},
        {"sweep": "E3", "runs": e3_eval, "core_seconds": f"{core_e3:.1f}"},
        {"sweep": "E4", "runs": e4_runs, "core_seconds": f"{core_e4:.1f}"},
        {"sweep": "E5", "runs": e5_runs, "core_seconds": f"{core_e5:.1f}"},
        {"sweep": "E6_30seeds", "runs": e6_30, "core_seconds": f"{core_e6_30:.1f}"},
        {"sweep": "E6_20seeds", "runs": e6_20, "core_seconds": f"{core_e6_20:.1f}"},
        {"sweep": "TOTAL_E6_30", "runs": tune_runs+e2_runs+e3_eval+e4_runs+e5_runs+e6_30, "core_seconds": f"{total30:.1f}"},
        {"sweep": "decision", "runs": 20 if wall30 > 12 else 30, "core_seconds": rule},
    ]
    path = TABLES_DIR / "e_compute_plan.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        handle.write(f"# measured {SHORT}-episode samples; sample workers 1; sweep workers {sweep_workers}; cpu_count {cpu}\n")
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    path2 = TABLES_DIR / "e_compute_totals.csv"
    with path2.open("w", newline="", encoding="utf-8") as handle:
        handle.write(f"# projected; wall30={wall30:.6f}h wall20={wall20:.6f}h sweep_workers={sweep_workers}\n")
        writer = csv.DictWriter(handle, fieldnames=list(plan_rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(plan_rows)
    print(f"tables -> {path} {path2}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
