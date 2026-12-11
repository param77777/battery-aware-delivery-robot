#!/usr/bin/env python
"""E6 ST-Dyna ablations. Oracle on S1-S5; other variants on S1, S2, S4.

    python -u experiments/e6_ablation.py --workers 15
    python -u experiments/e6_ablation.py --seeds 20
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.e_tables import load_run, write_csv  # noqa: E402
from rlbot.agents.jobs import run_spec, spec_done  # noqa: E402
from rlbot.agents.sweep import MORE_WORK_EXIT_CODE, add_sweep_args, resolve_workers, run_jobs  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.metrics.curves import regret  # noqa: E402
from rlbot.paths import FIGURES_DIR, RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402
from rlbot.stats import bootstrap_mean_ci  # noqa: E402
from rlbot.stats.plots import plot_bars_with_ci  # noqa: E402

BASE = {"alpha": 0.1, "epsilon": 0.1, "epsilon_schedule": "fixed", "n_planning": 20,
        "initial_q": 0.0, "theta": 0.8, "kappa": 0.01, "local_radius": 0, "boost_decay_episodes": 100}

VARIANTS = {
    "radius2": {"local_radius": 2, "scenarios": ("S1", "S2", "S4")},
    "noforget": {"forget": False, "scenarios": ("S1", "S2", "S4")},
    "globalbonus": {"local_bonus": False, "scenarios": ("S1", "S2", "S4")},
    "noboost": {"epsilon_boost_on": False, "scenarios": ("S1", "S2", "S4")},
    "theta0.3": {"theta": 0.3, "scenarios": ("S1", "S2", "S4")},
    "theta0.5": {"theta": 0.5, "scenarios": ("S1", "S2", "S4")},
    "hybrid": {"global_bonus_enabled": True, "weak_global_kappa": 0.0001, "scenarios": ("S1", "S2", "S4")},
    "oracle": {"oracle_trigger": True, "scenarios": ("S1", "S2", "S3", "S4", "S5")},
}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sweep_args(parser)
    parser.add_argument("--seeds", type=int, default=30, help="0..N-1 evaluation seeds")
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    seeds = list(range(int(args.seeds)))
    workers = resolve_workers(args.workers)
    print(f"cpu_count {os.cpu_count()}; workers {workers}; seeds {seeds[0]}-{seeds[-1]}", flush=True)
    jobs = []
    for tag, spec in VARIANTS.items():
        ov = {**BASE, **{k: v for k, v in spec.items() if k != "scenarios"}}
        for scenario in spec["scenarios"]:
            for seed in seeds:
                jobs.append({
                    "algo": "stdyna", "tag": tag, "scenario": scenario, "seed": seed,
                    "episodes": 10000, "eval_every": 5, "overrides": ov, "subdir": "stagee/e6",
                })
    _, remains = run_jobs(run_spec, jobs, workers=workers, chunk=args.chunk, is_done=spec_done, label="e6", allow_modified=args.allow_modified)
    if remains or args.runs_only:
        return MORE_WORK_EXIT_CODE if remains else 0

    change = int(cfg.scenarios.change_episode)
    window = int(cfg.metrics.regret_window_episodes)
    rows = []
    bar_labels, bar_mean, bar_lo, bar_hi = [], [], [], []
    oracle_notes = []
    for tag, spec in VARIANTS.items():
        for scenario in spec["scenarios"]:
            vals = []
            for seed in seeds:
                d = load_run(RAW_DIR / "stagee" / "e6" / f"stdyna__{tag}__{scenario}__seed{seed}.npz")
                val = regret(d["eval_episode"], d["eval_rho"], start_episode=change, window_episodes=window, eval_every=5)
                vals.append(val)
            arr = np.asarray(vals, dtype=float)
            ci = bootstrap_mean_ci(arr, resamples=10000, rng=np.random.default_rng(0))
            rows.append({
                "variant": tag, "scenario": scenario, "n": len(seeds),
                "mean_regret_1000": f"{ci.mean:.6f}", "lo": f"{ci.lo:.6f}", "hi": f"{ci.hi:.6f}",
            })
            bar_labels.append(f"{tag}/{scenario}")
            bar_mean.append(ci.mean); bar_lo.append(ci.lo); bar_hi.append(ci.hi)
            if tag == "oracle":
                oracle_notes.append((scenario, ci.mean, ci.lo, ci.hi))
    write_csv(TABLES_DIR / "e6_ablation.csv", rows, "# E6 regret first 1000 post-change; CIs 10000 bootstrap\n")
    plot_bars_with_ci(bar_labels, bar_mean, bar_lo, bar_hi, FIGURES_DIR / "e6_bars.png", ylabel="regret first 1000")
    print("Oracle-trigger (perfect detection, same response) first-1000 regret:", flush=True)
    for scenario, mean, lo, hi in oracle_notes:
        print(f"  {scenario}: {mean:.4f} [{lo:.4f},{hi:.4f}]", flush=True)
    print(
        "The oracle-trigger rows separate detection from response: they are the regret "
        "if the detector fired the full forget+local-bonus+epsilon-boost response at "
        "episode 5000 on the exact changed-pair set. They are an upper bound, not a deployable method.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
