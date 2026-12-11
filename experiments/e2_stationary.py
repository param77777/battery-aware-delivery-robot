#!/usr/bin/env python
"""E2 stationary learners on S0, seeds 0-29, 10,000 episodes, eval every 100.

    python -u experiments/e2_stationary.py --workers 15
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

from experiments.e_tables import (  # noqa: E402
    episodes_to_smoothed, load_run, mean_rho_window, paired_table, rho_at, write_csv,
)
from rlbot.agents.jobs import run_spec, spec_done  # noqa: E402
from rlbot.agents.sweep import MORE_WORK_EXIT_CODE, add_sweep_args, resolve_workers, run_jobs  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.metrics.reference import J_star  # noqa: E402
from rlbot.paths import RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402
from rlbot.stats import bootstrap_mean_ci, holm_adjust, paired_wilcoxon  # noqa: E402
from rlbot.stats.plots import plot_bars_with_ci, plot_learning_curves  # noqa: E402

ALGOS = ("mc", "sarsa", "qlearn", "nstep", "dyna")
CHECKPOINTS = (1000, 2000, 5000, 10000)


def _tuned(cfg, algo: str) -> dict:
    t = cfg.rl.tuned[algo] if "tuned" in cfg.rl else None
    if t is None:
        ov = {"alpha": 0.1, "epsilon": 0.1, "epsilon_schedule": "fixed", "initial_q": 0.0}
        if algo == "nstep":
            ov["n_step"] = 4
        if algo == "dyna":
            ov["n_planning"] = 20
        return ov
    ov = {
        "alpha": float(t.alpha), "epsilon": float(t.epsilon),
        "epsilon_schedule": "fixed", "initial_q": 0.0,
    }
    if algo == "nstep":
        ov["n_step"] = int(t.n_step)
    if algo == "dyna":
        ov["n_planning"] = int(t.n_planning)
    return ov


def _jobs(cfg, seeds):
    jobs = []
    for algo in ALGOS:
        ov = _tuned(cfg, algo)
        for seed in seeds:
            jobs.append({
                "algo": algo, "tag": "e2", "scenario": "S0", "seed": int(seed),
                "episodes": 10000, "eval_every": 100, "overrides": ov,
                "subdir": "stagee/e2",
            })
    return jobs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sweep_args(parser)
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    seeds = [int(s) for s in cfg.seeds.eval]
    workers = resolve_workers(args.workers)
    jobs = _jobs(cfg, seeds)
    print(f"E2: {len(jobs)} runs, cpu_count {os.cpu_count()}, workers {workers}", flush=True)
    _, remains = run_jobs(run_spec, jobs, workers=workers, chunk=args.chunk, is_done=spec_done, label="e2", allow_modified=args.allow_modified)
    if remains or args.runs_only:
        return MORE_WORK_EXIT_CODE if remains else 0

    jstar = J_star("S0", float(cfg.rl.gamma), cfg)
    rows = []
    curves = {}
    per_seed = {algo: [] for algo in ALGOS}
    for algo in ALGOS:
        eps, rhos = None, []
        metrics = []
        for seed in seeds:
            data = load_run(RAW_DIR / "stagee" / "e2" / f"{algo}__e2__S0__seed{seed}.npz")
            ep, rho = data["eval_episode"], data["eval_rho"]
            if eps is None:
                eps = ep
            rhos.append(rho)
            rets = np.asarray(data["returns"], dtype=float)
            outs = np.asarray(data["outcomes"], dtype=int)
            last500 = slice(-500, None)
            to90 = episodes_to_smoothed(ep, rho, threshold=0.9)
            plan = float(data["planning_updates"]) / max(float(data["real_steps"]), 1.0)
            row = {
                "algo": algo, "seed": seed,
                **{f"rho_{c}": f"{rho_at(ep, rho, c):.6f}" for c in CHECKPOINTS},
                "mean_rho_0_5000": f"{mean_rho_window(ep, rho, 0, 5000):.6f}",
                "mean_rho_0_10000": f"{mean_rho_window(ep, rho, 0, 10000):.6f}",
                "episodes_to_rho09": "" if np.isnan(to90) else f"{to90:.0f}",
                "censored_rho09": int(np.isnan(to90)),
                "optimality_gap": f"{jstar - rho_at(ep, rho, 10000) * jstar:.6f}",
                "delivery_last500": f"{float(np.mean(outs[last500] == 1)):.6f}",
                "death_last500": f"{float(np.mean(outs[last500] == 2)):.6f}",
                "planning_per_real": f"{plan:.6f}",
                "wall": f"{float(data['wall']):.6f}",
                "memory_bytes": int(data["memory_bytes"]),
            }
            metrics.append(row)
            per_seed[algo].append(float(mean_rho_window(ep, rho, 0, 10000)))
        rhos = np.vstack(rhos)
        curves[algo] = (eps, rhos)
        mean_row = {"algo": algo, "seed": "mean"}
        for key in metrics[0]:
            if key in ("algo", "seed"):
                continue
            vals = [float(m[key]) for m in metrics if m[key] != ""]
            if key in ("censored_rho09", "memory_bytes"):
                mean_row[key] = f"{float(np.mean(vals)):.4f}" if vals else ""
            elif key == "episodes_to_rho09":
                observed = np.array([float(m[key]) if m[key] else np.nan for m in metrics], dtype=float)
                mean_row[key] = "n/a" if not np.isfinite(observed).any() else f"{float(np.nanmean(observed)):.1f}"
                mean_row["censoring_rate"] = f"{np.mean([m['censored_rho09'] for m in metrics]):.3f}"
            else:
                mean_row[key] = f"{float(np.mean(vals)):.6f}" if vals else ""
        rows.extend(metrics)
        rows.append(mean_row)
        print(f"{algo}: mean rho 10k={mean_row.get('mean_rho_0_10000')} plan/step={mean_row.get('planning_per_real')} censor={mean_row.get('censoring_rate')}", flush=True)

    write_csv(TABLES_DIR / "e2_stationary.csv", rows, "# E2 S0 seeds 0-29; exact rho every 100. planning_per_real is model updates only: tuned Dyna-Q n_planning=50, others 0. Each method also does one learning update per real step.\n")
    pairs = []
    names = ALGOS
    pvals = []
    for i, a in enumerate(names):
        for b in names[i+1:]:
            w = paired_wilcoxon(per_seed[a], per_seed[b])
            rec = paired_table(np.asarray(per_seed[a]), np.asarray(per_seed[b]), alternative="two-sided", names=(a, b))
            rec["p_raw"] = rec["p"]
            pairs.append(rec)
            pvals.append(w.pvalue)
    adj = holm_adjust(pvals)
    for rec, p in zip(pairs, adj):
        rec["p_holm"] = f"{float(p):.6g}"
        print(f"  {rec['left']} vs {rec['right']}: p={rec['p']} holm={rec['p_holm']} identical={rec['identical']}", flush=True)
    write_csv(TABLES_DIR / "e2_pairwise.csv", pairs, "# 10 pairwise Wilcoxon on mean rho 0-10000; Holm\n")
    plot_learning_curves(curves, Path("results/figures/e2_curves.png"), title="E2 S0 exact rho")
    labels = list(ALGOS)
    means, lo, hi = [], [], []
    for algo in ALGOS:
        ci = bootstrap_mean_ci(np.asarray(per_seed[algo]), resamples=10000, rng=np.random.default_rng(0))
        means.append(ci.mean); lo.append(ci.lo); hi.append(ci.hi)
    plot_bars_with_ci(labels, means, lo, hi, Path("results/figures/e2_bars.png"), ylabel="mean rho 0-10000")
    print(
        "Measured planning_per_real is 50 for tuned Dyna-Q (n_planning 50) and 0 for MC, SARSA, Q-learning and n-step. "
        "Those four still do one learning update per real step and no planning updates. "
        "The E4-E6 shared base is n_planning 20 (about 21 updates per real step) and is not this E2 setting.",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
