#!/usr/bin/env python
"""E4 adaptation: Q-learning, Dyna-Q, Dyna-Q+, ST-Dyna on S1-S5.

Shared Dyna-family base alpha 0.1, epsilon 0.1, n_p 20.

    python -u experiments/e4_adaptation.py --workers 15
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

from experiments.e_tables import load_run, paired_table, write_csv  # noqa: E402
from rlbot.agents.jobs import run_spec, spec_done  # noqa: E402
from rlbot.agents.sweep import MORE_WORK_EXIT_CODE, add_sweep_args, resolve_workers, run_jobs  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.metrics.curves import regret, smooth_recovery  # noqa: E402
from rlbot.paths import FIGURES_DIR, RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402
from rlbot.stats import bootstrap_mean_ci, clipped_regret, holm_adjust, mean_one_minus_rho, median_regret, paired_wilcoxon  # noqa: E402
from rlbot.stats.plots import plot_bars_with_ci, plot_learning_curves  # noqa: E402

SCENARIOS = ("S1", "S2", "S3", "S4", "S5")
H1 = ("S1", "S2", "S4")
BASE = {"alpha": 0.1, "epsilon": 0.1, "epsilon_schedule": "fixed", "n_planning": 20, "initial_q": 0.0}


def _algos():
    return [
        ("qlearn", "qlearn", {k: BASE[k] for k in ("alpha", "epsilon", "epsilon_schedule", "initial_q")}),
        ("dyna", "dyna", dict(BASE)),
        ("dynaplus", "dynaplus_k0.0001", {**BASE, "kappa": 0.0001}),
        ("dynaplus", "dynaplus_k0.003", {**BASE, "kappa": 0.003}),
        ("dynaplus", "dynaplus_k0.01", {**BASE, "kappa": 0.01}),
        ("stdyna", "stdyna", {**BASE, "theta": 0.8, "kappa": 0.01, "local_radius": 0, "boost_decay_episodes": 100}),
    ]


def _jobs(cfg, seeds):
    jobs = []
    for algo, tag, ov in _algos():
        for scenario in SCENARIOS:
            for seed in seeds:
                jobs.append({
                    "algo": algo, "tag": tag, "scenario": scenario, "seed": int(seed),
                    "episodes": 10000, "eval_every": 5, "overrides": ov, "subdir": "stagee/e4",
                })
    return jobs


def _summarise(data, change, window, eval_every):
    ep, rho = data["eval_episode"], data["eval_rho"]
    rec = {}
    rec["mean_1_minus_rho_1000"] = mean_one_minus_rho(ep, rho, start=change, window=window)
    rec["regret_1000"] = regret(ep, rho, start_episode=change, window_episodes=window, eval_every=eval_every)
    rec["regret_whole"] = regret(ep, rho, start_episode=change, eval_every=eval_every)
    rec["clipped"] = clipped_regret(ep, rho, start=change, window=window)
    for th in (0.80, 0.85, 0.90):
        r = smooth_recovery(ep, rho, change_episode=change, threshold=th, window_episodes=100)
        rec[f"rec_{th:.2f}_status"] = r.status
        rec[f"rec_{th:.2f}_delay"] = r.delay
    rec["online"] = float(np.mean(np.asarray(data["returns"], dtype=float)[change:]))
    rec["death"] = float(np.mean(np.asarray(data["outcomes"], dtype=int)[change:] == 2))
    rec["plan_per"] = float(data["planning_updates"]) / max(float(data["real_steps"]), 1)
    rec["wall"] = float(data["wall"])
    rec["median_regret_seed"] = rec["regret_1000"]
    return rec


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sweep_args(parser)
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    seeds = [int(s) for s in cfg.seeds.eval]
    workers = resolve_workers(args.workers)
    print(f"cpu_count {os.cpu_count()}; workers {workers}", flush=True)
    jobs = _jobs(cfg, seeds)
    _, remains = run_jobs(run_spec, jobs, workers=workers, chunk=args.chunk, is_done=spec_done, label="e4", allow_modified=args.allow_modified)
    if remains or args.runs_only:
        return MORE_WORK_EXIT_CODE if remains else 0

    change = int(cfg.scenarios.change_episode)
    window = int(cfg.metrics.regret_window_episodes)
    eval_every = 5
    rows = []
    primary = {s: {} for s in SCENARIOS}
    for algo, tag, _ov in _algos():
        for scenario in SCENARIOS:
            vals = []
            stack = []
            ep0 = None
            for seed in seeds:
                d = load_run(RAW_DIR / "stagee" / "e4" / f"{algo}__{tag}__{scenario}__seed{seed}.npz")
                s = _summarise(d, change, window, eval_every)
                s.update({"algo": tag, "scenario": scenario, "seed": seed})
                rows.append({k: (f"{v:.6f}" if isinstance(v, float) and np.isfinite(v) else v) for k, v in s.items()})
                vals.append(s["mean_1_minus_rho_1000"])
                if ep0 is None:
                    ep0 = d["eval_episode"]
                stack.append(d["eval_rho"])
            primary[scenario][tag] = np.asarray(vals, dtype=float)
            if tag in ("dyna", "stdyna", "dynaplus_k0.0001", "qlearn"):
                plot_learning_curves(
                    {tag: (ep0, np.vstack(stack))},
                    FIGURES_DIR / f"e4_{scenario}_{tag}.png",
                    change_episode=change,
                    title=f"E4 {scenario} {tag}",
                )
    write_csv(TABLES_DIR / "e4_adaptation.csv", rows, "# E4 S1-S5 seeds 0-29; primary mean(1-rho) first 1000 post-change\n")
    for scenario in SCENARIOS:
        for tag in ("qlearn", "dyna", "dynaplus_k0.0001", "stdyna"):
            vals = [float(r["regret_1000"]) for r in rows if str(r["algo"]) == tag and str(r["scenario"]) == scenario]
            print(f"{scenario} {tag} median_regret_1000={median_regret(vals):.6f}", flush=True)
    tests = []
    pvals = []
    for scenario in H1:
        left, right = primary[scenario]["stdyna"], primary[scenario]["dyna"]
        w = paired_wilcoxon(left, right, alternative="less")
        rec = paired_table(left, right, alternative="less", names=("stdyna", "dyna"))
        rec["scenario"] = scenario
        rec["metric"] = "mean_1_minus_rho_1000"
        rec["pass_raw"] = (float(np.mean(left)) < float(np.mean(right))) and (w.pvalue < 0.05) and not w.identical
        tests.append(rec)
        pvals.append(w.pvalue)
    adj = holm_adjust(pvals)
    n_pass = 0
    for rec, p in zip(tests, adj):
        rec["p_holm"] = f"{float(p):.6g}"
        rec["pass"] = bool(rec["pass_raw"]) and float(p) < 0.05
        n_pass += int(rec["pass"])
        print(f"H1 {rec['scenario']}: mean ST={rec['mean_left']} Dyna={rec['mean_right']} p_holm={rec['p_holm']} PASS={rec['pass']}", flush=True)
    h1 = "PASS" if n_pass == 3 else ("PARTIAL" if n_pass else "FAIL")
    print(f"H1 overall {h1} ({n_pass}/3)", flush=True)
    write_csv(TABLES_DIR / "e4_h1.csv", tests, f"# H1 {h1}\n")
    _e4_figures(cfg, seeds, change, primary, rows)
    return 0


def _e4_figures(cfg, seeds, change, primary, rows):
    from rlbot.analysis.plots import plot_value_policy
    from rlbot.metrics.reference import scenario_model

    labels_main = ("qlearn", "dyna", "dynaplus_k0.0001", "stdyna")
    for scenario in SCENARIOS:
        curves = {}
        ep0 = None
        for tag in labels_main:
            stack = []
            for seed in seeds:
                d = load_run(RAW_DIR / "stagee" / "e4" / f"{'dynaplus' if tag.startswith('dynaplus') else tag}__{tag}__{scenario}__seed{seed}.npz")
                if ep0 is None:
                    ep0 = d["eval_episode"]
                stack.append(d["eval_rho"])
            curves[tag] = (ep0, np.vstack(stack))
        plot_learning_curves(curves, FIGURES_DIR / f"e4_{scenario}_curves.png", change_episode=change, title=f"E4 {scenario}")
        means, lo, hi = [], [], []
        for tag in labels_main:
            arr = primary[scenario][tag]
            ci = bootstrap_mean_ci(arr, resamples=10000, rng=np.random.default_rng(0))
            means.append(ci.mean); lo.append(ci.lo); hi.append(ci.hi)
        plot_bars_with_ci(labels_main, means, lo, hi, FIGURES_DIR / f"e4_{scenario}_regret_bars.png", ylabel="mean(1-rho) first 1000")
        rec_means, rec_lo, rec_hi, rec_labels = [], [], [], []
        for tag in labels_main:
            delays = []
            for seed in seeds:
                d = load_run(RAW_DIR / "stagee" / "e4" / f"{'dynaplus' if tag.startswith('dynaplus') else tag}__{tag}__{scenario}__seed{seed}.npz")
                r = smooth_recovery(d["eval_episode"], d["eval_rho"], change_episode=change, threshold=0.80, window_episodes=100)
                delays.append(r.delay if r.status == "recovered" else np.nan)
            arr = np.asarray(delays, dtype=float)
            arr = arr[np.isfinite(arr)]
            if arr.size:
                ci = bootstrap_mean_ci(arr, resamples=10000, rng=np.random.default_rng(0))
                rec_labels.append(tag); rec_means.append(ci.mean); rec_lo.append(ci.lo); rec_hi.append(ci.hi)
        if rec_labels:
            plot_bars_with_ci(rec_labels, rec_means, rec_lo, rec_hi, FIGURES_DIR / f"e4_{scenario}_recovery_bars.png", ylabel="recovery delay theta 0.80")
    seed0 = int(seeds[0])
    for scenario in ("S1", "S4"):
        d = load_run(RAW_DIR / "stagee" / "e4" / f"stdyna__stdyna__{scenario}__seed{seed0}.npz")
        _plot_surprise_trace(d, FIGURES_DIR / f"e4_{scenario}_surprise_seed{seed0}.png", change, float(cfg.st_dyna.theta))
    d = load_run(RAW_DIR / "stagee" / "e4" / f"stdyna__stdyna__S1__seed{seed0}.npz")
    model = scenario_model("S1", cfg)
    class _Pol:
        def __init__(self, policy, V):
            self.policy = policy
            self.V = V
    V = np.zeros(int(cfg.env.n_states) + 2, dtype=float)
    plot_value_policy(model, _Pol(d["policy_at_change"], V), [(9, 0), (9, 1)], "ST-Dyna S1 policy before change", FIGURES_DIR / f"e4_S1_policy_before_seed{seed0}.png", 150, changes=((2, 2),))
    plot_value_policy(model, _Pol(d["policy_final"], V), [(9, 0), (9, 1)], "ST-Dyna S1 policy after change", FIGURES_DIR / f"e4_S1_policy_after_seed{seed0}.png", 150, changes=((2, 2),))


def _plot_surprise_trace(data, path, change, theta):
    f = np.asarray(data.get("f_by_episode", []), dtype=float)
    b = np.asarray(data.get("b_by_episode", []), dtype=float)
    if f.size == 0:
        return
    ep = np.arange(f.size)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    ax.plot(ep, f, label="f")
    ax.plot(ep, b, label="b")
    ax.axhline(theta, color="k", ls=":", label="theta")
    ax.axvline(change, color="k", ls="--", label="change")
    starts = np.asarray(data.get("alert_start_episode", []), dtype=int)
    ends = np.asarray(data.get("alert_end_episode", []), dtype=int)
    for start, end in zip(starts, ends):
        right = int(end) if int(end) >= 0 else int(f.size - 1)
        ax.axvspan(int(start), right, color="C3", alpha=0.15)
    ax.set_xlabel("episode")
    ax.set_ylabel("surprise EMA")
    ax.legend(fontsize=8)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
