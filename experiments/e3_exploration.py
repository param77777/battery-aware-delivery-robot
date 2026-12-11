#!/usr/bin/env python
"""E3 exploration mechanisms on Dyna-Q (tuned alpha, n_p). Seeds 0-29 report all.

Selection of one config per family uses seeds 100-109, mean rho 0-5000.

    python -u experiments/e3_exploration.py --workers 15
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

from experiments.e_tables import load_run, mean_rho_window, paired_table, rho_at, write_csv  # noqa: E402
from rlbot.agents.jobs import run_spec, spec_done  # noqa: E402
from rlbot.agents.sweep import MORE_WORK_EXIT_CODE, add_sweep_args, resolve_workers, run_jobs  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.paths import RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402
from rlbot.stats import bootstrap_mean_ci, holm_adjust, paired_wilcoxon  # noqa: E402
from rlbot.stats.plots import plot_learning_curves  # noqa: E402

FAMILIES = {
    "eps_fixed": [{"tag": "eps_fixed", "ov": {"epsilon_schedule": "fixed"}}],
    "eps_decay": [{"tag": "eps_decay", "ov": {"epsilon_schedule": "decay", "decay_episodes": 1000}}],
    "optimistic": [
        {"tag": "opt60", "ov": {"initial_q": 60.0, "epsilon": 0.0, "epsilon_schedule": "fixed"}},
        {"tag": "opt120", "ov": {"initial_q": 120.0, "epsilon": 0.0, "epsilon_schedule": "fixed"}},
    ],
    "ucb": [
        {"tag": f"ucb{c}", "ov": {"exploration": "ucb", "ucb_c": float(c), "epsilon": 0.0}}
        for c in (1, 5, 20)
    ],
    "dynaplus": [
        {"tag": f"kp{k}", "ov": {"kappa": float(k)}}
        for k in (0.0001, 0.001, 0.01)
    ],
}


def _base(cfg) -> dict:
    t = cfg.rl.tuned.dyna if "tuned" in cfg.rl else None
    if t is None:
        return {"alpha": 0.1, "n_planning": 20, "epsilon": 0.1, "epsilon_schedule": "fixed", "initial_q": 0.0}
    return {
        "alpha": float(t.alpha), "n_planning": int(t.n_planning),
        "epsilon": float(t.epsilon), "epsilon_schedule": "fixed", "initial_q": 0.0,
    }


def _configs(cfg):
    out = []
    for family, items in FAMILIES.items():
        for item in items:
            ov = {**_base(cfg), **item["ov"]}
            algo = "dynaplus" if family == "dynaplus" else "dyna"
            out.append((family, item["tag"], algo, ov))
    return out


def _jobs(cfg, seeds, subdir):
    jobs = []
    for family, tag, algo, ov in _configs(cfg):
        for seed in seeds:
            jobs.append({
                "algo": algo, "tag": tag, "scenario": "S0", "seed": int(seed),
                "episodes": 10000, "eval_every": 100, "overrides": ov, "subdir": subdir,
            })
    return jobs


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sweep_args(parser)
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    workers = resolve_workers(args.workers)
    print(f"cpu_count {os.cpu_count()}; workers {workers}", flush=True)
    select_jobs = _jobs(cfg, [int(s) for s in cfg.seeds.tuning], "stagee/e3_select")
    # selection uses 5000-ep mean; still run 10000 for reuse
    _, remains = run_jobs(run_spec, select_jobs, workers=workers, chunk=args.chunk, is_done=spec_done, label="e3sel", allow_modified=args.allow_modified)
    if remains:
        return MORE_WORK_EXIT_CODE
    chosen = {}
    for family, items in FAMILIES.items():
        best_tag, best_mean = None, -1e9
        for item in items:
            rhos = []
            for seed in cfg.seeds.tuning:
                algo = "dynaplus" if family == "dynaplus" else "dyna"
                p = RAW_DIR / "stagee" / "e3_select" / f"{algo}__{item['tag']}__S0__seed{int(seed)}.npz"
                if p.exists():
                    d = load_run(p)
                    rhos.append(mean_rho_window(d["eval_episode"], d["eval_rho"], 0, 5000))
            if rhos and float(np.mean(rhos)) > best_mean:
                best_mean = float(np.mean(rhos))
                best_tag = item["tag"]
        chosen[family] = best_tag
        print(f"selected {family}: {best_tag} mean_rho_0_5000={best_mean:.6f}", flush=True)

    eval_jobs = _jobs(cfg, [int(s) for s in cfg.seeds.eval], "stagee/e3")
    _, remains = run_jobs(run_spec, eval_jobs, workers=workers, chunk=args.chunk, is_done=spec_done, label="e3", allow_modified=args.allow_modified)
    if remains or args.runs_only:
        return MORE_WORK_EXIT_CODE if remains else 0

    rows = []
    selected_vals = {}
    curves = {}
    for family, tag, algo, ov in _configs(cfg):
        rhos, deaths, b1000, b5000 = [], [], [], []
        eps = None
        stack = []
        for seed in cfg.seeds.eval:
            d = load_run(RAW_DIR / "stagee" / "e3" / f"{algo}__{tag}__S0__seed{int(seed)}.npz")
            ep, rho = d["eval_episode"], d["eval_rho"]
            if eps is None:
                eps = ep
            stack.append(rho)
            vf = np.asarray(d.get("eval_visit_frac", []), dtype=float)
            def _frac(at):
                hit = np.flatnonzero(ep == at)
                return float(vf[hit[0]]) if hit.size and vf.size else float("nan")
            outs = np.asarray(d["outcomes"], dtype=int)
            rec = {
                "family": family, "tag": tag, "algo": algo, "seed": int(seed), "selected": tag == chosen[family],
                "rho_1000": f"{rho_at(ep, rho, 1000):.6f}", "rho_5000": f"{rho_at(ep, rho, 5000):.6f}",
                "rho_10000": f"{rho_at(ep, rho, 10000):.6f}",
                "mean_rho_0_5000": f"{mean_rho_window(ep, rho, 0, 5000):.6f}",
                "mean_rho_0_10000": f"{mean_rho_window(ep, rho, 0, 10000):.6f}",
                "breadth_1000": f"{_frac(1000):.6f}", "breadth_5000": f"{_frac(5000):.6f}",
                "death_rate": f"{float(np.mean(outs == 2)):.6f}",
                "planning_per_real": f"{float(d['planning_updates']) / max(float(d['real_steps']), 1):.6f}",
            }
            rows.append(rec)
            rhos.append(float(rec["mean_rho_0_10000"]))
            deaths.append(float(rec["death_rate"]))
            b1000.append(float(rec["breadth_1000"]))
            b5000.append(float(rec["breadth_5000"]))
        if tag == chosen[family]:
            selected_vals[family] = np.asarray(rhos)
            curves[family] = (eps, np.vstack(stack))
    write_csv(TABLES_DIR / "e3_all.csv", rows, "# E3 all configs seeds 0-29; selected flag from seeds 100-109\n")
    fams = list(selected_vals)
    pairs, pvals = [], []
    for i, a in enumerate(fams):
        for b in fams[i+1:]:
            w = paired_wilcoxon(selected_vals[a], selected_vals[b])
            rec = paired_table(selected_vals[a], selected_vals[b], alternative="two-sided", names=(a, b))
            pairs.append(rec)
            pvals.append(w.pvalue)
    adj = holm_adjust(pvals)
    for rec, p in zip(pairs, adj):
        rec["p_holm"] = f"{float(p):.6g}"
    write_csv(TABLES_DIR / "e3_selected_pairwise.csv", pairs, "# pairwise among selected family configs\n")
    plot_learning_curves(curves, Path("results/figures/e3_curves.png"), title="E3 selected per family")
    print("E3 tables written", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
