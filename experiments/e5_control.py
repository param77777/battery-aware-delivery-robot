#!/usr/bin/env python
"""E5 control: S0, same four algorithms, H3.

    python -u experiments/e5_control.py --workers 15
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

from experiments.e_tables import load_run, mean_rho_window, paired_table, write_csv  # noqa: E402
from rlbot.agents.jobs import run_spec, spec_done  # noqa: E402
from rlbot.agents.sweep import MORE_WORK_EXIT_CODE, add_sweep_args, resolve_workers, run_jobs  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.paths import RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402
from rlbot.stats import bootstrap_paired_diff_ci, holm_adjust  # noqa: E402

BASE = {"alpha": 0.1, "epsilon": 0.1, "epsilon_schedule": "fixed", "n_planning": 20, "initial_q": 0.0}
ALGOS = [
    ("qlearn", "qlearn", {k: BASE[k] for k in ("alpha", "epsilon", "epsilon_schedule", "initial_q")}),
    ("dyna", "dyna", dict(BASE)),
    ("dynaplus", "dynaplus", {**BASE, "kappa": 0.0001}),
    ("stdyna", "stdyna", {**BASE, "theta": 0.8, "kappa": 0.01, "local_radius": 0, "boost_decay_episodes": 100}),
]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sweep_args(parser)
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    seeds = [int(s) for s in cfg.seeds.eval]
    warmup = int(cfg.st_dyna.warmup_episodes)
    workers = resolve_workers(args.workers)
    print(f"cpu_count {os.cpu_count()}; workers {workers}", flush=True)
    jobs = []
    for algo, tag, ov in ALGOS:
        for seed in seeds:
            jobs.append({
                "algo": algo, "tag": tag, "scenario": "S0", "seed": seed,
                "episodes": 10000, "eval_every": 5, "overrides": ov, "subdir": "stagee/e5",
            })
    _, remains = run_jobs(run_spec, jobs, workers=workers, chunk=args.chunk, is_done=spec_done, label="e5", allow_modified=args.allow_modified)
    if remains or args.runs_only:
        return MORE_WORK_EXIT_CODE if remains else 0

    rows = []
    rho_a, rho_b, ret_s, ret_d = [], [], [], []
    rho_late_s, rho_late_d = [], []
    alerts = []
    for seed in seeds:
        by = {}
        for algo, tag, _ov in ALGOS:
            d = load_run(RAW_DIR / "stagee" / "e5" / f"{algo}__{tag}__S0__seed{seed}.npz")
            by[tag] = d
        st = by["stdyna"]
        starts = np.asarray(st["alert_start_episode"], dtype=int)
        n_after = int(np.sum(starts >= warmup))
        alerts.append(n_after)
        rows.append({
            "seed": seed,
            "stdyna_alerts_after_warmup": n_after,
            "stdyna_mean_rho_4000_5000": f"{mean_rho_window(st['eval_episode'], st['eval_rho'], 4000, 5000):.6f}",
            "dyna_mean_rho_4000_5000": f"{mean_rho_window(by['dyna']['eval_episode'], by['dyna']['eval_rho'], 4000, 5000):.6f}",
            "stdyna_mean_rho_9000_10000": f"{mean_rho_window(st['eval_episode'], st['eval_rho'], 9000, 10000):.6f}",
            "dyna_mean_rho_9000_10000": f"{mean_rho_window(by['dyna']['eval_episode'], by['dyna']['eval_rho'], 9000, 10000):.6f}",
            "stdyna_online": f"{float(np.mean(st['returns'])):.6f}",
            "dyna_online": f"{float(np.mean(by['dyna']['returns'])):.6f}",
        })
        rho_a.append(mean_rho_window(st["eval_episode"], st["eval_rho"], 4000, 5000))
        rho_b.append(mean_rho_window(by["dyna"]["eval_episode"], by["dyna"]["eval_rho"], 4000, 5000))
        rho_late_s.append(mean_rho_window(st["eval_episode"], st["eval_rho"], 9000, 10000))
        rho_late_d.append(mean_rho_window(by["dyna"]["eval_episode"], by["dyna"]["eval_rho"], 9000, 10000))
        ret_s.append(float(np.mean(st["returns"])))
        ret_d.append(float(np.mean(by["dyna"]["returns"])))
    write_csv(TABLES_DIR / "e5_control.csv", rows, "# E5 S0 control; ST-Dyna alerts after warmup; H3 windows\n")
    ci1 = bootstrap_paired_diff_ci(np.asarray(rho_a), np.asarray(rho_b), resamples=10000, rng=np.random.default_rng(0))
    ci2 = bootstrap_paired_diff_ci(np.asarray(rho_late_s), np.asarray(rho_late_d), resamples=10000, rng=np.random.default_rng(1))
    h3_1 = ci1.lo >= -0.02 and ci1.hi <= 0.02
    h3_2 = ci2.lo >= -0.02 and ci2.hi <= 0.02
    h3 = "PASS" if h3_1 and h3_2 else "FAIL"
    print(f"alerts after warmup: mean={np.mean(alerts):.3f} max={np.max(alerts)} zero_frac={np.mean(np.asarray(alerts)==0):.3f}", flush=True)
    print(f"H3 4000-5000 CI [{ci1.lo:.4f},{ci1.hi:.4f}] inside +/-0.02: {h3_1}", flush=True)
    print(f"H3 9000-10000 CI [{ci2.lo:.4f},{ci2.hi:.4f}] inside +/-0.02: {h3_2}", flush=True)
    print(f"H3 {h3}", flush=True)
    write_csv(TABLES_DIR / "e5_h3.csv", [{
        "hypothesis": "H3", "verdict": h3,
        "diff_4000_5000": f"{ci1.mean:.6f}", "lo1": f"{ci1.lo:.6f}", "hi1": f"{ci1.hi:.6f}",
        "diff_9000_10000": f"{ci2.mean:.6f}", "lo2": f"{ci2.lo:.6f}", "hi2": f"{ci2.hi:.6f}",
        "alert_mean": f"{float(np.mean(alerts)):.6f}", "alert_max": int(np.max(alerts)),
        "alert_zero_frac": f"{float(np.mean(np.asarray(alerts)==0)):.6f}",
    }], "# H3 equivalence CIs\n")
    plus = [mean_rho_window(load_run(RAW_DIR/"stagee"/"e5"/f"dynaplus__dynaplus__S0__seed{s}.npz")["eval_episode"],
                            load_run(RAW_DIR/"stagee"/"e5"/f"dynaplus__dynaplus__S0__seed{s}.npz")["eval_rho"], 4000, 5000)
            for s in seeds]
    ret_p = [float(np.mean(load_run(RAW_DIR/"stagee"/"e5"/f"dynaplus__dynaplus__S0__seed{s}.npz")["returns"][4000:5000])) for s in seeds]
    ret_st = [float(np.mean(load_run(RAW_DIR/"stagee"/"e5"/f"stdyna__stdyna__S0__seed{s}.npz")["returns"][4000:5000])) for s in seeds]
    w_rho = paired_table(np.asarray(rho_a), np.asarray(plus), alternative="greater", names=("stdyna", "dynaplus"))
    w_ret = paired_table(np.asarray(ret_st), np.asarray(ret_p), alternative="greater", names=("stdyna", "dynaplus"))
    adj = holm_adjust([float(w_rho["p"]), float(w_ret["p"])])
    w_rho["p_holm"] = f"{float(adj[0]):.6g}"
    w_ret["p_holm"] = f"{float(adj[1]):.6g}"
    h2_rho_ok = (float(np.mean(rho_a)) > float(np.mean(plus))) and float(adj[0]) < 0.05 and not w_rho["identical"]
    h2_ret_ok = (float(np.mean(ret_st)) > float(np.mean(ret_p))) and float(adj[1]) < 0.05 and not w_ret["identical"]
    h2 = "PASS" if h2_rho_ok and h2_ret_ok else "FAIL"
    write_csv(TABLES_DIR / "e5_h2.csv", [w_rho, w_ret], f"# H2 ST-Dyna vs Dyna-Q+ episodes 4000-5000; {h2}\n")
    print(f"H2 rho ST-Dyna vs Dyna-Q+ p={w_rho['p']} p_holm={w_rho['p_holm']} identical={w_rho['identical']}", flush=True)
    print(f"H2 return ST-Dyna vs Dyna-Q+ p={w_ret['p']} p_holm={w_ret['p_holm']} identical={w_ret['identical']}", flush=True)
    print(f"H2 {h2}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
