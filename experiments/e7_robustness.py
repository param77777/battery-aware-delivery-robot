"""E7 robustness: H4 domain randomisation and H5 curriculum.

    python -u experiments/e7_robustness.py --workers 15 --allow-modified

Amendment 3 fixes the rules. Nominal, domain-randomised, and curriculum arms
are trained here. The decision uses the final greedy policy, scored exactly.
"""

from __future__ import annotations

import argparse
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.e_tables import load_run, write_csv  # noqa: E402
from rlbot.agents.stagef import job_path, train_job  # noqa: E402
from rlbot.agents.sweep import MORE_WORK_EXIT_CODE, add_sweep_args, resolve_workers, run_jobs  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.dp.value_iteration import J_gamma, value_iteration  # noqa: E402
from rlbot.model.exact import build_model  # noqa: E402
from rlbot.paths import FIGURES_DIR, TABLES_DIR, ensure_dirs  # noqa: E402
from rlbot.physics.dynamics import nominal_params  # noqa: E402
from rlbot.stats import bootstrap_paired_diff_ci, holm_adjust, paired_wilcoxon  # noqa: E402
from rlbot.stats.plots import plot_bars_with_ci  # noqa: E402

BASE = {"alpha": 0.1, "epsilon": 0.1, "epsilon_schedule": "fixed", "n_planning": 20, "initial_q": 0.0}
ALGOS = [
    ("dyna", {**BASE}),
    ("dynaplus", {**BASE, "kappa": 0.0001}),
    ("stdyna", {**BASE, "theta": 0.8, "kappa": 0.01, "local_radius": 0, "boost_decay_episodes": 100}),
]
MODES = ("nominal", "dr", "curriculum")


def _jobs(seeds: list[int]) -> list[dict]:
    jobs = []
    for algo, ov in ALGOS:
        for mode in MODES:
            for seed in seeds:
                jobs.append({
                    "algo": algo,
                    "mode": mode,
                    "seed": int(seed),
                    "episodes": 10000,
                    "eval_every": 100,
                    "overrides": ov,
                    "subdir": "stagef/e7",
                })
    return jobs


def _grid_worlds(cfg):
    gamma = float(cfg.dp.gamma)
    worlds = []
    for mu in cfg.randomisation.eval_grid_mu:
        for energy in cfg.randomisation.eval_grid_energy_factor:
            params = replace(
                nominal_params(cfg),
                name=f"grid_mu{float(mu):.1f}_e{float(energy):.1f}",
                mu=float(mu),
                energy_factor=float(energy),
                randomized=True,
            )
            model = build_model(params, cfg)
            solution = value_iteration(
                model,
                gamma=gamma,
                tol=float(cfg.dp.tol),
                max_sweeps=int(cfg.dp.max_sweeps),
                tie_tol=float(cfg.dp.tie_tol),
            )
            j_star = float(np.asarray(model.start, dtype=np.float64) @ solution.V)
            if j_star <= 0.0:
                raise RuntimeError(f"J* <= 0 at mu={mu}, energy={energy}: {j_star}")
            worlds.append((float(mu), float(energy), model, j_star))
    return worlds


def _rho(model, policy, j_star: float, gamma: float) -> float:
    return float(J_gamma(model, policy, gamma=gamma) / j_star)


def _verdict(rows: list[dict]) -> str:
    n_pass = sum(1 for row in rows if str(row["pass"]).lower() == "true")
    if n_pass == len(rows) and rows:
        return "PASS"
    if n_pass:
        return "PARTIAL"
    return "FAIL"


def _aggregate(cfg, seeds: list[int]) -> None:
    gamma = float(cfg.dp.gamma)
    print(f"building {len(list(cfg.randomisation.eval_grid_mu)) * len(list(cfg.randomisation.eval_grid_energy_factor))} grid worlds", flush=True)
    worlds = _grid_worlds(cfg)
    nominal_world = next(item for item in worlds if abs(item[0] - 0.6) < 1e-9 and abs(item[1] - 1.0) < 1e-9)
    grid_rows = []
    by = {}
    for algo, _ov in ALGOS:
        for mode in ("nominal", "dr"):
            for seed in seeds:
                policy = np.asarray(load_run(job_path({"algo": algo, "mode": mode, "seed": seed}))["policy_final"], dtype=np.int64)
                rhos = []
                for mu, energy, model, j_star in worlds:
                    rho = _rho(model, policy, j_star, gamma)
                    rhos.append(rho)
                    grid_rows.append({
                        "algo": algo, "mode": mode, "seed": seed,
                        "mu": f"{mu:.1f}", "energy_factor": f"{energy:.1f}",
                        "rho": f"{rho:.6f}",
                    })
                by[(algo, mode, seed)] = {
                    "mean": float(np.mean(rhos)),
                    "worst": float(np.min(rhos)),
                    "nominal_point": _rho(nominal_world[2], policy, nominal_world[3], gamma),
                }
        for seed in seeds:
            policy = np.asarray(load_run(job_path({"algo": algo, "mode": "curriculum", "seed": seed}))["policy_final"], dtype=np.int64)
            by[(algo, "curriculum", seed)] = {"s0": _rho(nominal_world[2], policy, nominal_world[3], gamma)}
            nominal_policy = np.asarray(load_run(job_path({"algo": algo, "mode": "nominal", "seed": seed}))["policy_final"], dtype=np.int64)
            by[(algo, "nominal_s0", seed)] = {"s0": _rho(nominal_world[2], nominal_policy, nominal_world[3], gamma)}

    h4 = []
    h5 = []
    p4 = []
    p5 = []
    labels, means, los, his = [], [], [], []
    rng = np.random.default_rng(0)
    for algo, _ov in ALGOS:
        dr = np.asarray([by[(algo, "dr", seed)]["mean"] for seed in seeds], dtype=float)
        nom = np.asarray([by[(algo, "nominal", seed)]["mean"] for seed in seeds], dtype=float)
        test = paired_wilcoxon(dr, nom)
        diff = bootstrap_paired_diff_ci(dr, nom, resamples=10000, rng=rng)
        worst_dr = float(np.mean([by[(algo, "dr", seed)]["worst"] for seed in seeds]))
        worst_nom = float(np.mean([by[(algo, "nominal", seed)]["worst"] for seed in seeds]))
        point_dr = float(np.mean([by[(algo, "dr", seed)]["nominal_point"] for seed in seeds]))
        point_nom = float(np.mean([by[(algo, "nominal", seed)]["nominal_point"] for seed in seeds]))
        h4.append({
            "algo": algo,
            "mean_dr": f"{float(dr.mean()):.6f}",
            "mean_nominal": f"{float(nom.mean()):.6f}",
            "mean_diff": f"{diff.mean:.6f}",
            "diff_lo": f"{diff.lo:.6f}",
            "diff_hi": f"{diff.hi:.6f}",
            "p": f"{test.pvalue:.6g}",
            "identical": test.identical,
            "higher": bool(dr.mean() > nom.mean()),
            "worst_dr": f"{worst_dr:.6f}",
            "worst_nominal": f"{worst_nom:.6f}",
            "nominal_point_dr": f"{point_dr:.6f}",
            "nominal_point_nominal": f"{point_nom:.6f}",
            "n": len(seeds),
        })
        p4.append(test.pvalue)
        cur = np.asarray([by[(algo, "curriculum", seed)]["s0"] for seed in seeds], dtype=float)
        base = np.asarray([by[(algo, "nominal_s0", seed)]["s0"] for seed in seeds], dtype=float)
        test5 = paired_wilcoxon(cur, base)
        diff5 = bootstrap_paired_diff_ci(cur, base, resamples=10000, rng=rng)
        h5.append({
            "algo": algo,
            "mean_curriculum": f"{float(cur.mean()):.6f}",
            "mean_nominal": f"{float(base.mean()):.6f}",
            "mean_diff": f"{diff5.mean:.6f}",
            "diff_lo": f"{diff5.lo:.6f}",
            "diff_hi": f"{diff5.hi:.6f}",
            "p": f"{test5.pvalue:.6g}",
            "identical": test5.identical,
            "higher": bool(cur.mean() > base.mean()),
            "n": len(seeds),
        })
        p5.append(test5.pvalue)
        for mode, values in (("nominal", nom), ("dr", dr)):
            labels.append(f"{algo}/{mode}")
            means.append(float(values.mean()))
            los.append(float(values.mean()))
            his.append(float(values.mean()))
    adj4 = holm_adjust(np.asarray(p4, dtype=float))
    adj5 = holm_adjust(np.asarray(p5, dtype=float))
    for row, adj in zip(h4, adj4):
        passed = bool(row["higher"]) and (not bool(row["identical"])) and float(adj) < 0.05
        row["p_holm"] = f"{float(adj):.6g}"
        row["pass"] = passed
    for row, adj in zip(h5, adj5):
        passed = bool(row["higher"]) and (not bool(row["identical"])) and float(adj) < 0.05
        row["p_holm"] = f"{float(adj):.6g}"
        row["pass"] = passed
    v4 = _verdict(h4)
    v5 = _verdict(h5)
    write_csv(TABLES_DIR / "e7_grid.csv", grid_rows, "# E7 exact rho on the mu x energy grid; map is S0\n")
    write_csv(TABLES_DIR / "e7_h4.csv", h4, f"# H4 {v4}; mean grid rho, DR minus nominal; Holm over 3 algorithms\n")
    write_csv(TABLES_DIR / "e7_h5.csv", h5, f"# H5 {v5}; final nominal-S0 rho, curriculum minus nominal; Holm over 3 algorithms\n")
    plot_bars_with_ci(labels, means, los, his, FIGURES_DIR / "e7_grid_mean.png", ylabel="mean exact rho on the 15-point grid")
    print(f"H4 {v4}", flush=True)
    for row in h4:
        print(f"  {row['algo']}: DR {row['mean_dr']} vs nominal {row['mean_nominal']} p_holm={row['p_holm']} PASS={row['pass']}", flush=True)
    print(f"H5 {v5}", flush=True)
    for row in h5:
        print(f"  {row['algo']}: curriculum {row['mean_curriculum']} vs nominal {row['mean_nominal']} p_holm={row['p_holm']} PASS={row['pass']}", flush=True)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sweep_args(parser)
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    seeds = [int(s) for s in cfg.seeds.eval]
    workers = resolve_workers(args.workers)
    print(f"cpu_count {os.cpu_count()}; workers {workers}; seeds {seeds[0]}-{seeds[-1]}", flush=True)
    jobs = _jobs(seeds)
    _, remains = run_jobs(
        train_job, jobs, workers=workers, chunk=args.chunk, is_done=lambda spec: job_path(spec).exists(),
        label="e7", allow_modified=args.allow_modified,
    )
    if remains or args.runs_only:
        return MORE_WORK_EXIT_CODE if remains else 0
    _aggregate(cfg, seeds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
