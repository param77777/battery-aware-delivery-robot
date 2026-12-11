"""E8 CO1: learned final policies versus exact non-RL baselines.

    python -u experiments/e8_co1.py

S0 policies come from E5. S1-S5 policies come from E4. Baselines are exact and
do not depend on the seed. A*-replan sees the true map; there is no rule that
RL must beat it.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.e8_baselines_exact import SCENARIOS, _policies, _score  # noqa: E402
from experiments.e_tables import load_run, write_csv  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.metrics.reference import J_star, scenario_model  # noqa: E402
from rlbot.paths import FIGURES_DIR, RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402
from rlbot.stats import bootstrap_mean_ci  # noqa: E402
from rlbot.stats.plots import plot_bars_with_ci  # noqa: E402

RL = {
    "S0": (
        ("qlearn", "qlearn", "stagee/e5"),
        ("dyna", "dyna", "stagee/e5"),
        ("dynaplus", "dynaplus", "stagee/e5"),
        ("stdyna", "stdyna", "stagee/e5"),
    ),
}
RL_CHANGE = (
    ("qlearn", "qlearn", "stagee/e4"),
    ("dyna", "dyna", "stagee/e4"),
    ("dynaplus", "dynaplus_k0.0001", "stagee/e4"),
    ("stdyna", "stdyna", "stagee/e4"),
)


def _rl_sources(scenario: str):
    if scenario == "S0":
        return RL["S0"]
    return RL_CHANGE


def _relation(lo: float, hi: float, baseline: float) -> str:
    if lo > baseline:
        return "higher"
    if hi < baseline:
        return "lower"
    return "overlaps"


def main(argv=None) -> int:
    del argv
    ensure_dirs()
    cfg = load_config()
    seeds = [int(s) for s in cfg.seeds.eval]
    built, _meta = _policies(cfg)
    rows = []
    summary = []
    labels, means, los, his = [], [], [], []
    rng = np.random.default_rng(0)
    for scenario in SCENARIOS:
        model = scenario_model(scenario, cfg)
        j_star = J_star(scenario, float(cfg.dp.gamma), cfg)
        base_rho = {}
        for name, policy in built[scenario].items():
            scored = _score(model, policy, j_star, cfg)
            base_rho[name] = float(scored["rho"])
            rows.append({
                "method": name, "kind": "baseline", "scenario": scenario, "seed": "all",
                "rho": f"{base_rho[name]:.8f}",
            })
        replan = base_rho["astar_replan"]
        for algo, tag, subdir in _rl_sources(scenario):
            values = []
            for seed in seeds:
                path = RAW_DIR / subdir / f"{algo}__{tag}__{scenario}__seed{seed}.npz"
                policy = np.asarray(load_run(path)["policy_final"], dtype=np.int64)
                rho = float(_score(model, policy, j_star, cfg)["rho"])
                values.append(rho)
                rows.append({
                    "method": algo, "kind": "rl", "scenario": scenario, "seed": seed,
                    "rho": f"{rho:.8f}",
                })
            arr = np.asarray(values, dtype=float)
            ci = bootstrap_mean_ci(arr, resamples=10000, rng=rng)
            summary.append({
                "method": algo,
                "scenario": scenario,
                "n": len(seeds),
                "mean_rho": f"{ci.mean:.6f}",
                "lo": f"{ci.lo:.6f}",
                "hi": f"{ci.hi:.6f}",
                "astar_replan": f"{replan:.6f}",
                "vs_astar_replan": _relation(ci.lo, ci.hi, replan),
                "best_baseline": max(base_rho, key=base_rho.get),
                "best_baseline_rho": f"{max(base_rho.values()):.6f}",
            })
            if algo in ("dyna", "stdyna"):
                labels.append(f"{algo}/{scenario}")
                means.append(ci.mean)
                los.append(ci.lo)
                his.append(ci.hi)
        labels.append(f"replan/{scenario}")
        means.append(replan)
        los.append(replan)
        his.append(replan)
    write_csv(TABLES_DIR / "e8_co1.csv", rows, "# E8 exact rho; RL final greedy policies vs non-RL baselines; S6 excluded\n")
    write_csv(TABLES_DIR / "e8_co1_summary.csv", summary, "# mean RL rho vs A*-replan; higher/lower means the 95% CI is entirely on that side\n")
    plot_bars_with_ci(labels, means, los, his, FIGURES_DIR / "e8_co1_rho.png", ylabel="exact rho")
    print("E8 CO1 vs A*-replan:", flush=True)
    for row in summary:
        if row["method"] in ("dyna", "stdyna"):
            print(
                f"  {row['method']} {row['scenario']}: {row['mean_rho']} "
                f"[{row['lo']},{row['hi']}] vs replan {row['astar_replan']} ({row['vs_astar_replan']})",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
