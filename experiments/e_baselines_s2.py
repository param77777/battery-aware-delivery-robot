#!/usr/bin/env python
"""Part 1.4: S2 sensitivity — S0-invalid cells get a sensible action instead of 0.

For (3,0): right if carrying, else left. Documents the action-0 convention.

    python -u experiments/e_baselines_s2.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.baselines.astar import static_policy  # noqa: E402
from rlbot.baselines.imitation import fit_imitation, imitation_policy  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.dp.value_iteration import J_gamma  # noqa: E402
from rlbot.env.robot_env import decode  # noqa: E402
from rlbot.metrics.reference import J_star, optimal_solution, scenario_model  # noqa: E402
from rlbot.paths import TABLES_DIR, ensure_dirs  # noqa: E402

LEFT, RIGHT = 2, 3
CELL_30 = (3, 0)


def _sensible(policy: np.ndarray, model) -> np.ndarray:
    """Replace action 0 on S2's newly opened cell (3,0): right if carrying else left."""
    out = np.array(policy, dtype=np.int64, copy=True)
    n_levels = int(model.n_states) // (int(model.grid.n_cells) * 2)
    n_states = int(model.n_states)
    for state in range(n_states):
        cell, _battery, carrying = decode(state, n_levels=n_levels, n_carry=2)
        xy = model.grid.cell_xy(cell)
        if xy != CELL_30:
            continue
        if int(out[state]) != 0:
            continue
        out[state] = RIGHT if int(carrying) else LEFT
    return out


def main(argv=None) -> int:
    ensure_dirs()
    cfg = load_config()
    gamma = float(cfg.dp.gamma)
    s0 = scenario_model("S0", cfg)
    s2 = scenario_model("S2", cfg)
    j_star = J_star("S2", gamma, cfg)
    s0_sol = optimal_solution("S0", gamma, cfg)
    tree_full, acc_full, leaves_full, n_train = fit_imitation(s0, s0_sol.policy, max_depth=None, seed=0)
    tree8, acc8, leaves8, _n = fit_imitation(s0, s0_sol.policy, max_depth=8, seed=0)
    policies = {
        "A*-static": static_policy(s2, s0.grid, cfg),
        "imitation unrestricted": imitation_policy(tree_full, s2),
        "imitation depth 8": imitation_policy(tree8, s2),
    }
    rows = []
    print(
        "Action-0 convention: unreachable and terminal ids, and cells that are walls "
        "on the map being scored, get action 0. A*-static plans on the S0 map, so "
        "(3,0) is a wall to the planner and stays action 0. The imitation tree is "
        "fit on S0-reachable states only, so (3,0) is not in its training set; the "
        "scorer still fills free S2 cells from features, except walls stay 0. "
        "Sensitivity: on S2, if (3,0) still has action 0, use right if carrying else left.",
        flush=True,
    )
    print("baseline rho_action0 rho_sensible", flush=True)
    for name, policy in policies.items():
        rho0 = J_gamma(s2, policy, gamma=gamma) / j_star
        rho_s = J_gamma(s2, _sensible(policy, s2), gamma=gamma) / j_star
        rows.append({
            "baseline": name,
            "scenario": "S2",
            "rho_action0": f"{float(rho0):.8f}",
            "rho_sensible_30": f"{float(rho_s):.8f}",
            "convention": "action 0 on S0-invalid / wall cells",
            "sensible_rule": "(3,0): right if carrying else left",
        })
        print(f"{name:24s} {float(rho0):.8f} {float(rho_s):.8f}", flush=True)
    path = TABLES_DIR / "e_baselines_s2_sensitivity.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        handle.write(
            "# S2 sensitivity; action-0 convention vs sensible action on (3,0); "
            f"imitation unrestricted acc={acc_full:.6f} leaves={leaves_full} n={n_train}; "
            f"depth8 acc={acc8:.6f} leaves={leaves8}\n"
        )
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"table -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
