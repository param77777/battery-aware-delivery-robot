#!/usr/bin/env python
"""Stage D / E8 baseline half: exact evaluation, no RL.

    python -u experiments/e8_baselines_exact.py

Each baseline is a length-582 action array. Unreachable cells and the two
terminal ids get action 0. S6 is excluded. The table is baseline x scenario
with exact rho, P(delivered), P(dead) and P(timeout). A bar figure shows rho.
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.baselines.astar import replan_policy, static_policy
from rlbot.baselines.blind import battery_blind_policy
from rlbot.baselines.imitation import fit_imitation, imitation_policy
from rlbot.config import load_config
from rlbot.dp.evaluation import exact_outcome_probs
from rlbot.dp.value_iteration import J_gamma
from rlbot.metrics.reference import J_star, optimal_solution, scenario_model
from rlbot.paths import FIGURES_DIR, TABLES_DIR, ensure_dirs

SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S5")
HEADER = (
    "# exact evaluation; no learning; S6 excluded; "
    "rho = J_gamma(policy) / J*_gamma(scenario); "
    "unreachable and terminal states use action 0\n"
)


def _policies(cfg):
    gamma = float(cfg.dp.gamma)
    s0_model = scenario_model("S0", cfg)
    s0_solution = optimal_solution("S0", gamma, cfg)
    s0_grid = s0_model.grid
    full, acc_full, leaves_full, n_train = fit_imitation(
        s0_model, s0_solution.policy, max_depth=None, seed=0,
    )
    depth8, acc8, leaves8, _n = fit_imitation(
        s0_model, s0_solution.policy, max_depth=8, seed=0,
    )
    meta = {
        "imitation_unrestricted": {
            "training_accuracy": acc_full, "n_leaves": leaves_full, "n_train": n_train, "max_depth": "none",
        },
        "imitation_depth8": {
            "training_accuracy": acc8, "n_leaves": leaves8, "n_train": n_train, "max_depth": 8,
        },
    }
    built = {}
    for name in SCENARIOS:
        model = scenario_model(name, cfg)
        built[name] = {
            "astar_static": static_policy(model, s0_grid, cfg),
            "astar_replan": replan_policy(model, cfg),
            "imitation_unrestricted": imitation_policy(full, model),
            "imitation_depth8": imitation_policy(depth8, model),
            "battery_blind": battery_blind_policy(model),
        }
    return built, meta


def _score(model, policy, j_star: float, cfg) -> dict:
    gamma = float(cfg.dp.gamma)
    value = J_gamma(model, policy, gamma=gamma)
    probs = exact_outcome_probs(model, policy, T=int(cfg.env.max_steps))
    total = probs.p_delivered + probs.p_dead + probs.p_timeout
    return {
        "rho": value / j_star,
        "p_delivered": probs.p_delivered,
        "p_dead": probs.p_dead,
        "p_timeout": probs.p_timeout,
        "prob_sum": total,
    }


def _paragraph(rows: list[dict]) -> str:
    by_scenario: dict[str, list[dict]] = {}
    for row in rows:
        by_scenario.setdefault(row["scenario"], []).append(row)
    lines = ["Where each baseline wins or loses, from the exact rho table. S6 is excluded.\n"]
    for scenario, group in by_scenario.items():
        ordered = sorted(group, key=lambda row: float(row["rho"]), reverse=True)
        best = ordered[0]
        worst = ordered[-1]
        lines.append(
            f"{scenario}: highest rho is {best['baseline']} at {float(best['rho']):.4f}; "
            f"lowest is {worst['baseline']} at {float(worst['rho']):.4f}.\n"
        )
    replan_wins = []
    for scenario, group in by_scenario.items():
        best_name = max(group, key=lambda row: float(row["rho"]))["baseline"]
        if best_name == "astar_replan":
            rho = float(next(row["rho"] for row in group if row["baseline"] == "astar_replan"))
            replan_wins.append(f"{scenario} ({rho:.4f})")
    if replan_wins:
        lines.append(
            "A*-replan is the best exact rho in "
            + ", ".join(replan_wins)
            + ". It is a strong classical baseline that is given the true map and charger; "
            "the RL agents are not.\n"
        )
    else:
        lines.append(
            "A*-replan is not the highest rho in every scenario. "
            "It still sees the true map, which the RL agents do not.\n"
        )
    return "".join(lines)


def _figure(rows: list[dict], path: Path) -> None:
    baselines = []
    for row in rows:
        if row["baseline"] not in baselines:
            baselines.append(row["baseline"])
    x = np.arange(len(SCENARIOS))
    width = 0.15
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for i, name in enumerate(baselines):
        vals = [float(next(row["rho"] for row in rows if row["scenario"] == s and row["baseline"] == name)) for s in SCENARIOS]
        ax.bar(x + (i - len(baselines) / 2) * width + width / 2, vals, width, label=name)
    ax.set_xticks(x)
    ax.set_xticklabels(SCENARIOS)
    ax.set_ylabel("exact rho = J / J*")
    ax.set_title("Stage D baselines, exact rho (S6 excluded)")
    ax.axhline(1.0, color="black", lw=0.6, ls="--")
    ax.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> int:
    ensure_dirs()
    cfg = load_config()
    gamma = float(cfg.dp.gamma)
    built, meta = _policies(cfg)
    rows = []
    for scenario in SCENARIOS:
        model = scenario_model(scenario, cfg)
        j_star = J_star(scenario, gamma, cfg)
        for name, policy in built[scenario].items():
            scored = _score(model, policy, j_star, cfg)
            row = {"baseline": name, "scenario": scenario, **{key: f"{value:.8f}" for key, value in scored.items()}}
            if name in meta:
                row["training_accuracy"] = f"{meta[name]['training_accuracy']:.8f}"
                row["n_leaves"] = meta[name]["n_leaves"]
                row["n_train"] = meta[name]["n_train"]
                row["max_depth"] = meta[name]["max_depth"]
            else:
                row["training_accuracy"] = ""
                row["n_leaves"] = ""
                row["n_train"] = ""
                row["max_depth"] = ""
            rows.append(row)
    table = TABLES_DIR / "e8_baselines_exact.csv"
    with table.open("w", newline="", encoding="utf-8") as handle:
        handle.write(HEADER)
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    paragraph = _paragraph(rows)
    (TABLES_DIR / "e8_baselines_exact.txt").write_text(paragraph, encoding="utf-8", newline="\n")
    _figure(rows, FIGURES_DIR / "e8_baselines_rho.png")
    print(paragraph, end="")
    print(f"table -> {table}")
    print(f"figure -> {FIGURES_DIR / 'e8_baselines_rho.png'}")
    for name, info in meta.items():
        print(
            f"{name}: training accuracy {info['training_accuracy']:.6f}, "
            f"leaves {info['n_leaves']}, train states {info['n_train']}, max_depth {info['max_depth']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
