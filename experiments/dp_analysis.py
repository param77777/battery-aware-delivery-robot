#!/usr/bin/env python
"""Phase 3, Part 0 and Part B: exact metric references and scenario analyses.

    python experiments/dp_analysis.py        # or: python run.py dp

Prints and writes (all deterministic, so two runs give byte-identical CSVs):

* results/tables/dp_metric_reference.csv  Part 0: J_random, J*, J_blind and what
                                          "90%" meant under the old random-normalised
                                          definition vs rho = J / J*.
* results/tables/dp_optimal.csv           optimal-policy table S0-S6.
* results/tables/dp_severity.csv          frozen pi*_S0 in each post-change model,
                                          both versions, with severity labels.
* results/tables/dp_stale_locality.csv    stale-state fraction, occupancy-weighted,
                                          S2's newly opened cells separately, locality.
* results/tables/dp_s6_decision.csv       S6 decision rule with BFS evidence.
* results/tables/dp_verified_check.csv    every VERIFIED reference number vs the value
                                          reproduced here.
* results/figures/dp_stale_maps.png, dp_value_policy_<S>.png

Exits non-zero if J* <= 0 anywhere, a VERIFIED number is not reproduced, or the
configured S6 disagrees with the decision rule.
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.analysis.plots import plot_stale_maps, plot_value_policy  # noqa: E402
from rlbot.analysis.scenarios import (  # noqa: E402
    changed_cells,
    frozen_rows,
    metric_reference_row,
    optimal_row,
    s6_decision,
    stale_rows,
)
from rlbot.analysis.severity import cells_of_states, frozen_policy, stale_mask  # noqa: E402
from rlbot.config import load_config, scenario_names  # noqa: E402
from rlbot.metrics.reference import optimal_solution, scenario_model  # noqa: E402
from rlbot.paths import FIGURES_DIR, TABLES_DIR, ensure_dirs  # noqa: E402

POST = ("S1", "S2", "S3", "S4", "S5")

# VERIFIED reference numbers from the independent review (gamma 0.99), with the
# number of decimals they were stated to. "pct" values are percentages.
VERIFIED: list[tuple[str, float, int]] = [
    ("J_star S0", 55.28, 2), ("J_star S1", 41.60, 2), ("J_star S2", 68.25, 2),
    ("J_star S3", 24.78, 2), ("J_star S4", 49.91, 2), ("J_star S5", 34.48, 2),
    ("J_star S6 wall_4_2", 43.60, 2),
    ("J_blind S0", 29.773, 3), ("rho_blind S0", 0.539, 3),
    ("rho_frozen_best_case S1", -5.08, 2), ("rho_frozen_best_case S2", 0.82, 2),
    ("rho_frozen_best_case S3", -0.11, 2), ("rho_frozen_best_case S4", -0.41, 2),
    ("rho_frozen_best_case S5", 0.98, 2),
    ("stale_pct S1", 19.8, 1), ("stale_pct S2", 20.2, 1), ("stale_pct S3", 10.9, 1),
    ("stale_pct S4", 32.4, 1), ("stale_pct S5", 2.8, 1),
    ("occ_weighted_stale_pct S1", 14.7, 1), ("occ_weighted_stale_pct S2", 27.8, 1),
    ("occ_weighted_stale_pct S3", 11.9, 1), ("occ_weighted_stale_pct S4", 15.5, 1),
    ("occ_weighted_stale_pct S5", 3.6, 1),
    ("S6 wall_4_2 stale_pct", 14.6, 1),
    ("S6 wall_2_1 J_star", 49.22, 2), ("S6 wall_2_1 rho_frozen", -3.26, 2),
    ("S6 wall_2_1 stale_pct", 6.9, 1),
]


def fmt(value: object) -> str:
    """Canonical cell formatting (fixed precision, so md5 is stable)."""
    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)):
            return "nan"
        return f"{float(value):.8f}"
    if isinstance(value, (list, tuple)):
        return " ".join(f"({c[0]},{c[1]})" if isinstance(c, tuple) else str(c) for c in value)
    return str(value)


def write_csv(path: Path, rows: list[dict[str, object]]) -> str:
    buffer = io.StringIO()
    fields = list(rows[0].keys())
    writer = csv.DictWriter(buffer, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: fmt(v) for k, v in row.items()})
    path.write_text(buffer.getvalue(), encoding="utf-8", newline="")
    return buffer.getvalue()


def print_table(title: str, rows: list[dict[str, object]], cols: list[str], digits: int = 3) -> None:
    print(f"\n== {title} ==")
    def cell(v: object) -> str:
        if isinstance(v, (float, np.floating)):
            return "nan" if math.isnan(float(v)) else f"{float(v):.{digits}f}"
        return fmt(v)
    table = [[c for c in cols]] + [[cell(r[c]) for c in cols] for r in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(cols))]
    for k, row in enumerate(table):
        print("  " + "  ".join(v.rjust(w) for v, w in zip(row, widths)))
        if k == 0:
            print("  " + "  ".join("-" * w for w in widths))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    gamma = float(cfg.dp.gamma)
    dpi = int(cfg.figures.dpi)
    names = scenario_names(cfg)
    failures: list[str] = []
    print(f"Phase 3 Part 0/B  gamma={gamma}  config fingerprint={cfg.fingerprint()}")

    # ---------------- Part 0: metric references ------------------------
    ref_rows = [metric_reference_row(n, cfg, gamma) for n in names]
    for r in ref_rows:
        if not r["J_star_positive"]:
            failures.append(f"J* <= 0 in {r['scenario']}")
    write_csv(TABLES_DIR / "dp_metric_reference.csv", ref_rows)
    print_table(
        "Part 0: what '90%' meant (old random-normalised) vs rho >= 0.9 (new PRIMARY)",
        ref_rows,
        ["scenario", "tuning_only", "J_random", "J_star", "J_blind", "J_at_old_random_norm_0.9",
         "rho_of_old_0.9", "J_at_rho_0.9", "rho_blind"],
    )
    print("  assert J* > 0 in S0..S6:", all(r["J_star_positive"] for r in ref_rows))

    # ---------------- Part B: optimal table ------------------------------
    opt_rows = [optimal_row(n, cfg, gamma) for n in names]
    write_csv(TABLES_DIR / "dp_optimal.csv", opt_rows)
    print_table(
        "Optimal policy per scenario (exact; J_T and probabilities over T=200)",
        opt_rows,
        ["scenario", "J_star", "J_T", "p_delivered", "p_dead", "p_timeout", "expected_length",
         "p_charge", "J_blind", "rho_blind"],
        digits=4,
    )

    # ---------------- Part B: frozen severity and stale states ----------
    m0 = scenario_model("S0", cfg)
    r0 = optimal_solution("S0", gamma, cfg)
    sev_rows: list[dict[str, object]] = []
    stale_out: list[dict[str, object]] = []
    stale_panels: list[dict[str, object]] = []
    for name in POST:
        model = scenario_model(name, cfg)
        result = optimal_solution(name, gamma, cfg)
        frozen = frozen_rows(model, result, m0, r0, cfg, gamma)
        sev_rows.append({"scenario": name, **frozen,
                         "recovery_time_metric": "regret (n/a)" if frozen["label"] == "mild" else "recovery time"})
        changes = changed_cells(name, cfg)
        for row in stale_rows(model, result, m0, r0, cfg, changes):
            stale_out.append({"scenario": name, "changed_cells": changes or "global", **row})
        policy = frozen_policy(r0.policy, m0.reachable, result.policy, "defaults")
        ids, stale = stale_mask(model, policy, result.near_ties)
        cells = cells_of_states(model, ids)
        per_cell = np.full(model.grid.n_cells, np.nan)
        for c in np.unique(cells):
            per_cell[c] = float(stale[cells == c].mean())
        stale_panels.append({"title": f"{name}: {cfg.scenarios.list[name].description}",
                             "grid": model.grid, "per_cell": per_cell, "changes": changes})
    write_csv(TABLES_DIR / "dp_severity.csv", sev_rows)
    print_table(
        "Frozen pi*_S0 evaluated exactly after the change (label from best case)",
        sev_rows,
        ["scenario", "J_star", "rho_frozen_defaults", "rho_frozen_best_case", "label",
         "p_delivered_frozen_best_case", "p_dead_frozen_best_case", "p_timeout_frozen_best_case",
         "n_policy_diff_between_versions", "recovery_time_metric"],
    )
    write_csv(TABLES_DIR / "dp_stale_locality.csv", stale_out)
    print_table(
        "Stale states of the frozen policy (fractions; occupancy = visits within T under post-change pi*)",
        stale_out,
        ["scenario", "version", "subset", "n_reachable", "n_stale", "stale_fraction",
         "occupancy_weighted_stale", "stale_within_radius", "mean_stale_distance"],
    )

    # ---------------- Part B: S6 decision -------------------------------
    decision = s6_decision(cfg, gamma)
    s6_rows = []
    for c in decision["candidates"]:
        s6_rows.append({**c, "chosen": c["wall"] == decision["chosen"]})
    write_csv(TABLES_DIR / "dp_s6_decision.csv", s6_rows)
    print_table(
        "S6 decision rule: prefer wall (2,1) if its BFS P->D route is 11 moves and differs from S1's",
        s6_rows,
        ["wall", "connected", "p_to_d_length", "differs_from_s1", "shared_cells_with_s1", "J_star",
         "rho_frozen_best_case", "stale_fraction", "occupancy_weighted_stale", "chosen"],
    )
    print(f"  S1 route ({len(decision['s1_route']) - 1} moves): {fmt(decision['s1_route'])}")
    for c in decision["candidates"]:
        print(f"  wall {c['wall']} route ({c['p_to_d_length']} moves): {fmt(c['route'])}")
    print(f"  rule satisfied by preferred: {decision['rule_satisfied_by_preferred']}; chosen {decision['chosen']}; "
          f"configured {decision['configured']}; config matches decision: {decision['config_matches_decision']}")
    if not decision["config_matches_decision"]:
        failures.append("configured S6 disagrees with the decision rule")

    # ---------------- VERIFIED numbers ----------------------------------
    by_name = {r["scenario"]: r for r in ref_rows}
    sev = {r["scenario"]: r for r in sev_rows}
    stale_all = {(r["scenario"], r["version"]): r for r in stale_out if r["subset"] == "all"}
    cand = {c["wall"]: c for c in decision["candidates"]}
    reproduced: dict[str, float] = {}
    for n in ("S0", "S1", "S2", "S3", "S4", "S5"):
        reproduced[f"J_star {n}"] = float(by_name[n]["J_star"])
    reproduced["J_star S6 wall_4_2"] = float(cand[(4, 2)]["J_star"])
    reproduced["J_blind S0"] = float(by_name["S0"]["J_blind"])
    reproduced["rho_blind S0"] = float(by_name["S0"]["rho_blind"])
    for n in POST:
        reproduced[f"rho_frozen_best_case {n}"] = float(sev[n]["rho_frozen_best_case"])
        reproduced[f"stale_pct {n}"] = 100.0 * float(stale_all[(n, "defaults")]["stale_fraction"])
        reproduced[f"occ_weighted_stale_pct {n}"] = 100.0 * float(stale_all[(n, "defaults")]["occupancy_weighted_stale"])
    reproduced["S6 wall_4_2 stale_pct"] = 100.0 * float(cand[(4, 2)]["stale_fraction"])
    reproduced["S6 wall_2_1 J_star"] = float(cand[(2, 1)]["J_star"])
    reproduced["S6 wall_2_1 rho_frozen"] = float(cand[(2, 1)]["rho_frozen_best_case"])
    reproduced["S6 wall_2_1 stale_pct"] = 100.0 * float(cand[(2, 1)]["stale_fraction"])
    check_rows = []
    for label, ref, decimals in VERIFIED:
        value = reproduced[label]
        half = 0.5 * 10.0 ** (-decimals)
        ok = abs(value - ref) <= half + 1e-12
        check_rows.append({"quantity": label, "verified": ref, "decimals": decimals, "reproduced": value,
                           "abs_diff": abs(value - ref), "within_stated_precision": ok})
        if not ok:
            failures.append(f"VERIFIED {label}: {ref} vs reproduced {value:.6f}")
    write_csv(TABLES_DIR / "dp_verified_check.csv", check_rows)
    print_table("VERIFIED reference numbers (agreement at the precision they were stated to)",
                check_rows, ["quantity", "verified", "decimals", "reproduced", "abs_diff",
                             "within_stated_precision"], digits=6)
    n_ok = sum(1 for r in check_rows if r["within_stated_precision"])
    print(f"  verified numbers reproduced: {n_ok} / {len(check_rows)}")

    # ---------------- figures --------------------------------------------
    if not args.no_figures:
        s6_model = scenario_model("S6", cfg)
        s6_res = optimal_solution("S6", gamma, cfg)
        pol = frozen_policy(r0.policy, m0.reachable, s6_res.policy, "defaults")
        ids, stale = stale_mask(s6_model, pol, s6_res.near_ties)
        cells = cells_of_states(s6_model, ids)
        per_cell = np.full(s6_model.grid.n_cells, np.nan)
        for c in np.unique(cells):
            per_cell[c] = float(stale[cells == c].mean())
        stale_panels.append({"title": "S6 [TUNING ONLY]: wall (2,1)", "grid": s6_model.grid,
                             "per_cell": per_cell, "changes": changed_cells("S6", cfg)})
        out = plot_stale_maps(stale_panels, FIGURES_DIR / "dp_stale_maps.png", dpi)
        print(f"\nfigure -> {out.relative_to(ROOT)}")
        slices = [tuple(int(v) for v in s) for s in cfg.analysis.value_slices]
        for name in names:
            tag = " [TUNING ONLY]" if cfg.scenarios.list[name].get("tuning_only", False) else ""
            out = plot_value_policy(
                scenario_model(name, cfg), optimal_solution(name, gamma, cfg), slices,
                f"{name}{tag}: V* and greedy action (gamma {gamma})",
                FIGURES_DIR / f"dp_value_policy_{name}.png", dpi, changes=changed_cells(name, cfg) if name != "S0" else (),
            )
            print(f"figure -> {out.relative_to(ROOT)}")

    print(f"\nfailures: {len(failures)}")
    for f in failures:
        print(f"  FAIL {f}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
