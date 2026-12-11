"""Exact per-scenario analyses for Phase 3 (Part 0 and Part B).

Every function returns plain dicts of floats/ints/strings so the experiment
script can format them deterministically and the tests can pin them.

* :func:`metric_reference_row` -- J_random, J*, J_blind and the J that "90%"
  meant under the old random-normalised definition vs the new rho definition.
* :func:`optimal_row`          -- the optimal-policy table.
* :func:`frozen_rows`          -- frozen pi*_S0 severity, both versions.
* :func:`stale_rows`           -- stale-state fraction and locality.
* :func:`s6_decision`          -- the S6 decision rule with its BFS evidence.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from rlbot.analysis.severity import (
    cells_of_states,
    frozen_policy,
    newly_opened_cells,
    occupancy_T,
    severity_label,
    stale_mask,
)
from rlbot.baselines.blind import battery_blind_policy
from rlbot.config import Config, get_scenario
from rlbot.dp.evaluation import exact_outcome_probs
from rlbot.dp.value_iteration import J_gamma, value_iteration
from rlbot.env.grid import build_state_grid, manhattan
from rlbot.metrics.reference import optimal_solution, references, scenario_model
from rlbot.model.exact import build_model
from rlbot.physics.dynamics import nominal_params, with_wall_changes

__all__ = [
    "changed_cells",
    "metric_reference_row",
    "optimal_row",
    "frozen_rows",
    "stale_rows",
    "s6_candidate_model",
    "s6_decision",
]


def changed_cells(scenario: str, cfg: Config) -> list[tuple[int, int]]:
    """Cells whose meaning changes in ``scenario`` (walls added/removed, old+new charger)."""
    spec = get_scenario(cfg, scenario)
    cells: list[tuple[int, int]] = list(spec.add_walls) + list(spec.remove_walls)
    if spec.charger_cell is not None:
        cells += [build_state_grid(cfg).charger, spec.charger_cell]
    return sorted(set(cells))


def metric_reference_row(scenario: str, cfg: Config, gamma: float) -> dict[str, object]:
    refs = references(scenario, gamma, cfg)
    target = float(cfg.metrics.rho_threshold)
    j_old = refs.J_at_random_normalised(target)
    return {
        "scenario": scenario,
        "tuning_only": bool(get_scenario(cfg, scenario).tuning_only),
        "J_random": refs.J_random,
        "J_star": refs.J_star,
        "J_blind": refs.J_blind,
        "J_at_old_random_norm_0.9": j_old,
        "rho_of_old_0.9": refs.rho(j_old),
        "J_at_rho_0.9": refs.J_at_rho(target),
        "rho_blind": refs.rho_blind,
        "J_star_positive": refs.J_star > 0.0,
    }


def optimal_row(scenario: str, cfg: Config, gamma: float) -> dict[str, object]:
    model = scenario_model(scenario, cfg)
    result = optimal_solution(scenario, gamma, cfg)
    probs = exact_outcome_probs(model, result.policy, T=int(cfg.env.max_steps))
    refs = references(scenario, gamma, cfg)
    return {
        "scenario": scenario,
        "tuning_only": bool(get_scenario(cfg, scenario).tuning_only),
        "J_star": refs.J_star,
        "J_T": probs.expected_return,
        "p_delivered": probs.p_delivered,
        "p_dead": probs.p_dead,
        "p_timeout": probs.p_timeout,
        "expected_length": probs.expected_length,
        "p_charge": probs.charged_probability,
        "J_blind": refs.J_blind,
        "rho_blind": refs.rho_blind,
        "n_reachable": int(model.reachable[: model.n_states].sum()),
    }


def _frozen(source_model, source_result, target_result, fill: str) -> np.ndarray:
    return frozen_policy(source_result.policy, source_model.reachable, target_result.policy, fill)


def frozen_rows(target_model, target_result, source_model, source_result, cfg: Config, gamma: float) -> dict[str, object]:
    """Exact rho of pi*_S0 in the post-change model, both fill versions."""
    J_star = float(np.asarray(target_model.start) @ target_result.V)
    out: dict[str, object] = {"J_star": J_star}
    for fill in ("defaults", "best_case"):
        policy = _frozen(source_model, source_result, target_result, fill)
        J = J_gamma(target_model, policy, gamma=gamma)
        probs = exact_outcome_probs(target_model, policy, T=int(cfg.env.max_steps))
        out[f"J_frozen_{fill}"] = J
        out[f"rho_frozen_{fill}"] = J / J_star
        out[f"p_delivered_frozen_{fill}"] = probs.p_delivered
        out[f"p_dead_frozen_{fill}"] = probs.p_dead
        out[f"p_timeout_frozen_{fill}"] = probs.p_timeout
    out["label"] = severity_label(float(out["rho_frozen_best_case"]), cfg)
    out["n_policy_diff_between_versions"] = int(
        np.count_nonzero(
            _frozen(source_model, source_result, target_result, "defaults")[: target_model.n_states]
            != _frozen(source_model, source_result, target_result, "best_case")[: target_model.n_states]
        )
    )
    return out


def stale_rows(
    target_model,
    target_result,
    source_model,
    source_result,
    cfg: Config,
    changes: list[tuple[int, int]],
) -> list[dict[str, object]]:
    """Stale fraction (plain and occupancy-weighted) per version and subset.

    Subsets: ``all`` reachable states; if the change opens cells, also
    ``newly_opened`` (states in those cells) and ``excluding_newly_opened``.
    Locality: share of stale states within ``st_dyna.local_radius`` (Manhattan,
    in (x, y)) of a changed cell, and the mean distance; n/a for global changes.
    """
    radius = int(cfg.st_dyna.local_radius)
    T = int(cfg.env.max_steps)
    occupancy = occupancy_T(target_model, target_result.policy, T)
    opened = newly_opened_cells(source_model, target_model)
    grid = target_model.grid
    rows: list[dict[str, object]] = []
    for fill in ("defaults", "best_case"):
        policy = _frozen(source_model, source_result, target_result, fill)
        ids, stale = stale_mask(target_model, policy, target_result.near_ties)
        cells = cells_of_states(target_model, ids)
        xy = [grid.cell_xy(int(c)) for c in cells]
        in_opened = np.array([c in opened for c in xy], dtype=bool)
        if changes:
            dist = np.array([min(manhattan(c, ch) for ch in changes) for c in xy], dtype=float)
        else:
            dist = np.full(len(xy), np.nan)
        subsets = [("all", np.ones(len(ids), dtype=bool))]
        if opened:
            subsets += [("newly_opened", in_opened), ("excluding_newly_opened", ~in_opened)]
        for subset, mask in subsets:
            n = int(mask.sum())
            s_mask = mask & stale
            w = occupancy[ids]
            w_total = float(w[mask].sum())
            row: dict[str, object] = {
                "version": fill,
                "subset": subset,
                "n_reachable": n,
                "n_stale": int(s_mask.sum()),
                "stale_fraction": (float(s_mask.sum()) / n) if n else float("nan"),
                "occupancy_weighted_stale": (float(w[s_mask].sum()) / w_total) if w_total > 0 else float("nan"),
                "occupancy_of_subset": w_total,
            }
            if changes and s_mask.any():
                row["stale_within_radius"] = float(np.mean(dist[s_mask] <= radius))
                row["mean_stale_distance"] = float(np.mean(dist[s_mask]))
            else:
                row["stale_within_radius"] = float("nan")
                row["mean_stale_distance"] = float("nan")
            rows.append(row)
    return rows


def s6_candidate_model(cell: tuple[int, int], cfg: Config):
    params = with_wall_changes(nominal_params(cfg), add_walls=[tuple(cell)])
    params = replace(params, name=f"S6@{cell[0]},{cell[1]}", tuning_only=True)
    return build_model(params, cfg)


def s6_decision(cfg: Config, gamma: float) -> dict[str, object]:
    """Apply the S6 decision rule and return the evidence per candidate."""
    base = build_state_grid(cfg)
    s1_grid = base.apply_scenario(get_scenario(cfg, "S1"))
    s1_path = s1_grid.shortest_path(s1_grid.pickup, s1_grid.dropoff)
    required = int(cfg.analysis.s6_required_length)
    preferred = tuple(int(v) for v in cfg.analysis.s6_preferred)
    source_model = scenario_model("S0", cfg)
    source_result = optimal_solution("S0", gamma, cfg)
    candidates: list[dict[str, object]] = []
    for raw in cfg.analysis.s6_candidates:
        cell = (int(raw[0]), int(raw[1]))
        grid = base.with_changes(add_walls=[cell])
        path = grid.shortest_path(grid.pickup, grid.dropoff)
        model = s6_candidate_model(cell, cfg)
        result = value_iteration(model, gamma=gamma, tol=float(cfg.dp.tol), tie_tol=float(cfg.dp.tie_tol))
        frozen = frozen_rows(model, result, source_model, source_result, cfg, gamma)
        stale = stale_rows(model, result, source_model, source_result, cfg, [cell])
        stale_all = next(r for r in stale if r["version"] == "defaults" and r["subset"] == "all")
        candidates.append(
            {
                "wall": cell,
                "connected": grid.is_connected(),
                "p_to_d_length": len(path) - 1,
                "route": path,
                "differs_from_s1": path != s1_path,
                "shared_cells_with_s1": sum(1 for c in path if c in set(s1_path)),
                "J_star": frozen["J_star"],
                "rho_frozen_defaults": frozen["rho_frozen_defaults"],
                "rho_frozen_best_case": frozen["rho_frozen_best_case"],
                "stale_fraction": stale_all["stale_fraction"],
                "occupancy_weighted_stale": stale_all["occupancy_weighted_stale"],
            }
        )
    pref = next(c for c in candidates if c["wall"] == preferred)
    rule_ok = bool(pref["p_to_d_length"] == required and pref["differs_from_s1"] and pref["connected"])
    fallback = next(c for c in candidates if c["wall"] != preferred)
    chosen = preferred if rule_ok else fallback["wall"]
    configured = tuple(tuple(int(v) for v in w) for w in get_scenario(cfg, "S6").add_walls)
    return {
        "candidates": candidates,
        "s1_route": s1_path,
        "rule_satisfied_by_preferred": rule_ok,
        "chosen": chosen,
        "configured": configured,
        "config_matches_decision": configured == (chosen,),
    }
