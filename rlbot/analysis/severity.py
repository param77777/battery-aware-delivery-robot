"""How badly does a change hurt a policy that does not adapt? (Phase 3, Part B)

All quantities are EXACT (linear solves / forward propagation on the model).

Frozen policy
    ``pi*_S0`` applied unchanged in a post-change model. ``pi*_S0`` is only
    meaningful on S0-reachable states; elsewhere it holds the value-iteration
    default (action 0, because unreachable rows are zero-reward self-loops). Two
    versions are reported:

    * ``defaults``  -- those default actions are left in place (what a frozen
      table would literally do);
    * ``best_case`` -- S0-unreachable states take the POST-change optimal
      action, so only the knowledge the agent actually had can be wrong.

Severity label (thresholds in ``analysis.severity``) from the best-case rho:
mild if rho >= mild_min_rho, moderate if rho >= moderate_min_rho, else severe.

Stale state
    A post-change-reachable non-terminal state whose frozen action is NOT in
    the post-change near-tie set (within ``dp.tie_tol`` of the best Q*). The
    stale fraction is reported over reachable states and weighted by
    occupancy: expected undiscounted visits within the T-step horizon under
    the post-change optimal policy (i.e. how often the stale entries matter
    once the agent behaves well again).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rlbot.config import Config

__all__ = [
    "FrozenResult",
    "frozen_policy",
    "stale_mask",
    "occupancy_T",
    "severity_label",
    "cells_of_states",
    "newly_opened_cells",
]


@dataclass(frozen=True)
class FrozenResult:
    rho_defaults: float
    rho_best_case: float
    label: str


def frozen_policy(
    source_policy: np.ndarray,
    source_reachable: np.ndarray,
    target_policy: np.ndarray,
    fill: str,
) -> np.ndarray:
    """``source_policy`` with S0-unreachable states left (``defaults``) or
    replaced by ``target_policy`` (``best_case``)."""
    policy = np.array(source_policy, dtype=np.int64, copy=True)
    if fill == "defaults":
        return policy
    if fill != "best_case":
        raise ValueError(f"fill must be 'defaults' or 'best_case', got {fill!r}")
    n = int(np.asarray(source_reachable).shape[0]) - 2
    unreachable = ~np.asarray(source_reachable, dtype=bool)[:n]
    policy[:n][unreachable] = np.asarray(target_policy, dtype=np.int64)[:n][unreachable]
    return policy


def stale_mask(model, policy: np.ndarray, near_ties) -> tuple[np.ndarray, np.ndarray]:
    """(reachable non-terminal ids, boolean stale flag per id)."""
    ids = np.flatnonzero(np.asarray(model.reachable, dtype=bool)[: model.n_states])
    stale = np.array([int(policy[s]) not in near_ties[s] for s in ids], dtype=bool)
    return ids, stale


def occupancy_T(model, policy: np.ndarray, T: int) -> np.ndarray:
    """Expected undiscounted visits to each state within ``T`` steps.

    ``occupancy_T(...)[:n_states].sum()`` equals ``E[min(episode length, T)]``.
    """
    dim = int(model.P.shape[0])
    P_pi = np.asarray(model.P, dtype=np.float64)[np.arange(dim), np.asarray(policy, dtype=np.int64)]
    mu = np.asarray(model.start, dtype=np.float64).copy()
    terminals = list(model.terminal_ids)
    mu[terminals] = 0.0
    visits = np.zeros(dim, dtype=np.float64)
    for _ in range(int(T)):
        visits += mu
        mu = mu @ P_pi
        mu[terminals] = 0.0
    return visits


def severity_label(rho_value: float, cfg: Config) -> str:
    sev = cfg.analysis.severity
    if rho_value >= float(sev.mild_min_rho):
        return "mild"
    if rho_value >= float(sev.moderate_min_rho):
        return "moderate"
    return "severe"


def cells_of_states(model, ids: np.ndarray) -> np.ndarray:
    """Cell id of each state id (state layout from docs/MDP.md)."""
    n_carry = 2
    n_levels = int(model.n_states) // (int(model.grid.n_cells) * n_carry)
    return (np.asarray(ids) // n_carry) // n_levels


def newly_opened_cells(base_model, target_model) -> list[tuple[int, int]]:
    """Cells that are walls in ``base_model``'s map but free after the change."""
    return sorted(set(base_model.grid.walls) - set(target_model.grid.walls))
