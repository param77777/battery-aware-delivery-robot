"""Return-normalised quality scores.

PRIMARY metric (SPEC CHANGE, ISSUES.md #12):

    rho(pi) = J_gamma(pi) / J*_gamma(scenario)        "90% of optimal" <=> rho >= 0.9

Secondary: blind-normalised ``(J - J_blind) / (J* - J_blind)`` (0 for the
battery-blind planner, 1 for the optimum). Reference only: the legacy
random-normalised ``(J - J_random) / (J* - J_random)``; it is reported with that
label and never used for a threshold, because J_random is so negative (about
-143 in S0) that a random-normalised 0.9 is reached by a policy with rho of only
about 0.64 (J = 35.4 vs J* = 55.3; table in experiments/dp_analysis.py).

``J*`` is cached per (model object, gamma), so a learning curve that evaluates
rho every few episodes solves value iteration once, not once per point.
"""

from __future__ import annotations

import weakref

import numpy as np

from rlbot.baselines.blind import battery_blind_policy
from rlbot.dp.value_iteration import J_gamma, value_iteration

__all__ = [
    "optimality_ratio",
    "rho",
    "blind_normalized_score",
    "random_baseline_score",
    "J_blind",
    "random_baseline",
    "optimal_return",
]

_J_STAR_CACHE: "weakref.WeakKeyDictionary[object, dict[float, float]]" = weakref.WeakKeyDictionary()
_SOLVES = {"count": 0}


def optimal_return(model, gamma: float) -> float:
    """``J*_gamma`` of ``model``, cached per (model, gamma). Must be positive."""
    gamma = float(gamma)
    try:
        per_model = _J_STAR_CACHE.setdefault(model, {})
    except TypeError:  # unhashable / non-weakref-able test doubles: no caching
        per_model = {}
    if gamma not in per_model:
        result = value_iteration(model, gamma=gamma, tol=1e-10, max_sweeps=10000, tie_tol=1e-9)
        _SOLVES["count"] += 1
        per_model[gamma] = float(np.asarray(model.start, dtype=np.float64) @ result.V)
    J_star = per_model[gamma]
    if J_star <= 0.0:
        raise ValueError(
            f"optimal return J* must be positive, got {J_star!r} for model {getattr(model, 'name', '<unnamed>')}"
        )
    return J_star


# Backwards-compatible private name.
_solve_optimal_return = optimal_return


def optimality_ratio(model, policy, gamma: float = 0.99, J_star: float | None = None) -> float:
    """Return ``J_gamma(policy) / J*``. The score is 1 for the optimal policy."""
    J = J_gamma(model, policy, gamma=float(gamma))
    if J_star is None:
        J_star = optimal_return(model, float(gamma))
    if J_star <= 0.0:
        raise ValueError(f"J* must be positive, got {J_star!r}")
    return float(J / J_star)


def rho(model, policy, gamma: float = 0.99, J_star: float | None = None) -> float:
    """PRIMARY metric: ``J_gamma(policy) / J*_gamma``."""
    return optimality_ratio(model, policy, gamma=float(gamma), J_star=J_star)


def J_blind(model, gamma: float = 0.99, blind_policy=None) -> float:
    if blind_policy is None:
        blind_policy = battery_blind_policy(model)
    return J_gamma(model, blind_policy, gamma=float(gamma))


def blind_normalized_score(model, policy, gamma: float = 0.99, blind_policy=None, J_star: float | None = None) -> float:
    """Secondary: (J - J_blind) / (J* - J_blind). The blind policy scores zero."""
    J = J_gamma(model, policy, gamma=float(gamma))
    if blind_policy is None:
        blind_policy = battery_blind_policy(model)
    J_blind_value = J_gamma(model, blind_policy, gamma=float(gamma))
    if J_star is None:
        J_star = optimal_return(model, float(gamma))
    denom = float(J_star - J_blind_value)
    if abs(denom) < 1e-12:
        if abs(J - J_star) <= 1e-12:
            return 1.0
        return 0.0
    return float((J - J_blind_value) / denom)


def random_baseline(model, gamma: float = 0.99):
    from rlbot.dp.evaluation import random_policy_value

    return float(random_policy_value(model, gamma=float(gamma)))


def random_baseline_score(model, policy, gamma: float = 0.99, J_star: float | None = None, J_random: float | None = None) -> float:
    """REFERENCE ONLY (legacy): (J - J_random) / (J* - J_random)."""
    J = J_gamma(model, policy, gamma=float(gamma))
    if J_random is None:
        J_random = random_baseline(model, gamma=float(gamma))
    if J_star is None:
        J_star = optimal_return(model, float(gamma))
    denom = float(J_star - J_random)
    if abs(denom) < 1e-12:
        return 1.0 if abs(J - J_star) <= 1e-12 else 0.0
    return float((J - J_random) / denom)
