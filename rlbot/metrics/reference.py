"""Cached exact reference quantities per (scenario, gamma).

Every learning curve, table and hypothesis divides by ``J*_gamma(scenario)``.
Solving value iteration for each evaluation point would dominate run time, so
the model, the optimal solution and the reference returns are cached here,
keyed by ``(config fingerprint, scenario, gamma)``. A changed config (or an
override) therefore never reuses a stale entry.

Reference returns (PRIMARY metric first, see docs/MDP.md section 5):

* ``J_star``   -- optimum, the denominator of rho = J / J*.
* ``J_blind``  -- battery-blind shortest-path planner on the CURRENT map
  (secondary blind-normalised score).
* ``J_random`` -- uniform-random policy (labelled reference only).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rlbot.baselines.blind import battery_blind_policy
from rlbot.config import Config, load_config
from rlbot.dp.evaluation import random_policy_value
from rlbot.dp.value_iteration import J_gamma, VIResult, value_iteration
from rlbot.model.exact import Model, build_model
from rlbot.physics.dynamics import scenario_params

__all__ = [
    "References",
    "scenario_model",
    "optimal_solution",
    "J_star",
    "references",
    "clear_cache",
    "cache_info",
]

_MODELS: dict[tuple[str, str], Model] = {}
_SOLUTIONS: dict[tuple[str, str, float], VIResult] = {}
_REFS: dict[tuple[str, str, float], "References"] = {}
_STATS = {"vi_solves": 0, "model_builds": 0}


@dataclass(frozen=True)
class References:
    scenario: str
    gamma: float
    J_star: float
    J_blind: float
    J_random: float

    @property
    def rho_blind(self) -> float:
        return self.J_blind / self.J_star

    def rho(self, J: float) -> float:
        """PRIMARY metric: ``J / J*``."""
        return float(J) / self.J_star

    def blind_normalised(self, J: float) -> float:
        """Secondary: ``(J - J_blind) / (J* - J_blind)``."""
        return (float(J) - self.J_blind) / (self.J_star - self.J_blind)

    def random_normalised(self, J: float) -> float:
        """Reference only: ``(J - J_random) / (J* - J_random)``."""
        return (float(J) - self.J_random) / (self.J_star - self.J_random)

    def J_at_rho(self, rho_value: float) -> float:
        return float(rho_value) * self.J_star

    def J_at_random_normalised(self, score: float) -> float:
        """The J that a random-normalised score of ``score`` corresponds to."""
        return self.J_random + float(score) * (self.J_star - self.J_random)


def _cfg(cfg: Config | None) -> Config:
    return cfg if cfg is not None else load_config()


def scenario_model(scenario: str, cfg: Config | None = None) -> Model:
    cfg = _cfg(cfg)
    key = (cfg.fingerprint(), scenario)
    if key not in _MODELS:
        _MODELS[key] = build_model(scenario_params(scenario, cfg), cfg)
        _STATS["model_builds"] += 1
    return _MODELS[key]


def optimal_solution(scenario: str, gamma: float | None = None, cfg: Config | None = None) -> VIResult:
    cfg = _cfg(cfg)
    gamma = float(cfg.dp.gamma if gamma is None else gamma)
    key = (cfg.fingerprint(), scenario, gamma)
    if key not in _SOLUTIONS:
        _SOLUTIONS[key] = value_iteration(
            scenario_model(scenario, cfg),
            gamma=gamma,
            tol=float(cfg.dp.tol),
            max_sweeps=int(cfg.dp.max_sweeps),
            tie_tol=float(cfg.dp.tie_tol),
        )
        _STATS["vi_solves"] += 1
    return _SOLUTIONS[key]


def J_star(scenario: str, gamma: float | None = None, cfg: Config | None = None) -> float:
    cfg = _cfg(cfg)
    value = float(np.asarray(scenario_model(scenario, cfg).start) @ optimal_solution(scenario, gamma, cfg).V)
    if value <= 0.0:
        raise ValueError(f"J* must be positive for rho to be meaningful; got {value} in {scenario}")
    return value


def references(scenario: str, gamma: float | None = None, cfg: Config | None = None) -> References:
    cfg = _cfg(cfg)
    gamma = float(cfg.dp.gamma if gamma is None else gamma)
    key = (cfg.fingerprint(), scenario, gamma)
    if key not in _REFS:
        model = scenario_model(scenario, cfg)
        _REFS[key] = References(
            scenario=scenario,
            gamma=gamma,
            J_star=J_star(scenario, gamma, cfg),
            J_blind=J_gamma(model, battery_blind_policy(model), gamma=gamma),
            J_random=random_policy_value(model, gamma=gamma),
        )
    return _REFS[key]


def clear_cache() -> None:
    _MODELS.clear()
    _SOLUTIONS.clear()
    _REFS.clear()
    _STATS.update(vi_solves=0, model_builds=0)


def cache_info() -> dict[str, int]:
    return dict(_STATS, models=len(_MODELS), solutions=len(_SOLUTIONS))
