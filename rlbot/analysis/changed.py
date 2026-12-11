"""Changed (s, a) pairs and stale pairs for locality / oracle-trigger.

Changed pair: a post-change-reachable non-terminal (s, a) whose exact
transition row differs from S0 by total variation greater than 1e-9.

Stale pair: (s, pi*_S0(s)) at a post-change-reachable stale state.
"""

from __future__ import annotations

import numpy as np

from rlbot.analysis.severity import frozen_policy, stale_mask
from rlbot.config import Config, load_config
from rlbot.metrics.reference import optimal_solution, scenario_model

__all__ = [
    "TV_TOL",
    "changed_pair_mask",
    "changed_pair_ids",
    "encode_pair",
    "decode_pair",
    "stale_pairs",
    "all_pair_count",
]

TV_TOL = 1e-9


def encode_pair(state: int, action: int, n_actions: int = 5) -> int:
    return int(state) * int(n_actions) + int(action)


def decode_pair(pair: int, n_actions: int = 5) -> tuple[int, int]:
    return divmod(int(pair), int(n_actions))


def all_pair_count(cfg: Config | None = None) -> int:
    cfg = cfg or load_config()
    return int(cfg.env.n_q_values)


def changed_pair_mask(scenario: str, cfg: Config | None = None, *, tol: float = TV_TOL) -> np.ndarray:
    """Boolean mask of shape (n_states, n_actions)."""
    cfg = cfg or load_config()
    n_states = int(cfg.env.n_states)
    n_actions = int(cfg.env.n_actions)
    s0 = scenario_model("S0", cfg)
    post = scenario_model(scenario, cfg)
    tv = 0.5 * np.abs(s0.P[:n_states, :n_actions] - post.P[:n_states, :n_actions]).sum(axis=-1)
    reach = np.asarray(post.reachable[:n_states], dtype=bool)
    return reach[:, None] & (tv > float(tol))


def changed_pair_ids(scenario: str, cfg: Config | None = None, *, tol: float = TV_TOL) -> np.ndarray:
    """Encoded pair ids ``s * n_actions + a`` of changed pairs, sorted."""
    cfg = cfg or load_config()
    n_actions = int(cfg.env.n_actions)
    mask = changed_pair_mask(scenario, cfg, tol=tol)
    states, actions = np.nonzero(mask)
    return np.sort(states.astype(np.int64) * n_actions + actions.astype(np.int64))


def stale_pairs(scenario: str, cfg: Config | None = None) -> np.ndarray:
    """Encoded pair ids (s, pi*_S0(s)) at post-change-reachable stale states."""
    cfg = cfg or load_config()
    n_actions = int(cfg.env.n_actions)
    gamma = float(cfg.dp.gamma)
    s0 = optimal_solution("S0", gamma, cfg)
    post = optimal_solution(scenario, gamma, cfg)
    model = scenario_model(scenario, cfg)
    policy = frozen_policy(s0.policy, scenario_model("S0", cfg).reachable, post.policy, "defaults")
    ids, stale = stale_mask(model, policy, post.near_ties)
    stale_ids = np.asarray(ids[stale], dtype=np.int64)
    actions = np.asarray(policy[stale_ids], dtype=np.int64)
    return np.sort(stale_ids * n_actions + actions)
