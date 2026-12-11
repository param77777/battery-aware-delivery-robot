"""DP tests: closed-form tiny model, exact evaluation, Monte Carlo cross-check.

The tiny model is a 1-state MDP with two actions that is solvable on paper, so
value iteration, policy evaluation and the outcome propagation are checked
against closed forms rather than against themselves.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from rlbot.baselines.blind import battery_blind_policy
from rlbot.config import Config
from rlbot.dp.evaluation import J_T, exact_outcome_probs, monte_carlo_episodes, random_policy_value
from rlbot.dp.policy_evaluation import iterative_policy_evaluation
from rlbot.dp.policy_iteration import modified_policy_iteration, policy_iteration
from rlbot.dp.value_iteration import (
    greedy_policy,
    J_gamma,
    policy_value,
    value_iteration,
)
from rlbot.metrics.scores import blind_normalized_score, rho
from rlbot.env.robot_env import RobotEnv
from rlbot.model.exact import build_model
from rlbot.physics.dynamics import nominal_params


def tiny_model() -> SimpleNamespace:
    """State 0: action 0 -> terminal (reward 1), action 1 -> self-loop (reward 0.5).

    With discount ``g`` the closed forms are ``V* = max(1, 0.5/(1-g))`` and, for
    the uniform-random policy, ``V = 0.75 / (1 - 0.5 g)``.
    """
    P = np.zeros((3, 2, 3), dtype=np.float64)
    R = np.zeros((3, 2), dtype=np.float64)
    P[0, 0, 1] = 1.0
    R[0, 0] = 1.0
    P[0, 1, 0] = 1.0
    R[0, 1] = 0.5
    P[1, :, 1] = 1.0
    P[2, :, 2] = 1.0
    return SimpleNamespace(
        P=P,
        R=R,
        start=np.array([1.0, 0.0, 0.0]),
        reachable=np.array([True, False, False]),
        n_states=1,
        n_actions=2,
        terminal_ids=(1, 2),
        DELIVERED=1,
        DEAD=2,
    )


def test_value_iteration_matches_the_closed_form() -> None:
    model = tiny_model()
    for gamma in (0.5, 0.9, 0.99):
        result = value_iteration(model, gamma=gamma, tol=1e-12, tie_tol=1e-9)
        assert result.V[0] == pytest.approx(max(1.0, 0.5 / (1.0 - gamma)), abs=1e-9)
        assert result.policy[0] == (1 if 0.5 / (1.0 - gamma) > 1.0 else 0)
        assert result.residual < 1e-9


def test_value_iteration_lowest_index_tie_break_and_near_ties() -> None:
    model = tiny_model()
    model.P[0, 1, :] = 0.0  # both actions now end in the terminal with reward 1
    model.P[0, 1, 1] = 1.0
    model.R[0, 1] = 1.0
    result = value_iteration(model, gamma=0.99, tol=1e-12, tie_tol=1e-9)
    assert result.V[0] == pytest.approx(1.0, abs=1e-9)
    assert result.policy[0] == 0
    assert result.near_ties[0] == (0, 1)


def test_greedy_policy_helper_respects_tie_tolerance() -> None:
    Q = np.array([[1.0, 1.0 - 1e-10], [2.0, 1.5]])
    policy, ties = greedy_policy(Q, tie_tol=1e-9)
    assert policy.tolist() == [0, 0]
    assert ties[0] == (0, 1) and ties[1] == (0,)


def test_policy_value_matches_the_closed_form() -> None:
    model = tiny_model()
    gamma = 0.9
    policy = np.array([1, 0, 0])
    V = policy_value(model, policy, gamma=gamma)
    assert V[0] == pytest.approx(0.5 / (1.0 - gamma), abs=1e-9)
    assert V[1] == 0.0 and V[2] == 0.0
    assert J_gamma(model, policy, gamma=gamma) == pytest.approx(0.5 / (1.0 - gamma), abs=1e-9)


def test_random_policy_value_closed_form() -> None:
    model = tiny_model()
    gamma = 0.9
    assert random_policy_value(model, gamma=gamma) == pytest.approx(0.75 / (1.0 - 0.5 * gamma), abs=1e-9)


def test_metrics_score_zero_for_blind_and_one_for_optimal() -> None:
    model = tiny_model()
    blind = battery_blind_policy(model)
    assert blind_normalized_score(model, blind, gamma=0.9) == pytest.approx(0.0, abs=1e-9)
    assert rho(model, np.array([1, 0, 0], dtype=np.int64), gamma=0.9) == pytest.approx(1.0, abs=1e-9)


def test_exact_outcome_probs_tiny() -> None:
    model = tiny_model()
    policy = np.array([0, 0, 0])
    probs = exact_outcome_probs(model, policy, T=50)
    assert probs.p_delivered == pytest.approx(1.0)
    assert probs.p_dead == pytest.approx(0.0)
    assert probs.p_timeout == pytest.approx(0.0)
    assert probs.expected_length == pytest.approx(1.0)
    assert probs.expected_return == pytest.approx(1.0)
    assert probs.charged_probability == pytest.approx(0.0)
    assert J_T(model, policy, T=50) == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# the real model
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def solved(cfg: Config):
    model = build_model(nominal_params(cfg), cfg)
    result = value_iteration(
        model, gamma=float(cfg.dp.gamma), tol=float(cfg.dp.tol), tie_tol=float(cfg.dp.tie_tol)
    )
    return model, result


def test_vi_residual_and_policy_value_agree(cfg: Config, solved) -> None:
    model, result = solved
    assert result.residual < 1e-9
    V_pi = policy_value(model, result.policy, gamma=float(cfg.dp.gamma))
    assert np.abs(result.V - V_pi).max() < 1e-6
    gap = abs(J_gamma(model, result.policy, gamma=float(cfg.dp.gamma)) - float(model.start @ result.V))
    assert gap < 1e-6


def test_optimal_policy_is_greedy_in_q(solved) -> None:
    model, result = solved
    for state in model.reachable_nonterminal:
        best = result.Q[state].max()
        assert result.Q[state, result.policy[state]] >= best - float(1e-9)
        assert result.policy[state] in result.near_ties[state]


def test_optimal_return_beats_a_fixed_policy(solved) -> None:
    model, result = solved
    always_up = np.zeros(model.dim, dtype=np.int64)
    assert J_gamma(model, result.policy) >= J_gamma(model, always_up) - 1e-9
    assert J_gamma(model, result.policy) > J_gamma(model, always_up)


def test_exact_outcome_probs_sum_to_one_on_real_model(cfg: Config, solved) -> None:
    model, result = solved
    probs = exact_outcome_probs(model, result.policy, T=int(cfg.env.max_steps))
    total = probs.p_delivered + probs.p_dead + probs.p_timeout
    assert total == pytest.approx(1.0, abs=1e-9)
    assert 0.0 <= probs.p_delivered <= 1.0
    assert 0.0 <= probs.p_timeout <= 1.0
    assert probs.expected_length <= cfg.env.max_steps + 1e-9
    assert 0.0 <= probs.charged_probability <= 1.0
    assert probs.charged_probability <= probs.expected_charge_steps + 1e-9


def test_policy_iteration_and_modpi_agree_with_value_iteration(cfg: Config, solved) -> None:
    model, result = solved
    V_pi, pol_pi, iters, total, _ = policy_iteration(model, gamma=float(cfg.dp.gamma), eval_tol=1e-8)
    assert float(np.max(np.abs(V_pi - result.V))) < 1e-6
    assert float(np.abs(J_gamma(model, pol_pi, gamma=float(cfg.dp.gamma)) - J_gamma(model, result.policy, gamma=float(cfg.dp.gamma)))) < 1e-6
    for k in (1, 3, 10):
        V_mpi, pol_mpi, _, _, _ = modified_policy_iteration(model, gamma=float(cfg.dp.gamma), k=k, eval_tol=1e-8)
        assert float(np.max(np.abs(V_mpi - result.V))) < 1e-6


@pytest.mark.slow
def test_monte_carlo_matches_exact_under_pi_star(cfg: Config, solved) -> None:
    """20,000 simulator episodes under pi* confirm the exact outcome mixture."""
    model, result = solved
    exact = exact_outcome_probs(model, result.policy, T=int(cfg.env.max_steps))
    env = RobotEnv(cfg=cfg, seed=int(cfg.project.base_seed))
    env.set_scenario("S0")
    mc = monte_carlo_episodes(
        env, result.policy, n_episodes=int(cfg.gates.mc_episodes), seed=int(cfg.project.base_seed)
    )
    assert abs(mc["p_delivered"] - exact.p_delivered) <= 3.0 * mc["se_delivered"], (
        f"success: MC {mc['p_delivered']:.4f} vs exact {exact.p_delivered:.4f}"
    )
    assert abs(mc["p_dead"] - exact.p_dead) <= 3.0 * mc["se_dead"], (
        f"death: MC {mc['p_dead']:.4f} vs exact {exact.p_dead:.4f}"
    )
    assert abs(mc["mean_return"] - exact.expected_return) <= 3.0 * mc["se_return"], (
        f"return: MC {mc['mean_return']:.3f} vs exact {exact.expected_return:.3f}"
    )
    assert abs(mc["mean_length"] - exact.expected_length) <= 3.0 * mc["se_length"], (
        f"length: MC {mc['mean_length']:.3f} vs exact {exact.expected_length:.3f}"
    )
