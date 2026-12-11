"""D1 algorithm tests: VI, Gauss-Seidel VI, PI and MPI agree -- by VALUE.

Policies are compared by their exact values (|J(pi) - J*| and max |V_pi - V*|
on reachable states, tolerance ``dp.d1.value_tol`` = 1e-6), never by action
equality: tied actions are equally optimal, and an argmax comparison would
flag them as disagreements. MPI with k = 1 must reproduce the value-iteration
iterates to ``dp.d1.mpi_vi_tol`` = 1e-12.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from rlbot.config import Config
from rlbot.dp.policy_iteration import modified_policy_iteration, mpi_lower_bound_start, policy_iteration
from rlbot.dp.value_iteration import (
    J_gamma,
    bellman_residual,
    policy_value,
    value_iteration_in_place,
    value_iteration_two_array,
)
from rlbot.metrics.reference import optimal_solution, scenario_model


def chain_model() -> SimpleNamespace:
    """3 states + 2 terminals. s0 -> s1 -> s2 -> GOAL (+10) by 'go'; 'stay' self-loops at -1.

    From s2, 'go' succeeds w.p. 0.8 and otherwise falls to DEAD (-5).
    Optimal: go everywhere.  V(s2) = 0.8*10 + 0.2*(-5) - 1 = 6 (reward -1 per step
    is folded into R), V(s1) = -1 + g*7, V(s0) = -1 + g*V(s1).
    """
    n, dim = 3, 5
    G, D = 3, 4
    P = np.zeros((dim, 2, dim))
    R = np.zeros((dim, 2))
    for s in range(n):
        P[s, 0, s] = 1.0
        R[s, 0] = -1.0
    P[0, 1, 1] = 1.0
    R[0, 1] = -1.0
    P[1, 1, 2] = 1.0
    R[1, 1] = -1.0
    P[2, 1, G] = 0.8
    P[2, 1, D] = 0.2
    R[2, 1] = -1.0 + 0.8 * 10 + 0.2 * (-5)
    for t in (G, D):
        P[t, :, t] = 1.0
    start = np.zeros(dim)
    start[0] = 1.0
    reachable = np.array([True, True, True, True, True])
    return SimpleNamespace(P=P, R=R, start=start, reachable=reachable, n_states=n,
                           terminal_ids=(G, D), DELIVERED=G, DEAD=D, dim=dim)


@pytest.mark.parametrize("gamma", [0.9, 0.99])
def test_every_method_solves_the_chain_in_closed_form(gamma: float) -> None:
    m = chain_model()
    v2 = 6.0
    v1 = -1.0 + gamma * v2
    v0 = -1.0 + gamma * v1
    expected = np.array([v0, v1, v2, 0.0, 0.0])
    for V in (
        value_iteration_two_array(m, gamma=gamma, tol=1e-12).V,
        value_iteration_in_place(m, gamma=gamma, tol=1e-12).V,
        policy_iteration(m, gamma=gamma, max_iterations=100)[0],
        modified_policy_iteration(m, gamma=gamma, k=1, eval_tol=1e-12, max_iterations=10_000)[0],
        modified_policy_iteration(m, gamma=gamma, k=5, eval_tol=1e-12, max_iterations=10_000)[0],
    ):
        np.testing.assert_allclose(V, expected, atol=1e-9)


@pytest.fixture(scope="module")
def s0(cfg: Config):
    return scenario_model("S0", cfg)


def test_mpi_k1_reproduces_value_iteration_iterates(cfg: Config, s0) -> None:
    tol = float(cfg.dp.d1.mpi_vi_tol)
    for gamma in [float(g) for g in cfg.dp.d1.gammas]:
        V0 = mpi_lower_bound_start(s0, gamma)
        vi_hist: list[np.ndarray] = []
        mpi_hist: list[np.ndarray] = []
        value_iteration_two_array(s0, gamma=gamma, tol=1e-8, V0=V0, value_history=vi_hist)
        modified_policy_iteration(s0, gamma=gamma, k=1, eval_tol=1e-8, V0=V0, tie_tol=0.0,
                                  value_history=mpi_hist, max_iterations=10_000)
        n = min(len(vi_hist), len(mpi_hist))
        assert n > 50 and abs(len(vi_hist) - len(mpi_hist)) <= 1
        worst = max(float(np.abs(vi_hist[i] - mpi_hist[i]).max()) for i in range(n))
        assert worst <= tol, f"gamma {gamma}: MPI(k=1) deviates from VI by {worst:.3e}"


def _check_by_value(model, policy, V_star, gamma, tol) -> None:
    sup = np.flatnonzero(model.reachable[: model.n_states])
    V_pi = policy_value(model, policy, gamma=gamma)
    assert float(np.max(np.abs(V_pi[sup] - V_star[sup]))) <= tol
    assert abs(J_gamma(model, policy, gamma) - float(model.start @ V_star)) <= tol


@pytest.mark.parametrize("gamma", [0.9, 0.95, 0.99, 0.999])
def test_pi_mpi_gs_agree_with_vi_by_value(cfg: Config, s0, gamma: float) -> None:
    tol = float(cfg.dp.d1.value_tol)
    ref = optimal_solution("S0", gamma, cfg)
    V_star = policy_value(s0, ref.policy, gamma=gamma)
    sup = np.flatnonzero(s0.reachable[: s0.n_states])

    V_pi, pol_pi, *_ = policy_iteration(s0, gamma=gamma)
    assert float(np.max(np.abs(V_pi[sup] - V_star[sup]))) <= tol
    _check_by_value(s0, pol_pi, V_star, gamma, tol)

    for k in [int(k) for k in cfg.dp.d1.mpi_k]:
        V_m, pol_m, *_ = modified_policy_iteration(s0, gamma=gamma, k=k, eval_tol=float(cfg.dp.d1.tol),
                                                   max_iterations=10_000)
        assert float(np.max(np.abs(V_m[sup] - V_star[sup]))) <= tol
        _check_by_value(s0, pol_m, V_star, gamma, tol)

    gs = value_iteration_in_place(s0, gamma=gamma, tol=float(cfg.dp.d1.tol))
    assert float(np.max(np.abs(gs.V[sup] - V_star[sup]))) <= tol
    _check_by_value(s0, gs.policy, V_star, gamma, tol)


def test_value_iteration_stops_below_tolerance(cfg: Config, s0) -> None:
    tol = float(cfg.dp.d1.tol)
    for gamma in [float(g) for g in cfg.dp.d1.gammas]:
        r = value_iteration_two_array(s0, gamma=gamma, tol=tol)
        # residual of the RETURNED iterate is one contraction step below the last delta
        assert bellman_residual(s0, r.V, gamma) < tol


def test_value_iteration_history_lengths_match_sweeps(s0) -> None:
    res: list[float] = []
    vals: list[np.ndarray] = []
    r = value_iteration_two_array(s0, gamma=0.99, tol=1e-8, residual_history=res, value_history=vals)
    assert len(res) == len(vals) == r.sweeps
    np.testing.assert_array_equal(vals[-1], r.V)
