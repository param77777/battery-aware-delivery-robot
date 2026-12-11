"""Policy iteration and modified policy iteration on the exact model.

* :func:`policy_iteration` -- Howard's PI with exact evaluation (a linear
  solve per iteration). Stops when the improved policy is unchanged, with a
  tie-keeping rule so near-equal actions cannot make it ping-pong.
* :func:`modified_policy_iteration` -- greedy step, then ``k`` applications of
  the policy operator ``T_pi``; stops on the Bellman OPTIMALITY residual. With
  ``k = 1`` and ``tie_tol = 0`` it is value iteration step for step: the greedy
  step and ``T_pi V`` both use :func:`rlbot.dp.value_iteration.bellman_q`, so
  ``T_pi V = max_a Q(V)`` holds bit for bit (the test demands 1e-12).

Both return ``(V, policy, iterations, total_sweeps, J_history)`` as before;
optional list arguments collect residual and value histories for D1.
"""

from __future__ import annotations

import numpy as np

from rlbot.config import load_config
from rlbot.dp.value_iteration import bellman_q, policy_value

__all__ = [
    "policy_improvement",
    "policy_iteration",
    "modified_policy_iteration",
]


def _support(model) -> np.ndarray:
    reachable = np.asarray(model.reachable, dtype=bool)[: int(model.n_states)]
    return np.flatnonzero(reachable)


def _normalize_policy(model, policy):
    dim = int(model.P.shape[0])
    arr = np.asarray(policy, dtype=np.int64)
    if arr.shape == (dim,):
        return arr
    if arr.shape == (int(model.n_states),):
        out = np.zeros(dim, dtype=np.int64)
        out[: int(model.n_states)] = arr
        return out
    raise ValueError(f"policy must have shape ({dim},) or ({model.n_states},), got {arr.shape}")


def _improve_from_q(model, Q: np.ndarray, prev_policy: np.ndarray, tie_tol: float):
    best = np.max(Q, axis=1, keepdims=True)
    tie_mask = np.abs(Q - best) <= float(tie_tol)
    policy = np.argmax(tie_mask, axis=1).astype(np.int64)
    support = _support(model)
    keep = tie_mask[support, prev_policy[support]]
    policy[support[keep]] = prev_policy[support[keep]]
    policy[list(model.terminal_ids)] = 0
    stable = bool(np.array_equal(policy, prev_policy))
    return policy, stable


def policy_improvement(model, V, gamma: float, prev_policy=None, tie_tol: float = 1e-9):
    """One step of policy improvement with tie-aware stability.

    When the previous action is within ``tie_tol`` of the best Q-value, keep it
    so that ties cannot cause policy ping-pong.
    """
    dim = int(model.P.shape[0])
    if prev_policy is None:
        prev_policy = np.zeros(dim, dtype=np.int64)
    prev_policy = _normalize_policy(model, prev_policy)
    Q = bellman_q(model, np.asarray(V, dtype=np.float64), gamma)
    return _improve_from_q(model, Q, prev_policy, tie_tol)


def policy_iteration(
    model,
    gamma: float,
    eval_tol: float | None = None,
    max_iterations: int | None = None,
    tie_tol: float = 1e-9,
    residual_history: list[float] | None = None,
):
    """Exact policy iteration (linear-solve evaluation).

    ``residual_history`` (optional) receives the Bellman optimality residual of
    each evaluated ``V_pi``. ``eval_tol`` is accepted for API compatibility;
    evaluation is exact, so it is unused.
    """
    if max_iterations is None:
        max_iterations = int(getattr(load_config().dp, "max_sweeps", 10000))

    dim = int(model.P.shape[0])
    support = _support(model)
    policy = np.zeros(dim, dtype=np.int64)
    V = np.zeros(dim, dtype=np.float64)
    J_history: list[float] = []
    seen: set[bytes] = set()

    for iteration in range(1, int(max_iterations) + 1):
        V = policy_value(model, policy, gamma=gamma)
        J_history.append(float(np.asarray(model.start, dtype=np.float64) @ V))
        Q = bellman_q(model, V, gamma)
        if residual_history is not None:
            T_V = Q.max(axis=1)
            residual_history.append(float(np.max(np.abs(T_V[support] - V[support]))) if support.size else 0.0)
        new_policy, stable = _improve_from_q(model, Q, policy, tie_tol)
        key = new_policy.tobytes()
        if (not stable) and key in seen:
            raise RuntimeError(
                f"policy iteration cycle detected at {iteration}: policy repeated without convergence"
            )
        seen.add(policy.tobytes())
        policy = new_policy
        if stable:
            return V, policy, iteration, 0, J_history

    raise RuntimeError(f"policy iteration did not converge within {max_iterations} iterations")


def mpi_lower_bound_start(model, gamma: float) -> np.ndarray:
    """``V0 = r_min / (1 - gamma)`` on reachable non-terminals (so ``T V0 >= V0``)."""
    dim = int(model.P.shape[0])
    support = _support(model)
    V = np.zeros(dim, dtype=np.float64)
    if support.size:
        V[support] = float(np.min(model.R[support])) / (1.0 - gamma)
    return V


def modified_policy_iteration(
    model,
    gamma: float,
    k: int,
    eval_tol: float | None = None,
    max_iterations: int | None = None,
    V0: np.ndarray | None = None,
    tie_tol: float = 1e-9,
    residual_history: list[float] | None = None,
    value_history: list[np.ndarray] | None = None,
):
    """Modified policy iteration with ``k`` policy-operator sweeps per improvement.

    Default start is the lower bound ``V0 = r_min / (1 - gamma)`` on the
    reachable non-terminals. Each outer iteration: (1) greedy improvement from
    ``Q = bellman_q(V)``, (2) apply ``T_pi`` ``k`` times, (3) stop when the
    Bellman optimality residual of the new ``V`` is below ``eval_tol``.
    ``value_history`` receives ``V`` after each outer iteration.
    """
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k!r}")
    if eval_tol is None:
        eval_tol = float(load_config().dp.theta)
    if max_iterations is None:
        max_iterations = int(getattr(load_config().dp, "max_sweeps", 10000))

    dim = int(model.P.shape[0])
    rows = np.arange(dim)
    support = _support(model)
    V = mpi_lower_bound_start(model, gamma) if V0 is None else np.array(V0, dtype=np.float64)
    policy = np.zeros(dim, dtype=np.int64)
    J_history: list[float] = []
    total_sweeps = 0

    Q = bellman_q(model, V, gamma)
    for outer in range(1, int(max_iterations) + 1):
        policy, _ = _improve_from_q(model, Q, policy, tie_tol)
        for _ in range(int(k)):
            # T_pi V, read from the same backup the greedy step used.
            V = Q[rows, policy].copy()
            total_sweeps += 1
            Q = bellman_q(model, V, gamma)
        T_V = Q.max(axis=1)
        residual = float(np.max(np.abs(T_V[support] - V[support]))) if support.size else 0.0
        J_history.append(float(np.asarray(model.start, dtype=np.float64) @ V))
        if residual_history is not None:
            residual_history.append(residual)
        if value_history is not None:
            value_history.append(V.copy())
        if residual < eval_tol:
            return V, policy, outer, total_sweeps, J_history

    raise RuntimeError(f"modified policy iteration did not converge within {max_iterations} outer iterations")
