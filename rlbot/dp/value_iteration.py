"""Exact DP on the tabular model: value iteration and exact policy evaluation.

* :func:`bellman_q` -- the ONE Bellman backup ``Q = R + gamma * P V`` used by
  value iteration, modified policy iteration and the residual. Sharing it is
  what lets the test suite demand that MPI with ``k = 1`` reproduces the
  value-iteration iterates to 1e-12: both run the same floating-point ops.
* :func:`value_iteration` -- synchronous (two-array) or Gauss-Seidel (in-place)
  value iteration. Returns ``V``, ``Q``, a lowest-index greedy ``policy`` and
  the near-ties per state (several actions within ``tie_tol`` are equally good,
  which matters for the hardware agreement check and the stale-state analysis).
* :func:`policy_value` -- exact evaluation of a fixed policy by solving the
  linear system ``V = R_pi + gamma * P_pi V`` on the reachable non-terminal
  states. Terminals and unreachable states have value 0.
* :func:`bellman_residual` -- ``max |T V - V|`` over reachable non-terminals,
  the stopping criterion D1 compares across methods.

``J_gamma(model, policy) = start . V`` is the discounted return VI optimises,
so ``J*`` from :func:`value_iteration` is a true upper bound on it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "VIResult",
    "bellman_q",
    "bellman_residual",
    "value_iteration",
    "value_iteration_two_array",
    "value_iteration_in_place",
    "greedy_policy",
    "policy_value",
    "policy_value_from_matrices",
    "J_gamma",
]


@dataclass(frozen=True)
class VIResult:
    """Result of value iteration (values over all 582 states)."""

    V: np.ndarray
    Q: np.ndarray
    policy: np.ndarray
    near_ties: tuple[tuple[int, ...], ...]
    sweeps: int
    residual: float
    final_delta: float
    mode: str = "two-array"

    @property
    def greedy(self) -> np.ndarray:
        """Alias for the lowest-index greedy policy (kept for readability)."""
        return self.policy


def _support(model) -> np.ndarray:
    """Reachable non-terminal ids of the model's DP (the linear-system support)."""
    reachable = np.asarray(model.reachable, dtype=bool)[: model.n_states]
    return np.flatnonzero(reachable)


def _terminal_mask(model) -> np.ndarray:
    dim = int(model.P.shape[0])
    is_term = np.zeros(dim, dtype=bool)
    is_term[np.asarray(model.terminal_ids, dtype=int)] = True
    return is_term


def bellman_q(model, V: np.ndarray, gamma: float) -> np.ndarray:
    """One Bellman backup ``Q[s, a] = R[s, a] + gamma * sum_t P[s, a, t] V[t]``.

    Terminal rows are forced to 0. This single function is used by every DP
    method so that their iterates are bit-comparable.
    """
    dim = int(model.P.shape[0])
    n_actions = int(model.P.shape[1])
    P_flat = model.P.reshape(dim * n_actions, dim)
    Q = (P_flat @ np.asarray(V, dtype=np.float64)).reshape(dim, n_actions)
    Q *= float(gamma)
    Q += np.asarray(model.R, dtype=np.float64)
    Q[_terminal_mask(model), :] = 0.0
    return Q


def bellman_residual(model, V: np.ndarray, gamma: float) -> float:
    """``max |T V - V|`` over reachable non-terminal states (optimality operator)."""
    support = _support(model)
    if support.size == 0:
        return 0.0
    T_V = bellman_q(model, V, gamma).max(axis=1)
    return float(np.max(np.abs(T_V[support] - np.asarray(V)[support])))


def greedy_policy(Q: np.ndarray, tie_tol: float = 1e-9) -> tuple[np.ndarray, tuple[tuple[int, ...], ...]]:
    """Lowest-index argmax per state plus all actions within ``tie_tol`` of it."""
    best = Q.max(axis=1, keepdims=True)
    is_max = Q >= best - float(tie_tol)
    policy = np.argmax(is_max, axis=1).astype(np.int64)
    near_ties = tuple(tuple(int(a) for a in np.flatnonzero(row)) for row in is_max)
    return policy, near_ties


def _finish(model, V, gamma, tie_tol, sweeps, delta, mode) -> VIResult:
    is_term = _terminal_mask(model)
    dim = int(model.P.shape[0])
    Q = bellman_q(model, V, gamma)
    residual = float(np.abs(V - np.where(is_term, 0.0, Q.max(axis=1))).max())
    policy, near_ties = greedy_policy(Q, tie_tol=tie_tol)
    policy[is_term] = 0
    near_ties = tuple(() if is_term[i] else near_ties[i] for i in range(dim))
    return VIResult(
        V=V,
        Q=Q,
        policy=policy,
        near_ties=near_ties,
        sweeps=sweeps,
        residual=residual,
        final_delta=delta,
        mode=mode,
    )


def value_iteration_two_array(
    model,
    gamma: float = 0.99,
    tol: float = 1e-10,
    max_sweeps: int = 10000,
    tie_tol: float = 1e-9,
    V0: np.ndarray | None = None,
    residual_history: list[float] | None = None,
    value_history: list[np.ndarray] | None = None,
) -> VIResult:
    """Synchronous value iteration on the exact model.

    ``V0`` sets the starting values (default 0). If given, ``residual_history``
    receives ``max |V_{k+1} - V_k|`` after every sweep and ``value_history``
    receives a copy of every iterate ``V_1, V_2, ...`` (used by D1 and by the
    MPI-k=1 equivalence test).
    """
    dim = int(model.P.shape[0])
    is_term = _terminal_mask(model)
    V = np.zeros(dim, dtype=np.float64) if V0 is None else np.array(V0, dtype=np.float64)
    V[is_term] = 0.0
    delta = np.inf
    sweep = 0
    for sweep in range(1, int(max_sweeps) + 1):
        V_new = bellman_q(model, V, gamma).max(axis=1)
        V_new[is_term] = 0.0
        delta = float(np.abs(V_new - V).max())
        V = V_new
        if residual_history is not None:
            residual_history.append(delta)
        if value_history is not None:
            value_history.append(V.copy())
        if delta < float(tol):
            break
    else:
        raise RuntimeError(
            f"value iteration did not reach tol={tol} in {max_sweeps} sweeps "
            f"(last delta {delta:.3e})"
        )
    return _finish(model, V, gamma, tie_tol, sweep, delta, "two-array")


def value_iteration_in_place(
    model,
    gamma: float = 0.99,
    tol: float = 1e-10,
    max_sweeps: int = 10000,
    tie_tol: float = 1e-9,
    residual_history: list[float] | None = None,
) -> VIResult:
    """Gauss-Seidel value iteration on the exact model (states in id order).

    The recorded per-sweep quantity is the largest single-state change in the
    sweep, which bounds the optimality residual of the iterate before the
    sweep; the returned ``residual`` is always the true ``|T V - V|``.
    """
    dim = int(model.P.shape[0])
    is_term = _terminal_mask(model)
    support = np.arange(dim)[~is_term]
    R = np.asarray(model.R, dtype=np.float64)
    V = np.zeros(dim, dtype=np.float64)
    delta = np.inf
    sweep = 0
    for sweep in range(1, int(max_sweeps) + 1):
        delta = 0.0
        for s in support:
            new_v = float(np.max(R[s] + gamma * (model.P[s] @ V)))
            delta = max(delta, abs(new_v - V[s]))
            V[s] = new_v
        if residual_history is not None:
            residual_history.append(delta)
        if delta < float(tol):
            break
    else:
        raise RuntimeError(
            f"value iteration did not reach tol={tol} in {max_sweeps} sweeps "
            f"(last delta {delta:.3e})"
        )
    return _finish(model, V, gamma, tie_tol, sweep, delta, "in-place")


def value_iteration(
    model,
    gamma: float = 0.99,
    tol: float = 1e-10,
    max_sweeps: int = 10000,
    tie_tol: float = 1e-9,
    in_place: bool = False,
) -> VIResult:
    """Value iteration, with either synchronous or in-place Gauss-Seidel mode."""
    if in_place:
        return value_iteration_in_place(model, gamma=gamma, tol=tol, max_sweeps=max_sweeps, tie_tol=tie_tol)
    return value_iteration_two_array(model, gamma=gamma, tol=tol, max_sweeps=max_sweeps, tie_tol=tie_tol)


def policy_value_from_matrices(
    model,
    P_pi: np.ndarray,
    R_pi: np.ndarray,
    gamma: float = 0.99,
) -> np.ndarray:
    """Solve ``V = R_pi + gamma P_pi V`` on the model's reachable states.

    ``P_pi`` and ``R_pi`` are the transition matrix and reward vector of a
    fixed policy (deterministic or averaged, e.g. the uniform-random policy).
    Terminals and unreachable states get value 0.
    """
    dim = int(model.P.shape[0])
    sub = _support(model)
    if sub.size == 0:
        return np.zeros(dim)
    P_sub = np.asarray(P_pi, dtype=np.float64)[np.ix_(sub, sub)]
    R_sub = np.asarray(R_pi, dtype=np.float64)[sub]
    A = np.eye(sub.size) - float(gamma) * P_sub
    V_sub = np.linalg.solve(A, R_sub)
    V = np.zeros(dim, dtype=np.float64)
    V[sub] = V_sub
    return V


def policy_value(model, policy, gamma: float = 0.99) -> np.ndarray:
    """Exact state values of a deterministic ``policy`` (length ``dim``)."""
    dim = int(model.P.shape[0])
    policy = np.asarray(policy, dtype=np.int64)
    if policy.shape != (dim,):
        raise ValueError(f"policy must have shape ({dim},), got {policy.shape}")
    P_pi = model.P[np.arange(dim), policy]
    R_pi = model.R[np.arange(dim), policy]
    return policy_value_from_matrices(model, P_pi, R_pi, gamma=gamma)


def J_gamma(model, policy, gamma: float = 0.99) -> float:
    """Discounted return from the start distribution: ``start . V_pi``."""
    V = policy_value(model, policy, gamma=gamma)
    return float(np.asarray(model.start, dtype=np.float64) @ V)
