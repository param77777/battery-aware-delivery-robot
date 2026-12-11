from __future__ import annotations

import numpy as np

__all__ = ["iterative_policy_evaluation"]


def _support(model) -> np.ndarray:
    reachable = np.asarray(model.reachable, dtype=bool)[: int(model.n_states)]
    return np.flatnonzero(reachable)


def _policy_as_full(model, policy: np.ndarray | list[int]) -> np.ndarray:
    arr = np.asarray(policy, dtype=np.int64)
    dim = int(model.P.shape[0])
    if arr.shape == (dim,):
        return arr
    if arr.shape == (int(model.n_states),):
        full = np.zeros(dim, dtype=np.int64)
        full[: int(model.n_states)] = arr
        return full
    raise ValueError(f"policy must have shape ({dim},) or ({model.n_states},), got {arr.shape}")


def iterative_policy_evaluation(model, policy, gamma: float, tol: float = 1e-10, in_place: bool = False, max_sweeps: int | None = None) -> tuple[np.ndarray, int, list[float]]:
    """Iteratively evaluate a fixed deterministic policy.

    Returns ``(V, sweeps, residual_history)``. When ``in_place`` is true, the
    update uses a Gauss-Seidel sweep order on the reachable non-terminal states;
    otherwise it is the standard synchronous two-array update.
    """
    policy = _policy_as_full(model, policy)
    dim = int(model.P.shape[0])
    if max_sweeps is None:
        max_sweeps = int(getattr(model, "max_sweeps", 10_000))

    V = np.zeros(dim, dtype=np.float64)
    support = _support(model)
    residual_history: list[float] = []
    P_pi = np.asarray(model.P[np.arange(dim), policy], dtype=np.float64)
    R_pi = np.asarray(model.R[np.arange(dim), policy], dtype=np.float64)

    for sweep in range(1, int(max_sweeps) + 1):
        if in_place:
            delta = 0.0
            for s in support:
                new_v = float(R_pi[s] + gamma * np.dot(P_pi[s], V))
                delta = max(delta, abs(new_v - V[s]))
                V[s] = new_v
            residual = delta
        else:
            V_new = R_pi + gamma * (P_pi @ V)
            residual = float(np.max(np.abs(V_new[support] - V[support]))) if support.size else 0.0
            V = V_new
        residual_history.append(float(residual))
        if residual <= tol:
            return V, sweep, residual_history

    return V, int(max_sweeps), residual_history
