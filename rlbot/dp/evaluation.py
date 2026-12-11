"""Exact outcome probabilities and Monte Carlo helpers (Phase 2).

* :func:`exact_outcome_probs` propagates the state distribution forward ``T``
  steps under a deterministic policy and returns P(delivered), P(dead),
  P(timeout), the expected (possibly truncated) episode length, the exact
  undiscounted T-step return ``J_T`` and the charging statistics. Nothing here
  is sampled, so it is the ground truth the Monte Carlo check compares against.
* :func:`random_policy_value` evaluates the uniform-random policy exactly.
* :func:`monte_carlo_episodes` rolls the *simulator* (never the model) so the
  gate can compare the two worlds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from rlbot.dp.value_iteration import policy_value_from_matrices

__all__ = [
    "OutcomeProbs",
    "exact_outcome_probs",
    "J_T",
    "random_policy_value",
    "monte_carlo_episodes",
]


@dataclass(frozen=True)
class OutcomeProbs:
    """Exact distribution of episode outcomes under one policy."""

    p_delivered: float
    p_dead: float
    p_timeout: float
    expected_length: float
    expected_return: float
    expected_charge_steps: float
    charged_probability: float

    def as_dict(self) -> dict[str, float]:
        return {
            "p_delivered": self.p_delivered,
            "p_dead": self.p_dead,
            "p_timeout": self.p_timeout,
            "expected_length": self.expected_length,
            "expected_return": self.expected_return,
            "expected_charge_steps": self.expected_charge_steps,
            "charged_probability": self.charged_probability,
        }


def exact_outcome_probs(model, policy, T: int | None = None) -> OutcomeProbs:
    """Propagate the start distribution ``T`` steps under ``policy``.

    Two compartments are tracked -- never charged and already charged -- so the
    charging statistics are exact as well. ``expected_return`` is the exact
    online (undiscounted, truncated) return ``J_T``; ``expected_length`` is
    ``E[min(T_episode, T)]``.
    """
    if T is None:
        T = 200
    T = int(T)
    dim = int(model.P.shape[0])
    policy = np.asarray(policy, dtype=np.int64)
    if policy.shape != (dim,):
        raise ValueError(f"policy must have shape ({dim},), got {policy.shape}")

    rows = np.arange(dim)
    P_pi = np.asarray(model.P, dtype=np.float64)[rows, policy]
    R_pi = np.asarray(model.R, dtype=np.float64)[rows, policy]

    delivered, dead = int(model.DELIVERED), int(model.DEAD)
    take = policy == 4
    charged_idx = np.flatnonzero(take)

    mu_never = np.asarray(model.start, dtype=np.float64).copy()
    mu_never[[delivered, dead]] = 0.0
    mu_charged = np.zeros(dim, dtype=np.float64)

    p_delivered = [0.0, 0.0]
    p_dead = [0.0, 0.0]
    expected_length = 0.0
    expected_return = 0.0
    charge_steps = 0.0

    for _ in range(T):
        live = mu_never + mu_charged
        expected_length += float(live.sum())
        expected_return += float(live @ R_pi)
        charge_steps += float(mu_never[charged_idx].sum()) if charged_idx.size else 0.0

        n_never = mu_never @ P_pi
        n_charged = mu_charged @ P_pi
        if charged_idx.size:
            moved = mu_never[charged_idx] @ P_pi[charged_idx]
            n_never = n_never - moved
            n_charged = n_charged + moved

        p_delivered[0] += float(n_never[delivered])
        p_delivered[1] += float(n_charged[delivered])
        p_dead[0] += float(n_never[dead])
        p_dead[1] += float(n_charged[dead])
        n_never[delivered] = n_never[dead] = 0.0
        n_charged[delivered] = n_charged[dead] = 0.0
        mu_never, mu_charged = n_never, n_charged

    p_timeout_never = float(mu_never.sum())
    p_timeout_charged = float(mu_charged.sum())
    return OutcomeProbs(
        p_delivered=float(p_delivered[0] + p_delivered[1]),
        p_dead=float(p_dead[0] + p_dead[1]),
        p_timeout=float(p_timeout_never + p_timeout_charged),
        expected_length=float(expected_length),
        expected_return=float(expected_return),
        expected_charge_steps=float(charge_steps),
        charged_probability=float(1.0 - (p_delivered[0] + p_dead[0] + p_timeout_never)),
    )


def J_T(model, policy, T: int | None = None) -> float:
    """Convenience wrapper: exact undiscounted T-step return under ``policy``."""
    return exact_outcome_probs(model, policy, T=T).expected_return


def random_policy_value(model, gamma: float | None = None) -> float:
    """Exact ``J_gamma`` of the uniform-random policy over the five actions."""
    from rlbot.config import load_config

    if gamma is None:
        gamma = float(load_config().dp.gamma)
    P_rand = np.asarray(model.P, dtype=np.float64).mean(axis=1)
    R_rand = np.asarray(model.R, dtype=np.float64).mean(axis=1)
    V = policy_value_from_matrices(model, P_rand, R_rand, gamma=float(gamma))
    return float(np.asarray(model.start, dtype=np.float64) @ V)


def monte_carlo_episodes(
    env,
    policy,
    n_episodes: int,
    seed: int | None = None,
) -> dict[str, object]:
    """Roll ``n_episodes`` from the SIMULATOR under a deterministic policy.

    ``env`` is a :class:`~rlbot.env.robot_env.RobotEnv`; the model is never used
    here. Returns counts, rates, the mean return with its standard error and the
    mean episode length.
    """
    if seed is not None:
        env.reseed(int(seed))
    policy = np.asarray(policy, dtype=np.int64)
    n_episodes = int(n_episodes)

    delivered = dead = timeout = 0
    returns = np.empty(n_episodes, dtype=np.float64)
    lengths = np.empty(n_episodes, dtype=np.int64)
    charged = np.zeros(n_episodes, dtype=bool)

    for episode in range(n_episodes):
        obs, _info = env.reset()
        total = 0.0
        steps = 0
        did_charge = False
        while True:
            action = int(policy[obs])
            if action == 4:
                did_charge = True
            obs, reward, terminated, truncated, info = env.step(action)
            total += float(reward)
            steps += 1
            if terminated or truncated:
                break
        outcome = info.get("outcome")
        if outcome == "delivered":
            delivered += 1
        elif outcome == "dead":
            dead += 1
        else:
            timeout += 1
        returns[episode] = total
        lengths[episode] = steps
        charged[episode] = did_charge

    p_delivered = delivered / n_episodes
    p_dead = dead / n_episodes
    p_timeout = timeout / n_episodes
    return {
        "n_episodes": n_episodes,
        "delivered": delivered,
        "dead": dead,
        "timeout": timeout,
        "p_delivered": p_delivered,
        "p_dead": p_dead,
        "p_timeout": p_timeout,
        "se_delivered": float(np.sqrt(p_delivered * (1.0 - p_delivered) / n_episodes)),
        "se_dead": float(np.sqrt(p_dead * (1.0 - p_dead) / n_episodes)),
        "mean_return": float(returns.mean()),
        "se_return": float(returns.std(ddof=1) / np.sqrt(n_episodes)),
        "mean_length": float(lengths.mean()),
        "se_length": float(lengths.std(ddof=1) / np.sqrt(n_episodes)),
        "charge_fraction": float(charged.mean()),
        "returns": returns,
        "lengths": lengths,
    }
