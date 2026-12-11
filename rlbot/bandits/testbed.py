"""Vectorised k-armed bandit testbed (Sutton & Barto, Reinforcement Learning:
An Introduction, 2nd ed., Ch. 2).

Everything is vectorised over ``runs`` independent problems, so arrays have
shape ``(runs, k)`` for q* and ``(runs,)`` for rewards. Two variants:

* stationary:  ``q*(a) ~ N(q_star_mean, q_star_sd^2)``, fixed for the episode;
* non-stationary (Exercise 2.5): all ``q*(a)`` start at 0 and every step each arm
  takes an independent random-walk increment ``N(0, walk_sd^2)``.

Reward noise is drawn from the testbed's own generator, so two testbeds created
with the same seed follow the SAME q* trajectory (the drift draws have the same
shape every step) even when the agents choose different actions. That is what
makes a within-study comparison fair.
"""

from __future__ import annotations

import numpy as np

__all__ = ["BanditTestbed"]


class BanditTestbed:
    """``runs`` independent k-armed bandit problems advanced in lockstep."""

    def __init__(
        self,
        k: int,
        runs: int,
        rng: np.random.Generator,
        *,
        nonstationary: bool = False,
        walk_sd: float = 0.01,
        q_star_sd: float = 1.0,
        reward_sd: float = 1.0,
        q_star_mean: float = 0.0,
    ) -> None:
        if k < 1 or runs < 1:
            raise ValueError(f"need k >= 1 and runs >= 1, got k={k}, runs={runs}")
        self.k = int(k)
        self.runs = int(runs)
        self.rng = rng
        self.nonstationary = bool(nonstationary)
        self.walk_sd = float(walk_sd)
        self.reward_sd = float(reward_sd)
        self.step_index = 0

        if self.nonstationary:
            # Exercise 2.5 starts every arm at 0 and lets it drift.
            self.q_star = np.zeros((self.runs, self.k), dtype=float)
        else:
            self.q_star = float(q_star_mean) + float(q_star_sd) * rng.standard_normal(
                (self.runs, self.k)
            )

    # -- read-only views --------------------------------------------------
    def best_q(self) -> np.ndarray:
        """``max_a q*(a)`` per run (the expected reward of an optimal action)."""
        return self.q_star.max(axis=1)

    def optimal_actions(self) -> np.ndarray:
        """argmax of the CURRENT q* (ties resolved by lowest index)."""
        return np.argmax(self.q_star, axis=1)

    def q_of(self, actions: np.ndarray) -> np.ndarray:
        """``q*`` of the chosen actions: the mean reward they will return."""
        actions = np.asarray(actions, dtype=np.int64)
        return self.q_star[np.arange(self.runs), actions]

    def is_optimal(self, actions: np.ndarray) -> np.ndarray:
        """Boolean mask: was each chosen action *an* optimal action?"""
        return np.isclose(self.q_of(actions), self.best_q())

    # -- dynamics ---------------------------------------------------------
    def pull(self, actions: np.ndarray) -> np.ndarray:
        """Pull one arm per run; returns rewards, then applies the drift.

        Order matters for reproducibility: reward is drawn from the q* the agent
        acted on, and only then does the non-stationary random walk move q*.
        """
        actions = np.asarray(actions, dtype=np.int64)
        if actions.shape != (self.runs,):
            raise ValueError(f"actions shape {actions.shape} != ({self.runs},)")
        mean = self.q_star[np.arange(self.runs), actions]
        rewards = mean + self.reward_sd * self.rng.standard_normal(self.runs)
        if self.nonstationary:
            self.q_star += self.walk_sd * self.rng.standard_normal((self.runs, self.k))
        self.step_index += 1
        return rewards
