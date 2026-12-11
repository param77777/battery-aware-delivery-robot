"""Vectorised bandit agents (Sutton & Barto, Ch. 2), implemented from scratch.

All agents act on ``runs`` independent problems at once: ``select`` returns an
integer array of shape ``(runs,)`` and ``update`` consumes the matching rewards.

RNG discipline: every agent receives a generator from :mod:`rlbot.seeding` on each
``select`` call, so no global random state is touched and each method inside a
study owns its own stream.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

__all__ = ["BanditAgent", "EpsilonGreedy", "UCB", "GradientBandit"]


def argmax_uniform_ties(scores: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """argmax with ties broken uniformly at random (vectorised over rows).

    The random draw is only made for rows that actually have ties, so the common
    case stays cheap and the RNG draw pattern is deterministic given the scores.
    """
    best = scores.max(axis=1, keepdims=True)
    is_best = scores == best
    actions = np.argmax(scores, axis=1)
    tied_rows = np.flatnonzero(is_best.sum(axis=1) > 1)
    if tied_rows.size:
        noise = rng.random((tied_rows.size, scores.shape[1]))
        actions[tied_rows] = np.argmax(np.where(is_best[tied_rows], noise, -np.inf), axis=1)
    return actions


class BanditAgent(ABC):
    """Common interface for the bandit methods."""

    name: str = "agent"

    def __init__(self, k: int, runs: int) -> None:
        self.k = int(k)
        self.runs = int(runs)
        self.t = 0  # number of updates applied
        self.Q = np.zeros((self.runs, self.k), dtype=float)
        self.N = np.zeros((self.runs, self.k), dtype=np.int64)

    @abstractmethod
    def select(self, rng: np.random.Generator) -> np.ndarray:
        """Choose one action per run."""

    @abstractmethod
    def update(self, actions: np.ndarray, rewards: np.ndarray) -> None:
        """Apply one reward observation per run."""

    # -- helpers ----------------------------------------------------------
    def _increment(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bump the visit counts and return the (row, action) index arrays."""
        rows = np.arange(self.runs)
        self.N[rows, actions] += 1
        return rows, actions

    def greedy_actions(self, rng: np.random.Generator) -> np.ndarray:
        """Current greedy action, ties broken uniformly at random."""
        return argmax_uniform_ties(self.Q, rng)

    def counts(self) -> np.ndarray:
        """Visit counts per arm, shape ``(runs, k)``."""
        return self.N.copy()


class EpsilonGreedy(BanditAgent):
    """epsilon-greedy with sample averages (``alpha=None``) or constant step size.

    ``q0=5, alpha=0.1, eps=0`` is the "optimistic initial values" method;
    ``alpha=0.1`` with ``eps=0.1`` is the "realistic" tracking variant.
    """

    def __init__(
        self,
        k: int,
        runs: int,
        eps: float = 0.1,
        q0: float = 0.0,
        alpha: float | None = None,
    ) -> None:
        super().__init__(k, runs)
        if not 0.0 <= eps <= 1.0:
            raise ValueError(f"eps must be in [0, 1], got {eps}")
        if alpha is not None and alpha <= 0.0:
            raise ValueError(f"alpha must be > 0 or None, got {alpha}")
        self.eps = float(eps)
        self.q0 = float(q0)
        self.alpha = alpha
        self.Q = np.full((self.runs, self.k), self.q0, dtype=float)
        self.name = f"eps={eps:g}" + (", sample-avg" if alpha is None else f", alpha={alpha:g}")

    def select(self, rng: np.random.Generator) -> np.ndarray:
        actions = self.greedy_actions(rng)
        if self.eps > 0.0:
            explore = rng.random(self.runs) < self.eps
            n_explore = int(explore.sum())
            if n_explore:
                actions[explore] = rng.integers(0, self.k, n_explore)
        return actions

    def update(self, actions: np.ndarray, rewards: np.ndarray) -> None:
        rows, cols = self._increment(actions)
        step = self.alpha if self.alpha is not None else 1.0 / self.N[rows, cols]
        self.Q[rows, cols] += step * (rewards - self.Q[rows, cols])
        self.t += 1


class UCB(BanditAgent):
    """Upper-confidence-bound action selection with sample-average values.

    ``A_t = argmax Q(a) + c sqrt(ln t / N(a))``; arms with ``N(a) = 0`` always win,
    so every arm is tried once before any arm is tried twice.
    """

    def __init__(self, k: int, runs: int, c: float = 2.0) -> None:
        super().__init__(k, runs)
        if c < 0.0:
            raise ValueError(f"c must be >= 0, got {c}")
        self.c = float(c)
        self.name = f"UCB c={c:g}"

    def select(self, rng: np.random.Generator) -> np.ndarray:
        untried = self.N == 0
        bonus = self.c * np.sqrt(np.log(max(self.t, 1)) / np.maximum(self.N, 1))
        scores = np.where(untried, np.inf, self.Q + bonus)
        return argmax_uniform_ties(scores, rng)

    def update(self, actions: np.ndarray, rewards: np.ndarray) -> None:
        rows, cols = self._increment(actions)
        self.Q[rows, cols] += (rewards - self.Q[rows, cols]) / self.N[rows, cols]
        self.t += 1


class GradientBandit(BanditAgent):
    """Softmax preference method with an optional running-average baseline.

    Without a baseline the reward scale matters, which is why the study that uses
    it shifts q* upward (``q_mean_shift`` in the config).
    """

    def __init__(self, k: int, runs: int, alpha: float, baseline: bool = True) -> None:
        super().__init__(k, runs)
        if alpha <= 0.0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        self.alpha = float(alpha)
        self.baseline = bool(baseline)
        self.H = np.zeros((self.runs, self.k), dtype=float)
        self.r_bar = np.zeros(self.runs, dtype=float)
        self.name = f"gradient alpha={alpha:g}" + (", baseline" if baseline else ", no baseline")

    def probabilities(self) -> np.ndarray:
        """Softmax over the current preferences, shape ``(runs, k)``."""
        shifted = self.H - self.H.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def select(self, rng: np.random.Generator) -> np.ndarray:
        cdf = np.cumsum(self.probabilities(), axis=1)
        draws = rng.random(self.runs)
        actions = (draws[:, None] >= cdf).sum(axis=1)
        return np.clip(actions, 0, self.k - 1).astype(np.int64)

    def update(self, actions: np.ndarray, rewards: np.ndarray) -> None:
        self.t += 1
        if self.baseline:
            self.r_bar += (rewards - self.r_bar) / self.t
            advantage = rewards - self.r_bar
        else:
            advantage = rewards
        probs = self.probabilities()
        onehot = np.zeros_like(self.H)
        onehot[np.arange(self.runs), actions] = 1.0
        self.H += self.alpha * advantage[:, None] * (onehot - probs)
        self.N[np.arange(self.runs), actions] += 1
