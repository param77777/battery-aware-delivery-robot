"""Tabular agents for the robot task (Stage B rewrite; ISSUES.md #16).

Common interface (every agent):

* ``begin_episode(i)``   set epsilon from the agent's :class:`EpsilonSchedule`.
* ``select_action(s)``   epsilon-greedy; greedy ties broken by LOWEST index.
* ``update(s, a, r, s2, *, terminated, truncated, next_action=None)``
  ``terminated`` = a true terminal (delivery or death): the target uses 0
  after it. ``truncated`` = the time limit: the target BOOTSTRAPS from
  ``s2`` (``max Q[s2]`` off-policy, ``Q[s2, next_action]`` on-policy), because
  the robot's world did not end, only the episode did.
* ``end_episode()``      clear per-episode buffers (flushes happen in ``update``).
* ``greedy_policy()``    int64 array of length ``n_states``: lowest-index argmax
  of Q per state. With ``n_states = 582`` it can be passed straight to
  :func:`rlbot.dp.value_iteration.policy_value` (exact evaluation).
* ``q`` (the Q table, same object as ``Q``) and ``memory_bytes()``.

Old names still work: ``choose_action`` (= select_action), ``train_step(s, a,
r, s2, terminated, next_action=)`` (= update with truncated False),
``reset_episode`` (= end_episode), ``planning_step()`` (one planning update).

Exploration is NEVER taken from the config implicitly: the constructor's
``epsilon`` is used unless an explicit ``epsilon_schedule`` is passed (bug 1).
Initial Q defaults to 0 (bug 3). The Dyna model keeps counts
``N[s, a, s']`` and the mean reward per outcome and samples ``s'`` in
proportion to the counts (bug 4).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from rlbot.config import Config

__all__ = [
    "EpsilonSchedule",
    "BaseTabularAgent",
    "FirstVisitMonteCarlo",
    "Sarsa",
    "QLearning",
    "NStepSarsa",
    "DynaQ",
    "DynaQPlus",
    "STDyna",
    "TERMINAL",
]

TERMINAL = -1      # successor id for a true terminal in the Dyna model


def _parse_region_radius(raw: Any) -> int | str:
    """Amendment 1: ``none`` keeps surprised pairs; an int is a Manhattan radius."""
    if isinstance(raw, str) and raw.strip().lower() == "none":
        return "none"
    return int(raw)
_EMPTY = -2        # unused successor slot
_K_SLOTS = 16      # successor slots per (s, a); the exact model needs <= 7 per scenario


@dataclass(frozen=True)
class EpsilonSchedule:
    """``fixed``: epsilon = start forever. ``decay``: linear start -> end, reaching
    ``end`` exactly at episode index ``episodes`` and staying there."""

    kind: str
    start: float
    end: float
    episodes: int

    @classmethod
    def fixed(cls, epsilon: float) -> "EpsilonSchedule":
        return cls("fixed", float(epsilon), float(epsilon), 1)

    @classmethod
    def decay(cls, start: float, end: float, episodes: int) -> "EpsilonSchedule":
        if int(episodes) < 1:
            raise ValueError("decay episodes must be >= 1")
        return cls("decay", float(start), float(end), int(episodes))

    @classmethod
    def from_config(cls, cfg: Config, kind: str | None = None, epsilon: float | None = None,
                    episodes: int | None = None) -> "EpsilonSchedule":
        kind = str(kind or cfg.rl.epsilon_schedule)
        if kind == "fixed":
            return cls.fixed(float(cfg.rl.epsilon if epsilon is None else epsilon))
        if kind == "decay":
            dec = cfg.rl.decaying_epsilon
            return cls.decay(float(dec.start), float(dec.end), int(dec.episodes if episodes is None else episodes))
        raise ValueError(f"unknown epsilon schedule {kind!r}")

    def value(self, episode: int) -> float:
        if self.kind == "fixed":
            return self.start
        frac = min(1.0, max(0, int(episode)) / self.episodes)
        return self.start + (self.end - self.start) * frac


class BaseTabularAgent:
    """Shared epsilon-greedy machinery and the common interface."""

    name = "base"

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        *,
        gamma: float = 0.99,
        alpha: float = 0.1,
        initial_q: float = 0.0,
        epsilon: float = 0.1,
        epsilon_schedule: EpsilonSchedule | None = None,
        rng: np.random.Generator | None = None,
        cfg: Config | None = None,
        epsilon_min: float | None = None,      # accepted for backwards compatibility; unused
        epsilon_decay: float | None = None,    # accepted for backwards compatibility; unused
        exploration: str = "epsilon",
        ucb_c: float | None = None,
    ) -> None:
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.initial_q = float(initial_q)
        self.cfg = cfg
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.schedule = epsilon_schedule if epsilon_schedule is not None else EpsilonSchedule.fixed(epsilon)
        self.episode_index = 0
        self.epsilon = self.schedule.value(0)
        self.Q = np.full((self.n_states, self.n_actions), self.initial_q, dtype=np.float64)
        self.real_steps = 0
        self.planning_updates = 0
        self.exploration = str(exploration)
        if ucb_c is None and cfg is not None:
            ucb_c = float(cfg.rl.ucb_c)
        self.ucb_c = float(2.0 if ucb_c is None else ucb_c)
        self.n_sa = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.n_s = np.zeros(self.n_states, dtype=np.float64)

    # -- interface ---------------------------------------------------------
    @property
    def q(self) -> np.ndarray:
        return self.Q

    def begin_episode(self, episode_index: int = 0) -> None:
        self.episode_index = int(episode_index)
        self.epsilon = self.schedule.value(self.episode_index)

    def _record_visit(self, state: int, action: int) -> None:
        s, a = int(state), int(action)
        if 0 <= s < self.n_states and 0 <= a < self.n_actions:
            self.n_sa[s, a] += 1.0
            self.n_s[s] += 1.0

    def _ucb_action(self, state: int) -> int:
        s = int(state)
        untried = np.flatnonzero(self.n_sa[s] == 0.0)
        if untried.size:
            return int(untried[0])
        ns = float(self.n_s[s])
        bonus = self.ucb_c * np.sqrt(np.log(ns + 1.0) / np.maximum(self.n_sa[s], 1.0))
        return int(np.argmax(self.Q[s] + bonus))

    def select_action(self, state: int) -> int:
        if self.exploration == "ucb":
            return self._ucb_action(int(state))
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.Q[int(state)]))

    def choose_action(self, state: int, *, force_random: bool = False) -> int:
        if force_random:
            return int(self.rng.integers(self.n_actions))
        return self.select_action(state)

    def update(self, state: int, action: int, reward: float, next_state: int, *,
               terminated: bool, truncated: bool = False, next_action: int | None = None) -> None:
        raise NotImplementedError

    def train_step(self, state: int, action: int, reward: float, next_state: int, terminated: bool,
                   *, next_action: int | None = None, truncated: bool = False) -> None:
        self.update(state, action, reward, next_state, terminated=terminated, truncated=truncated,
                    next_action=next_action)

    def end_episode(self) -> None:
        """Clear per-episode buffers (subclasses extend)."""

    def reset_episode(self) -> None:
        self.end_episode()

    def greedy_policy(self) -> np.ndarray:
        """Lowest-index argmax of Q per state (int64, length ``n_states``)."""
        return np.argmax(self.Q, axis=1).astype(np.int64)

    def memory_bytes(self) -> int:
        return int(self.Q.nbytes)

    # -- helpers -----------------------------------------------------------
    def _max_q(self, state: int) -> float:
        return float(self.Q[state].max())

    def _onpolicy_bootstrap(self, next_state: int, next_action: int | None, terminated: bool) -> float:
        if terminated:
            return 0.0
        if next_action is None:
            raise ValueError("SARSA requires the action selected for next_state (also on truncation)")
        return float(self.Q[int(next_state), int(next_action)])


class QLearning(BaseTabularAgent):
    """Off-policy TD control."""

    name = "qlearn"

    def update(self, state, action, reward, next_state, *, terminated, truncated=False, next_action=None):
        self.real_steps += 1
        self._record_visit(state, action)
        target = float(reward) if terminated else float(reward) + self.gamma * self._max_q(int(next_state))
        q = self.Q[int(state), int(action)]
        self.Q[int(state), int(action)] = q + self.alpha * (target - q)


class Sarsa(BaseTabularAgent):
    """On-policy TD control; on truncation it bootstraps from Q(s', a') with a' selected by the runner."""

    name = "sarsa"

    def update(self, state, action, reward, next_state, *, terminated, truncated=False, next_action=None):
        self.real_steps += 1
        self._record_visit(state, action)
        target = float(reward) + self.gamma * self._onpolicy_bootstrap(next_state, next_action, terminated)
        q = self.Q[int(state), int(action)]
        self.Q[int(state), int(action)] = q + self.alpha * (target - q)


class NStepSarsa(BaseTabularAgent):
    """n-step SARSA (Sutton & Barto 2nd ed., Section 7.2).

    The buffer holds (S_t, A_t, R_{t+1}). When it holds ``n`` items, the oldest
    gets ``G = sum_i gamma^i R + gamma^n Q(S_{t+n}, A_{t+n})``. At the end of an
    episode every remaining item is flushed with the truncated sum plus
    ``gamma^h Q(s', a')`` on truncation, or nothing on termination. Each G is
    computed at its own update time (S&B order), so a buffered pair updated
    earlier in the flush can affect a later bootstrap.
    """

    name = "nstep"

    def __init__(self, *args: Any, n_steps: int = 4, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if int(n_steps) < 1:
            raise ValueError("n_steps must be >= 1")
        self.n_steps = int(n_steps)
        self._S: list[int] = []
        self._A: list[int] = []
        self._R: list[float] = []

    def end_episode(self) -> None:
        self._S.clear()
        self._A.clear()
        self._R.clear()

    def _apply(self, j: int, boot: float) -> None:
        G = 0.0
        L = len(self._R)
        for i in range(L - 1, j - 1, -1):
            G = self._R[i] + self.gamma * G
        G += (self.gamma ** (L - j)) * boot
        s, a = self._S[j], self._A[j]
        self.Q[s, a] += self.alpha * (G - self.Q[s, a])

    def update(self, state, action, reward, next_state, *, terminated, truncated=False, next_action=None):
        self.real_steps += 1
        self._record_visit(state, action)
        if not terminated and next_action is None:
            raise ValueError("n-step SARSA requires the action selected for next_state (also on truncation)")
        self._S.append(int(state))
        self._A.append(int(action))
        self._R.append(float(reward))
        if terminated or truncated:
            while self._R:
                boot = 0.0 if terminated else float(self.Q[int(next_state), int(next_action)])
                self._apply(0, boot)
                self._S.pop(0)
                self._A.pop(0)
                self._R.pop(0)
            return
        if len(self._R) == self.n_steps:
            self._apply(0, float(self.Q[int(next_state), int(next_action)]))
            self._S.pop(0)
            self._A.pop(0)
            self._R.pop(0)


class FirstVisitMonteCarlo(BaseTabularAgent):
    """Constant-alpha FIRST-visit Monte Carlo control.

    The episode return is accumulated backwards from 0 on termination or from
    ``Q(s_T, a_T)`` (``max Q(s_T)`` if no next action is given) on truncation,
    i.e. a truncated episode is completed with the current estimate.
    (The pre-Stage-B version iterated in reverse with a "seen" set, which is
    LAST-visit MC; ISSUES.md #16.)
    """

    name = "mc"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._episode_trace: list[tuple[int, int, float]] = []

    def end_episode(self) -> None:
        self._episode_trace.clear()

    def update(self, state, action, reward, next_state, *, terminated, truncated=False, next_action=None):
        self.real_steps += 1
        self._record_visit(state, action)
        self._episode_trace.append((int(state), int(action), float(reward)))
        if not (terminated or truncated):
            return
        if terminated:
            G = 0.0
        elif next_action is not None:
            G = float(self.Q[int(next_state), int(next_action)])
        else:
            G = self._max_q(int(next_state))
        first: dict[tuple[int, int], int] = {}
        for t, (s, a, _r) in enumerate(self._episode_trace):
            first.setdefault((s, a), t)
        for t in range(len(self._episode_trace) - 1, -1, -1):
            s, a, r = self._episode_trace[t]
            G = r + self.gamma * G
            if first[(s, a)] == t:
                self.Q[s, a] += self.alpha * (G - self.Q[s, a])
        self._episode_trace.clear()


class DynaQ(BaseTabularAgent):
    """Dyna-Q (S&B Section 8.2) with a count-based stochastic model.

    Model arrays, indexed by a compact pair id assigned on first visit:
    ``_succ[i, k]`` successor state (``TERMINAL`` for a true terminal),
    ``_cnt[i, k]`` count, ``_rsum[i, k]`` reward sum, so planning samples
    ``s'`` with probability ``N(s,a,s') / N(s,a)`` and uses the mean reward of
    that outcome. Visited pairs live in ``_vs/_va[:n_visited_pairs]``
    (appended once, never rebuilt). Planning draws all ``n_planning`` pair
    indices and successor uniforms in two vectorised calls, then applies the
    updates sequentially (S&B semantics).
    """

    name = "dyna"

    def __init__(self, *args: Any, n_planning: int = 20, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.n_planning = int(n_planning)
        cap = self.n_states * self.n_actions
        self._pair = np.full((self.n_states, self.n_actions), -1, dtype=np.int64)
        self._vs = np.zeros(cap, dtype=np.int64)
        self._va = np.zeros(cap, dtype=np.int64)
        self._succ = np.full((cap, _K_SLOTS), _EMPTY, dtype=np.int64)
        self._cnt = np.zeros((cap, _K_SLOTS), dtype=np.float64)
        self._rsum = np.zeros((cap, _K_SLOTS), dtype=np.float64)
        self._nsucc = np.zeros(cap, dtype=np.int64)
        self.n_visited_pairs = 0

    # -- model -------------------------------------------------------------
    def _pair_id(self, state: int, action: int) -> int:
        i = int(self._pair[state, action])
        if i < 0:
            i = self.n_visited_pairs
            self._pair[state, action] = i
            self._vs[i] = state
            self._va[i] = action
            self.n_visited_pairs += 1
        return i

    def model_update(self, state: int, action: int, reward: float, next_state: int, terminated: bool) -> int:
        i = self._pair_id(int(state), int(action))
        key = TERMINAL if terminated else int(next_state)
        n = int(self._nsucc[i])
        row = self._succ[i]
        for k in range(n):
            if row[k] == key:
                break
        else:
            if n >= _K_SLOTS:
                raise RuntimeError(f"more than {_K_SLOTS} successors observed for pair ({state},{action})")
            k = n
            row[k] = key
            self._nsucc[i] = n + 1
        self._cnt[i, k] += 1.0
        self._rsum[i, k] += float(reward)
        return i

    def model_counts_for(self, state: int, action: int) -> dict[Any, float]:
        i = int(self._pair[int(state), int(action)])
        if i < 0:
            return {}
        out: dict[Any, float] = {}
        for k in range(int(self._nsucc[i])):
            if self._cnt[i, k] > 0:
                key = int(self._succ[i, k])
                out["terminal" if key == TERMINAL else key] = float(self._cnt[i, k])
        return out

    def model_mean_reward(self, state: int, action: int, next_state: Any) -> float:
        i = int(self._pair[int(state), int(action)])
        key = TERMINAL if next_state == "terminal" else int(next_state)
        for k in range(int(self._nsucc[i])):
            if int(self._succ[i, k]) == key:
                return float(self._rsum[i, k] / self._cnt[i, k])
        raise KeyError((state, action, next_state))

    # -- planning ----------------------------------------------------------
    def _bonus(self, pairs: np.ndarray) -> np.ndarray | None:
        return None

    def plan(self, n: int) -> None:
        nv = self.n_visited_pairs
        if n <= 0 or nv == 0:
            return
        idx = self.rng.integers(nv, size=n)
        u = self.rng.random(n)
        cnt = self._cnt[idx]
        cum = np.cumsum(cnt, axis=1)
        k = np.minimum((cum <= (u * cum[:, -1])[:, None]).sum(axis=1), _K_SLOTS - 1)
        rows = np.arange(n)
        succ = self._succ[idx, k]
        rew = self._rsum[idx, k] / cnt[rows, k]
        bonus = self._bonus(idx)
        if bonus is not None:
            rew = rew + bonus
        Q = self.Q
        g = self.gamma
        alpha = self.alpha
        trace_hook = getattr(self, "planning_trace_hook", None)
        for j, (s, a, s2, r) in enumerate(zip(self._vs[idx].tolist(), self._va[idx].tolist(), succ.tolist(), rew.tolist())):
            target = r if s2 == TERMINAL else r + g * Q[s2].max()
            q = Q[s, a]
            Q[s, a] = q + alpha * (target - q)
            if trace_hook is not None:
                pair_id = int(idx[j])
                slots = int(self._nsucc[pair_id])
                total = float(self._cnt[pair_id, :slots].sum())
                trace_hook({
                    "backup": j + 1, "batch_size": int(n),
                    "model_pair_count": int(nv), "pair_id": pair_id,
                    "state": int(s), "action": int(a), "next_state": int(s2),
                    "reward_used": float(r), "q_before": float(q),
                    "target": float(target), "q_after": float(Q[s, a]),
                    "alpha": float(alpha), "gamma": float(g),
                    "successor_uniform": float(u[j]),
                    "selected_probability": float(self._cnt[pair_id, int(k[j])] / total),
                    "synthetic_placeholder": bool(getattr(self, "_fake", np.zeros(0, dtype=bool))[pair_id])
                    if hasattr(self, "_fake") else False,
                    "outcomes": [{"state": int(self._succ[pair_id, t]),
                                  "count": float(self._cnt[pair_id, t]),
                                  "probability": float(self._cnt[pair_id, t] / total)}
                                 for t in range(slots)],
                })
        self.planning_updates += n

    def planning_step(self, **_ignored: Any) -> None:
        """One planning update (backwards-compatible name)."""
        self.plan(1)

    # -- learning ----------------------------------------------------------
    def update(self, state, action, reward, next_state, *, terminated, truncated=False, next_action=None):
        self.real_steps += 1
        self._record_visit(state, action)
        s, a = int(state), int(action)
        target = float(reward) if terminated else float(reward) + self.gamma * self._max_q(int(next_state))
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])
        self.model_update(s, a, reward, next_state, terminated)
        self.plan(self.n_planning)

    def memory_bytes(self) -> int:
        return int(self.Q.nbytes + self._pair.nbytes + self._vs.nbytes + self._va.nbytes + self._succ.nbytes
                   + self._cnt.nbytes + self._rsum.nbytes + self._nsucc.nbytes)


class DynaQPlus(DynaQ):
    """Dyna-Q+ (S&B Section 8.3): planning reward ``r + kappa * sqrt(tau)``.

    ``tau`` = real steps since the pair was last tried. When a state is first
    visited, every action not yet tried there is entered in the model as a
    self-loop with reward 0 (S&B footnote); its tau counts from that moment.
    The first real try of such an action replaces the fake entry.
    """

    name = "dynaplus"

    def __init__(self, *args: Any, kappa: float = 0.01, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.kappa = float(kappa)
        self.time_step = 0
        self._last = np.zeros(self.n_states * self.n_actions, dtype=np.float64)
        self._fake = np.zeros(self.n_states * self.n_actions, dtype=bool)
        self._seen_state = np.zeros(self.n_states, dtype=bool)

    def _bonus(self, pairs: np.ndarray) -> np.ndarray | None:
        if self.kappa == 0.0:
            return None
        return self.kappa * np.sqrt(np.maximum(self.time_step - self._last[pairs], 0.0))

    def tau(self, state: int, action: int) -> float:
        i = int(self._pair[int(state), int(action)])
        return float(self.time_step - self._last[i]) if i >= 0 else float("nan")

    def planning_bonus(self, state: int, action: int) -> float:
        """``kappa * sqrt(tau)`` used on the next planning update of this pair."""
        i = int(self._pair[int(state), int(action)])
        if i < 0:
            return 0.0
        return float(self.kappa * np.sqrt(max(self.time_step - self._last[i], 0.0)))

    def model_update(self, state, action, reward, next_state, terminated):
        self.time_step += 1
        s, a = int(state), int(action)
        if not self._seen_state[s]:
            self._seen_state[s] = True
            for b in range(self.n_actions):
                if b != a and self._pair[s, b] < 0:
                    j = self._pair_id(s, b)
                    self._succ[j, 0] = s
                    self._cnt[j, 0] = 1.0
                    self._rsum[j, 0] = 0.0
                    self._nsucc[j] = 1
                    self._fake[j] = True
                    self._last[j] = self.time_step
        i = self._pair_id(s, a)
        if self._fake[i]:
            self._succ[i, :] = _EMPTY
            self._cnt[i, :] = 0.0
            self._rsum[i, :] = 0.0
            self._nsucc[i] = 0
            self._fake[i] = False
        self._last[i] = self.time_step
        return super().model_update(s, a, reward, next_state, terminated)

    def memory_bytes(self) -> int:
        return int(super().memory_bytes() + self._last.nbytes + self._fake.nbytes + self._seen_state.nbytes)


class STDyna(DynaQPlus):
    """Surprise-triggered Dyna-Q: a small extension of Dyna-Q+ (S&B Ch. 8).

    Surprise comes from the agent's own counts, never from the true P. Global
    EMAs ``f`` / ``b`` raise a single alert; on the rising edge the local region
    R is frozen, counts in R are scaled (never deleted), and planning uses
    ``kappa * sqrt(tau)`` only inside R until the alert clears. With the alert
    off the agent is plain Dyna-Q.
    """

    name = "stdyna"

    def __init__(
        self,
        *args: Any,
        state_cells: tuple[tuple[int, int], ...] | None = None,
        n_levels: int | None = None,
        n_carry: int | None = None,
        surprise_threshold: float | None = None,
        local_radius: int | str | None = None,
        epsilon_boost: float | None = None,
        boost_decay_episodes: int | None = None,
        warmup_episodes: int | None = None,
        forget: bool = True,
        local_bonus: bool | None = None,
        epsilon_boost_on: bool = True,
        weak_global_kappa: float | None = None,
        global_bonus_enabled: bool | None = None,
        transition_baseline: Any = None,
        oracle_trigger: bool = False,
        oracle_episode: int | None = None,
        oracle_region: np.ndarray | None = None,
        change_episode: int | None = None,
        **kwargs: Any,
    ) -> None:
        if transition_baseline is not None:
            raise TypeError(
                "ST-Dyna must not receive the true transition matrix or scenario dynamics"
            )
        cfg_obj = kwargs.get("cfg")
        if "kappa" not in kwargs and cfg_obj is not None:
            kwargs["kappa"] = float(cfg_obj.st_dyna.kappa)
        super().__init__(*args, **kwargs)
        st = getattr(self.cfg, "st_dyna", None) if self.cfg is not None else None

        def _st(name: str, default: Any) -> Any:
            return default if st is None else getattr(st, name, default)

        self.n_sa_min = int(_st("n_sa_min", 3))
        self.prior = float(_st("prior_count", 0.1))
        self.K = int(_st("n_outcomes_max", 7))
        self.clip = float(_st("surprise_clip", 6.0))
        self.ema_fast = float(_st("ema_fast", 0.05))
        self.ema_slow = float(_st("ema_slow", 0.002))
        self.ema_local = float(_st("ema_local", 0.3))
        self.theta = float(surprise_threshold if surprise_threshold is not None else _st("theta", 0.5))
        self.theta_local_mult = float(_st("theta_local_mult", 2.0))
        self.alert_on_consecutive = int(_st("alert_on_consecutive", 10))
        self.alert_off_consecutive = int(_st("alert_off_consecutive", 50))
        self.release_ratio = float(_st("release_ratio", 0.5))
        self.warmup_episodes = int(warmup_episodes if warmup_episodes is not None else _st("warmup_episodes", 500))
        if local_radius is not None:
            radius_raw = local_radius
        elif _st("region_mode", None) not in (None, ""):
            radius_raw = _st("region_mode", 2)
        else:
            radius_raw = _st("local_radius", 2)
        self.local_radius = _parse_region_radius(radius_raw)
        self.forget_scale = float(_st("forget_scale", 0.2))
        self.epsilon_boost = float(epsilon_boost if epsilon_boost is not None else _st("epsilon_boost", 0.3))
        default_boost = int(_st("boost_decay_episodes", _st("epsilon_boost_episodes", 500)))
        self.boost_decay_episodes = int(boost_decay_episodes if boost_decay_episodes is not None else default_boost)
        self.forget = bool(forget)
        self.local_bonus = bool(_st("local_bonus", True) if local_bonus is None else local_bonus)
        self.epsilon_boost_on = bool(epsilon_boost_on)
        self.weak_global_kappa = float(
            _st("weak_global_kappa", 0.0) if weak_global_kappa is None else weak_global_kappa
        )
        if global_bonus_enabled is not None:
            self.global_bonus_enabled = bool(global_bonus_enabled)
        else:
            flag = _st("weak_global_bonus", None)
            if flag is None:
                self.global_bonus_enabled = self.weak_global_kappa != 0.0
            else:
                self.global_bonus_enabled = bool(flag)
        self.trace_enabled = bool(_st("trace_enabled", True))
        self.state_cells = state_cells
        if self.cfg is not None:
            self.n_levels = int(self.cfg.battery.n_levels if n_levels is None else n_levels)
            self.n_carry = int(self.cfg.env.n_carry if n_carry is None else n_carry)
            self.n_env_states = int(self.cfg.env.n_states)
        else:
            self.n_levels = 10 if n_levels is None else int(n_levels)
            self.n_carry = 2 if n_carry is None else int(n_carry)
            self.n_env_states = int(self.n_states)

        self.f = 0.0
        self.b = 0.0
        self._e_sa = np.zeros((self.n_states, self.n_actions), dtype=np.float64)
        self.alert = False
        self._high_steps = 0
        self._low_steps = 0
        self.region_pairs = np.zeros((self.n_states, self.n_actions), dtype=bool)
        self.alert_log: list[dict[str, Any]] = []
        self._open_alert: dict[str, Any] | None = None
        self.forgetting_events = 0
        self.f_by_episode: list[float] = []
        self.b_by_episode: list[float] = []
        self.z_mean_by_episode: list[float] = []
        self.fb_by_episode: list[float] = []
        self._z_sum = 0.0
        self._z_n = 0
        self.boost_start_episode: int | None = None
        self._base_eps = self.epsilon
        self.last_z: float | None = None
        self.oracle_trigger = bool(oracle_trigger if oracle_trigger else _st("oracle_trigger", False))
        default_change = int(self.cfg.scenarios.change_episode) if self.cfg is not None else 5000
        self.oracle_episode = int(oracle_episode if oracle_episode is not None else default_change)
        self.oracle_region = oracle_region
        self._oracle_fired = False
        self.change_episode = int(change_episode if change_episode is not None else default_change)
        self.max_fb_after_change = float("-inf")
        self.longest_high_run = 0
        self._high_run_now = 0
        self.try20_right: list[dict[str, Any]] = []

    def begin_episode(self, episode_index: int = 0) -> None:
        super().begin_episode(episode_index)
        self._base_eps = self.epsilon
        self._apply_boost_epsilon()
        self._maybe_oracle()
        if self.trace_enabled:
            self.f_by_episode.append(float(self.f))
            self.b_by_episode.append(float(self.b))

    def _maybe_oracle(self) -> None:
        if not self.oracle_trigger or self._oracle_fired:
            return
        if int(self.episode_index) < int(self.oracle_episode):
            return
        region = self.oracle_region
        if region is None:
            region = np.zeros((self.n_states, self.n_actions), dtype=bool)
        self._oracle_fired = True
        self._raise_alert(0, region=np.asarray(region, dtype=bool))

    def _apply_boost_epsilon(self) -> None:
        if not self.epsilon_boost_on or self.boost_start_episode is None:
            return
        elapsed = int(self.episode_index) - int(self.boost_start_episode)
        decay = max(1, self.boost_decay_episodes)
        if elapsed >= decay:
            if not self.alert:
                self.boost_start_episode = None
            return
        self.epsilon = self.epsilon_boost + (self._base_eps - self.epsilon_boost) * (elapsed / decay)

    def _surprise_z(self, state: int, action: int, next_state: int, terminated: bool) -> float | None:
        i = int(self._pair[int(state), int(action)])
        if i < 0:
            return None
        n_succ = int(self._nsucc[i])
        n_sa = float(self._cnt[i, :n_succ].sum()) if n_succ else 0.0
        if n_sa < self.n_sa_min:
            return None
        key = TERMINAL if terminated else int(next_state)
        n_sasp = 0.0
        for k in range(n_succ):
            if int(self._succ[i, k]) == key:
                n_sasp = float(self._cnt[i, k])
                break
        p_hat = (n_sasp + self.prior) / (n_sa + self.prior * self.K)
        z = -float(np.log(p_hat))
        if z > self.clip:
            z = self.clip
        return z

    def _active_global_kappa(self) -> float:
        if not self.global_bonus_enabled:
            return 0.0
        return float(self.weak_global_kappa)

    def _expand_region(self, trigger_state: int) -> np.ndarray:
        local_cut = self.theta_local_mult * self.theta
        surprised = (self._e_sa - self.b) > local_cut
        if self.local_radius == "none":
            return surprised
        radius = int(self.local_radius)
        if self.state_cells is None:
            # Synthetic tests have no map. Mark every action of a surprised state
            # and of the triggering state, which is the pre-map behaviour.
            region = surprised.copy()
            seeds = set(int(s) for s in np.flatnonzero(surprised.any(axis=1)))
            seeds.add(int(trigger_state))
            for state in seeds:
                if 0 <= state < self.n_states:
                    region[state, :] = True
            return region
        from rlbot.env.grid import manhattan
        from rlbot.env.robot_env import decode

        n_env = min(self.n_env_states, self.n_states, len(self.state_cells) * self.n_levels * self.n_carry)
        seed_xy: list[tuple[int, int]] = []
        for state in np.flatnonzero(surprised.any(axis=1)):
            state = int(state)
            if 0 <= state < n_env:
                cell, _, _ = decode(state, n_levels=self.n_levels, n_carry=self.n_carry)
                seed_xy.append(self.state_cells[cell])
        region = np.zeros_like(surprised)
        if not seed_xy:
            return region
        seeds = set(seed_xy)
        for state in range(n_env):
            cell, _, _ = decode(state, n_levels=self.n_levels, n_carry=self.n_carry)
            xy = self.state_cells[cell]
            if any(manhattan(xy, other) <= radius for other in seeds):
                region[state, :] = True
        return region

    def _scale_region(self) -> None:
        scale = self.forget_scale
        states, actions = np.nonzero(self.region_pairs)
        for state, action in zip(states.tolist(), actions.tolist()):
            i = int(self._pair[int(state), int(action)])
            if i < 0:
                continue
            self._cnt[i] *= scale
            self._rsum[i] *= scale

    def model_update(self, state, action, reward, next_state, terminated):
        """Dyna-Q model unless the hybrid global Dyna-Q+ bonus is on.

        Fake untried-action self-loops are Dyna-Q+ behaviour. With the detector
        inert they change the planning support and the agent RNG draw order, so
        ST-Dyna would not match Dyna-Q on the same seed.
        """
        if self.global_bonus_enabled:
            return DynaQPlus.model_update(self, state, action, reward, next_state, terminated)
        self.time_step += 1
        i = self._pair_id(int(state), int(action))
        self._last[i] = self.time_step
        return DynaQ.model_update(self, state, action, reward, next_state, terminated)

    def _raise_alert(self, trigger_state: int, region: np.ndarray | None = None) -> None:
        self.alert = True
        self.region_pairs = np.asarray(region, dtype=bool) if region is not None else self._expand_region(trigger_state)
        if self.forget:
            self._scale_region()
            self.forgetting_events += 1
        if self.epsilon_boost_on:
            self.boost_start_episode = int(self.episode_index)
            self.epsilon = self.epsilon_boost
        region_states = np.flatnonzero(self.region_pairs.any(axis=1)).astype(np.int64)
        region_pair_ids = np.flatnonzero(self.region_pairs).astype(np.int64)
        self._open_alert = {
            "start_step": int(self.real_steps),
            "start_episode": int(self.episode_index),
            "end_step": -1,
            "end_episode": -1,
            "region_size": int(self.region_pairs.sum()),
            "region_states": region_states,
            "region_pairs": region_pair_ids,
        }
        self.alert_log.append(self._open_alert)

    def _clear_alert(self) -> None:
        if self._open_alert is not None:
            self._open_alert["end_step"] = int(self.real_steps)
            self._open_alert["end_episode"] = int(self.episode_index)
        self.alert = False
        self.region_pairs[:] = False
        self._open_alert = None
        self._high_steps = 0
        self._low_steps = 0

    def _step_detector(self, z: float | None, trigger_state: int) -> None:
        if z is not None:
            self.f = (1.0 - self.ema_fast) * self.f + self.ema_fast * z
            if not self.alert:
                self.b = (1.0 - self.ema_slow) * self.b + self.ema_slow * z
        if self.episode_index < self.warmup_episodes:
            self._high_steps = 0
            self._low_steps = 0
            return
        diff = self.f - self.b
        if diff > self.theta:
            self._high_steps += 1
            self._low_steps = 0
        elif diff < self.theta * self.release_ratio:
            self._low_steps += 1
            self._high_steps = 0
        else:
            self._high_steps = 0
            self._low_steps = 0
        if (
            not self.alert
            and self.episode_index >= self.warmup_episodes
            and self._high_steps >= self.alert_on_consecutive
        ):
            self._raise_alert(trigger_state)
        elif self.alert and self._low_steps >= self.alert_off_consecutive:
            self._clear_alert()

    def end_episode(self) -> None:
        if self.trace_enabled:
            if self._z_n > 0:
                self.z_mean_by_episode.append(self._z_sum / self._z_n)
            else:
                self.z_mean_by_episode.append(float("nan"))
            self.fb_by_episode.append(float(self.f - self.b))
            self._z_sum = 0.0
            self._z_n = 0

    def _bonus(self, pairs: np.ndarray) -> np.ndarray | None:
        global_kappa = self._active_global_kappa()
        if global_kappa == 0.0 and not self.alert:
            return None
        tau = np.sqrt(np.maximum(self.time_step - self._last[pairs], 0.0))
        bonus = global_kappa * tau
        if self.alert:
            extra = self.kappa * tau
            if self.local_bonus:
                in_r = self.region_pairs[self._vs[pairs], self._va[pairs]]
                extra = np.where(in_r, extra, 0.0)
            bonus = bonus + extra
        return bonus

    def update(self, state, action, reward, next_state, *, terminated, truncated=False, next_action=None):
        self.real_steps += 1
        self._record_visit(state, action)
        s, a = int(state), int(action)
        z = self._surprise_z(s, a, next_state, terminated)
        self.last_z = z
        if z is not None:
            self._z_sum += z
            self._z_n += 1
            self._e_sa[s, a] = (1.0 - self.ema_local) * self._e_sa[s, a] + self.ema_local * z
        self._step_detector(z, trigger_state=s)
        self._track_mechanism(s, a)
        target = float(reward) if terminated else float(reward) + self.gamma * self._max_q(int(next_state))
        self.Q[s, a] += self.alpha * (target - self.Q[s, a])
        self.model_update(s, a, reward, next_state, terminated)
        self.plan(self.n_planning)

    def _track_mechanism(self, state: int, action: int) -> None:
        if int(self.episode_index) < int(self.change_episode):
            return
        fb = float(self.f - self.b)
        if fb > self.max_fb_after_change:
            self.max_fb_after_change = fb
        if fb > self.theta:
            self._high_run_now += 1
            if self._high_run_now > self.longest_high_run:
                self.longest_high_run = int(self._high_run_now)
        else:
            self._high_run_now = 0
        if self.state_cells is None or len(self.try20_right) >= 5:
            return
        n_env = min(self.n_env_states, self.n_states, len(self.state_cells) * self.n_levels * self.n_carry)
        if not (0 <= int(state) < n_env):
            return
        from rlbot.env.robot_env import decode

        cell, _b, _c = decode(int(state), n_levels=self.n_levels, n_carry=self.n_carry)
        if self.state_cells[cell] == (2, 0) and int(action) == 3:
            self.try20_right.append({
                "episode": int(self.episode_index),
                "z": float("nan") if self.last_z is None else float(self.last_z),
                "e": float(self._e_sa[int(state), int(action)]),
            })

    def diagnostics(self) -> dict[str, Any]:
        """Compact alert / EMA traces for a finished run."""
        log = self.alert_log
        starts = np.array([row["start_episode"] for row in log], dtype=np.int64)
        start_steps = np.array([row["start_step"] for row in log], dtype=np.int64)
        ends = np.array([row["end_episode"] for row in log], dtype=np.int64)
        end_steps = np.array([row["end_step"] for row in log], dtype=np.int64)
        sizes = np.array([row["region_size"] for row in log], dtype=np.int64)
        return {
            "n_alerts": int(len(log)),
            "forgetting_events": int(self.forgetting_events),
            "alert_start_episode": starts,
            "alert_start_step": start_steps,
            "alert_end_episode": ends,
            "alert_end_step": end_steps,
            "alert_region_size": sizes,
            "f_by_episode": np.asarray(self.f_by_episode, dtype=np.float64),
            "b_by_episode": np.asarray(self.b_by_episode, dtype=np.float64),
            "z_mean_by_episode": np.asarray(self.z_mean_by_episode, dtype=np.float64),
            "fb_by_episode": np.asarray(self.fb_by_episode, dtype=np.float64),
            "alert_regions": [np.asarray(row["region_states"], dtype=np.int64) for row in log],
            "alert_region_pairs": [
                np.asarray(row.get("region_pairs", np.zeros(0, dtype=np.int64)), dtype=np.int64)
                for row in log
            ],
            "max_fb_after_change": float(self.max_fb_after_change),
            "longest_high_run": int(self.longest_high_run),
            "try20_right_z": np.asarray(
                [row["z"] for row in self.try20_right], dtype=np.float64
            ),
            "try20_right_e": np.asarray(
                [row["e"] for row in self.try20_right], dtype=np.float64
            ),
            "try20_right_episode": np.asarray(
                [row["episode"] for row in self.try20_right], dtype=np.int64
            ),
        }

    def memory_bytes(self) -> int:
        return int(super().memory_bytes() + self._e_sa.nbytes + self.region_pairs.nbytes)
