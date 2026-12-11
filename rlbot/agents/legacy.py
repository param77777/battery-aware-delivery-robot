"""LEGACY agents (pre-Stage-B), frozen for diagnosis only. DO NOT USE for results.

This is rlbot/agents/tabular.py as of commit 56c6cab, plus the matching old
runner and factory (``legacy_run_episode`` / ``legacy_agent_factory``), kept so
that the Stage-B diagnoses and the G3 "old code fails these tests" evidence can
run the exact code that produced the old validation CSVs.

Known bugs (ISSUES.md #16): constructor epsilon overridden by the config decay,
truncation treated as termination by the old runner, last-sample Dyna model,
last-visit MC, Q0 = optimistic_q0 for every algorithm. ST-Dyna's four detector
root causes (ISSUES.md #17) are exercised by ``experiments/c_legacy_regress.py``.

Nothing under production ``rlbot.agents.evaluation`` / ``tabular`` imports this
module. It is reached only from ``experiments/b_diagnose_legacy.py``,
``experiments/b_g3_old_code.py``, ``experiments/c_legacy_regress.py`` and the
pytest plugin ``rlbot.agents.legacy_g3_plugin``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from rlbot.config import Config, load_config
from rlbot.env.robot_env import decode

__all__ = [
    "BaseTabularAgent",
    "FirstVisitMonteCarlo",
    "Sarsa",
    "QLearning",
    "NStepSarsa",
    "DynaQ",
    "DynaQPlus",
    "STDyna",
    "legacy_agent_factory",
    "legacy_run_episode",
]


@dataclass
class TransitionModelEntry:
    next_state: int
    reward: float
    terminated: bool


class BaseTabularAgent:
    """Simple tabular RL agent interface used by the robot task."""

    def __init__(
        self,
        n_states: int,
        n_actions: int,
        *,
        gamma: float = 0.99,
        alpha: float = 0.1,
        initial_q: float = 0.0,
        epsilon: float = 0.1,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 1.0,
        rng: np.random.Generator | None = None,
        cfg: Config | None = None,
    ) -> None:
        self.n_states = int(n_states)
        self.n_actions = int(n_actions)
        self.gamma = float(gamma)
        self.alpha = float(alpha)
        self.cfg = cfg or load_config()
        self.rng = rng or np.random.default_rng(0)

        decaying = getattr(getattr(self.cfg, "rl", None), "decaying_epsilon", None)
        self.epsilon_start = float(epsilon)
        self.epsilon_end = float(epsilon_min)
        self.epsilon_decay_episodes = max(1, int(epsilon_decay))
        self._use_config_decay = bool(decaying is not None)
        if self._use_config_decay:
            self.epsilon_start = float(getattr(decaying, "start", epsilon))
            self.epsilon_end = float(getattr(decaying, "end", epsilon_min))
            self.epsilon_decay_episodes = max(1, int(getattr(decaying, "episodes", 200)))
        self.epsilon = float(self.epsilon_start)

        self.epsilon_min = float(epsilon_min)
        self.epsilon_decay = float(epsilon_decay)
        self.episode_index = 0
        self.Q = np.full((self.n_states, self.n_actions), float(initial_q), dtype=float)
        self.model: dict[tuple[int, int], TransitionModelEntry] = {}
        self.model_counts: dict[tuple[int, int], int] = {}
        self.visits: np.ndarray = np.zeros((self.n_states, self.n_actions), dtype=float)
        self.tau: dict[tuple[int, int], float] = {}

    def begin_episode(self, episode_index: int = 0) -> None:
        """Apply the configured schedule to epsilon at the start of a new episode."""
        self.episode_index = int(episode_index)
        if self._use_config_decay:
            start = float(self.epsilon_start)
            end = float(self.epsilon_end)
            if self.epsilon_decay_episodes <= 1:
                self.epsilon = end
            else:
                frac = min(1.0, self.episode_index / max(1, self.epsilon_decay_episodes))
                self.epsilon = start + (end - start) * frac
        else:
            self.epsilon = max(self.epsilon_min, self.epsilon_start)

    def _action_index(self, state: int) -> int:
        if state < 0 or state >= self.n_states:
            raise IndexError(f"state index {state} out of range for {self.n_states} states")
        return int(state)

    def choose_action(self, state: int, *, force_random: bool = False) -> int:
        state = self._action_index(state)
        if force_random or (self.rng.random() < self.epsilon):
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.Q[state]))

    def update_epsilon(self, *, decay: float | None = None) -> None:
        if decay is not None:
            self.epsilon_decay = float(decay)
        if self.epsilon_decay <= 1.0:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        else:
            self.epsilon = max(self.epsilon_min, self.epsilon / self.epsilon_decay)

    def record_transition(self, state: int, action: int, next_state: int, reward: float, terminated: bool) -> None:
        key = (int(state), int(action))
        self.model[key] = TransitionModelEntry(int(next_state), float(reward), bool(terminated))
        self.model_counts[key] = self.model_counts.get(key, 0) + 1
        self.visits[state, action] += 1.0
        self.tau[key] = self.tau.get(key, 0.0) + 1.0

    def planning_step(self, *, bonus_scale: float = 0.0, local_region: set[int] | None = None) -> None:
        if not self.model:
            return
        key = list(self.model)[int(self.rng.integers(len(self.model)))]
        state, action = key
        entry = self.model[key]
        bonus = 0.0
        if bonus_scale > 0.0:
            if local_region is None or state in local_region:
                bonus = bonus_scale * np.sqrt(self.tau.get(key, 1.0))
        value = entry.reward + (0.0 if entry.terminated else self.gamma * np.max(self.Q[entry.next_state]))
        target = value + bonus
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])

    def reset_episode(self) -> None:
        pass

    def train_step(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
        *,
        next_action: int | None = None,
    ) -> None:
        raise NotImplementedError


class FirstVisitMonteCarlo(BaseTabularAgent):
    """First-visit Monte Carlo control, using full episode returns after the episode ends."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.returns: dict[tuple[int, int], list[float]] = {}
        self._episode_trace: list[tuple[int, int, float]] = []

    def reset_episode(self) -> None:
        self._episode_trace.clear()

    def train_step(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
        *,
        next_action: int | None = None,
    ) -> None:
        self._episode_trace.append((state, action, reward))
        if terminated:
            G = 0.0
            seen: set[tuple[int, int]] = set()
            for state_t, action_t, reward_t in reversed(self._episode_trace):
                G = reward_t + self.gamma * G
                key = (state_t, action_t)
                if key not in seen:
                    seen.add(key)
                    self.returns.setdefault(key, []).append(G)
                    self.Q[state_t, action_t] += self.alpha * (G - self.Q[state_t, action_t])
            self._episode_trace.clear()


class Sarsa(BaseTabularAgent):
    """On-policy temporal-difference control (SARSA)."""

    def train_step(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
        *,
        next_action: int | None = None,
    ) -> None:
        self.record_transition(state, action, next_state, reward, terminated)
        if not terminated and next_action is None:
            raise ValueError("SARSA requires the action selected for next_state")
        if terminated:
            target = reward
        else:
            assert next_action is not None
            target = reward + self.gamma * self.Q[next_state, next_action]
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])


class QLearning(BaseTabularAgent):
    """Off-policy temporal-difference control (Q-learning)."""

    def train_step(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
        *,
        next_action: int | None = None,
    ) -> None:
        self.record_transition(state, action, next_state, reward, terminated)
        target = reward + (0.0 if terminated else self.gamma * np.max(self.Q[next_state]))
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])


class NStepSarsa(BaseTabularAgent):
    """n-step SARSA using a rolling episode buffer and standard bootstrapping."""

    def __init__(self, *args: Any, n_steps: int = 4, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.n_steps = int(n_steps)
        self._history: list[tuple[int, int, float, int, int | None, bool]] = []

    def reset_episode(self) -> None:
        self._history.clear()

    def train_step(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
        *,
        next_action: int | None = None,
    ) -> None:
        if not terminated and next_action is None:
            raise ValueError("n-step SARSA requires the action selected for next_state")
        self._history.append((state, action, reward, next_state, next_action, terminated))
        if len(self._history) < self.n_steps and not terminated:
            return

        while len(self._history) >= self.n_steps or (terminated and self._history):
            horizon = min(self.n_steps, len(self._history))
            G = 0.0
            for transition in reversed(self._history[:horizon]):
                G = transition[2] + self.gamma * G
            last = self._history[horizon - 1]
            if not last[5] and horizon == self.n_steps:
                if last[4] is None:
                    raise RuntimeError("n-step SARSA history is missing its bootstrap action")
                assert last[4] is not None
                G += self.gamma**horizon * self.Q[last[3], last[4]]

            first = self._history[0]
            self.Q[first[0], first[1]] += self.alpha * (G - self.Q[first[0], first[1]])
            self._history.pop(0)
            if not terminated and len(self._history) < self.n_steps:
                break


class DynaQ(BaseTabularAgent):
    """Dyna-Q with a simple model and planning updates."""

    def __init__(self, *args: Any, n_planning: int = 20, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.n_planning = int(n_planning)

    def train_step(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
        *,
        next_action: int | None = None,
    ) -> None:
        self.record_transition(state, action, next_state, reward, terminated)
        target = reward + (0.0 if terminated else self.gamma * np.max(self.Q[next_state]))
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])
        for _ in range(self.n_planning):
            self.planning_step()


class DynaQPlus(DynaQ):
    """Dyna-Q+ adds a recency-based bonus to model-planning updates."""

    def __init__(self, *args: Any, kappa: float = 0.01, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.kappa = float(kappa)
        self.time_step = 0

    def record_transition(self, state: int, action: int, next_state: int, reward: float, terminated: bool) -> None:
        self.time_step += 1
        for key in self.tau:
            self.tau[key] += 1.0

        super().record_transition(state, action, next_state, reward, terminated)
        self.tau[(int(state), int(action))] = 0.0

        for candidate_action in range(self.n_actions):
            key = (int(state), candidate_action)
            if key not in self.model:
                self.model[key] = TransitionModelEntry(int(state), 0.0, False)
                self.model_counts[key] = 0
                self.tau[key] = 0.0

    def planning_step(self, *, bonus_scale: float | None = None, local_region: set[int] | None = None) -> None:
        if not self.model:
            return
        bonus_scale = self.kappa if bonus_scale is None else bonus_scale
        super().planning_step(bonus_scale=bonus_scale, local_region=local_region)


class STDyna(DynaQPlus):
    """Surprise-triggered Dyna-Q: a local, surprise-driven model reset + bonus region."""

    def __init__(
        self,
        *args: Any,
        surprise_threshold: float = 0.5,
        local_radius: int = 2,
        epsilon_boost: float = 0.25,
        transition_baseline: np.ndarray | None = None,
        state_cells: tuple[tuple[int, int], ...] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.surprise_threshold = float(surprise_threshold)
        self.local_radius = int(local_radius)
        self.epsilon_boost = float(epsilon_boost)
        self.transition_baseline = transition_baseline
        self.state_cells = state_cells
        self.surprise: dict[tuple[int, int], float] = {}
        self.fast_surprise: dict[tuple[int, int], float] = {}
        self.slow_surprise: dict[tuple[int, int], float] = {}
        self.local_surprise: dict[tuple[int, int], float] = {}
        self.transition_counts: dict[tuple[int, int], dict[int, int]] = {}
        self._high_surprise_steps = 0
        self._normal_surprise_steps = 0
        self.alert = False
        self.local_region: set[int] = set()
        self._base_epsilon_for_episode = self.epsilon

    def _surprise_for(self, state: int, action: int, next_state: int) -> float:
        if (
            self.transition_baseline is None
            or state < 0
            or state >= self.Q.shape[0]
            or next_state < 0
            or next_state >= self.transition_baseline.shape[2]
        ):
            return 0.0
        key = (int(state), int(action))
        counts = self.transition_counts.setdefault(key, {})
        counts[next_state] = counts.get(next_state, 0) + 1
        n_observed = sum(counts.values())
        min_observations = int(self.cfg.st_dyna.n_sa_min)
        if n_observed < min_observations:
            return 0.0

        baseline = self.transition_baseline[state, action]
        possible = np.flatnonzero(baseline)
        outcome_count = min(int(self.cfg.st_dyna.n_outcomes_max), max(1, len(possible)))
        prior = float(self.cfg.st_dyna.prior_count)
        denominator = n_observed + prior * outcome_count
        divergence = 0.0
        for outcome in possible:
            empirical = (counts.get(int(outcome), 0) + prior) / denominator
            expected = float(baseline[outcome])
            divergence += empirical * np.log(empirical / expected)
        if next_state not in possible:
            return float(self.cfg.st_dyna.surprise_clip)

        degrees_freedom = max(1, len(possible) - 1)
        likelihood_ratio = 2.0 * n_observed * divergence
        excess = max(0.0, (likelihood_ratio - degrees_freedom) / np.sqrt(2.0 * degrees_freedom))
        return min(float(excess), float(self.cfg.st_dyna.surprise_clip))

    def _local_states_for(self, state: int, *, n_states: int | None = None) -> set[int]:
        n_states = self.n_states if n_states is None else int(n_states)
        if self.state_cells is None or state >= int(self.cfg.env.n_states):
            return {int(state)}
        cell_index, _, _ = decode(state, n_levels=int(self.cfg.battery.n_levels), n_carry=int(self.cfg.env.n_carry))
        x, y = self.state_cells[cell_index]
        radius = self.local_radius
        states: set[int] = set()
        valid_states = min(
            n_states,
            int(self.cfg.env.n_states),
            len(self.state_cells) * int(self.cfg.battery.n_levels) * int(self.cfg.env.n_carry),
        )
        for candidate in range(valid_states):
            candidate_cell, _, _ = decode(candidate, n_levels=int(self.cfg.battery.n_levels), n_carry=int(self.cfg.env.n_carry))
            candidate_x, candidate_y = self.state_cells[candidate_cell]
            if abs(x - candidate_x) + abs(y - candidate_y) <= radius:
                states.add(candidate)
        return states

    def update_surprise(self, state: int, action: int, reward: float, next_state: int, terminated: bool) -> None:
        key = (int(state), int(action))
        score = self._surprise_for(state, action, next_state)
        fast_rate = float(self.cfg.st_dyna.ema_fast)
        slow_rate = float(self.cfg.st_dyna.ema_slow)
        previous_fast = self.fast_surprise.get(key, 0.0)
        previous_slow = self.slow_surprise.get(key, 0.0)
        fast = (1.0 - fast_rate) * previous_fast + fast_rate * score
        slow = (1.0 - slow_rate) * previous_slow + slow_rate * score
        self.fast_surprise[key] = fast
        if not self.alert:
            self.slow_surprise[key] = slow
        self.surprise[key] = fast

        difference = fast - self.slow_surprise.get(key, slow)
        if difference > self.surprise_threshold:
            self._high_surprise_steps += 1
            self._normal_surprise_steps = 0
            local_rate = float(self.cfg.st_dyna.ema_local)
            local = self.local_surprise.get(key, score)
            self.local_surprise[key] = (1.0 - local_rate) * local + local_rate * score
            local_threshold = float(self.cfg.st_dyna.theta_local_mult) * self.surprise_threshold
            if self.local_surprise[key] >= local_threshold:
                self.local_region.update(self._local_states_for(state))
        else:
            self._high_surprise_steps = 0
            self._normal_surprise_steps += 1

        warmup = int(self.cfg.st_dyna.warmup_episodes)
        if self.episode_index >= warmup and self._high_surprise_steps >= int(self.cfg.st_dyna.alert_on_consecutive):
            self.alert = True
            self.local_region.update(self._local_states_for(state))
        else:
            release_threshold = self.surprise_threshold * float(self.cfg.st_dyna.release_ratio)
            if difference < release_threshold and self._normal_surprise_steps >= int(self.cfg.st_dyna.alert_off_consecutive):
                self.alert = False
                self.local_region.clear()
                self._high_surprise_steps = 0
                self._normal_surprise_steps = 0

    def begin_episode(self, episode_index: int = 0) -> None:
        super().begin_episode(episode_index)
        self._base_epsilon_for_episode = self.epsilon

    def _forget_local_model(self) -> None:
        for key in list(self.model):
            if key[0] in self.local_region:
                del self.model[key]
                self.model_counts.pop(key, None)
                self.tau.pop(key, None)
        forget_scale = float(self.cfg.st_dyna.forget_scale)
        for key, counts in list(self.transition_counts.items()):
            if key[0] in self.local_region:
                self.transition_counts[key] = {
                    outcome: int(count * forget_scale)
                    for outcome, count in counts.items()
                    if int(count * forget_scale) > 0
                }

    def choose_action(self, state: int, *, force_random: bool = False) -> int:
        if self.alert and not force_random:
            self.epsilon = min(1.0, max(self.epsilon, self._base_epsilon_for_episode + self.epsilon_boost))
        else:
            self.epsilon = self._base_epsilon_for_episode
        return super().choose_action(state, force_random=force_random)

    def train_step(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        terminated: bool,
        *,
        next_action: int | None = None,
    ) -> None:
        self.update_surprise(state, action, reward, next_state, terminated)
        if self.alert:
            self._forget_local_model()
        self.record_transition(state, action, next_state, reward, terminated)
        target = reward + (0.0 if terminated else self.gamma * np.max(self.Q[next_state]))
        self.Q[state, action] += self.alpha * (target - self.Q[state, action])
        for _ in range(self.n_planning):
            self.planning_step(bonus_scale=self.kappa if self.alert else 0.0, local_region=self.local_region if self.alert else None)


# ---------------------------------------------------------------------------
# The OLD factory and episode runner (rlbot/agents/evaluation.py at 56c6cab).
# Bug 3: every algorithm got Q0 = rl.optimistic_q0.
# Bug 1: epsilon came from rl.decaying_epsilon.start, never from the caller.
# Bug 2: ``episode_done = terminated or truncated or steps >= limit`` was passed
#        as the ``terminated`` flag, so a 200-step timeout killed the bootstrap.
# ---------------------------------------------------------------------------
def legacy_agent_factory(
    name: str,
    n_states: int,
    n_actions: int,
    cfg: Config,
    rng: np.random.Generator,
    *,
    transition_baseline: np.ndarray | None = None,
    state_cells: tuple[tuple[int, int], ...] | None = None,
) -> BaseTabularAgent:
    """The pre-Stage-B factory, verbatim (no ``overrides``, no optimistic variants)."""
    decaying = getattr(getattr(cfg, "rl", None), "decaying_epsilon", None)
    epsilon = (float(getattr(decaying, "start", getattr(cfg.rl, "epsilon", 0.1)))
               if decaying is not None else float(cfg.rl.epsilon))
    common = dict(n_states=n_states, n_actions=n_actions, gamma=float(cfg.rl.gamma),
                  alpha=float(cfg.rl.alpha), initial_q=float(cfg.rl.optimistic_q0),
                  epsilon=epsilon, rng=rng, cfg=cfg)
    if name == "mc":
        return FirstVisitMonteCarlo(**common)
    if name == "sarsa":
        return Sarsa(**common)
    if name == "qlearn":
        return QLearning(**common)
    if name == "nstep":
        return NStepSarsa(**common, n_steps=int(cfg.rl.n_step))
    if name == "dyna":
        return DynaQ(**common, n_planning=int(cfg.rl.n_planning))
    if name == "dynaplus":
        return DynaQPlus(**common, n_planning=int(cfg.rl.n_planning), kappa=float(cfg.rl.kappa))
    if name == "stdyna":
        return STDyna(
            **common,
            n_planning=int(cfg.rl.n_planning),
            kappa=float(cfg.rl.kappa),
            surprise_threshold=float(cfg.st_dyna.theta),
            local_radius=int(cfg.st_dyna.local_radius),
            epsilon_boost=float(cfg.st_dyna.epsilon_boost),
            transition_baseline=transition_baseline,
            state_cells=state_cells,
        )
    raise ValueError(f"Unknown algorithm {name!r}")


def legacy_run_episode(agent: BaseTabularAgent, env: Any, *, max_steps: int | None = None,
                       state_override: int | None = None,
                       episode_index: int = 0) -> tuple[float, int, bool, bool, int]:
    """The pre-Stage-B episode loop, verbatim (truncation passed as termination)."""
    if state_override is not None:
        state, _ = env.reset(options={"state": int(state_override)})
    else:
        state, _ = env.reset()
    agent.begin_episode(episode_index)
    total_reward = 0.0
    steps = 0
    delivered = False
    dead = False
    planning_updates = 0
    action = agent.choose_action(state)
    step_limit = env.max_steps if max_steps is None else max_steps
    info: dict = {}
    while True:
        next_state, reward, terminated, truncated, info = env.step(action)
        total_reward += float(reward)
        steps += 1
        episode_done = terminated or truncated or steps >= step_limit
        next_action = None if episode_done else agent.choose_action(int(next_state))
        if isinstance(agent, (DynaQ, DynaQPlus, STDyna)):
            planning_updates += int(getattr(agent, "n_planning", 0))
        agent.train_step(state, action, reward, next_state, episode_done, next_action=next_action)
        state = int(next_state)
        if episode_done:
            delivered = bool(info.get("delivered", False) or info.get("outcome") == "delivered")
            dead = bool(info.get("dead", False) or info.get("outcome") == "dead")
            break
        assert next_action is not None
        action = next_action
    return float(total_reward), int(steps), delivered, dead, int(planning_updates)
