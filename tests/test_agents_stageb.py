"""Stage B: regression tests for the learner bugs (written BEFORE the fixes).

Each block names the bug it guards (ISSUES.md #16). Where a fix adds an API
(``update(..., truncated=...)``, ``greedy_policy()``), there is also a
behavioural test through APIs the old code already had (``_run_episode``,
``train_step``, ``planning_step``, ``_agent_factory``), so the old code fails on
behaviour, not just on a missing attribute.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from rlbot.agents import evaluation
from rlbot.agents.evaluation import _agent_factory, _run_episode
from rlbot.agents.tabular import DynaQ, DynaQPlus, FirstVisitMonteCarlo, NStepSarsa, QLearning, Sarsa, STDyna
from rlbot.config import load_config
from rlbot.dp.value_iteration import policy_value, value_iteration


# ---------------------------------------------------------------------------
# scripted environments
# ---------------------------------------------------------------------------
class TruncatingEnv:
    """state 0 --(any action, reward 0)--> state 1, truncated (NOT terminated)."""

    max_steps = 1

    def reset(self, options=None):
        return 0, {}

    def step(self, action):
        return 1, 0.0, False, True, {"outcome": None}


class TerminatingEnv:
    """state 0 --(any action, reward 0)--> state 1, terminated."""

    max_steps = 10

    def reset(self, options=None):
        return 0, {}

    def step(self, action):
        return 1, 0.0, True, False, {"outcome": "delivered"}


class StayOrCashEnv:
    """Tiny continuing-ish MDP whose answer depends on bootstrapping at truncation.

    States 0 and 1, start uniform. Actions: 0 = stay (+1, same state),
    1 = switch (0, other state), 2 = cash out (+5 in state 1 -> terminal; in
    state 0 it is a no-op with reward 0). With gamma 0.9 the discounted value of
    staying forever is 10 > 5, so "stay" is optimal everywhere. Episodes are
    truncated after ``horizon`` steps: an agent that treats truncation as
    termination learns finite-horizon values and prefers cashing out.
    """

    def __init__(self, horizon: int = 6, seed: int = 0):
        self.max_steps = horizon
        self.rng = np.random.default_rng(seed)
        self.s = 0
        self.t = 0

    def reset(self, options=None):
        self.s = int(self.rng.integers(2))
        self.t = 0
        return self.s, {}

    def step(self, action):
        self.t += 1
        a = int(action)
        if a == 0:
            r, s2, term = 1.0, self.s, False
        elif a == 1:
            r, s2, term = 0.0, 1 - self.s, False
        else:
            if self.s == 1:
                r, s2, term = 5.0, self.s, True
            else:
                r, s2, term = 0.0, self.s, False
        self.s = s2
        trunc = (not term) and self.t >= self.max_steps
        return s2, r, term, trunc, {"outcome": "delivered" if term else None}

    @staticmethod
    def model():
        """Exact model with the same layout as rlbot.model (2 states + 2 terminals)."""
        dim = 4
        P = np.zeros((dim, 3, dim))
        R = np.zeros((dim, 3))
        for s in (0, 1):
            P[s, 0, s] = 1.0
            R[s, 0] = 1.0
            P[s, 1, 1 - s] = 1.0
        P[0, 2, 0] = 1.0
        P[1, 2, 2] = 1.0
        R[1, 2] = 5.0
        for t in (2, 3):
            P[t, :, t] = 1.0
        return SimpleNamespace(P=P, R=R, start=np.array([0.5, 0.5, 0, 0]),
                               reachable=np.array([True, True, True, True]), n_states=2,
                               terminal_ids=(2, 3), DELIVERED=2, DEAD=3, dim=dim)


# ---------------------------------------------------------------------------
# (a) epsilon: the constructor argument must be respected
# ---------------------------------------------------------------------------
def test_a_constructor_epsilon_is_not_overridden_by_config_decay():
    agent = QLearning(n_states=3, n_actions=2, epsilon=0.1, rng=np.random.default_rng(0), cfg=load_config())
    for episode in (0, 1, 50, 199, 5000):
        agent.begin_episode(episode)
        assert agent.epsilon == pytest.approx(0.1), f"episode {episode}: epsilon {agent.epsilon}"


def test_a_decay_schedule_reaches_end_at_configured_episode():
    from rlbot.agents.tabular import EpsilonSchedule

    schedule = EpsilonSchedule.decay(start=1.0, end=0.05, episodes=200)
    agent = QLearning(n_states=3, n_actions=2, epsilon_schedule=schedule, rng=np.random.default_rng(0))
    agent.begin_episode(0)
    assert agent.epsilon == pytest.approx(1.0)
    agent.begin_episode(100)
    assert agent.epsilon == pytest.approx(0.525)
    agent.begin_episode(200)
    assert agent.epsilon == pytest.approx(0.05)
    agent.begin_episode(10_000)
    assert agent.epsilon == pytest.approx(0.05)


def test_a_schedule_from_config_is_explicit():
    from rlbot.agents.tabular import EpsilonSchedule

    cfg = load_config()
    fixed = EpsilonSchedule.from_config(cfg, kind="fixed", epsilon=0.1)
    decay = EpsilonSchedule.from_config(cfg, kind="decay", episodes=400)
    assert fixed.value(0) == fixed.value(10_000) == pytest.approx(0.1)
    assert decay.value(0) == pytest.approx(float(cfg.rl.decaying_epsilon.start))
    assert decay.value(400) == pytest.approx(float(cfg.rl.decaying_epsilon.end))


# ---------------------------------------------------------------------------
# (b) truncation bootstraps, termination does not
# ---------------------------------------------------------------------------
def _fresh(cls, **kw):
    return cls(n_states=3, n_actions=2, gamma=0.9, alpha=1.0, epsilon=0.0, rng=np.random.default_rng(0), **kw)


def test_b_runner_bootstraps_on_truncation_for_q_learning():
    agent = _fresh(QLearning)
    agent.Q[1, :] = 10.0
    _run_episode(agent, TruncatingEnv(), episode_index=0)
    assert agent.Q[0, 0] == pytest.approx(0.9 * 10.0), "a 200-step timeout must bootstrap from Q(s')"


def test_b_runner_does_not_bootstrap_on_termination():
    agent = _fresh(QLearning)
    agent.Q[1, :] = 10.0
    _run_episode(agent, TerminatingEnv(), episode_index=0)
    assert agent.Q[0, 0] == pytest.approx(0.0)


@pytest.mark.parametrize("cls,kw", [(QLearning, {}), (Sarsa, {}), (NStepSarsa, {"n_steps": 3}),
                                    (FirstVisitMonteCarlo, {}), (DynaQ, {"n_planning": 0}),
                                    (DynaQPlus, {"n_planning": 0, "kappa": 0.0}),
                                    (STDyna, {"n_planning": 0, "kappa": 0.0, "warmup_episodes": 10_000})])
def test_b_every_agent_bootstraps_on_truncation_only(cls, kw):
    for truncated, expected in ((True, 0.9 * 10.0), (False, 0.0)):
        agent = _fresh(cls, **kw)
        agent.Q[1, :] = 10.0
        agent.begin_episode(0)
        agent.update(0, 0, 0.0, 1, terminated=not truncated, truncated=truncated, next_action=0)
        agent.end_episode()
        assert agent.Q[0, 0] == pytest.approx(expected), f"{cls.__name__} truncated={truncated}"


# ---------------------------------------------------------------------------
# (c) initial Q is 0 unless the optimistic variant is asked for
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["mc", "sarsa", "qlearn", "nstep", "dyna", "dynaplus", "stdyna"])
def test_c_factory_initial_q_is_zero(name):
    cfg = load_config()
    agent = _agent_factory(name, 582, 5, cfg, np.random.default_rng(0))
    assert np.all(agent.Q == 0.0), f"{name}: Q0 must default to 0"


def test_c_optimistic_variant_uses_configured_q0():
    cfg = load_config()
    agent = _agent_factory("qlearn_optimistic", 582, 5, cfg, np.random.default_rng(0))
    assert np.all(agent.Q[:580] == float(cfg.rl.optimistic_q0))


# ---------------------------------------------------------------------------
# (d) count-based Dyna model
# ---------------------------------------------------------------------------
def test_d_dyna_planning_uses_all_observed_outcomes_not_the_last_one():
    agent = DynaQ(n_states=4, n_actions=2, gamma=0.9, alpha=0.01, epsilon=0.0,
                  rng=np.random.default_rng(0), n_planning=0)
    for s_next in (1, 1, 1, 2):            # 3 x s'=1, then 1 x s'=2 (the LAST sample)
        agent.train_step(0, 1, 0.0, s_next, False)
    agent.Q[:] = 0.0
    agent.Q[1, :] = 10.0
    agent.Q[2, :] = 0.0
    for _ in range(5000):
        agent.planning_step()
    # expected planning target: 0 + 0.9 * (0.75 * 10 + 0.25 * 0) = 6.75
    assert agent.Q[0, 1] == pytest.approx(6.75, abs=0.3)


def test_d_dyna_model_counts_and_mean_reward():
    agent = DynaQ(n_states=4, n_actions=2, gamma=0.9, alpha=0.5, epsilon=0.0,
                  rng=np.random.default_rng(0), n_planning=0)
    for s_next, r in ((1, -1.0), (1, -3.0), (2, 5.0)):
        agent.update(0, 1, r, s_next, terminated=False, truncated=False)
    agent.update(0, 0, 7.0, 3, terminated=True, truncated=False)
    assert agent.model_counts_for(0, 1) == {1: 2.0, 2: 1.0}
    assert agent.model_mean_reward(0, 1, 1) == pytest.approx(-2.0)
    assert agent.model_counts_for(0, 0) == {"terminal": 1.0}
    assert agent.n_visited_pairs == 2


# ---------------------------------------------------------------------------
# (e) common interface
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", ["mc", "sarsa", "qlearn", "nstep", "dyna", "dynaplus", "qlearn_optimistic"])
def test_e_common_interface(name):
    agent = _agent_factory(name, 582, 5, load_config(), np.random.default_rng(0))
    for method in ("select_action", "update", "end_episode", "greedy_policy", "memory_bytes",
                   "choose_action", "train_step", "begin_episode", "reset_episode"):
        assert callable(getattr(agent, method)), method
    agent.Q[7] = [1.0, 3.0, 3.0, 0.0, 0.0]          # tie -> lowest index
    policy = agent.greedy_policy()
    assert policy.dtype.kind == "i" and policy.shape == (582,)
    assert policy[7] == 1
    assert agent.q is agent.Q
    assert agent.memory_bytes() >= agent.Q.nbytes


# ---------------------------------------------------------------------------
# (f) plumbing: an alpha-0 agent holding Q* behaves like pi*
# ---------------------------------------------------------------------------
@pytest.mark.slow
def test_f_plumbing_alpha0_vi_agent_delivers_like_pi_star():
    from rlbot.dp.evaluation import exact_outcome_probs
    from rlbot.env.robot_env import RobotEnv
    from rlbot.metrics.reference import optimal_solution, scenario_model

    cfg = load_config()
    model = scenario_model("S0", cfg)
    result = optimal_solution("S0", 0.99, cfg)
    exact = exact_outcome_probs(model, result.policy, T=int(cfg.env.max_steps))
    agent = QLearning(n_states=582, n_actions=5, gamma=0.99, alpha=0.0, epsilon=0.0,
                      rng=np.random.default_rng(0), cfg=cfg)
    agent.Q[:] = result.Q
    env = RobotEnv(cfg=cfg, seed=12345)
    env.set_scenario("S0")
    episodes = 3000
    delivered = 0
    returns = []
    for episode in range(episodes):
        total, _length, ok, _dead, _p = _run_episode(agent, env, episode_index=episode)
        delivered += int(ok)
        returns.append(total)
    p = delivered / episodes
    se = np.sqrt(exact.p_delivered * (1 - exact.p_delivered) / episodes)
    print(f"plumbing: delivered {p:.4f} (exact {exact.p_delivered:.4f}, 3SE {3*se:.4f}); "
          f"mean return {np.mean(returns):.3f} (exact J_T {exact.expected_return:.3f})")
    assert abs(p - exact.p_delivered) <= 3 * se
    assert np.array_equal(agent.Q, result.Q), "alpha 0 must not change Q"


# ---------------------------------------------------------------------------
# (g) every agent converges to the value-iteration answer on a tiny MDP
# ---------------------------------------------------------------------------
def _train_tiny(name: str, episodes: int, seed: int = 0, alpha: float = 0.1, epsilon: float = 0.1,
                average_from: int | None = None):
    """Train on StayOrCashEnv; optionally return the time-average of Q[:2] from ``average_from``."""
    cfg = load_config()
    agent = _agent_factory(name, 4, 3, cfg, np.random.default_rng(seed),
                           overrides={"gamma": 0.9, "alpha": alpha, "epsilon": epsilon, "n_planning": 5,
                                      "n_step": 3, "kappa": 0.0})
    env = StayOrCashEnv(horizon=6, seed=seed)
    total = np.zeros((2, 3))
    count = 0
    for episode in range(episodes):
        _run_episode(agent, env, episode_index=episode)
        if average_from is not None and episode >= average_from:
            total += agent.Q[:2]
            count += 1
    return agent, (total / count if count else None)


def _greedy_value_gap(Q2: np.ndarray) -> float:
    model = StayOrCashEnv.model()
    vi = value_iteration(model, gamma=0.9, tol=1e-12)
    policy = np.zeros(4, dtype=np.int64)
    policy[:2] = np.argmax(Q2, axis=1)
    return float(np.max(np.abs(policy_value(model, policy, gamma=0.9)[:2] - vi.V[:2])))


@pytest.mark.parametrize("name", ["qlearn", "dyna", "dynaplus"])
def test_g_off_policy_agents_converge_to_q_star(name):
    """Deterministic env + constant alpha: Q-learning and Dyna converge to Q* itself."""
    model = StayOrCashEnv.model()
    vi = value_iteration(model, gamma=0.9, tol=1e-12)
    agent, _ = _train_tiny(name, episodes=6000)
    assert np.max(np.abs(agent.Q[:2] - vi.Q[:2])) < 0.05, f"{name}: Q {agent.Q[:2]} vs Q* {vi.Q[:2]}"
    assert _greedy_value_gap(agent.Q[:2]) < 1e-9


@pytest.mark.parametrize("name", ["mc", "sarsa", "nstep"])
def test_g_on_policy_agents_evaluate_a_fixed_policy_exactly(name):
    """With epsilon = 1 the behaviour policy is fixed (uniform), so the time-averaged Q
    must equal the exact Q of that policy (DP policy evaluation). Truncation at 6
    steps is frequent, so this also exercises bootstrapping on truncation."""
    from rlbot.dp.value_iteration import policy_value_from_matrices

    model = StayOrCashEnv.model()
    pi = np.full((4, 3), 1.0 / 3.0)
    V = policy_value_from_matrices(model, np.einsum("sa,sat->st", pi, model.P), (pi * model.R).sum(1), gamma=0.9)
    Q_pi = model.R + 0.9 * np.einsum("sat,t->sa", model.P, V)
    _, Q_avg = _train_tiny(name, episodes=6000, alpha=0.05, epsilon=1.0, average_from=2000)
    assert np.max(np.abs(Q_avg - Q_pi[:2])) < 0.1, f"{name}: {Q_avg} vs exact {Q_pi[:2]}"


@pytest.mark.slow
@pytest.mark.parametrize("name", ["mc", "sarsa", "nstep"])
def test_g_on_policy_control_time_averaged_greedy_is_optimal(name):
    """On-policy control learns Q^eps. With constant alpha the greedy action chatters when
    the action gap is small, which biases Q low; the bias grows with alpha and with n
    (alpha 0.05: n-step time-averaged Q(1,stay) 8.03 < Q(1,switch) 8.13; alpha 0.01:
    8.68 vs 8.24, exact Q^eps 8.73 vs 8.25; ISSUES.md #17). At alpha 0.01 the greedy
    policy of the time-averaged Q must be optimal by value."""
    _, Q_avg = _train_tiny(name, episodes=30000, alpha=0.01, epsilon=0.1, average_from=15000)
    assert _greedy_value_gap(Q_avg) < 1e-9, f"{name}: time-averaged Q {Q_avg}"


def test_n_step_returns_hand_computed_with_flush_on_truncation():
    g = 0.9
    agent = NStepSarsa(n_states=6, n_actions=2, gamma=g, alpha=1.0, epsilon=0.0, rng=np.random.default_rng(0), n_steps=3)
    agent.Q[5, 1] = 10.0
    rewards = [1.0, 2.0, 3.0, 4.0]
    states = [0, 1, 2, 3, 4]
    # steps 1..3: buffer fills; at step 3 Q[0,0] <- 1 + g*2 + g^2*3 + g^3*Q[3,0] (= 0)
    for t in range(3):
        agent.update(states[t], 0, rewards[t], states[t + 1], terminated=False, next_action=0)
    assert agent.Q[0, 0] == pytest.approx(1 + g * 2 + g * g * 3)
    # step 4 truncates in state 5 with next action 1: flush (1,0), (2,0), (3,0) with bootstrap Q[5,1]
    agent.update(states[3], 0, rewards[3], 5, terminated=False, truncated=True, next_action=1)
    assert agent.Q[1, 0] == pytest.approx(2 + g * 3 + g ** 2 * 4 + g ** 3 * 10.0)
    assert agent.Q[2, 0] == pytest.approx(3 + g * 4 + g ** 2 * 10.0)
    assert agent.Q[3, 0] == pytest.approx(4 + g * 10.0)


def test_n_step_flush_on_termination_does_not_bootstrap():
    g = 0.9
    agent = NStepSarsa(n_states=6, n_actions=2, gamma=g, alpha=1.0, epsilon=0.0, rng=np.random.default_rng(0), n_steps=4)
    agent.Q[:] = 100.0
    agent.update(0, 1, 1.0, 1, terminated=False, next_action=0)
    agent.update(1, 0, 2.0, 2, terminated=True)
    assert agent.Q[0, 1] == pytest.approx(1 + g * 2)
    assert agent.Q[1, 0] == pytest.approx(2.0)
    assert agent._R == []


def test_mc_is_first_visit():
    """(0,0) occurs at t=0 and t=2; first-visit uses G_0, last-visit (old bug) would use G_2."""
    g = 0.9
    agent = FirstVisitMonteCarlo(n_states=3, n_actions=2, gamma=g, alpha=1.0, epsilon=0.0, rng=np.random.default_rng(0))
    agent.update(0, 0, 1.0, 1, terminated=False)
    agent.update(1, 0, 2.0, 0, terminated=False)
    agent.update(0, 0, 3.0, 2, terminated=True)
    assert agent.Q[0, 0] == pytest.approx(1 + g * 2 + g * g * 3)
