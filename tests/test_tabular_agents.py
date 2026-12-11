import numpy as np
import pytest

from rlbot.config import load_config
from rlbot.agents import evaluation
from rlbot.agents.tabular import (
    BaseTabularAgent,
    DynaQ,
    DynaQPlus,
    EpsilonSchedule,
    FirstVisitMonteCarlo,
    NStepSarsa,
    QLearning,
    Sarsa,
)
from rlbot.agents.evaluation import (
    EpisodeSummary,
    _evaluate_greedy,
    _run_episode,
    _train_agent_with_context,
    summarise_episodes,
)


def test_q_learning_update():
    agent = QLearning(n_states=3, n_actions=2, gamma=0.9, alpha=0.5, epsilon=0.0, rng=np.random.default_rng(0))
    agent.Q[0, 1] = 1.0
    agent.Q[1, 0] = 2.0
    agent.train_step(0, 1, 1.0, 1, False)
    expected = 1.0 + 0.9 * 2.0
    assert abs(agent.Q[0, 1] - (1.0 + 0.5 * (expected - 1.0))) < 1e-12


def test_agent_initial_q_can_use_configured_optimistic_value():
    agent = QLearning(n_states=3, n_actions=2, initial_q=120.0, rng=np.random.default_rng(0))
    assert np.all(agent.Q == 120.0)


def test_decaying_epsilon_is_honoured_when_explicitly_requested():
    # Pre-Stage-B this test asserted the BUG (config decay silently overriding the
    # constructor epsilon, ISSUES.md #16). The decay is now an explicit schedule.
    cfg = load_config()
    dec = cfg.rl.decaying_epsilon
    agent = QLearning(n_states=3, n_actions=2, gamma=0.9, alpha=0.5,
                      epsilon_schedule=EpsilonSchedule.from_config(cfg, kind="decay"),
                      rng=np.random.default_rng(0), cfg=cfg)
    assert abs(agent.epsilon - float(dec.start)) < 1e-12
    agent.begin_episode(int(dec.episodes))
    assert agent.epsilon == pytest.approx(float(dec.end))


def test_sarsa_update():
    agent = Sarsa(n_states=3, n_actions=2, gamma=0.9, alpha=0.5, epsilon=0.0, rng=np.random.default_rng(0))
    agent.Q[1, 0] = 2.0
    agent.choose_action = lambda state, force_random=False: (_ for _ in ()).throw(AssertionError("SARSA update must not choose an action"))
    agent.train_step(0, 1, 1.0, 1, False, next_action=0)
    expected = 1.0 + 0.9 * agent.Q[1, 0]
    assert abs(agent.Q[0, 1] - (0.0 + 0.5 * (expected - 0.0))) < 1e-12


def test_sarsa_requires_the_runner_selected_action_for_nonterminal_update():
    agent = Sarsa(n_states=3, n_actions=2, gamma=0.9, alpha=0.5, epsilon=0.0, rng=np.random.default_rng(0))
    try:
        agent.train_step(0, 1, 1.0, 1, False)
    except ValueError as exc:
        assert "selected for next_state" in str(exc)
    else:
        raise AssertionError("a nonterminal SARSA update without next_action must fail")


def test_n_step_sarsa_update():
    agent = NStepSarsa(n_states=3, n_actions=2, gamma=0.9, alpha=0.5, epsilon=0.0, rng=np.random.default_rng(0), n_steps=2)
    agent.Q[2, 1] = 3.0
    agent.train_step(0, 1, 1.0, 1, False, next_action=0)
    agent.train_step(1, 0, 2.0, 2, False, next_action=1)
    expected = 1.0 + 0.9 * (2.0 + 0.9 * 3.0)
    assert abs(agent.Q[0, 1] - (0.0 + 0.5 * (expected - 0.0))) < 1e-12


def test_episode_runner_reuses_selected_next_action_for_sarsa_update():
    class TwoStepEnv:
        max_steps = 10

        def __init__(self):
            self.actions = []
            self.step_number = 0

        def reset(self):
            return 0, {}

        def step(self, action):
            self.actions.append(action)
            self.step_number += 1
            if self.step_number == 1:
                return 1, 1.0, False, False, {}
            return 2, 2.0, True, False, {"outcome": "delivered", "delivered": True}

    class RecordingSarsa(Sarsa):
        def __init__(self):
            super().__init__(n_states=3, n_actions=2, gamma=0.9, alpha=0.5, epsilon=0.0, rng=np.random.default_rng(0))
            self.chosen = iter((0, 1))
            self.selected_actions = []
            self.received_actions = []

        def choose_action(self, state, *, force_random=False):
            action = next(self.chosen)
            self.selected_actions.append(action)
            return action

        def update(self, state, action, reward, next_state, *, terminated, truncated=False, next_action=None):
            self.received_actions.append(next_action)
            super().update(state, action, reward, next_state, terminated=terminated, truncated=truncated,
                           next_action=next_action)

    env = TwoStepEnv()
    agent = RecordingSarsa()
    agent.Q[1, 1] = 4.0
    total_return, length, delivered, dead, _ = _run_episode(agent, env)

    assert env.actions == [0, 1]
    assert agent.selected_actions == [0, 1]
    assert agent.received_actions == [1, None]
    assert agent.Q[0, 0] == 0.5 * (1.0 + 0.9 * 4.0)
    assert (total_return, length, delivered, dead) == (3.0, 2, True, False)


def test_episode_summary_reports_median_and_early_to_late_learning_change():
    summaries = [
        EpisodeSummary("qlearn", "S0", 0, float(value), 1, value > 0, False, value > 0)
        for value in [-10, -8, -4, -2, 0, 2, 4, 6, 8, 10]
    ]

    stats = summarise_episodes(summaries)

    assert stats["median_return"] == 1.0
    assert stats["early_mean_return"] == -9.0
    assert stats["late_mean_return"] == 9.0
    assert stats["return_improvement"] == 18.0
    assert stats["early_success_rate"] == 0.0
    assert stats["late_success_rate"] == 1.0


def test_first_visit_mc_update():
    agent = FirstVisitMonteCarlo(n_states=3, n_actions=2, gamma=0.9, alpha=0.5, epsilon=0.0, rng=np.random.default_rng(0))
    agent._episode_trace = [(0, 1, 1.0), (1, 0, 2.0)]
    agent.train_step(1, 0, 2.0, 2, True)
    # trace is (0,1,1) (1,0,2) (1,0,2): FIRST visit of (1,0) is t=1 -> G = 2 + 0.9*2.
    # (Pre-Stage-B this test expected 2.0, the LAST-visit return: ISSUES.md #16.)
    expected = 2.0 + 0.9 * 2.0
    assert abs(agent.Q[1, 0] - (0.0 + 0.5 * (expected - 0.0))) < 1e-12


def test_dyna_q_model_and_planning_update():
    agent = DynaQ(n_states=3, n_actions=2, gamma=0.9, alpha=0.5, epsilon=0.0, rng=np.random.default_rng(0), n_planning=2)
    agent.train_step(0, 1, 1.0, 1, False)
    assert agent.model_counts_for(0, 1) == {1: 1.0}
    assert agent.model_mean_reward(0, 1, 1) == 1.0
    assert agent.planning_updates == 2


def test_dyna_q_plus_bonus_increases_value():
    agent = DynaQPlus(n_states=3, n_actions=2, gamma=0.9, alpha=0.5, epsilon=0.0, rng=np.random.default_rng(0), n_planning=0, kappa=0.5)
    agent.update(0, 1, 0.0, 1, terminated=False)
    agent.update(1, 0, 0.0, 2, terminated=False)       # advances the clock: tau(0,1) = 1
    agent.Q[:] = 0.0
    agent.plan(200)
    assert agent.Q[0, 1] > 0.0                           # only the bonus can make it positive


def test_dyna_q_plus_tau_tracks_elapsed_steps_and_untried_actions():
    agent = DynaQPlus(n_states=3, n_actions=2, gamma=0.9, alpha=1.0, epsilon=0.0, rng=np.random.default_rng(0), n_planning=0, kappa=2.0)
    agent.update(0, 0, 1.0, 1, terminated=False)
    # the untried action (0,1) is a self-loop with reward 0
    assert agent.model_counts_for(0, 1) == {0: 1.0}
    assert agent.model_mean_reward(0, 1, 0) == 0.0
    assert agent.tau(0, 0) == 0.0 and agent.tau(0, 1) == 0.0
    agent.update(1, 1, 0.0, 2, terminated=False)
    assert agent.tau(0, 0) == 1.0 and agent.tau(0, 1) == 1.0 and agent.tau(1, 1) == 0.0
    # trying the fake action replaces the fake self-loop with the real outcome
    agent.update(0, 1, 3.0, 2, terminated=False)
    assert agent.model_counts_for(0, 1) == {2: 1.0}


def test_training_environment_stream_is_seeded_and_reproducible():
    def sample_start_states(seed):
        _, _, env, rngs = _train_agent_with_context("S0", "qlearn", seed=seed, episodes=0)
        env.set_rng(rngs.env)
        return [env.reset()[0] for _ in range(5)]

    first = sample_start_states(7)
    assert first == sample_start_states(7)
    assert first != sample_start_states(8)


@pytest.mark.parametrize("scenario", ["S1", "S2", "S3", "S4", "S5"])
def test_environment_scenario_changes_at_configured_training_episode(monkeypatch, scenario):
    cfg = load_config().override({"scenarios": {"change_episode": 2}})
    observed_params = []

    def record_episode(agent, env, **kwargs):
        observed_params.append(env.params)
        return 0.0, 1, False, False, 0

    monkeypatch.setattr(evaluation, "_run_episode", record_episode)
    summaries, _, _, _ = evaluation._train_agent_with_context(
        scenario,
        "qlearn",
        cfg=cfg,
        seed=3,
        episodes=4,
    )

    expected_params = evaluation.scenario_params(scenario, cfg)
    assert len(summaries) == 4
    assert [params.name for params in observed_params] == ["S0", "S0", scenario, scenario]
    assert observed_params[0].to_dict() == observed_params[1].to_dict()
    assert observed_params[2].to_dict() == expected_params.to_dict()
    assert observed_params[3].to_dict() == expected_params.to_dict()


def test_greedy_evaluation_uses_q_table_without_learning():
    class OneStepEnv:
        max_steps = 2

        def set_rng(self, rng):
            self.rng = rng

        def reset(self):
            return 0, {}

        def step(self, action):
            return 1, 5.0 if action == 1 else -5.0, True, False, {"outcome": "delivered" if action == 1 else "dead"}

    agent = QLearning(n_states=2, n_actions=2, initial_q=0.0, rng=np.random.default_rng(0))
    agent.Q[0] = [0.0, 3.0]
    before = agent.Q.copy()
    metrics = _evaluate_greedy(agent, OneStepEnv(), episodes=4, rng=np.random.default_rng(2))

    assert metrics["greedy_mean_return"] == 5.0
    assert metrics["greedy_median_return"] == 5.0
    assert metrics["greedy_success_rate"] == 1.0
    assert metrics["greedy_death_rate"] == 0.0
    assert np.array_equal(agent.Q, before)
