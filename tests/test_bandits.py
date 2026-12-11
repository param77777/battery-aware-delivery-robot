"""Bandit tests: testbed statistics, update rules, tie-breaking, bounds.

Every statistical assertion uses a fixed generator from :mod:`rlbot.seeding`, so
failures are reproducible. Tolerances are stated in standard errors.
"""

from __future__ import annotations

import numpy as np
import pytest

from rlbot.bandits.agents import EpsilonGreedy, GradientBandit, UCB, argmax_uniform_ties
from rlbot.bandits.runner import PER_RUN_KEYS, run_bandit
from rlbot.bandits.testbed import BanditTestbed
from rlbot.config import Config
from rlbot.seeding import STREAMS, make_rng
from rlbot.stats.bootstrap import bootstrap_ci


def _testbed_rng(tag: int = 0) -> np.random.Generator:
    return make_rng(0, tag, STREAMS["testbed"])


def _agent_rng(tag: int = 0) -> np.random.Generator:
    return make_rng(0, tag, STREAMS["bandit"])


# ---------------------------------------------------------------------------
# Testbed statistics
# ---------------------------------------------------------------------------
def test_q_star_moments() -> None:
    runs, k = 4000, 10
    testbed = BanditTestbed(k, runs, _testbed_rng(1))
    values = testbed.q_star.ravel()
    n = values.size
    assert abs(values.mean()) < 4.0 / np.sqrt(n)
    assert abs(values.std() - 1.0) < 0.05


def test_reward_mean_equals_q_star() -> None:
    """Each arm's empirical mean reward must match its q*."""
    runs, k, repeats = 2000, 10, 20
    testbed = BanditTestbed(k, runs, _testbed_rng(2))
    totals = np.zeros((runs, k))
    for arm in range(k):
        for _ in range(repeats):
            totals[:, arm] += testbed.pull(np.full(runs, arm))
    empirical = totals / repeats
    error = empirical - testbed.q_star
    se_error = 1.0 / np.sqrt(repeats) / np.sqrt(runs * k)  # se of the mean error
    assert abs(error.mean()) < 4.0 * se_error
    assert np.abs(error.mean(axis=0)).max() < 4.0 / np.sqrt(repeats * runs)


def test_random_walk_variance_matches_theory() -> None:
    """Var(q*(T) - q*(0)) = T * walk_sd^2 (Exercise 2.5)."""
    runs, k, steps, walk_sd = 2000, 10, 100, 0.01
    testbed = BanditTestbed(k, runs, _testbed_rng(3), nonstationary=True, walk_sd=walk_sd)
    start = testbed.q_star.copy()
    for _ in range(steps):
        testbed.pull(np.zeros(runs, dtype=np.int64))
    delta = (testbed.q_star - start).ravel()
    expected_var = steps * walk_sd**2
    assert abs(delta.mean()) < 3.0 * np.sqrt(expected_var) / np.sqrt(delta.size)
    assert abs(delta.var() - expected_var) < 0.001


def test_optimal_actions_follow_the_current_q_star() -> None:
    runs, k = 50, 4
    testbed = BanditTestbed(k, runs, _testbed_rng(4), nonstationary=True)
    testbed.q_star = np.tile(np.array([0.0, 1.0, 2.0, -1.0]), (runs, 1))
    assert (testbed.optimal_actions() == 2).all()
    assert (testbed.best_q() == 2.0).all()
    assert np.allclose(testbed.q_of(np.full(runs, 1)), 1.0)
    start = testbed.optimal_actions().copy()
    for _ in range(5000):  # drift far enough (sd ~0.7) that some runs change their best arm
        testbed.pull(np.zeros(runs, dtype=np.int64))
    changed = (testbed.optimal_actions() != start).mean()
    assert changed > 0.05, f"optimal arm barely moved under drift: {changed:.3f}"
    assert np.allclose(testbed.best_q(), testbed.q_of(testbed.optimal_actions()))


def test_best_q_and_optimal_actions_are_consistent() -> None:
    testbed = BanditTestbed(5, 100, _testbed_rng(5))
    best = testbed.best_q()
    chosen = testbed.q_of(testbed.optimal_actions())
    assert np.allclose(best, chosen)
    assert testbed.is_optimal(testbed.optimal_actions()).all()


# ---------------------------------------------------------------------------
# Update rules against a plain Python loop
# ---------------------------------------------------------------------------
def test_sample_average_matches_loop_reference() -> None:
    actions = np.array([0, 1, 2, 1, 1])
    rewards = np.array([1.0, 2.0, -1.0, 0.5, 3.0])
    agent = EpsilonGreedy(3, 1, eps=0.0, q0=0.0, alpha=None)
    for action, reward in zip(actions, rewards):
        agent.update(np.array([action]), np.array([reward]))

    q = np.zeros(3)
    counts = np.zeros(3)
    for action, reward in zip(actions, rewards):
        counts[action] += 1
        q[action] += (reward - q[action]) / counts[action]
    assert np.allclose(agent.Q[0], q)
    assert np.array_equal(agent.N[0], counts)


def test_constant_alpha_matches_loop_reference() -> None:
    actions = np.array([0, 1, 0, 0, 1])
    rewards = np.array([1.0, -1.0, 2.0, 0.0, 1.0])
    agent = EpsilonGreedy(2, 1, eps=0.0, q0=5.0, alpha=0.1)
    for action, reward in zip(actions, rewards):
        agent.update(np.array([action]), np.array([reward]))

    q = np.full(2, 5.0)
    for action, reward in zip(actions, rewards):
        q[action] += 0.1 * (reward - q[action])
    assert np.allclose(agent.Q[0], q)


def test_ucb_update_uses_sample_averages() -> None:
    agent = UCB(2, 1, c=2.0)
    agent.update(np.array([1]), np.array([4.0]))
    agent.update(np.array([1]), np.array([2.0]))
    assert agent.Q[0, 1] == pytest.approx(3.0)
    assert agent.N[0, 1] == 2
    assert agent.t == 2


def test_gradient_bandit_update_matches_loop_reference() -> None:
    agent = GradientBandit(2, 1, alpha=0.5, baseline=True)
    actions = np.array([0, 0, 1])
    rewards = np.array([2.0, 0.0, 1.0])
    for action, reward in zip(actions, rewards):
        agent.update(np.array([action]), np.array([reward]))

    h = np.zeros(2)
    r_bar = 0.0
    for step, (action, reward) in enumerate(zip(actions, rewards), start=1):
        r_bar += (reward - r_bar) / step
        shifted = h - h.max()
        exp = np.exp(shifted)
        probs = exp / exp.sum()
        onehot = np.zeros(2)
        onehot[action] = 1.0
        h += 0.5 * (reward - r_bar) * (onehot - probs)
    assert np.allclose(agent.H[0], h)


# ---------------------------------------------------------------------------
# Action selection
# ---------------------------------------------------------------------------
def test_tie_break_is_uniform() -> None:
    runs, k = 20000, 10
    agent = EpsilonGreedy(k, runs, eps=0.0)
    actions = agent.select(_agent_rng(6))
    counts = np.bincount(actions, minlength=k)
    assert counts.sum() == runs
    tolerance = 4.0 * np.sqrt(runs * (1.0 / k) * (1.0 - 1.0 / k))
    assert np.abs(counts - runs / k).max() < tolerance


def test_argmax_uniform_ties_prefers_the_maximisers() -> None:
    scores = np.array([[1.0, 5.0, 5.0, 0.0], [3.0, 0.0, 1.0, 2.0]])
    rng = _agent_rng(7)  # ONE generator reused: fresh per-draw generators would repeat
    draws = np.stack([argmax_uniform_ties(scores, rng) for _ in range(200)])
    assert (draws[:, 1] == 0).all(), "row with a unique maximum must always pick it"
    assert set(draws[:, 0].tolist()) <= {1, 2}, "ties must only resolve to a maximiser"
    counts = np.bincount(draws[:, 0], minlength=4)
    assert counts[1] > 50 and counts[2] > 50, f"the two maximisers should split: {counts}"
    assert abs(counts[1] - counts[2]) < 60, "tie-breaking should be even-handed"


def test_ucb_tries_every_arm_before_any_arm_twice() -> None:
    runs, k = 8, 10
    agent = UCB(k, runs, c=2.0)
    rng = _agent_rng(8)
    actions = []
    for _ in range(k):
        act = agent.select(rng)
        actions.append(act.copy())
        agent.update(act, np.zeros(runs))
    for run in range(runs):
        assert sorted(int(actions[t][run]) for t in range(k)) == list(range(k))


def test_greedy_sample_average_locks_in_on_a_lucky_first_arm() -> None:
    """The textbook failure mode of eps=0 with sample averages."""
    agent = EpsilonGreedy(2, 1, eps=0.0, q0=0.0, alpha=None)
    rng = _agent_rng(9)
    # Give arm 0 a lucky first reward; from then on Q(0) > Q(1) and eps=0 never explores.
    agent.update(np.array([0]), np.array([1.0]))
    rewards_of = {0: 1.0, 1: 0.0}
    actions = []
    for _ in range(20):
        action = int(agent.select(rng)[0])
        actions.append(action)
        agent.update(np.array([action]), np.array([rewards_of[action]]))
    assert set(actions) == {0}, f"greedy should stay on arm 0, saw {set(actions)}"
    assert agent.Q[0, 0] > agent.Q[0, 1]
    assert agent.N[0, 1] == 0, "the worse arm must never be tried again"


def test_optimistic_initial_values_try_every_arm_first() -> None:
    runs, k = 50, 10
    agent = EpsilonGreedy(k, runs, eps=0.0, q0=5.0, alpha=0.1)
    rng = _agent_rng(10)
    for step in range(k):
        action = agent.select(rng)
        agent.update(action, np.zeros(runs))  # rewards ~0 << Q0
        if step >= k - 1:
            break
    assert (agent.N == 1).all(), "every arm must be tried exactly once before repeating"


def test_epsilon_greedy_explores_at_the_right_rate() -> None:
    runs, k = 20000, 10
    agent = EpsilonGreedy(k, runs, eps=0.3)
    actions = agent.select(_agent_rng(11))
    # With all Q equal, every action is greedy, so the choice is 0.3 uniform + 0.7 ties.
    counts = np.bincount(actions, minlength=k)
    assert 0.7 <= counts.sum() / runs == 1.0
    assert np.abs(counts / runs - 1.0 / k).max() < 0.02


# ---------------------------------------------------------------------------
# Analytic bounds (also used as gates in E1)
# ---------------------------------------------------------------------------
def test_stationary_bounds_hold_on_a_small_run(cfg: Config) -> None:
    k = int(cfg.bandits.k_arms)
    runs, steps = 400, 400
    result = run_bandit(
        lambda: EpsilonGreedy(k, runs, eps=0.1),
        lambda rng: BanditTestbed(k, runs, rng),
        steps,
        runs,
        42,
        name="eps=0.1",
        cfg=cfg,
    )
    from experiments.e1_bandits import expected_max_of_k_normals

    bound = expected_max_of_k_normals(k)
    mean = float(np.mean(result.per_run["reward_all"]))
    se = float(np.std(result.per_run["reward_all"], ddof=1) / np.sqrt(runs))
    assert mean <= bound + 3.0 * se, f"mean reward {mean:.3f} exceeded bound {bound:.3f}"

    eps = 0.1
    limit = 1.0 - eps + eps / k
    optimal = float(np.mean(result.per_run["optimal_late"]))
    se_opt = float(np.std(result.per_run["optimal_late"], ddof=1) / np.sqrt(runs))
    assert optimal <= limit + 3.0 * se_opt, f"optimal fraction {optimal:.3f} > bound {limit:.3f}"


def test_per_run_scalars_are_present_and_sane(cfg: Config) -> None:
    runs, steps, k = 30, 50, 5
    result = run_bandit(
        lambda: EpsilonGreedy(k, runs, eps=0.2),
        lambda rng: BanditTestbed(k, runs, rng),
        steps,
        runs,
        7,
        name="check",
        cfg=cfg,
        early_window=10,
        late_window=10,
    )
    for key in PER_RUN_KEYS:
        assert result.per_run[key].shape == (runs,), f"{key} has the wrong shape"
    assert result.reward_sum.shape == (steps,)
    assert np.allclose(result.pct_optimal() * runs, result.optimal_count)
    assert np.all(result.pct_optimal() <= 1.0)
    assert np.allclose(
        np.mean(result.per_run["reward_all"]), np.mean(result.reward_sum) / runs
    ), "average reward per run must equal the stepwise average over runs"
    assert np.allclose(
        np.mean(result.per_run["optimal_all"]), result.optimal_count.sum() / runs / steps
    )


def test_bootstrap_ci_brackets_the_mean() -> None:
    values = np.linspace(0.0, 1.0, 50)
    ci = bootstrap_ci(values, resamples=400, level=0.95, rng=make_rng(0, 0, STREAMS["eval"]))
    assert ci.lo <= ci.mean <= ci.hi
    assert ci.lo < ci.hi
    assert ci.n == 50


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
def test_same_seed_gives_identical_results(cfg: Config) -> None:
    runs, steps, k = 40, 30, 5
    kwargs = dict(agent_factory=lambda: EpsilonGreedy(k, runs, eps=0.1),
                  testbed_factory=lambda rng: BanditTestbed(k, runs, rng),
                  steps=steps, runs=runs)
    first = run_bandit(cfg=cfg, seed=3, name="a", **kwargs)
    second = run_bandit(cfg=cfg, seed=3, name="a", **kwargs)
    third = run_bandit(cfg=cfg, seed=4, name="a", **kwargs)
    assert np.array_equal(first.reward_sum, second.reward_sum)
    assert np.array_equal(first.per_run["reward_all"], second.per_run["reward_all"])
    assert not np.array_equal(first.reward_sum, third.reward_sum)


def test_methods_in_one_study_share_the_same_q_star() -> None:
    """Identical testbed seed => identical q* trajectory, whatever the agent does."""
    k, runs = 10, 200
    left = BanditTestbed(k, runs, make_rng(0, 5, STREAMS["testbed"]), nonstationary=True)
    right = BanditTestbed(k, runs, make_rng(0, 5, STREAMS["testbed"]), nonstationary=True)
    for _ in range(50):
        left.pull(np.zeros(runs, dtype=np.int64))
        right.pull(np.full(runs, k - 1, dtype=np.int64))
    assert np.array_equal(left.q_star, right.q_star), "the drift must not depend on the actions"


def test_npz_round_trip(tmp_path) -> None:
    from rlbot.bandits.runner import BanditResult

    k, runs, steps = 5, 20, 15
    result = run_bandit(
        lambda: EpsilonGreedy(k, runs, eps=0.1),
        lambda rng: BanditTestbed(k, runs, rng),
        steps,
        runs,
        1,
        name="round-trip",
    )
    path = result.to_npz(tmp_path / "x.npz")
    loaded = BanditResult.from_npz(path)
    assert loaded.name == "round-trip" and loaded.steps == steps and loaded.runs == runs
    assert np.array_equal(loaded.reward_sum, result.reward_sum)
    assert loaded.matches("round-trip", steps, runs, k)
    assert not loaded.matches("other", steps, runs, k)
    assert not loaded.matches("round-trip", steps + 1, runs, k), "size change must invalidate"


def test_cache_path_keeps_quick_and_full_runs_apart(tmp_path) -> None:
    """Regression: a --quick run must not overwrite a full run's cached data."""
    from rlbot.bandits.runner import cache_path

    full = cache_path(tmp_path, "S-a", "eps=0.1 (sample avg)", 2000, 1000)
    quick = cache_path(tmp_path, "S-a", "eps=0.1 (sample avg)", 200, 300)
    assert full != quick
    assert "r2000s1000" in full.name and "r200s300" in quick.name
    for path in (full, quick):
        assert path.name == path.name.replace(" ", "_")
        assert "=" not in path.name and "(" not in path.name
