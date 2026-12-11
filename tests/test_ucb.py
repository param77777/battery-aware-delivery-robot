"""UCB-style action selection: untried first, then Q + c sqrt(ln(N_s+1)/N_sa)."""

from __future__ import annotations

import numpy as np
import pytest

from rlbot.agents.tabular import QLearning


def test_ucb_picks_untried_actions_first_lowest_index():
    agent = QLearning(
        n_states=2, n_actions=3, gamma=0.9, alpha=1.0, epsilon=1.0,
        rng=np.random.default_rng(0), exploration="ucb", ucb_c=1.0,
    )
    agent.Q[0] = np.array([10.0, 0.0, 5.0])
    assert agent.select_action(0) == 0
    agent._record_visit(0, 0)
    assert agent.select_action(0) == 1
    agent._record_visit(0, 1)
    assert agent.select_action(0) == 2


def test_ucb_bonus_hand_computed_in_return_units():
    agent = QLearning(
        n_states=1, n_actions=2, gamma=0.9, alpha=1.0, epsilon=0.0,
        rng=np.random.default_rng(0), exploration="ucb", ucb_c=5.0,
    )
    agent.Q[0] = np.array([0.0, 1.0])
    for _ in range(3):
        agent._record_visit(0, 0)
    agent._record_visit(0, 1)
    # N_s = 4, N_00 = 3, N_01 = 1
    bonus0 = 5.0 * np.sqrt(np.log(4.0 + 1.0) / 3.0)
    bonus1 = 5.0 * np.sqrt(np.log(4.0 + 1.0) / 1.0)
    score = agent.Q[0] + np.array([bonus0, bonus1])
    assert agent.select_action(0) == int(np.argmax(score))
    assert bonus1 > bonus0
