"""Stage E ST-Dyna: inert-detector equivalence, variants off, oracle-trigger."""

from __future__ import annotations

import numpy as np
import pytest

from rlbot.agents.evaluation import _run_episode, make_agent
from rlbot.agents.tabular import DynaQ, DynaQPlus, STDyna
from rlbot.config import load_config
from rlbot.env.robot_env import RobotEnv
from rlbot.physics.dynamics import nominal_params
from rlbot.seeding import make_rngs


def _stdyna(**kwargs):
    defaults = dict(
        n_states=4,
        n_actions=2,
        gamma=0.9,
        alpha=1.0,
        epsilon=0.0,
        rng=np.random.default_rng(0),
        n_planning=0,
        kappa=0.01,
        warmup_episodes=0,
        surprise_threshold=0.5,
    )
    defaults.update(kwargs)
    return STDyna(**defaults)


def _pair_overrides():
    return {
        "n_planning": 5,
        "epsilon": 0.1,
        "epsilon_schedule": "fixed",
        "alpha": 0.1,
        "initial_q": 0.0,
    }


def test_inert_stdyna_matches_dyna_same_seed_same_rng_order():
    """With theta = inf the detector never fires; trajectories must match Dyna-Q.

    This is the test that FAILS if ST-Dyna still inserts Dyna-Q+ fake self-loops
    (those extra model pairs change planning's RNG draws).
    """
    cfg = load_config()
    seed = 107
    episodes = 25
    ov = _pair_overrides()
    rngs_d = make_rngs(base_seed=int(cfg.project.base_seed), run_id=seed, cfg=cfg)
    rngs_s = make_rngs(base_seed=int(cfg.project.base_seed), run_id=seed, cfg=cfg)
    env_d = RobotEnv(cfg=cfg, rng=rngs_d.env)
    env_s = RobotEnv(cfg=cfg, rng=rngs_s.env)
    env_d.set_params(nominal_params(cfg))
    env_s.set_params(nominal_params(cfg))
    dyna = make_agent("dyna", cfg, rngs_d.agent, ov)
    stdyna = make_agent(
        "stdyna",
        cfg,
        rngs_s.agent,
        {**ov, "theta": float("inf"), "forget": True, "epsilon_boost_on": True},
    )
    ret_d, ret_s = [], []
    for ep in range(episodes):
        t_d, l_d, *_ = _run_episode(dyna, env_d, episode_index=ep)
        t_s, l_s, *_ = _run_episode(stdyna, env_s, episode_index=ep)
        ret_d.append(t_d)
        ret_s.append(t_s)
        assert l_d == l_s
    assert ret_d == ret_s
    assert np.allclose(dyna.Q, stdyna.Q)
    assert int(dyna.n_visited_pairs) == int(stdyna.n_visited_pairs)
    assert stdyna.alert_log == []


def test_old_dynaqplus_self_loops_break_equivalence():
    """Failing-first evidence: DynaQPlus.model_update on ST-Dyna adds extra pairs."""
    cfg = load_config()
    seed = 107
    ov = _pair_overrides()
    rngs_d = make_rngs(base_seed=int(cfg.project.base_seed), run_id=seed, cfg=cfg)
    rngs_s = make_rngs(base_seed=int(cfg.project.base_seed), run_id=seed, cfg=cfg)
    env_d = RobotEnv(cfg=cfg, rng=rngs_d.env)
    env_s = RobotEnv(cfg=cfg, rng=rngs_s.env)
    env_d.set_params(nominal_params(cfg))
    env_s.set_params(nominal_params(cfg))
    dyna = make_agent("dyna", cfg, rngs_d.agent, ov)
    stdyna = make_agent("stdyna", cfg, rngs_s.agent, {**ov, "theta": float("inf")})
    stdyna.model_update = DynaQPlus.model_update.__get__(stdyna, STDyna)
    _run_episode(dyna, env_d, episode_index=0)
    _run_episode(stdyna, env_s, episode_index=0)
    assert int(stdyna.n_visited_pairs) > int(dyna.n_visited_pairs)


def test_variant_switches_off_leave_default_q_unchanged():
    a = _stdyna(n_planning=0, epsilon=0.0, forget=True, local_bonus=True, epsilon_boost_on=True)
    b = _stdyna(n_planning=0, epsilon=0.0, forget=True, local_bonus=True, epsilon_boost_on=True)
    for ep in range(4):
        a.begin_episode(ep)
        b.begin_episode(ep)
        for step in range(8):
            nxt = 1 if step % 2 == 0 else 2
            a.update(0, 0, 1.0, nxt, terminated=False)
            b.update(0, 0, 1.0, nxt, terminated=False)
    assert np.allclose(a.Q, b.Q)


def test_forget_off_does_not_scale_counts():
    cfg = load_config().override(
        {
            "st_dyna": {
                "ema_fast": 1.0,
                "alert_on_consecutive": 1,
                "warmup_episodes": 0,
                "n_sa_min": 3,
                "theta": 0.5,
            }
        }
    )
    agent = _stdyna(cfg=cfg, warmup_episodes=0, forget=False, n_planning=0)
    agent.begin_episode(0)
    for _ in range(10):
        agent.update(0, 0, 1.0, 1, terminated=False)
    before = dict(agent.model_counts_for(0, 0))
    for _ in range(8):
        agent.update(0, 0, 1.0, 2, terminated=False)
        if agent.alert:
            break
    assert agent.alert
    after = agent.model_counts_for(0, 0)
    assert after[1] == pytest.approx(before[1])
    assert agent.forgetting_events == 0


def test_no_epsilon_boost_keeps_base_epsilon():
    agent = _stdyna(
        epsilon=0.1, epsilon_boost=0.3, boost_decay_episodes=10,
        warmup_episodes=0, epsilon_boost_on=False, n_planning=0,
    )
    agent.boost_start_episode = 0
    agent.begin_episode(0)
    assert agent.epsilon == pytest.approx(0.1)


def test_oracle_trigger_fires_full_response_at_configured_episode():
    region = np.zeros((4, 2), dtype=bool)
    region[0, 0] = True
    agent = _stdyna(
        n_planning=0, warmup_episodes=0, forget=True, epsilon_boost_on=True,
        epsilon=0.1, epsilon_boost=0.3, oracle_trigger=True, oracle_episode=1,
        oracle_region=region,
    )
    agent.begin_episode(0)
    for _ in range(5):
        agent.update(0, 0, 1.0, 1, terminated=False)
    assert not agent.alert
    counts_before = dict(agent.model_counts_for(0, 0))
    agent.begin_episode(1)
    assert agent.alert
    assert agent.forgetting_events == 1
    assert agent.epsilon == pytest.approx(0.3)
    assert agent.region_pairs[0, 0]
    assert not agent.region_pairs[0, 1]
    after = agent.model_counts_for(0, 0)
    assert after[1] == pytest.approx(0.2 * counts_before[1])
