"""Stage C: Dyna-Q+ hand-computed bonuses and ST-Dyna detector tests."""

from __future__ import annotations

import numpy as np
import pytest

from rlbot.agents.tabular import DynaQPlus, STDyna
from rlbot.config import load_config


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


class _PlanPair:
    """Planning RNG that always replays one visited pair and its first successor."""

    def __init__(self, pair: int) -> None:
        self.pair = int(pair)

    def integers(self, _high: int, size: int | None = None) -> np.ndarray:
        return np.full(int(size), self.pair, dtype=np.int64)

    def random(self, n: int) -> np.ndarray:
        return np.zeros(int(n), dtype=np.float64)


def test_dyna_q_plus_bonus_grows_as_kappa_sqrt_tau_hand_computed():
    agent = DynaQPlus(
        n_states=3, n_actions=2, gamma=0.9, alpha=1.0, epsilon=0.0,
        rng=np.random.default_rng(0), n_planning=0, kappa=0.5,
    )
    agent.update(0, 0, 2.0, 1, terminated=False)
    agent.time_step += 4
    assert agent.tau(0, 0) == pytest.approx(4.0)
    assert agent.planning_bonus(0, 0) == pytest.approx(0.5 * np.sqrt(4.0))
    agent.Q[:] = 0.0
    agent.rng = _PlanPair(int(agent._pair[0, 0]))
    agent.plan(1)
    # r = 2, bonus = 0.5 * 2, Q(s') = 0, alpha = 1 -> Q = 3
    assert agent.Q[0, 0] == pytest.approx(2.0 + 0.5 * np.sqrt(4.0))


def test_dyna_q_plus_never_tried_action_is_self_loop_reward_zero():
    agent = DynaQPlus(
        n_states=3, n_actions=2, gamma=0.9, alpha=1.0, epsilon=0.0,
        rng=np.random.default_rng(0), n_planning=0, kappa=2.0,
    )
    agent.update(0, 0, 1.0, 1, terminated=False)
    assert agent.model_counts_for(0, 1) == {0: 1.0}
    assert agent.model_mean_reward(0, 1, 0) == 0.0
    assert agent.tau(0, 0) == 0.0 and agent.tau(0, 1) == 0.0
    agent.time_step += 4
    assert agent.planning_bonus(0, 1) == pytest.approx(2.0 * np.sqrt(4.0))
    agent.Q[:] = 0.0
    agent.rng = _PlanPair(int(agent._pair[0, 1]))
    agent.plan(1)
    # self-loop reward 0 + kappa*sqrt(4), bootstrap from Q(s)=0, alpha = 1
    assert agent.Q[0, 1] == pytest.approx(2.0 * np.sqrt(4.0))


def test_dyna_q_plus_no_bonus_for_pair_tried_this_step():
    kwargs = dict(
        n_states=3, n_actions=2, gamma=0.9, alpha=1.0, epsilon=0.0,
        rng=np.random.default_rng(0), n_planning=1,
    )
    zero = DynaQPlus(**kwargs, kappa=0.0)
    big = DynaQPlus(**kwargs, kappa=10.0)
    zero.update(0, 0, 1.0, 1, terminated=False)
    big.update(0, 0, 1.0, 1, terminated=False)
    assert big.planning_bonus(0, 0) == pytest.approx(0.0)
    assert zero.Q[0, 0] == pytest.approx(big.Q[0, 0])


def test_stdyna_rejects_true_transition_matrix():
    with pytest.raises(TypeError, match="true transition matrix"):
        STDyna(
            n_states=3, n_actions=2, rng=np.random.default_rng(0), n_planning=0,
            transition_baseline=np.zeros((3, 2, 3)),
        )


def test_stdyna_warmup_does_not_carry_alert_streak():
    cfg = load_config().override(
        {
            "st_dyna": {
                "ema_fast": 1.0,
                "ema_slow": 0.002,
                "alert_on_consecutive": 10,
                "warmup_episodes": 1,
                "n_sa_min": 3,
                "theta": 0.5,
            }
        }
    )
    agent = _stdyna(cfg=cfg, warmup_episodes=1, surprise_threshold=0.5)
    agent.begin_episode(0)
    for _ in range(20):
        agent.update(0, 0, 0.0, 1, terminated=False)
    for _ in range(12):
        agent.update(0, 0, 0.0, 2, terminated=False)
    assert not agent.alert
    agent.begin_episode(1)
    for _ in range(9):
        agent.update(0, 0, 0.0, 2, terminated=False)
        assert not agent.alert
    agent.update(0, 0, 0.0, 2, terminated=False)
    assert agent.alert


def test_stdyna_stationary_stream_does_not_alert():
    agent = _stdyna()
    agent.begin_episode(0)
    for _ in range(400):
        agent.update(0, 0, 0.0, 1, terminated=False)
    assert not agent.alert
    assert agent.forgetting_events == 0


def test_stdyna_alerts_after_transition_change_and_region_contains_pair():
    cfg = load_config().override(
        {
            "st_dyna": {
                "ema_fast": 1.0,
                "ema_slow": 0.002,
                "alert_on_consecutive": 1,
                "alert_off_consecutive": 50,
                "warmup_episodes": 0,
                "n_sa_min": 3,
                "theta": 0.5,
            }
        }
    )
    agent = _stdyna(cfg=cfg, warmup_episodes=0, surprise_threshold=0.5)
    agent.begin_episode(0)
    for _ in range(20):
        agent.update(0, 0, 0.0, 1, terminated=False)
    assert not agent.alert
    fired = None
    for step in range(1, 25):
        agent.update(0, 0, 0.0, 2, terminated=False)
        if agent.alert:
            fired = step
            break
    assert fired is not None and fired <= 20
    assert agent.region_pairs[0, 0]
    assert agent.forgetting_events == 1
    assert agent.forgetting_events == len(agent.alert_log)


def test_stdyna_alert_clears_and_frozen_baseline_does_not_absorb_change():
    cfg = load_config().override(
        {
            "st_dyna": {
                "ema_fast": 1.0,
                "ema_slow": 0.002,
                "alert_on_consecutive": 1,
                "alert_off_consecutive": 5,
                "release_ratio": 0.5,
                "warmup_episodes": 0,
                "n_sa_min": 3,
                "theta": 0.5,
                "forget_scale": 0.2,
            }
        }
    )
    agent = _stdyna(cfg=cfg, warmup_episodes=0)
    agent.begin_episode(0)
    for _ in range(20):
        agent.update(0, 0, 0.0, 1, terminated=False)
    fired = False
    for _ in range(8):
        agent.update(0, 0, 0.0, 2, terminated=False)
        if agent.alert:
            fired = True
            break
    assert fired
    frozen_b = float(agent.b)
    for _ in range(3):
        agent.update(0, 0, 0.0, 2, terminated=False)
        assert agent.alert
        assert agent.b == pytest.approx(frozen_b)
    for _ in range(120):
        agent.update(0, 0, 0.0, 2, terminated=False)
    assert not agent.alert
    assert agent.alert_log[0]["end_step"] > 0


def test_stdyna_forgetting_scales_counts_once_and_never_deletes():
    cfg = load_config().override(
        {
            "st_dyna": {
                "ema_fast": 1.0,
                "alert_on_consecutive": 1,
                "warmup_episodes": 0,
                "n_sa_min": 3,
                "forget_scale": 0.2,
                "theta": 0.5,
            }
        }
    )
    agent = _stdyna(cfg=cfg, warmup_episodes=0)
    agent.begin_episode(0)
    for _ in range(10):
        agent.update(0, 0, 1.0, 1, terminated=False)
    before = dict(agent.model_counts_for(0, 0))
    assert before[1] == pytest.approx(10.0)
    for _ in range(8):
        agent.update(0, 0, 1.0, 2, terminated=False)
        if agent.alert:
            break
    assert agent.alert
    after = agent.model_counts_for(0, 0)
    assert 1 in after and 2 in after
    assert after[1] == pytest.approx(0.2 * 10.0)
    pair_id = int(agent._pair[0, 0])
    assert pair_id >= 0
    assert int(agent._nsucc[pair_id]) >= 2
    held = after[1]
    agent.update(0, 0, 1.0, 2, terminated=False)
    assert agent.alert
    assert agent.forgetting_events == 1
    assert agent.model_counts_for(0, 0)[1] == pytest.approx(held)


def test_stdyna_em_as_are_global_not_per_pair():
    cfg = load_config().override(
        {"st_dyna": {"ema_fast": 1.0, "ema_slow": 0.0, "warmup_episodes": 0, "n_sa_min": 3}}
    )
    agent = _stdyna(cfg=cfg, warmup_episodes=0)
    agent.begin_episode(0)
    for _ in range(5):
        agent.update(0, 0, 0.0, 1, terminated=False)
        agent.update(1, 0, 0.0, 2, terminated=False)
    f_one = float(agent.f)
    agent.update(0, 0, 0.0, 3, terminated=False)
    assert agent.f != pytest.approx(f_one)
    assert not hasattr(agent, "fast_surprise")


def test_stdyna_scattered_high_scores_do_not_trigger_via_global_counter():
    cfg = load_config().override(
        {
            "st_dyna": {
                "ema_fast": 1.0,
                "ema_slow": 0.0,
                "alert_on_consecutive": 10,
                "warmup_episodes": 0,
                "n_sa_min": 3,
                "theta": 0.5,
            }
        }
    )
    agent = _stdyna(cfg=cfg, warmup_episodes=0)
    agent.begin_episode(0)
    for _ in range(10):
        agent.update(0, 0, 0.0, 1, terminated=False)
    for _ in range(9):
        agent.update(0, 0, 0.0, 2, terminated=False)
        for _gap in range(20):
            agent.update(0, 0, 0.0, 1, terminated=False)
    assert not agent.alert


def test_stdyna_off_alert_has_no_dyna_q_plus_bonus():
    agent = _stdyna(kappa=5.0, n_planning=0)
    agent.begin_episode(0)
    agent.update(0, 0, 1.0, 1, terminated=False)
    agent.time_step += 4
    assert not agent.alert
    assert agent._bonus(np.array([0], dtype=np.int64)) is None


def test_stdyna_local_bonus_only_inside_region_during_alert():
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
    agent = _stdyna(cfg=cfg, kappa=1.0, warmup_episodes=0, n_planning=0)
    agent.begin_episode(0)
    for _ in range(8):
        agent.update(0, 0, 0.0, 1, terminated=False)
    agent.update(1, 0, 0.0, 2, terminated=False)
    for _ in range(8):
        agent.update(0, 0, 0.0, 2, terminated=False)
        if agent.alert:
            break
    assert agent.alert
    agent.time_step += 4
    pairs = np.arange(agent.n_visited_pairs, dtype=np.int64)
    bonus = agent._bonus(pairs)
    assert bonus is not None
    for i, pair in enumerate(pairs.tolist()):
        s, a = int(agent._vs[pair]), int(agent._va[pair])
        if agent.region_pairs[s, a]:
            assert bonus[i] > 0.0
        else:
            assert bonus[i] == pytest.approx(0.0)


def test_surprise_is_hand_computed_from_the_agents_own_counts():
    agent = _stdyna()
    agent.begin_episode(0)
    agent.update(0, 0, 0.0, 1, terminated=False)
    agent.update(0, 0, 0.0, 1, terminated=False)
    assert agent._surprise_z(0, 0, 2, False) is None
    agent.update(0, 0, 0.0, 1, terminated=False)
    z = agent._surprise_z(0, 0, 2, False)
    p_hat = (0.0 + 0.1) / (3.0 + 0.1 * 7.0)
    assert z == pytest.approx(min(float(-np.log(p_hat)), 6.0))


def test_epsilon_boost_decays_linearly_back_to_base():
    agent = _stdyna(epsilon=0.1, epsilon_boost=0.3, boost_decay_episodes=500, warmup_episodes=0)
    agent.boost_start_episode = 0
    agent.begin_episode(0)
    assert agent.epsilon == pytest.approx(0.3)
    agent.begin_episode(250)
    assert agent.epsilon == pytest.approx(0.3 + (0.1 - 0.3) * (250 / 500))
    agent.begin_episode(500)
    assert agent.epsilon == pytest.approx(0.1)
    assert agent.boost_start_episode is None


def test_radius_none_keeps_only_the_surprised_pairs():
    """Amendment 1: 'none' does not expand to other actions, battery levels, or cells."""
    from rlbot.env.robot_env import encode

    cfg = load_config().override(
        {
            "st_dyna": {
                "ema_fast": 1.0,
                "ema_slow": 0.002,
                "alert_on_consecutive": 1,
                "warmup_episodes": 0,
                "n_sa_min": 3,
                "theta": 0.5,
            }
        }
    )
    n_levels, n_carry = 2, 2
    agent = STDyna(
        n_states=12,
        n_actions=2,
        gamma=0.9,
        alpha=1.0,
        epsilon=0.0,
        rng=np.random.default_rng(0),
        n_planning=0,
        kappa=0.01,
        cfg=cfg,
        warmup_episodes=0,
        surprise_threshold=0.5,
        local_radius="none",
        state_cells=((0, 0), (1, 0), (2, 0)),
        n_levels=n_levels,
        n_carry=n_carry,
    )
    agent.begin_episode(0)
    for _ in range(8):
        agent.update(0, 0, 0.0, 1, terminated=False)
    fired = False
    for _ in range(8):
        agent.update(0, 0, 0.0, 2, terminated=False)
        if agent.alert:
            fired = True
            break
    assert fired
    other_battery = encode(0, 1, 0, n_levels=n_levels, n_carry=n_carry)
    assert agent.region_pairs[0, 0]
    assert not agent.region_pairs[0, 1]
    assert not agent.region_pairs[other_battery].any()


def test_hybrid_switch_off_matches_plain_stdyna():
    """E6 switch off must ignore a stored global kappa (behaviour unchanged)."""
    plain = _stdyna(weak_global_kappa=0.0, n_planning=0, epsilon=0.0)
    switched_off = _stdyna(
        weak_global_kappa=0.05,
        global_bonus_enabled=False,
        n_planning=0,
        epsilon=0.0,
    )
    for episode in range(3):
        plain.begin_episode(episode)
        switched_off.begin_episode(episode)
        for step in range(6):
            nxt = 1 if step % 2 == 0 else 2
            plain.update(0, 0, 1.0, nxt, terminated=False)
            switched_off.update(0, 0, 1.0, nxt, terminated=False)
    assert np.allclose(plain.Q, switched_off.Q)
    pairs = np.arange(switched_off.n_visited_pairs, dtype=np.int64)
    assert pairs.size > 0
    assert switched_off._bonus(pairs) is None
    assert plain._bonus(pairs) is None
    switched_on = _stdyna(
        weak_global_kappa=0.05,
        global_bonus_enabled=True,
        n_planning=0,
        epsilon=0.0,
        kappa=0.0,
    )
    switched_on.begin_episode(0)
    switched_on.update(0, 0, 1.0, 1, terminated=False)
    switched_on.time_step += 4
    assert not switched_on.alert
    on_pairs = np.arange(switched_on.n_visited_pairs, dtype=np.int64)
    bonus = switched_on._bonus(on_pairs)
    assert bonus is not None
    assert float(np.min(bonus)) > 0.0


def test_region_is_manhattan_ball_over_battery_and_carry():
    from rlbot.env.robot_env import encode

    cfg = load_config().override(
        {
            "st_dyna": {
                "ema_fast": 1.0,
                "ema_slow": 0.002,
                "alert_on_consecutive": 1,
                "warmup_episodes": 0,
                "n_sa_min": 3,
                "theta": 0.5,
            }
        }
    )
    n_levels, n_carry = 2, 2
    agent = STDyna(
        n_states=12,
        n_actions=2,
        gamma=0.9,
        alpha=1.0,
        epsilon=0.0,
        rng=np.random.default_rng(0),
        n_planning=0,
        kappa=0.01,
        cfg=cfg,
        warmup_episodes=0,
        surprise_threshold=0.5,
        local_radius=2,
        state_cells=((0, 0), (2, 0), (4, 0)),
        n_levels=n_levels,
        n_carry=n_carry,
    )
    agent.begin_episode(0)
    for _ in range(8):
        agent.update(0, 0, 0.0, 1, terminated=False)
    fired = False
    for _ in range(8):
        agent.update(0, 0, 0.0, 2, terminated=False)
        if agent.alert:
            fired = True
            break
    assert fired
    near = encode(1, 1, 1, n_levels=n_levels, n_carry=n_carry)
    far = encode(2, 0, 0, n_levels=n_levels, n_carry=n_carry)
    assert agent.region_pairs[0, 0] and agent.region_pairs[0, 1]
    assert agent.region_pairs[near, 0] and agent.region_pairs[near, 1]
    assert not agent.region_pairs[far].any()


def test_factory_stdyna_runs_without_a_true_model():
    from rlbot.agents.evaluation import make_agent

    cfg = load_config()
    agent = make_agent(
        "stdyna",
        cfg,
        np.random.default_rng(0),
        {
            "forget": False,
            "local_bonus": False,
            "epsilon_boost_on": False,
            "weak_global_kappa": 0.001,
            "theta": 0.8,
            "boost_decay_episodes": 100,
        },
    )
    assert isinstance(agent, STDyna)
    assert not hasattr(agent, "transition_baseline")
    assert agent.warmup_episodes == 500
    assert agent.epsilon_boost == pytest.approx(0.3)
    assert agent.boost_decay_episodes == 100
    assert agent.forget is False
    assert agent.local_bonus is False
    assert agent.epsilon_boost_on is False
    assert agent.weak_global_kappa == pytest.approx(0.001)
    assert agent.theta == pytest.approx(0.8)


def test_production_agent_modules_do_not_import_legacy():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "rlbot" / "agents"
    for name in ("tabular.py", "evaluation.py", "runner.py"):
        text = (root / name).read_text(encoding="utf-8")
        assert "rlbot.agents.legacy" not in text
        assert "import legacy" not in text
