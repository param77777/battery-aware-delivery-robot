"""Config loader, override merging, validation and scenario parsing."""

from __future__ import annotations

import math

import pytest

from rlbot.config import Config, get_scenario, load_config, scenario_names, validate_config
from rlbot.paths import DEFAULT_CONFIG_PATH


def test_load_config_has_required_sections(cfg: Config) -> None:
    for section in ("project", "env", "physics", "battery", "reward", "scenarios",
                    "rl", "st_dyna", "bandits", "hardware"):
        assert section in cfg, f"missing config section {section}"


def test_attribute_and_dotted_access_agree(cfg: Config) -> None:
    assert cfg.rl.alpha == cfg.get_path("rl.alpha") == 0.1
    assert cfg.get_path("does.not.exist", default=-1) == -1


def test_unknown_key_raises_attribute_error(cfg: Config) -> None:
    with pytest.raises(AttributeError):
        _ = cfg.rl.not_a_key


def test_override_is_deep_and_immutable(cfg: Config) -> None:
    child = cfg.override({"rl": {"alpha": 0.2}})
    assert child.rl.alpha == 0.2
    assert child.rl.gamma == cfg.rl.gamma, "sibling keys must survive a partial override"
    assert cfg.rl.alpha == 0.1, "the parent config must not be mutated"


def test_fingerprint_changes_with_overrides(cfg: Config) -> None:
    assert cfg.fingerprint() == load_config().fingerprint()
    assert cfg.override({"rl": {"alpha": 0.2}}).fingerprint() != cfg.fingerprint()


def test_yaml_round_trip(cfg: Config) -> None:
    import yaml

    dumped = yaml.safe_load(cfg.dump_yaml())
    assert dumped["battery"]["delta_j"] == cfg.battery.delta_j


def test_config_path_is_the_committed_default(cfg: Config) -> None:
    assert DEFAULT_CONFIG_PATH.name == "default.yaml"
    assert DEFAULT_CONFIG_PATH.exists()


def test_map_shape_and_counts(cfg: Config) -> None:
    rows = list(cfg.env.map)
    assert len(rows) == 6 and all(len(r) == 6 for r in rows), "map must be 6x6"
    free = sum(row.count(c) for row in rows for c in ".PDC")
    walls = sum(row.count("#") for row in rows)
    assert free == cfg.env.base_free_cells == 28
    assert walls == cfg.env.base_walls == 8
    assert free + walls == 36


def test_derived_state_space_constants_agree(cfg: Config) -> None:
    """Guards against editing one number and forgetting the others."""
    levels = int(cfg.battery.n_levels)
    assert cfg.env.state_cells == cfg.env.base_free_cells + 1, "S2 frees one cell"
    assert cfg.env.n_states == cfg.env.state_cells * levels * int(cfg.env.n_carry) == 580
    assert cfg.env.n_q_values == cfg.env.n_states * int(cfg.env.n_actions) == 2900
    assert cfg.env.start_cells == cfg.env.base_free_cells - 2, "26 starts: no P, no D"
    assert cfg.hardware.n_states == cfg.env.n_states
    assert cfg.hardware.policy_bytes == cfg.env.n_states, "one int8 per state"


def test_landmarks_are_where_the_spec_says(cfg: Config) -> None:
    rows = list(cfg.env.map)
    assert (rows[0][0], rows[0][5], rows[5][0]) == ("P", "D", "C")
    assert cfg.env.start_exclude_cells == [[0, 0], [5, 0]]


def test_actions_and_horizon(cfg: Config) -> None:
    assert cfg.env.n_actions == 5
    assert cfg.rl.gamma == 0.99 and cfg.dp.gamma == 0.99
    assert cfg.env.max_steps == 200


def test_scenario_fields(cfg: Config) -> None:
    no_change = get_scenario(cfg, "S0")
    assert not no_change.add_walls and not no_change.remove_walls
    assert no_change.energy_factor == 1.0 and no_change.charger_cell is None

    assert get_scenario(cfg, "S1").add_walls == ((2, 2),)
    assert get_scenario(cfg, "S2").remove_walls == ((3, 0),)
    assert get_scenario(cfg, "S3").energy_factor == 2.0
    assert get_scenario(cfg, "S4").charger_cell == (5, 5)
    assert get_scenario(cfg, "S5").mu == pytest.approx(0.35)

    s6 = get_scenario(cfg, "S6")
    assert s6.tuning_only is True, "S6 must never appear in reported results"
    assert s6.add_walls == ((2, 1),), "S6 = wall (2,1) by the Phase-3 decision rule (ISSUES.md #13)"


def test_reported_scenarios_exclude_tuning_only(cfg: Config) -> None:
    assert scenario_names(cfg, include_tuning=False) == ["S0", "S1", "S2", "S3", "S4", "S5"]
    assert "S6" in scenario_names(cfg)


def test_change_episode_is_shared_by_all_scenarios(cfg: Config) -> None:
    # Stage-B protocol decision (ISSUES.md #18): T_pre = 5000, total = 2 * T_pre,
    # epsilon decay over 20% of T_pre.
    assert cfg.scenarios.change_episode == 5000
    assert cfg.scenarios.total_episodes == 2 * cfg.scenarios.change_episode
    assert cfg.rl.decaying_epsilon.episodes == cfg.scenarios.change_episode // 5
    for name in scenario_names(cfg):
        assert get_scenario(cfg, name).change_episode == 5000


def test_tuning_and_eval_seeds_are_disjoint_and_complete(cfg: Config) -> None:
    tuning, evaluation = list(cfg.seeds.tuning), list(cfg.seeds.eval)
    assert tuning == list(range(100, 110))
    assert evaluation == list(range(0, 30))
    assert set(tuning).isdisjoint(evaluation)


def test_bandit_defaults_match_sutton_barto(cfg: Config) -> None:
    b = cfg.bandits
    assert b.k_arms == 10
    assert b.runs == 2000 and b.steps == 1000
    assert b.q_star_sd == 1.0 and b.reward_sd == 1.0
    assert [float(e) for e in b.sample_avg_epsilons] == [0.0, 0.01, 0.1]
    assert b.optimistic_q0 == 5.0 and b.constant_alpha == 0.1 and b.ucb_c == 2.0
    assert b.random_walk_sigma == 0.01
    assert b.ns_steps == 10000 and b.long_steps == 10000
    assert [float(a) for a in b.gradient_alphas] == [0.1, 0.4]
    # S-g grids are powers of two on a log2 axis.
    for key in ("epsilons", "gradient_alphas", "ucb_c", "optimistic_q0"):
        values = [float(v) for v in b.parameter_study[key]]
        assert all(abs(math.log2(v) % 1.0) < 1e-9 for v in values), f"{key} is not on a log2 grid"


def test_quick_bandit_budgets_are_smaller(cfg: Config) -> None:
    b = cfg.bandits
    assert b.quick["runs"] < b.runs
    assert b.quick["steps"] < b.steps
    assert b.quick["ns_steps"] < b.ns_steps
    assert b.quick["long_steps"] < b.long_steps


def test_validation_rejects_bad_configs(cfg: Config) -> None:
    with pytest.raises(ValueError):
        validate_config(cfg.override({"env": {"start_battery_range": [3, 12]}}))
    with pytest.raises(ValueError):
        validate_config(cfg.override({"seeds": {"tuning": [0, 1, 2]}}))
    with pytest.raises(ValueError):
        validate_config(cfg.override({"scenarios": {"change_episode": 10000}}))
    with pytest.raises(ValueError):
        validate_config(cfg.override({"st_dyna": {"ema_slow": 0.5, "ema_fast": 0.05}}))
    with pytest.raises(ValueError):
        validate_config(cfg.override({"env": {"n_states": 560}}))          # stale 28-cell count
    with pytest.raises(ValueError):
        validate_config(cfg.override({"hardware": {"policy_bytes": 560}}))
    with pytest.raises(ValueError):
        validate_config(cfg.override({"env": {"base_free_cells": 27}}))


def test_validation_rejects_bad_bandit_settings(cfg: Config) -> None:
    with pytest.raises(ValueError):
        validate_config(cfg.override({"bandits": {"k_arms": 1}}))
    with pytest.raises(ValueError):
        validate_config(cfg.override({"bandits": {"runs": 0}}))
    with pytest.raises(ValueError):
        validate_config(cfg.override({"bandits": {"sample_avg_epsilons": [-0.1, 0.1]}}))
    with pytest.raises(ValueError):
        validate_config(cfg.override({"bandits": {"sample_avg_epsilons": [0.0]}}))
    with pytest.raises(ValueError):
        validate_config(cfg.override({"bandits": {"constant_alpha": 0.0}}))
    with pytest.raises(ValueError):
        validate_config(cfg.override({"bandits": {"random_walk_sigma": -0.01}}))
    with pytest.raises(ValueError):
        validate_config(cfg.override({"bandits": {"gradient_alphas": [0.0, 0.4]}}))
    with pytest.raises(ValueError):
        validate_config(cfg.override({"bandits": {"quick": {"runs": 2000}}}))
    with pytest.raises(ValueError):
        validate_config(cfg.override({"bandits": {"summary": {"ci": 1.5}}}))


def test_quick_mode_is_smaller_than_the_full_protocol(cfg: Config) -> None:
    assert cfg.quick.seeds < len(cfg.seeds.eval)
    assert cfg.quick.episodes < cfg.scenarios.total_episodes
