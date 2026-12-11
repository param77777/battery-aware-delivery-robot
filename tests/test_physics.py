"""Shared constant layer: slip, energies, drop probabilities, charge rule."""

from __future__ import annotations

import pytest

from rlbot.config import Config, get_scenario
from rlbot.physics.dynamics import (
    PERPENDICULARS,
    EnvParams,
    build_dynamics,
    nominal_params,
    scenario_params,
)


def test_nominal_slip_probability(cfg: Config) -> None:
    dyn = build_dynamics(cfg, nominal_params(cfg))
    assert dyn.p_slip == pytest.approx(0.10)
    assert dyn.p_slip_half == pytest.approx(0.05)


def test_wet_floor_slip_probability(cfg: Config) -> None:
    dyn = build_dynamics(cfg, scenario_params("S5", cfg))
    assert dyn.mu == pytest.approx(0.35)
    assert dyn.p_slip == pytest.approx(0.225)


def test_move_energies_and_drop_probabilities(cfg: Config) -> None:
    dyn = build_dynamics(cfg, nominal_params(cfg))
    assert dyn.move_empty_j == pytest.approx(36.905, abs=0.01)
    assert dyn.move_loaded_j == pytest.approx(38.867, abs=0.01)
    assert dyn.idle_j == pytest.approx(32.0)
    assert dyn.p_drop_empty == pytest.approx(0.2460, abs=0.0002)
    assert dyn.p_drop_loaded == pytest.approx(0.2591, abs=0.0002)
    assert dyn.p_drop_idle == pytest.approx(0.2133, abs=0.0002)


def test_energy_factor_scales_moves_not_idle(cfg: Config) -> None:
    dyn = build_dynamics(cfg, scenario_params("S3", cfg))
    nominal = build_dynamics(cfg, nominal_params(cfg))
    assert dyn.energy_factor == 2.0
    assert dyn.move_loaded_j == pytest.approx(2.0 * nominal.move_loaded_j)
    assert dyn.idle_j == pytest.approx(nominal.idle_j)
    assert dyn.p_drop_loaded == pytest.approx(0.5182, abs=0.0005)
    dyn.assert_energy_ok()  # 77.7 J < 150 J


def test_move_outcomes_match_the_spec(cfg: Config) -> None:
    dyn = build_dynamics(cfg, nominal_params(cfg))
    for action in range(4):
        outcomes = dyn.move_outcomes(action)
        assert outcomes[0] == (action, pytest.approx(0.9))
        first, second = PERPENDICULARS[action]
        assert outcomes[1] == (first, pytest.approx(0.05))
        assert outcomes[2] == (second, pytest.approx(0.05))
        assert sum(p for _d, p in outcomes) == pytest.approx(1.0)
    assert dyn.move_outcomes(4) == (), "Charge does not move"


def test_charge_outcomes(cfg: Config) -> None:
    dyn = build_dynamics(cfg, nominal_params(cfg))
    assert dyn.charge_outcomes(0) == ((2, 1.0),)
    assert dyn.charge_outcomes(7) == ((9, 1.0),), "7 + 2 capped at 9"
    assert dyn.charge_outcomes(8) == ((9, pytest.approx(0.8)), (8, pytest.approx(0.2)))
    assert dyn.charge_outcomes(9) == ((9, 1.0),), "already full: merged outcome"


def test_energy_invariant_is_enforced(cfg: Config) -> None:
    with pytest.raises(AssertionError):
        build_dynamics(cfg, EnvParams(name="x", energy_factor=4.0))
    # Everything the project actually uses must pass.
    for name in ("S0", "S1", "S2", "S3", "S4", "S5", "S6"):
        build_dynamics(cfg, scenario_params(name, cfg)).assert_energy_ok()


def test_scenario_params_are_absolute(cfg: Config) -> None:
    nominal = nominal_params(cfg)
    assert nominal.mu == pytest.approx(cfg.physics.mu_nominal)
    assert nominal.energy_factor == 1.0 and not nominal.add_walls

    s1 = scenario_params("S1", cfg)
    assert s1.add_walls == ((2, 2),) and s1.to_dict()["add_walls"] == [[2, 2]]
    assert scenario_params("S2", cfg).remove_walls == ((3, 0),)
    assert scenario_params("S3", cfg).energy_factor == 2.0
    assert scenario_params("S4", cfg).charger_cell == (5, 5)
    assert scenario_params("S5", cfg).mu == pytest.approx(0.35)
    assert scenario_params("S6", cfg).tuning_only is True
    assert scenario_params("S0", cfg).to_dict() == nominal.to_dict()


def test_scenario_matches_config_edits(cfg: Config) -> None:
    for name in ("S0", "S1", "S2", "S3", "S4", "S5", "S6"):
        params = scenario_params(name, cfg)
        scenario = get_scenario(cfg, name)
        assert params.add_walls == scenario.add_walls
        assert params.remove_walls == scenario.remove_walls
        assert params.energy_factor == scenario.energy_factor
        assert params.charger_cell == scenario.charger_cell
