"""Energy and slip formulas, plus the E_move < delta invariant."""

from __future__ import annotations

import pytest

from rlbot.config import Config, get_scenario, scenario_names
from rlbot.physics.energy import build_energy_model, check_energy_invariants, slip_probability


def test_move_energies_match_the_spec(cfg: Config) -> None:
    model = build_energy_model(cfg)
    assert model.move_empty_j == pytest.approx(36.9, abs=0.05)
    assert model.move_loaded_j == pytest.approx(38.9, abs=0.05)
    assert model.idle_j == pytest.approx(32.0, abs=1e-9)


def test_battery_drops_about_a_quarter_level_per_move(cfg: Config) -> None:
    model = build_energy_model(cfg)
    assert model.move_drop_prob(0) == pytest.approx(0.2460, abs=0.002)
    assert model.move_drop_prob(1) == pytest.approx(0.2591, abs=0.002)


def test_slip_probability_formula(cfg: Config) -> None:
    assert slip_probability(cfg, 0.6) == pytest.approx(0.10)
    assert slip_probability(cfg, 0.35) == pytest.approx(0.225)  # scenario S5
    assert slip_probability(cfg, 0.9) == pytest.approx(0.0), "low friction cannot go negative"
    assert slip_probability(cfg, 0.0) == pytest.approx(0.40)
    assert slip_probability(cfg, -1.0) == pytest.approx(0.5), "clipped at p_slip_max"


def test_energy_invariant_holds_everywhere(cfg: Config) -> None:
    summary = check_energy_invariants(cfg)  # raises if any scenario breaks E_move < delta
    assert summary["move_empty_prob"] < 1.0
    assert summary["move_loaded_prob"] < 1.0
    assert summary["idle_prob"] < 1.0
    for name in scenario_names(cfg):
        assert summary[f"scenario_{name}_move_cost_j"] < summary["delta_j"]
    assert summary["worst_case_move_cost_j"] < summary["delta_j"]


def test_worst_case_is_scenario_s3_times_loaded_move(cfg: Config) -> None:
    model = build_energy_model(cfg)
    worst_factor = max(get_scenario(cfg, n).energy_factor for n in scenario_names(cfg))
    assert worst_factor == pytest.approx(2.0), "S3 (x2 ageing) is the harshest energy scenario"
    assert model.move_loaded_j * 2.0 == pytest.approx(77.73, abs=0.05)
    assert model.move_loaded_j * 2.0 < model.delta_j


def test_invariant_violation_is_caught(cfg: Config) -> None:
    # An energy factor of 4 would cost >150 J per move: the Bernoulli battery
    # model would break, so the check must refuse it.
    bad = cfg.override({"scenarios": {"list": {"S3": {"energy_factor": 4.0}}}})
    with pytest.raises(AssertionError):
        check_energy_invariants(bad)
