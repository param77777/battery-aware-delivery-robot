"""Learning-curve summaries and the Stage-B-VERIFY grid decision."""

from __future__ import annotations

import csv
import math

import numpy as np
import pytest

from rlbot.config import load_config, validate_config
from rlbot.metrics.curves import (
    consecutive_crossing,
    first_crossing,
    recovery_episodes,
    regret,
    smooth_recovery,
    subsample,
    sustained_crossing,
    trailing_mean,
)
from rlbot.paths import TABLES_DIR


def _grid(every: int, last: int) -> np.ndarray:
    return np.arange(every, last + 1, every, dtype=np.int64)


# ---------------------------------------------------------------------------
# crossings
# ---------------------------------------------------------------------------
def test_first_crossing_and_after():
    ep = np.array([5, 10, 15, 20, 25])
    rho = np.array([0.1, 0.95, 0.2, 0.95, 0.96])
    assert first_crossing(ep, rho, 0.9) == 10
    assert first_crossing(ep, rho, 0.9, after=10) == 20
    assert math.isnan(first_crossing(ep, rho, 1.5))


def test_consecutive_crossing_matches_the_feasibility_rule():
    ep = np.array([100, 200, 300, 400, 500, 600])
    rho = np.array([0.95, 0.5, 0.91, 0.92, 0.93, 0.4])
    # first three-in-a-row ends at 500, not at 100
    assert consecutive_crossing(ep, rho, 0.9, 3) == 500
    assert consecutive_crossing(ep, rho, 0.9, 1) == 100
    assert math.isnan(consecutive_crossing(ep, rho, 0.99, 2))


def test_sustained_crossing_needs_the_whole_window_and_censors_at_the_end():
    ep = _grid(5, 200)
    rho = np.where(ep >= 40, 0.95, 0.1)
    rho[ep == 60] = 0.2                      # a dip 20 episodes after the first crossing
    # every start from 40 to 55 has the dip at 60 inside its 50-episode window; 65 is the
    # first evaluation whose whole window is clean
    assert sustained_crossing(ep, rho, 0.9, 50) == 65
    # a curve that only crosses at the very end cannot demonstrate 50 sustained episodes
    late = np.where(ep >= 180, 0.95, 0.1)
    assert math.isnan(sustained_crossing(ep, late, 0.9, 50))


def test_sustained_crossing_is_the_same_on_a_5_grid_and_a_25_grid():
    """The sustain window is stated in EPISODES, so a coarser grid gives the same
    answer up to one grid step; this is why recovery time uses this rule."""
    fine = _grid(5, 4000)
    rho = np.where(fine >= 1000, 0.95, 0.3)
    coarse_ep, coarse_rho = subsample(fine, rho, 25)
    assert sustained_crossing(fine, rho, 0.9, 50) == 1000
    assert sustained_crossing(coarse_ep, coarse_rho, 0.9, 50) == 1000


def test_consecutive_rule_is_not_grid_independent_which_is_why_it_is_not_used():
    """3 evaluations span 15 episodes on a 5-grid but 75 on a 25-grid, so the same
    rule answers differently; recorded as the reason for the switch."""
    fine = _grid(5, 4000)
    rho = np.full(fine.shape, 0.3)
    rho[(fine >= 1000) & (fine <= 1020)] = 0.95     # a 20-episode-long good patch
    rho[fine >= 2000] = 0.95
    assert consecutive_crossing(fine, rho, 0.9, 3) == 1010          # the short patch counts
    coarse_ep, coarse_rho = subsample(fine, rho, 25)
    assert consecutive_crossing(coarse_ep, coarse_rho, 0.9, 3) == 2050   # it does not
    assert sustained_crossing(fine, rho, 0.9, 50) == sustained_crossing(coarse_ep, coarse_rho, 0.9, 50) == 2000


def test_subsample_keeps_a_subset_of_the_fine_grid():
    fine = _grid(5, 1000)
    ep, _ = subsample(fine, np.zeros(fine.size), 25)
    assert set(ep.tolist()).issubset(set(fine.tolist()))
    assert ep[0] == 25 and ep[-1] == 1000 and ep.size == 40


# ---------------------------------------------------------------------------
# recovery and regret
# ---------------------------------------------------------------------------
def test_recovery_episodes_counts_from_the_change():
    ep = _grid(25, 10000)
    rho = np.where(ep <= 5000, 0.95, np.where(ep >= 6000, 0.95, 0.2))
    assert recovery_episodes(ep, rho, change_episode=5000, threshold=0.9, sustain_episodes=50) == 1000


def test_recovery_is_censored_when_it_never_comes_back():
    ep = _grid(25, 10000)
    rho = np.where(ep <= 5000, 0.95, 0.2)
    assert math.isnan(recovery_episodes(ep, rho, change_episode=5000, threshold=0.9, sustain_episodes=50))


def test_smooth_recovery_crosses_at_the_exact_evaluation_episode():
    ep = _grid(25, 400)
    rho = np.ones(ep.size)
    rho[(ep > 100) & (ep <= 200)] = 0.0
    result = smooth_recovery(
        ep, rho, change_episode=100, threshold=0.8, window_episodes=100
    )
    assert result.status == "recovered"
    assert result.episode == 300
    assert result.delay == 200


def test_smooth_recovery_ignores_one_noisy_threshold_point():
    ep = _grid(25, 400)
    rho = np.full(ep.size, 0.84)
    rho[ep == 250] = 0.87
    result = smooth_recovery(
        ep, rho, change_episode=100, threshold=0.85, window_episodes=100
    )
    assert result.status == "censored"
    assert math.isnan(result.episode)


def test_smooth_recovery_is_not_applicable_if_curve_never_falls_below():
    ep = _grid(25, 400)
    result = smooth_recovery(
        ep, np.full(ep.size, 0.95), change_episode=100,
        threshold=0.9, window_episodes=100,
    )
    assert result.status == "not_applicable"
    assert math.isnan(result.delay)


def test_smooth_recovery_reports_censoring_after_a_drop_without_return():
    ep = _grid(25, 400)
    rho = np.where(ep <= 100, 0.95, 0.2)
    result = smooth_recovery(
        ep, rho, change_episode=100, threshold=0.9, window_episodes=100
    )
    assert result.status == "censored"
    assert math.isnan(result.delay)


def test_trailing_mean_uses_exactly_the_trailing_100_episode_interval():
    ep = _grid(25, 150)
    rho = np.arange(ep.size, dtype=float)
    smooth = trailing_mean(ep, rho, window_episodes=100)
    assert smooth[-1] == pytest.approx(np.mean(rho[-4:]))


def test_regret_is_the_area_above_the_curve_in_episodes():
    ep = _grid(25, 200)
    rho = np.full(ep.size, 0.8)
    # 4 evaluation points in (0, 100], each 0.2 below the optimum, 25 episodes apart
    assert regret(ep, rho, start_episode=0, window_episodes=100) == pytest.approx(0.2 * 4 * 25)
    assert regret(ep, np.ones(ep.size), start_episode=0, window_episodes=100) == pytest.approx(0.0)


def test_curves_reject_a_non_monotone_grid():
    with pytest.raises(ValueError):
        first_crossing([10, 5], [0.0, 1.0], 0.5)


# ---------------------------------------------------------------------------
# config: verified metric and retained grid
# ---------------------------------------------------------------------------
def test_config_keeps_the_5_episode_evaluation_grid():
    """Stage B-VERIFY rejected the move to 25 on the original three curves."""
    cfg = load_config()
    assert int(cfg.metrics.eval_every_episodes) == 5
    assert int(cfg.metrics.recovery_smooth_window_episodes) == 100
    assert [float(v) for v in cfg.metrics.recovery_thresholds] == [0.8, 0.85, 0.9]
    assert int(cfg.metrics.regret_window_episodes) == 1000


def test_config_rejects_recovery_thresholds_without_primary_threshold():
    cfg = load_config().override({"metrics": {"recovery_thresholds": [0.8, 0.85]}})
    with pytest.raises(ValueError, match="include metrics.rho_threshold"):
        validate_config(cfg)


# ---------------------------------------------------------------------------
# committed evidence: experiments/b_eval_resolution.py (ISSUES.md #19)
# ---------------------------------------------------------------------------
def _resolution_rows() -> list[dict[str, str]]:
    path = TABLES_DIR / "b_eval_resolution.csv"
    assert path.exists(), "run: python run.py b-evalres"
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 9, f"expected 3 seeds x 3 thresholds, got {len(rows)}"
    return rows


def _floats(rows, column: str) -> list[float]:
    return [float(r[column]) for r in rows if r[column] != "nan"]


def test_stored_resolution_evidence_matches_the_config_decision():
    rows = _resolution_rows()
    decision_pass = {r["resolution_pass"] for r in rows}
    assert decision_pass in ({"True"}, {"False"})
    expected_grid = 25 if decision_pass == {"True"} else 5
    assert int(load_config().metrics.eval_every_episodes) == expected_grid


def test_stored_resolution_evidence_applies_the_preregistered_rule():
    rows = _resolution_rows()
    recovery_ok = all(
        r["recovery_diff_episodes"] != "inf"
        and float(r["recovery_diff_episodes"]) <= 50
        for r in rows
    )
    first_1000 = {float(r["regret_first1000_rel_diff"]) for r in rows}
    whole = {float(r["regret_whole_rel_diff"]) for r in rows}
    regret_ok = max(first_1000 | whole) < 0.01
    observed = {r["resolution_pass"] == "True" for r in rows}
    assert observed == {recovery_ok and regret_ok}
