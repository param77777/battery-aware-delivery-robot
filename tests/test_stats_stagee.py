"""Statistics tooling: bootstrap CIs, Wilcoxon, Holm, rank-biserial, regret helpers."""

from __future__ import annotations

import numpy as np
import pytest

from rlbot.stats import (
    bootstrap_mean_ci,
    bootstrap_paired_diff_ci,
    clipped_regret,
    holm_adjust,
    matched_pairs_rank_biserial,
    mean_one_minus_rho,
    median_regret,
    paired_wilcoxon,
    recovery_at_thresholds,
)


def test_bootstrap_mean_ci_on_constant():
    rng = np.random.default_rng(0)
    ci = bootstrap_mean_ci(np.ones(20), resamples=10000, rng=rng)
    assert ci.mean == pytest.approx(1.0)
    assert ci.lo == pytest.approx(1.0)
    assert ci.hi == pytest.approx(1.0)
    assert ci.resamples == 10000


def test_bootstrap_paired_diff_recovers_known_shift():
    rng = np.random.default_rng(1)
    x = rng.normal(0.0, 1.0, size=40)
    y = x - 0.5
    ci = bootstrap_paired_diff_ci(x, y, resamples=10000, rng=np.random.default_rng(2))
    assert ci.mean == pytest.approx(0.5)
    assert ci.lo > 0.3 and ci.hi < 0.7


def test_wilcoxon_all_zero_differences_are_identical():
    x = np.arange(10.0)
    result = paired_wilcoxon(x, x)
    assert result.identical
    assert result.pvalue == 1.0
    assert result.n_nonzero == 0
    assert result.rank_biserial == 0.0


def test_wilcoxon_ties_and_nonzero():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    y = np.array([0.0, 2.0, 1.0, 4.0, 0.0])
    result = paired_wilcoxon(x, y, alternative="two-sided")
    assert not result.identical
    assert result.n_nonzero == 3
    assert 0.0 <= result.pvalue <= 1.0


def test_matched_pairs_rank_biserial_all_positive():
    diff = np.array([1.0, 2.0, 3.0, 4.0])
    assert matched_pairs_rank_biserial(diff) == pytest.approx(1.0)


def test_holm_adjust_known_example():
    p = np.array([0.01, 0.04, 0.03, 0.20])
    adj = holm_adjust(p)
    # smallest 0.01 * 4 = 0.04; next 0.03 * 3 = 0.09; 0.04 * 2 = 0.08 -> monotonic 0.09; 0.20 * 1 = 0.20
    assert adj[0] == pytest.approx(0.04)
    assert adj[2] == pytest.approx(0.09)
    assert adj[1] == pytest.approx(0.09)
    assert adj[3] == pytest.approx(0.20)


def test_mean_one_minus_rho_and_clipped_and_median():
    ep = np.array([5, 10, 15, 20])
    rho = np.array([1.0, 0.5, -4.0, 0.0])
    assert mean_one_minus_rho(ep, rho, start=0, window=20) == pytest.approx(np.mean(1.0 - rho))
    assert clipped_regret(ep, rho, start=0, window=20) == pytest.approx(np.mean(1.0 - np.clip(rho, 0, 1)))
    assert median_regret([1.0, 3.0, 2.0]) == pytest.approx(2.0)


def test_recovery_at_thresholds_censor_and_na():
    ep = np.arange(5, 21, 5)
    rho = np.ones_like(ep, dtype=float)
    out = recovery_at_thresholds(ep, rho, change_episode=0, thresholds=(0.9,))
    assert out["0.90"].status == "not_applicable"
    rho2 = np.array([0.5, 0.5, 0.5, 0.5], dtype=float)
    out2 = recovery_at_thresholds(ep, rho2, change_episode=0, thresholds=(0.9,))
    assert out2["0.90"].status == "censored"
