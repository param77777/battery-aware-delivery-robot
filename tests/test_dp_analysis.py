"""Phase-3 Part 0 / Part B: metric definitions, caches, severity, staleness, S6.

The VERIFIED reference numbers from the independent review are stated to 1-3
decimals; tests check agreement at that precision AND pin the full-precision
values reproduced by experiments/dp_analysis.py to 1e-6 (regression guard).
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from rlbot.analysis.scenarios import (
    changed_cells,
    frozen_rows,
    metric_reference_row,
    s6_decision,
    stale_rows,
)
from rlbot.analysis.severity import frozen_policy, occupancy_T, severity_label
from rlbot.config import Config, scenario_names
from rlbot.dp.evaluation import exact_outcome_probs
from rlbot.metrics import reference
from rlbot.metrics.scores import _SOLVES, optimal_return
from rlbot.stats.multiple import bonferroni_z

POST = ("S1", "S2", "S3", "S4", "S5")
GAMMA = 0.99

# full precision reproduced values (pinned to 1e-6)
PIN_J_STAR = {"S0": 55.27652385, "S1": 41.60074351, "S2": 68.25088006, "S3": 24.78010249,
              "S4": 49.90646719, "S5": 34.48117149, "S6": 49.21588600}
PIN_RHO_FROZEN = {"S1": -5.07566484, "S2": 0.82336528, "S3": -0.11236689, "S4": -0.41309427,
                  "S5": 0.97950009}
# stale counts / reachable (defaults version) -- exact integers
PIN_STALE = {"S1": (103, 520), "S2": (113, 560), "S3": (59, 540), "S4": (175, 540), "S5": (15, 540)}
PIN_OCC = {"S1": 0.1465741450, "S2": 0.2778205053, "S3": 0.1192659424, "S4": 0.1548756060,
           "S5": 0.0357156978}
VERIFIED_J = {"S0": 55.28, "S1": 41.60, "S2": 68.25, "S3": 24.78, "S4": 49.91, "S5": 34.48}
VERIFIED_RHO = {"S1": -5.08, "S2": 0.82, "S3": -0.11, "S4": -0.41, "S5": 0.98}
VERIFIED_STALE = {"S1": 19.8, "S2": 20.2, "S3": 10.9, "S4": 32.4, "S5": 2.8}
VERIFIED_OCC = {"S1": 14.7, "S2": 27.8, "S3": 11.9, "S4": 15.5, "S5": 3.6}


def test_bonferroni_cutoff_for_g4() -> None:
    z = bonferroni_z(0.01, 4200)
    assert z == pytest.approx(4.718, abs=1e-3)
    # the old fixed 4 SE had a 23% family-wise false-alarm rate at 4,200 pairs
    assert 1 - (1 - 2 * norm.sf(4.0)) ** 4200 == pytest.approx(0.2336, abs=1e-3)
    assert 1 - (1 - 2 * norm.sf(z)) ** 4200 <= 0.01
    with pytest.raises(ValueError):
        bonferroni_z(0.0, 10)


def test_config_names_rho_as_primary(cfg: Config) -> None:
    assert cfg.metrics.primary == "rho"
    assert cfg.metrics.rho_threshold == 0.9
    assert cfg.metrics.secondary == "blind_normalised"
    assert cfg.metrics.reference_only == "random_normalised"
    assert cfg.gates.reward_z_rule == "bonferroni"


def test_j_star_positive_and_cached(cfg: Config) -> None:
    for name in scenario_names(cfg):
        assert reference.J_star(name, GAMMA, cfg) > 0.0
    before = reference.cache_info()["vi_solves"]
    for name in scenario_names(cfg):
        reference.J_star(name, GAMMA, cfg)
    assert reference.cache_info()["vi_solves"] == before, "J* must be cached per (scenario, gamma)"


def test_scores_cache_j_star_per_model(cfg: Config) -> None:
    model = reference.scenario_model("S0", cfg)
    optimal_return(model, GAMMA)
    count = _SOLVES["count"]
    for _ in range(3):
        optimal_return(model, GAMMA)
    assert _SOLVES["count"] == count


def test_metric_definitions(cfg: Config) -> None:
    refs = reference.references("S0", GAMMA, cfg)
    assert refs.rho(refs.J_star) == pytest.approx(1.0)
    assert refs.blind_normalised(refs.J_blind) == pytest.approx(0.0)
    assert refs.random_normalised(refs.J_random) == pytest.approx(0.0)
    assert refs.random_normalised(refs.J_at_random_normalised(0.9)) == pytest.approx(0.9)
    row = metric_reference_row("S0", cfg, GAMMA)
    # under the old definition "90%" was only rho ~= 0.64
    assert row["rho_of_old_0.9"] == pytest.approx(0.64042866, abs=1e-6)
    assert refs.J_blind == pytest.approx(29.773, abs=5e-4)
    assert refs.rho_blind == pytest.approx(0.539, abs=5e-4)


def test_verified_j_star(cfg: Config) -> None:
    for name, value in PIN_J_STAR.items():
        J = reference.J_star(name, GAMMA, cfg)
        assert J == pytest.approx(value, abs=1e-6)
        if name in VERIFIED_J:
            assert abs(J - VERIFIED_J[name]) <= 0.005 + 1e-12


def test_severity_labels(cfg: Config) -> None:
    assert severity_label(0.98, cfg) == "mild"
    assert severity_label(0.9, cfg) == "mild"
    assert severity_label(0.82, cfg) == "moderate"
    assert severity_label(0.49, cfg) == "severe"


@pytest.fixture(scope="module")
def s0_solution(cfg: Config):
    return reference.scenario_model("S0", cfg), reference.optimal_solution("S0", GAMMA, cfg)


def test_frozen_policy_best_case_only_touches_s0_unreachable(cfg: Config, s0_solution) -> None:
    m0, r0 = s0_solution
    r2 = reference.optimal_solution("S2", GAMMA, cfg)
    best = frozen_policy(r0.policy, m0.reachable, r2.policy, "best_case")
    changed = np.flatnonzero(best != r0.policy)
    assert changed.size > 0
    assert not m0.reachable[changed].any()
    with pytest.raises(ValueError):
        frozen_policy(r0.policy, m0.reachable, r2.policy, "bogus")


def test_frozen_severity_and_stale_states(cfg: Config, s0_solution) -> None:
    m0, r0 = s0_solution
    labels = {}
    for name in POST:
        model = reference.scenario_model(name, cfg)
        result = reference.optimal_solution(name, GAMMA, cfg)
        fr = frozen_rows(model, result, m0, r0, cfg, GAMMA)
        assert fr["rho_frozen_best_case"] == pytest.approx(PIN_RHO_FROZEN[name], abs=1e-6)
        assert abs(fr["rho_frozen_best_case"] - VERIFIED_RHO[name]) <= 0.005 + 1e-12
        labels[name] = fr["label"]
        rows = stale_rows(model, result, m0, r0, cfg, changed_cells(name, cfg))
        allrow = next(r for r in rows if r["version"] == "defaults" and r["subset"] == "all")
        assert (allrow["n_stale"], allrow["n_reachable"]) == PIN_STALE[name]
        assert abs(100 * allrow["stale_fraction"] - VERIFIED_STALE[name]) <= 0.05 + 1e-12
        assert allrow["occupancy_weighted_stale"] == pytest.approx(PIN_OCC[name], abs=1e-6)
        assert abs(100 * allrow["occupancy_weighted_stale"] - VERIFIED_OCC[name]) <= 0.05 + 1e-12
    assert labels == {"S1": "severe", "S2": "moderate", "S3": "severe", "S4": "severe", "S5": "mild"}


def test_s2_newly_opened_cells_reported_separately(cfg: Config, s0_solution) -> None:
    m0, r0 = s0_solution
    model = reference.scenario_model("S2", cfg)
    result = reference.optimal_solution("S2", GAMMA, cfg)
    rows = stale_rows(model, result, m0, r0, cfg, changed_cells("S2", cfg))
    subsets = {(r["version"], r["subset"]): r for r in rows}
    assert subsets[("defaults", "newly_opened")]["n_reachable"] == 20
    assert subsets[("defaults", "newly_opened")]["n_stale"] == 20
    assert subsets[("best_case", "newly_opened")]["n_stale"] == 0
    a, b = subsets[("defaults", "newly_opened")], subsets[("defaults", "excluding_newly_opened")]
    assert a["n_stale"] + b["n_stale"] == subsets[("defaults", "all")]["n_stale"]


def test_occupancy_sums_to_expected_length(cfg: Config, s0_solution) -> None:
    m0, r0 = s0_solution
    T = int(cfg.env.max_steps)
    occ = occupancy_T(m0, r0.policy, T)
    probs = exact_outcome_probs(m0, r0.policy, T=T)
    assert occ[: m0.n_states].sum() == pytest.approx(probs.expected_length, abs=1e-9)


def test_s6_decision_rule(cfg: Config) -> None:
    d = s6_decision(cfg, GAMMA)
    assert d["rule_satisfied_by_preferred"]
    assert d["chosen"] == (2, 1)
    assert d["config_matches_decision"]
    cand = {c["wall"]: c for c in d["candidates"]}
    assert cand[(2, 1)]["p_to_d_length"] == 11 and cand[(2, 1)]["differs_from_s1"]
    assert cand[(4, 2)]["p_to_d_length"] == 13 and not cand[(4, 2)]["differs_from_s1"]
    assert abs(cand[(4, 2)]["J_star"] - 43.60) <= 0.005
    assert abs(100 * cand[(4, 2)]["stale_fraction"] - 14.6) <= 0.05
    assert abs(cand[(2, 1)]["J_star"] - 49.22) <= 0.005
    assert abs(cand[(2, 1)]["rho_frozen_best_case"] - (-3.26)) <= 0.005
    assert abs(100 * cand[(2, 1)]["stale_fraction"] - 6.9) <= 0.05
