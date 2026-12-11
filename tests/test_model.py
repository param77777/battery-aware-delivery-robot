"""Exact model tests: integrity, hand-computed rows, and env agreement.

The fast tests pin the structure and a few rows that were computed by hand from
the written rules. The slow test compares every reachable (s, a) in S0 (and
sampled pairs in S1-S5) against the simulator with a pooled chi-square,
Holm-corrected at ``gates.alpha``, plus reward means and pooled battery-drop
rates. That statistical agreement test is what makes the B1 independence rule
(no shared transition code) a safety net instead of a formality.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from scipy.stats import chisquare

from rlbot.config import Config, scenario_names
from rlbot.docs.mdp import NUMERIC_FIELDS, format_number, render_markdown
from rlbot.env.grid import build_state_grid
from rlbot.env.robot_env import RobotEnv, encode
from rlbot.model.exact import build_model
from rlbot.paths import DOCS_DIR
from rlbot.physics.dynamics import scenario_params
from rlbot.stats.multiple import bonferroni_z

SCENARIO_NAMES = ("S0", "S1", "S2", "S3", "S4", "S5", "S6")


@pytest.fixture(scope="module")
def models(cfg: Config) -> dict[str, object]:
    return {name: build_model(scenario_params(name, cfg), cfg) for name in SCENARIO_NAMES}


def _state(model, cell: int, battery: int, carrying: int) -> int:
    return encode(cell, battery, carrying)


# ---------------------------------------------------------------------------
# structure and integrity
# ---------------------------------------------------------------------------
def test_shapes_and_terminal_ids(models) -> None:
    model = models["S0"]
    assert model.P.shape == (582, 5, 582) and model.P.dtype == np.float64
    assert model.R.shape == (582, 5)
    assert model.start.shape == (582,) and model.reachable.shape == (582,)
    assert model.DELIVERED == 580 and model.DEAD == 581
    assert model.dim == 582


def test_rows_sum_to_one_in_every_scenario(models) -> None:
    for name, model in models.items():
        error = np.abs(model.P[: model.n_states].sum(axis=2) - 1.0).max()
        assert error < 1e-12, f"{name}: transition row sums off by {error:.3e}"


def test_successors_are_at_most_seven(models) -> None:
    for name, model in models.items():
        n_succ = np.count_nonzero(model.P, axis=2)
        assert int(n_succ.max()) <= 7, f"{name}: {n_succ.max()} successors"
        assert model.n_succ_max == int(n_succ.max())


def test_terminals_are_absorbing_with_zero_reward(models) -> None:
    for name, model in models.items():
        for terminal in (model.DELIVERED, model.DEAD):
            for action in range(model.n_actions):
                assert model.P[terminal, action, terminal] == 1.0
                assert model.P[terminal, action].sum() == 1.0
                assert model.R[terminal, action] == 0.0


def test_start_distribution_follows_the_rule(models, cfg: Config) -> None:
    grid = build_state_grid(cfg)
    low, high = (int(v) for v in cfg.env.start_battery_range)
    for name, model in models.items():
        assert model.start.sum() == pytest.approx(1.0, abs=1e-15)
        assert np.all(model.start >= 0.0)
        params = scenario_params(name, cfg)
        walls = grid.with_changes(
            add_walls=params.add_walls, remove_walls=params.remove_walls
        ).walls
        cells = [c for c in grid.start_cells if c not in walls]
        support = np.flatnonzero(model.start)
        expected_count = len(cells) * (high - low + 1)
        assert support.size == expected_count == model.n_start_states
        for state in support:
            cell, battery, carrying = _decode(model, int(state))
            x, y = grid.cell_xy(cell)
            assert (x, y) in set(cells) and low <= battery <= high and carrying == 0
        assert model.start[support] == pytest.approx(1.0 / expected_count)
    assert models["S0"].n_start_states == 26 * 7
    assert models["S1"].n_start_states == 25 * 7  # (2,2) is a wall in S1


def _decode(model, state: int) -> tuple[int, int, int]:
    carrying = state % 2
    rest = state // 2
    return rest // 10, rest % 10, carrying


def test_reachable_mask_matches_an_independent_graph_search(models) -> None:
    for name, model in models.items():
        mask = np.zeros(model.dim, dtype=bool)
        mask[np.flatnonzero(model.start > 0)] = True
        queue = list(np.flatnonzero(model.start > 0))
        while queue:
            state = int(queue.pop())
            for action in range(model.n_actions):
                for nxt in np.flatnonzero(model.P[state, action]):
                    nxt = int(nxt)
                    if not mask[nxt]:
                        mask[nxt] = True
                        if nxt < model.n_states:
                            queue.append(nxt)
        assert np.array_equal(mask, model.reachable), f"{name}: reachable mask disagrees"

        # Closed under the dynamics: no transition from a reachable state may
        # leave the reachable set.
        reachable = np.flatnonzero(model.reachable[: model.n_states])
        leak = model.P[reachable][:, :, ~model.reachable].sum()
        assert leak == 0.0, f"{name}: {leak} probability leaks to unreachable states"


def test_expected_unreachable_states(models) -> None:
    for name, model in models.items():
        grid = model.grid
        for cell in range(model.n_states // 20):
            x, y = grid.cell_xy(cell)
            if grid.cells[y][x] == "#":
                for battery in range(10):
                    for carrying in (0, 1):
                        assert not model.reachable[_state(model, cell, battery, carrying)], (
                            f"{name}: wall state ({x},{y},b{battery},c{carrying}) is reachable"
                        )
        dropoff = grid.cell_id(*grid.dropoff)
        pickup = grid.cell_id(*grid.pickup)
        for battery in range(10):
            assert not model.reachable[_state(model, dropoff, battery, 1)], "D carrying is unreachable"
            assert not model.reachable[_state(model, pickup, battery, 0)], "P empty is unreachable"


def test_unreachable_rows_are_self_loops_with_zero_reward(models) -> None:
    for name, model in models.items():
        for state in range(model.n_states):
            if model.reachable[state]:
                continue
            for action in range(model.n_actions):
                assert model.P[state, action, state] == 1.0
                assert model.R[state, action] == 0.0


def test_s0_reachable_count(models) -> None:
    # 29 cells x 10 x 2 = 580 minus the (3,0) wall (20) minus D-carrying (10)
    # minus P-empty (10) = 540.
    assert int(models["S0"].reachable[:580].sum()) == 540


# ---------------------------------------------------------------------------
# hand-computed rows
# ---------------------------------------------------------------------------
def test_hand_computed_row_2_2_empty_up(models) -> None:
    """From (2,2) b=5 c=0, 'up': 0.9 to (2,1), 0.05 bumps into (1,2), 0.05 to (3,2)."""
    model = models["S0"]
    q = model.dynamics.p_drop_empty
    assert q == pytest.approx(0.2460, abs=2e-4)
    state = _state(model, 11, 5, 0)
    assert model.R[state, 0] == pytest.approx(-1.0 + 0.05 * -5.0, abs=1e-12)

    # Union-map cell ids: (2,2)=11, (2,1)=7, (3,2)=12.
    expected = {
        _state(model, 7, 5, 0): 0.9 * (1 - q),
        _state(model, 7, 4, 0): 0.9 * q,
        _state(model, 11, 5, 0): 0.05 * (1 - q),
        _state(model, 11, 4, 0): 0.05 * q,
        _state(model, 12, 5, 0): 0.05 * (1 - q),
        _state(model, 12, 4, 0): 0.05 * q,
    }
    for successor, probability in expected.items():
        assert model.P[state, 0, successor] == pytest.approx(probability, abs=1e-15)
    assert model.P[state, 0].sum() == pytest.approx(1.0)


def test_death_from_level_zero_enters_the_expected_row(models) -> None:
    model = models["S0"]
    q = model.dynamics.p_drop_empty
    state = _state(model, 11, 0, 0)
    # Every direction dies with probability q: the row loses exactly q to DEAD,
    # and the bump direction pays the extra -5 on death (-106 instead of -101).
    assert model.P[state, 0, model.DEAD] == pytest.approx(q, abs=1e-15)
    expected_R = (
        0.9 * ((1 - q) * -1.0 + q * -101.0)
        + 0.05 * ((1 - q) * -6.0 + q * -106.0)
        + 0.05 * ((1 - q) * -1.0 + q * -101.0)
    )
    assert model.R[state, 0] == pytest.approx(expected_R, abs=1e-12)


def test_death_beats_delivery_in_the_model(models) -> None:
    """(4,0) carrying, b=0, right: P(DEAD) = q, P(DELIVERED) = 0.9*(1-q)."""
    model = models["S0"]
    q = model.dynamics.p_drop_loaded
    state = _state(model, 4, 0, 1)
    assert model.P[state, 3, model.DEAD] == pytest.approx(q, abs=1e-15)
    assert model.P[state, 3, model.DELIVERED] == pytest.approx(0.9 * (1 - q), abs=1e-15)
    expected_R = (
        0.9 * ((1 - q) * 99.0 + q * -101.0)
        + 0.05 * ((1 - q) * -6.0 + q * -106.0)
        + 0.05 * ((1 - q) * -1.0 + q * -101.0)
    )
    assert model.R[state, 3] == pytest.approx(expected_R, abs=1e-12)


def test_delivery_reward_without_death_risk(models) -> None:
    model = models["S0"]
    state = _state(model, 4, 5, 1)
    assert model.R[state, 3] == pytest.approx(0.9 * 99.0 + 0.05 * -6.0 + 0.05 * -1.0, abs=1e-12)
    assert model.P[state, 3, model.DELIVERED] == pytest.approx(0.9, abs=1e-15)
    # Exact second moment of the same row: 0.9*99^2 + 0.05*36 + 0.05*1.
    assert model.R2[state, 3] == pytest.approx(0.9 * 99.0**2 + 0.05 * 36.0 + 0.05 * 1.0, abs=1e-9)
    expected_var = 0.9 * 99.0**2 + 0.05 * 36.0 + 0.05 * 1.0 - (0.9 * 99.0 + 0.05 * -6.0 + 0.05 * -1.0) ** 2
    assert model.reward_std(state, 3) ** 2 == pytest.approx(expected_var, abs=1e-9)


def test_charge_on_charger_row(models) -> None:
    model = models["S0"]
    at_charger = _state(model, 24, 7, 0)  # C = (0,5) -> cell id 24
    assert model.R[at_charger, 4] == pytest.approx(-1.0)
    assert model.P[at_charger, 4, _state(model, 24, 9, 0)] == pytest.approx(1.0)
    # Off the charger, Charge is idle: it can die at level 0.
    idle = model.dynamics.p_drop_idle
    off = _state(model, 19, 0, 0)  # (0,4), adjacent to the charger
    assert model.R[off, 4] == pytest.approx(-1.0 - 100.0 * idle, abs=1e-12)
    assert model.P[off, 4, model.DEAD] == pytest.approx(idle, abs=1e-15)


# ---------------------------------------------------------------------------
# documentation and independence
# ---------------------------------------------------------------------------
def test_mdp_doc_matches_config(cfg: Config) -> None:
    """docs/MDP.md is byte-identical to a fresh render and contains every number."""
    text = render_markdown(cfg)
    committed = (DOCS_DIR / "MDP.md").read_text(encoding="utf-8")
    assert committed == text, "docs/MDP.md is stale; run: python -m rlbot.docs.mdp"
    for label, dotted in NUMERIC_FIELDS.items():
        node = cfg
        for part in dotted.split("."):
            node = node[int(part)] if part.isdigit() else getattr(node, part)
        value = format_number(node)
        assert value in text, f"{label}: {value!r} missing from docs/MDP.md"


def test_mdp_doc_says_time_limit_truncation_bootstraps(cfg: Config) -> None:
    """The Stage-B runner bootstraps at a time limit; the formal MDP must agree."""
    text = render_markdown(cfg)
    normalized = " ".join(text.split())
    assert "learners bootstrap from the last state" in normalized
    assert "must not bootstrap from it" not in normalized


def test_model_does_not_import_the_simulator() -> None:
    """Independence rule B1, checked on the AST rather than on the docstring."""
    import ast

    import rlbot.model.exact as module

    tree = ast.parse(inspect.getsource(module))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
    assert not any(name.startswith("rlbot.env.robot_env") for name in imported)
    assert "rlbot.env.grid" in imported, "the model is allowed to share the map constants"


# ---------------------------------------------------------------------------
# slow: statistical agreement between the simulator and the model
# ---------------------------------------------------------------------------
def _merge_low_expected(observed: np.ndarray, expected: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Merge cells with expected count < 5 into one bucket (standard chi-square rule)."""
    keep = expected >= 5.0
    if keep.all():
        return observed, expected
    merged_obs = np.concatenate([observed[keep], [observed[~keep].sum()]])
    merged_exp = np.concatenate([expected[keep], [expected[~keep].sum()]])
    return merged_obs, merged_exp


def agreement_report(
    cfg: Config,
    samples: int | None = None,
    pairs: int | None = None,
    alpha: float | None = None,
    scenarios: tuple[str, ...] = ("S0", "S1", "S2", "S3", "S4", "S5"),
) -> dict[str, object]:
    """Env-vs-model agreement over reachable (s, a) pairs.

    S0 uses EVERY reachable pair; S1-S5 use ``pairs`` random reachable pairs
    each. Chi-square p-values are Holm-corrected across all pairs at ``alpha``.
    Reward means must lie within the two-sided Bonferroni cutoff
    ``bonferroni_z(alpha, n_pairs)`` (about 4.72 SE for 4,200 pairs; for the max
    |z| this is Holm's first step) of ``R[s, a]``; the old fixed 4 SE gave a 23.4%
    family-wise false-alarm rate at 4,200 pairs (ISSUES.md #12). Battery-drop frequencies
    pooled over S0 moves (2 tests) must lie within ``gates.drop_check_se`` SE of
    0.246 (empty) and 0.259 (loaded).
    """
    samples = int(samples if samples is not None else cfg.gates.slow_samples)
    pairs = int(pairs if pairs is not None else cfg.gates.slow_pairs)
    alpha = float(alpha if alpha is not None else cfg.gates.alpha)
    rng = np.random.default_rng(int(cfg.project.base_seed))
    env = RobotEnv(cfg=cfg, seed=int(cfg.project.base_seed))
    models = {name: build_model(scenario_params(name, cfg), cfg) for name in scenarios}

    p_values: list[tuple[float, str, int, int]] = []
    reward_z: list[tuple[float, str, int, int]] = []
    unexpected = 0
    pairs_by_scenario: dict[str, int] = {}
    drop_counts = {0: [0, 0], 1: [0, 0]}  # carrying -> [drops, moves] (S0 only)

    for scenario in scenarios:
        model = models[scenario]
        env.set_scenario(scenario)
        reachable = np.flatnonzero(model.reachable[: model.n_states])
        all_pairs = [(int(s), a) for s in reachable for a in range(model.n_actions)]
        if scenario == "S0":
            chosen = all_pairs
        else:
            take = min(pairs, len(all_pairs))
            chosen = [all_pairs[int(i)] for i in rng.choice(len(all_pairs), size=take, replace=False)]
        pairs_by_scenario[scenario] = len(chosen)

        for state, action in chosen:
            counts = np.zeros(model.dim, dtype=np.int64)
            rewards = np.empty(samples, dtype=np.float64)
            for index in range(samples):
                env.reset(options={"state": state})
                obs, reward, _terminated, _truncated, info = env.step(action)
                # The simulator deliberately returns the PHYSICAL post-step state
                # on termination (dead: battery 0; delivered: carrying reset),
                # while the model has absorbing terminals 580/581. Map it here.
                if info["outcome"] == "dead":
                    counts[model.DEAD] += 1
                elif info["outcome"] == "delivered":
                    counts[model.DELIVERED] += 1
                else:
                    counts[obs] += 1
                rewards[index] = reward
                if scenario == "S0" and action < 4:
                    carrying = state % 2
                    drop_counts[carrying][1] += 1
                    if info["battery_dropped"]:
                        drop_counts[carrying][0] += 1

            row = model.P[state, action]
            support = np.flatnonzero(row)
            observed = counts[support].astype(np.float64)
            extra = int(counts.sum() - observed.sum())
            unexpected += extra
            expected = row[support] * samples
            merged_obs, merged_exp = _merge_low_expected(observed, expected)
            if extra:
                p_value = 0.0
            elif merged_obs.size >= 2:
                p_value = float(chisquare(merged_obs, merged_exp).pvalue)
            else:
                p_value = 1.0
            p_values.append((p_value, scenario, state, action))

            # Reward check with the EXACT model-implied standard error: the
            # sample SE is noisy when the reward is a rare-event mixture (a
            # 400-draw bump shortfall gave a spurious 4.28 sigma pair), while
            # R2 - R^2 is exact, so the check has a well-controlled error rate.
            model_sd = model.reward_std(state, action)
            se = model_sd / np.sqrt(samples)
            z = abs(float(rewards.mean()) - float(model.R[state, action])) / se if se > 0 else 0.0
            reward_z.append((z, scenario, state, action))

    total = len(p_values)
    order = sorted(range(total), key=lambda i: p_values[i][0])
    holm_fail = None
    for rank, index in enumerate(order):
        threshold = alpha / max(total - rank, 1)
        if p_values[index][0] <= threshold:
            holm_fail = {"p": p_values[index][0], "threshold": threshold, "pair": p_values[index][1:]}
            break
    worst_reward = max(reward_z) if reward_z else (0.0, "S0", 0, 0)

    drop_stats: dict[int, dict[str, float]] = {}
    s0 = models["S0"]
    for carrying, (drops, moves) in drop_counts.items():
        expected_p = s0.dynamics.p_drop_loaded if carrying else s0.dynamics.p_drop_empty
        p_hat = drops / moves if moves else 0.0
        se = float(np.sqrt(p_hat * (1 - p_hat) / moves)) if moves else 0.0
        drop_stats[carrying] = {
            "drops": drops,
            "moves": moves,
            "p_hat": p_hat,
            "expected": expected_p,
            "se": se,
            "z": abs(p_hat - expected_p) / se if se > 0 else 0.0,
        }

    reward_cutoff = bonferroni_z(alpha, max(total, 1), two_sided=True)
    drop_cutoff = float(cfg.gates.drop_check_se)
    passed = (
        holm_fail is None
        and unexpected == 0
        and worst_reward[0] <= reward_cutoff
        and all(stats["z"] <= drop_cutoff for stats in drop_stats.values())
    )
    return {
        "samples": samples,
        "n_pairs": total,
        "pairs_by_scenario": pairs_by_scenario,
        "min_p": p_values[order[0]][0] if total else 1.0,
        "min_p_pair": p_values[order[0]][1:] if total else None,
        "holm_threshold": alpha / max(total, 1),
        "holm_fail": holm_fail,
        "unexpected_successors": unexpected,
        "max_reward_z": worst_reward[0],
        "max_reward_z_pair": worst_reward[1:],
        "reward_z_cutoff": reward_cutoff,
        "drop_z_cutoff": drop_cutoff,
        "drop_stats": drop_stats,
        "passed": bool(passed),
    }


@pytest.mark.slow
def test_env_model_agreement_s0_every_pair_and_s1_s5_sampled(cfg: Config) -> None:
    report = agreement_report(cfg)
    assert report["unexpected_successors"] == 0
    assert report["max_reward_z"] <= report["reward_z_cutoff"], f"reward mean off at {report['max_reward_z_pair']}"
    for carrying, stats in report["drop_stats"].items():
        assert stats["z"] <= report["drop_z_cutoff"], f"drop rate (carrying={carrying}) off: {stats}"
    assert report["holm_fail"] is None, f"chi-square failed: {report['holm_fail']}"
    assert report["passed"]
