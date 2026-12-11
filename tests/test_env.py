"""Simulator tests: scripted rules, API contract and the start distribution.

Rule-level tests install a :class:`~tests.conftest.ScriptedRNG` so each step is
deterministic. Note: ``reset(seed=...)`` re-seeds the environment and would
replace a scripted generator, so scripted tests always call ``reset(options=...)``
without a seed, exactly like the phase-2 probe.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import chisquare

from rlbot.config import Config
from rlbot.env.robot_env import RobotEnv, cell_of_state, decode, encode
from rlbot.model.exact import build_model
from rlbot.physics.dynamics import nominal_params, scenario_params


@pytest.fixture()
def env(cfg: Config) -> RobotEnv:
    env = RobotEnv(cfg=cfg)
    env.set_scenario("S0")
    return env


def start(env: RobotEnv, scripted: type, cell: tuple[int, int], battery: int, carrying: int, values):
    """Put the env in a known state with a scripted RNG (no reseeding)."""
    env.set_rng(scripted(values))
    state = encode(env.grid.cell_id(*cell), battery, carrying)
    env.reset(options={"state": state})
    return state


# ---------------------------------------------------------------------------
# encoding and API contract
# ---------------------------------------------------------------------------
def test_encode_decode_roundtrip(cfg: Config) -> None:
    seen = set()
    for cell in range(cfg.env.state_cells):
        for battery in range(cfg.battery.n_levels):
            for carrying in range(cfg.env.n_carry):
                state = encode(cell, battery, carrying)
                seen.add(state)
                assert decode(state) == (cell, battery, carrying)
    assert seen == set(range(cfg.env.n_states))


def test_encode_rejects_bad_values() -> None:
    with pytest.raises(ValueError):
        encode(0, 10, 0)
    with pytest.raises(ValueError):
        encode(0, 0, 2)
    with pytest.raises(ValueError):
        decode(-1)


def test_reset_returns_state_and_info(env: RobotEnv) -> None:
    obs, info = env.reset(seed=3)
    assert 0 <= obs < env.n_states
    assert info["outcome"] is None and info["t"] == 0
    assert set(info) >= {"outcome", "bumped", "slipped", "battery_dropped", "x", "y",
                         "battery", "carrying", "t", "state"}
    assert decode(obs) == (env.grid.cell_id(info["x"], info["y"]), info["battery"], info["carrying"])


def test_options_state_starts_there(env: RobotEnv) -> None:
    state = encode(env.grid.cell_id(2, 2), 5, 0)
    obs, info = env.reset(options={"state": state})
    assert obs == state
    assert (info["x"], info["y"], info["battery"], info["carrying"]) == (2, 2, 5, 0)
    with pytest.raises(ValueError):
        env.reset(options={"state": env.n_states})


def test_step_after_done_raises(env: RobotEnv, scripted: type) -> None:
    start(env, scripted, (4, 0), 5, 1, [0.5, 0.99])
    obs, r, terminated, truncated, info = env.step(3)  # deliver
    assert terminated and info["outcome"] == "delivered"
    with pytest.raises(RuntimeError):
        env.step(0)


def test_invalid_action_raises(env: RobotEnv) -> None:
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(5)
    with pytest.raises(ValueError):
        env.step(-1)


def test_cell_of_state(env: RobotEnv) -> None:
    assert cell_of_state(encode(env.grid.cell_id(4, 2), 7, 1), env.grid) == (4, 2)


# ---------------------------------------------------------------------------
# scripted step rules
# ---------------------------------------------------------------------------
def test_slip_first_perpendicular_bumps_into_wall(env: RobotEnv, scripted: type) -> None:
    start(env, scripted, (2, 2), 5, 0, [0.03, 0.99])  # up -> slips left into (1,2)
    obs, reward, terminated, truncated, info = env.step(0)
    assert (info["x"], info["y"], info["bumped"], info["slipped"]) == (2, 2, True, True)
    assert reward == pytest.approx(-6.0)
    assert decode(obs)[0] == env.grid.cell_id(2, 2)
    assert not terminated and not truncated


def test_slip_second_perpendicular_moves(env: RobotEnv, scripted: type) -> None:
    start(env, scripted, (2, 2), 5, 0, [0.08, 0.99])  # up -> slips right to (3,2)
    obs, reward, _, _, info = env.step(0)
    assert (info["x"], info["y"], info["slipped"], info["bumped"]) == (3, 2, True, False)
    assert reward == pytest.approx(-1.0)


def test_intended_direction_without_slip(env: RobotEnv, scripted: type) -> None:
    start(env, scripted, (2, 2), 5, 0, [0.5, 0.99])
    _, reward, _, _, info = env.step(0)
    assert (info["x"], info["y"], info["slipped"]) == (2, 1, False)
    assert reward == pytest.approx(-1.0)


def test_pickup_sets_carrying(env: RobotEnv, scripted: type) -> None:
    start(env, scripted, (0, 1), 5, 0, [0.5, 0.99])
    _, reward, terminated, _, info = env.step(0)  # up into P
    assert (info["x"], info["y"], info["carrying"]) == (0, 0, 1)
    assert reward == pytest.approx(-1.0) and not terminated


def test_delivery_reward_and_terminal_observation(env: RobotEnv, scripted: type) -> None:
    start(env, scripted, (4, 0), 5, 1, [0.5, 0.99])
    obs, reward, terminated, truncated, info = env.step(3)  # right into D
    assert reward == pytest.approx(99.0)
    assert terminated and not truncated and info["outcome"] == "delivered"
    assert decode(obs) == (env.grid.cell_id(5, 0), 5, 0)


def test_death_beats_delivery(env: RobotEnv, scripted: type) -> None:
    start(env, scripted, (4, 0), 0, 1, [0.5, 0.0])  # forced battery drop while delivering
    obs, reward, terminated, truncated, info = env.step(3)
    assert reward == pytest.approx(-101.0)
    assert terminated and info["outcome"] == "dead"
    assert info["battery"] == 0 and decode(obs)[1] == 0


def test_death_by_bump_is_minus_106(env: RobotEnv, scripted: type) -> None:
    start(env, scripted, (2, 2), 0, 0, [0.03, 0.0])  # slip left into a wall and drop
    _, reward, terminated, _, info = env.step(0)
    assert reward == pytest.approx(-106.0)
    assert terminated and info["outcome"] == "dead"


def test_charge_below_taper_is_deterministic(env: RobotEnv, scripted: type) -> None:
    start(env, scripted, (0, 5), 7, 0, [])  # no draw must be consumed
    _, reward, _, _, info = env.step(4)
    assert info["battery"] == 9 and reward == pytest.approx(-1.0)


def test_charge_at_taper_is_probabilistic(env: RobotEnv, scripted: type) -> None:
    start(env, scripted, (0, 5), 8, 0, [0.5])
    _, _, _, _, info = env.step(4)
    assert info["battery"] == 9
    start(env, scripted, (0, 5), 8, 0, [0.9])
    _, _, _, _, info = env.step(4)
    assert info["battery"] == 8


def test_charge_at_full_is_stable(env: RobotEnv, scripted: type) -> None:
    start(env, scripted, (0, 5), 9, 0, [])
    _, _, _, _, info = env.step(4)
    assert info["battery"] == 9


def test_idle_off_charger_costs_one_draw(env: RobotEnv, scripted: type) -> None:
    start(env, scripted, (0, 4), 5, 0, [0.0])
    _, reward, _, _, info = env.step(4)
    assert info["battery"] == 4 and info["battery_dropped"] is True
    assert reward == pytest.approx(-1.0)


def test_charge_off_charger_does_not_move(env: RobotEnv, scripted: type) -> None:
    start(env, scripted, (2, 2), 5, 0, [0.99])
    _, _, _, _, info = env.step(4)
    assert (info["x"], info["y"]) == (2, 2) and info["battery"] == 5


def test_truncation_at_max_steps(env: RobotEnv, scripted: type) -> None:
    start(env, scripted, (0, 5), 9, 0, [])
    for step in range(env.max_steps - 1):
        _, _, terminated, truncated, info = env.step(4)
        assert not terminated and not truncated, f"ended early at step {step + 1}"
    _, _, terminated, truncated, info = env.step(4)
    assert not terminated and truncated and info["t"] == env.max_steps


# ---------------------------------------------------------------------------
# world setup, determinism, start distribution
# ---------------------------------------------------------------------------
def test_same_seed_gives_identical_trajectories(cfg: Config) -> None:
    actions = np.random.default_rng(123).integers(0, 5, size=300)

    def trajectory() -> tuple[int, list[tuple]]:
        env = RobotEnv(cfg=cfg, seed=7)
        steps = 0
        trace = [env.reset()]
        for action in actions:
            obs, reward, terminated, truncated, info = env.step(int(action))
            trace.append((obs, reward, terminated, truncated, info["outcome"], info["battery"]))
            steps += 1
            if terminated or truncated:
                break
        return steps, trace

    assert trajectory() == trajectory()


def test_different_seed_changes_the_trajectory(cfg: Config) -> None:
    actions = np.random.default_rng(123).integers(0, 5, size=100).tolist()
    traces = []
    for seed in (0, 1):
        env = RobotEnv(cfg=cfg, seed=seed)
        trace = [env.reset()[0]]
        for action in actions:
            obs, _, terminated, truncated, _ = env.step(action)
            trace.append(obs)
            if terminated or truncated:
                break
        traces.append(trace)
    assert traces[0] != traces[1]


def test_set_scenario_is_absolute(env: RobotEnv) -> None:
    env.set_scenario("S3")
    assert env.dynamics.energy_factor == pytest.approx(2.0)
    env.set_scenario("S1")
    assert env.dynamics.energy_factor == pytest.approx(1.0)
    assert (2, 2) in env.walls
    env.set_scenario("S0")  # nominal again: no walls added, mu nominal
    assert env.dynamics.energy_factor == pytest.approx(1.0)
    assert env.dynamics.mu == pytest.approx(env.cfg.physics.mu_nominal)
    assert (2, 2) not in env.walls and (3, 0) in env.walls
    assert env.charger == (0, 5)
    assert env.p_slip == pytest.approx(0.10)


def test_set_params_fields_rejects_unsafe_energy(env: RobotEnv) -> None:
    with pytest.raises(AssertionError):
        env.set_params_fields(mu=0.4, energy_factor=5.0)
    env.set_params_fields(mu=0.5, energy_factor=1.2)
    assert env.dynamics.mu == pytest.approx(0.5)
    assert env.dynamics.energy_factor == pytest.approx(1.2)
    env.set_scenario("S0")


def test_environment_does_not_use_the_model() -> None:
    """Independence rule B1: the simulator must not import/call the model.

    Checked on the AST (imports and referenced names), not on the raw text, so
    the docstring may still *talk* about the independence rule.
    """
    import ast
    import inspect

    import rlbot.env.robot_env as module

    tree = ast.parse(inspect.getsource(module))
    imported: set[str] = set()
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
        elif isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Attribute):
            names.add(node.attr)
    assert not any(module_name.startswith("rlbot.model") for module_name in imported)
    assert "build_model" not in names
    assert "RobotEnv" not in imported


def test_start_distribution_matches_model_chi_square(cfg: Config) -> None:
    """100,000 resets in S0 and S1 agree with the model's start vector."""
    draws = 100_000
    for scenario in ("S0", "S1"):
        params = nominal_params(cfg) if scenario == "S0" else scenario_params(scenario, cfg)
        model = build_model(params, cfg)
        env = RobotEnv(cfg=cfg, seed=int(cfg.project.base_seed))
        env.set_scenario(scenario)
        counts = np.zeros(env.n_states, dtype=np.int64)
        for _ in range(draws):
            obs, _info = env.reset()
            counts[obs] += 1
        support = np.flatnonzero(model.start > 0)
        observed = counts[support]
        expected = model.start[support] * draws
        assert observed.sum() == draws
        # Chi-square over every start state: with 100k draws the expected count
        # per state is ~550, far above the usual 5-per-cell rule.
        result = chisquare(observed, expected)
        assert result.pvalue > 1e-4, f"{scenario}: start distribution drifted (p={result.pvalue:.3g})"
        # No state outside the model support may ever occur.
        assert counts.sum() - observed.sum() == 0, f"{scenario}: reset produced an unknown state"


def test_s1_start_never_in_the_new_wall(cfg: Config) -> None:
    env = RobotEnv(cfg=cfg, seed=0)
    env.set_scenario("S1")
    wall_cell = env.grid.cell_id(2, 2)
    starts = {decode(env.reset(seed=i)[0])[0] for i in range(5000)}
    assert wall_cell not in starts
    assert len(starts) == 25
    assert env.n_start_states == 25 * int(cfg.env.start_battery_range[1] - cfg.env.start_battery_range[0] + 1)


def test_render_rgb_array(env: RobotEnv) -> None:
    env.reset(seed=0)
    image = env.render(mode="rgb_array")
    assert image.ndim == 3 and image.shape[2] == 3
    assert image.dtype == np.uint8
    assert image.shape[0] > 50 and image.shape[1] > 50
    with pytest.raises(ValueError):
        env.render(mode="human")


