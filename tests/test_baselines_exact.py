"""Stage D baseline tests. Exact policies only; no learning."""

from __future__ import annotations

import numpy as np
import pytest

from rlbot.baselines.astar import astar_path, replan_policy, static_policy
from rlbot.baselines.blind import battery_blind_policy
from rlbot.baselines.imitation import fit_imitation, imitation_policy
from rlbot.config import load_config
from rlbot.dp.evaluation import exact_outcome_probs
from rlbot.env.grid import DIRECTIONS
from rlbot.env.robot_env import decode, encode
from rlbot.metrics.reference import optimal_solution, scenario_model

SCENARIOS = ("S0", "S1", "S2", "S3", "S4", "S5")


def _n_levels(model) -> int:
    return int(model.n_states) // (int(model.grid.n_cells) * 2)


def _follow(grid, policy, start, *, battery: int, carrying: int, target) -> list:
    n_levels = 10
    cell = grid.cell_id(*start)
    path = [start]
    seen = set()
    for _ in range(40):
        if path[-1] == target:
            return path
        state = encode(cell, battery, carrying, n_levels=n_levels, n_carry=2)
        action = int(policy[state])
        if action == 4 or action not in range(4):
            return path
        dx, dy = DIRECTIONS[action]
        nxt, moved = grid.move(path[-1][0], path[-1][1], dx, dy)
        if not moved or nxt in seen:
            return path
        seen.add(nxt)
        path.append(nxt)
        cell = grid.cell_id(*nxt)
    return path


def test_every_baseline_action_is_in_range():
    cfg = load_config()
    s0 = scenario_model("S0", cfg)
    solution = optimal_solution("S0", float(cfg.dp.gamma), cfg)
    tree, _acc, _leaves, _n = fit_imitation(s0, solution.policy, max_depth=8, seed=0)
    policies = [
        static_policy(s0, s0.grid, cfg),
        replan_policy(s0, cfg),
        imitation_policy(tree, s0),
        battery_blind_policy(s0),
    ]
    for policy in policies:
        assert policy.shape == (s0.dim,)
        assert int(policy.min()) >= 0
        assert int(policy.max()) <= 4
        assert int(policy[s0.DELIVERED]) == 0
        assert int(policy[s0.DEAD]) == 0


def test_astar_path_length_matches_bfs_everywhere():
    cfg = load_config()
    for name in SCENARIOS:
        grid = scenario_model(name, cfg).grid
        targets = (grid.pickup, grid.dropoff, grid.charger)
        for cell_id, xy in enumerate(grid.state_cells):
            if grid.is_wall(*xy):
                continue
            for target in targets:
                if grid.is_wall(*target):
                    continue
                astar = astar_path(grid, xy, target)
                bfs = grid.shortest_path(xy, target)
                assert len(astar) == len(bfs), (name, xy, target, len(astar), len(bfs))


def test_astar_replan_follows_the_scenario_shortest_path():
    cfg = load_config()
    for name in SCENARIOS:
        model = scenario_model(name, cfg)
        policy = replan_policy(model, cfg)
        grid = model.grid
        for cell_id, xy in enumerate(grid.state_cells):
            if grid.is_wall(*xy):
                assert int(policy[encode(cell_id, 9, 0)]) == 0
                continue
            walked = _follow(grid, policy, xy, battery=9, carrying=0, target=grid.pickup)
            assert walked == grid.shortest_path(xy, grid.pickup)
            walked_d = _follow(grid, policy, xy, battery=9, carrying=1, target=grid.dropoff)
            assert walked_d == grid.shortest_path(xy, grid.dropoff)


def test_charging_rule_triggers_at_the_thresholds():
    cfg = load_config()
    model = scenario_model("S0", cfg)
    grid = model.grid
    policy = replan_policy(model, cfg)
    dist = grid.distances(grid.charger)
    threshold = int(cfg.baselines.charge_threshold)
    radius = int(cfg.baselines.charge_radius)
    until = int(cfg.battery.taper_threshold)
    assert threshold == 3 and radius == 4 and until == 8

    charger_id = grid.cell_id(*grid.charger)
    assert int(policy[encode(charger_id, 3, 0)]) == 4
    assert int(policy[encode(charger_id, 7, 0)]) == 4
    assert int(policy[encode(charger_id, 8, 0)]) != 4

    far = None
    edge = None
    for cell_id, xy in enumerate(grid.state_cells):
        if grid.is_wall(*xy) or xy == grid.charger or xy == grid.pickup:
            continue
        d = int(dist[cell_id])
        if d == radius and edge is None:
            edge = (cell_id, xy)
        if d == radius + 1 and far is None:
            far = (cell_id, xy)
    assert edge is not None and far is not None
    edge_id, edge_xy = edge
    far_id, far_xy = far
    toward_charger = DIRECTIONS.index(
        (
            astar_path(grid, edge_xy, grid.charger)[1][0] - edge_xy[0],
            astar_path(grid, edge_xy, grid.charger)[1][1] - edge_xy[1],
        )
    )
    toward_pickup = DIRECTIONS.index(
        (
            astar_path(grid, edge_xy, grid.pickup)[1][0] - edge_xy[0],
            astar_path(grid, edge_xy, grid.pickup)[1][1] - edge_xy[1],
        )
    )
    assert int(policy[encode(edge_id, threshold, 0)]) == toward_charger
    assert int(policy[encode(edge_id, threshold + 1, 0)]) == toward_pickup
    far_pickup = DIRECTIONS.index(
        (
            astar_path(grid, far_xy, grid.pickup)[1][0] - far_xy[0],
            astar_path(grid, far_xy, grid.pickup)[1][1] - far_xy[1],
        )
    )
    assert int(policy[encode(far_id, threshold, 0)]) == far_pickup


def test_imitation_tree_matches_its_training_accuracy():
    cfg = load_config()
    model = scenario_model("S0", cfg)
    solution = optimal_solution("S0", float(cfg.dp.gamma), cfg)
    for depth in (None, 8):
        tree, accuracy, leaves, n_train = fit_imitation(
            model, solution.policy, max_depth=depth, seed=0,
        )
        reachable = np.flatnonzero(model.reachable[: model.n_states])
        policy = imitation_policy(tree, model)
        matched = policy[reachable] == np.asarray(solution.policy, dtype=np.int64)[reachable]
        assert leaves >= 1
        assert n_train == int(reachable.size)
        assert float(matched.mean()) == pytest.approx(accuracy)
        assert int(policy.min()) >= 0 and int(policy.max()) <= 4


def test_exact_outcome_probabilities_sum_to_one():
    cfg = load_config()
    s0 = scenario_model("S0", cfg)
    policies = {
        "static": static_policy(s0, s0.grid, cfg),
        "replan": replan_policy(s0, cfg),
    }
    tree, _a, _l, _n = fit_imitation(
        s0, optimal_solution("S0", float(cfg.dp.gamma), cfg).policy, max_depth=8, seed=0,
    )
    policies["tree"] = imitation_policy(tree, s0)
    for name, policy in policies.items():
        probs = exact_outcome_probs(s0, policy, T=int(cfg.env.max_steps))
        total = probs.p_delivered + probs.p_dead + probs.p_timeout
        assert total == pytest.approx(1.0), name
