"""A* delivery policies with a deterministic charging rule (Stage D, CO1).

The policy is a state-indexed array of length ``model.dim`` (582 ids). Terminal
ids and any state whose cell is a wall on the map being evaluated get action 0.
Navigation uses A* with a Manhattan heuristic. On this unweighted grid the
search length matches BFS. Among equal-length paths the returned path is the
BFS path (``DIRECTIONS`` order, first visit), the same path
``grid.shortest_path`` returns.

A*-static plans on the original S0 map and the S0 charger and never replans.
A*-replan is given the true scenario map and charger. Both use the same rule:
if battery <= ``baselines.charge_threshold`` and the BFS distance to the
planner's charger is <= ``baselines.charge_radius``, walk to that charger; at
the charger, action Charge until battery >= ``battery.taper_threshold``.
"""

from __future__ import annotations

import heapq

import numpy as np

from rlbot.env.grid import DIRECTIONS, manhattan
from rlbot.env.robot_env import decode

__all__ = ["astar_path", "astar_policy", "static_policy", "replan_policy"]

CHARGE_ACTION = 4


def astar_path(grid, source: tuple[int, int], target: tuple[int, int]) -> list[tuple[int, int]]:
    """Shortest cell path. ``[]`` if either cell is missing or blocked.

    Length in moves is ``len(path) - 1``. The Manhattan heuristic is consistent
    on this 4-connected grid, so the search returns an optimal path.
    """
    if source == target:
        if not grid.is_modelled(*source) or grid.is_wall(*source):
            return []
        return [source]
    if not grid.is_modelled(*source) or not grid.is_modelled(*target):
        return []
    if grid.is_wall(*source) or grid.is_wall(*target):
        return []

    def heuristic(cell: tuple[int, int]) -> int:
        return manhattan(cell, target)

    counter = 0
    open_heap: list[tuple[int, int, tuple[int, int]]] = [(heuristic(source), 0, source)]
    came: dict[tuple[int, int], tuple[int, int] | None] = {source: None}
    g_score = {source: 0}
    closed: set[tuple[int, int]] = set()
    while open_heap:
        _f, _order, current = heapq.heappop(open_heap)
        if current in closed:
            continue
        if current == target:
            break
        closed.add(current)
        for nxt in grid.successors(*current):
            tentative = g_score[current] + 1
            if tentative < g_score.get(nxt, 10**9):
                g_score[nxt] = tentative
                came[nxt] = current
                counter += 1
                heapq.heappush(open_heap, (tentative + heuristic(nxt), counter, nxt))
    if target not in came:
        return []
    path: list[tuple[int, int]] = []
    node: tuple[int, int] | None = target
    while node is not None:
        path.append(node)
        node = came[node]
    path.reverse()
    # Manhattan A* is optimal on this grid, but the first parent it stores is
    # not the BFS parent. The published tie-break is BFS in DIRECTIONS order
    # (the same path grid.shortest_path returns) whenever the lengths match.
    bfs = grid.shortest_path(source, target)
    if len(bfs) == len(path):
        return bfs
    return path


def _step_action(grid, source: tuple[int, int], target: tuple[int, int]) -> int:
    path = astar_path(grid, source, target)
    if len(path) < 2:
        return 0
    (x0, y0), (x1, y1) = path[0], path[1]
    try:
        return DIRECTIONS.index((x1 - x0, y1 - y0))
    except ValueError:
        return 0


def astar_policy(eval_model, planning_grid, cfg) -> np.ndarray:
    """State-indexed policy. Unreachable and terminal ids are action 0.

    ``planning_grid`` is the map the planner believes (S0 for static, the
    scenario map for replan). ``eval_model.grid`` decides which cells are
    walls in the world being scored; those states stay action 0.
    """
    dim = int(eval_model.dim)
    policy = np.zeros(dim, dtype=np.int64)
    n_levels = int(eval_model.n_states) // (int(eval_model.grid.n_cells) * 2)
    threshold = int(cfg.baselines.charge_threshold)
    radius = int(cfg.baselines.charge_radius)
    until = int(cfg.battery.taper_threshold)
    dist = planning_grid.distances(planning_grid.charger)
    blocked = set(eval_model.grid.blocked_ids)
    for state in range(int(eval_model.n_states)):
        cell, battery, carrying = decode(state, n_levels=n_levels, n_carry=2)
        if cell in blocked:
            policy[state] = 0
            continue
        xy = eval_model.grid.cell_xy(cell)
        if not planning_grid.is_modelled(*xy) or planning_grid.is_wall(*xy):
            policy[state] = 0
            continue
        d_charger = int(dist[planning_grid.cell_id(*xy)])
        if xy == planning_grid.charger and int(battery) < until:
            policy[state] = CHARGE_ACTION
            continue
        if int(battery) <= threshold and 0 <= d_charger <= radius:
            policy[state] = _step_action(planning_grid, xy, planning_grid.charger)
            continue
        target = planning_grid.dropoff if int(carrying) else planning_grid.pickup
        policy[state] = _step_action(planning_grid, xy, target)
    return policy


def static_policy(eval_model, s0_grid, cfg) -> np.ndarray:
    """A* on the original S0 map and S0 charger. Does not see the change."""
    return astar_policy(eval_model, s0_grid, cfg)


def replan_policy(eval_model, cfg) -> np.ndarray:
    """A* on this scenario's true map and charger."""
    return astar_policy(eval_model, eval_model.grid, cfg)
