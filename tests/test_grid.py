"""Map geometry: golden map, state space, shortest paths, scenario edits.

GOLDEN MAP (spec, x = column, y = row, row 0 at the top):

    x: 0  1  2  3  4  5
y0:   P  .  .  #  .  D
y1:   .  #  .  #  .  .
y2:   .  #  .  .  .  .
y3:   .  .  .  #  #  .
y4:   .  #  .  .  .  .
y5:   C  .  .  #  .  .

The spec writes rows as space-separated cells, so y3 = ". . . # # ." = the string
"...##." (walls at x=3 and x=4). The Phase 0 encoding used "..##.." instead, which
shifted that row's walls one column left (ISSUES.md #11).
Walls: (3,0) (1,1) (3,1) (1,2) (3,3) (4,3) (1,4) (3,5) = 8, free = 28.
"""

from __future__ import annotations

import numpy as np
import pytest

from rlbot.config import Config, Scenario, get_scenario, scenario_names
from rlbot.env.grid import (
    DIRECTIONS,
    GridMap,
    adjust_map,
    build_state_grid,
    is_connected as grid_is_connected,
    manhattan,
    parse_map,
    validate_path,
)

GOLDEN_ROWS: tuple[str, ...] = ("P..#.D", ".#.#..", ".#....", "...##.", ".#....", "C..#..")
GOLDEN_WALLS = [(1, 1), (1, 2), (1, 4), (3, 0), (3, 1), (3, 3), (3, 5), (4, 3)]

# Proven shortest distances (Manhattan lower bound to the drop-off is 5).
# S1: the only crossing to the right half is the row-4 corridor through x=3, so the
# route is 7 moves to (3,4) plus 6 to the drop-off = 13, which equals the
# Manhattan sum of the two legs -> minimal.
# S6 (wall (2,1), Phase 3 / ISSUES.md #13): the top pocket {(1,0),(2,0)} becomes a
# dead end, so the x=1 -> x=2 crossing must happen at y=3: 3 down + 5 across +
# 3 up = 11, a DIFFERENT route from S1's 13-move row-4 detour.
EXPECTED_DISTANCE_TO_DROPOFF = {"S0": 9, "S1": 13, "S2": 5, "S3": 9, "S4": 9, "S5": 9, "S6": 11}
EXPECTED_DISTANCE_TO_CHARGER = {"S0": 5, "S1": 5, "S2": 5, "S3": 5, "S4": 10, "S5": 5, "S6": 5}

# Cells a valid shortest path must (or must not) pass through.
MUST_VISIT = {"S1": {(2, 3), (2, 4), (3, 4)}, "S2": {(3, 0)}, "S6": {(1, 3), (2, 3), (2, 2)}}
MUST_AVOID = {"S1": {(2, 2)}, "S6": {(2, 1), (3, 4)}}

# Exact shortest pickup -> drop-off paths, hand-checked step by step.
# shortest_path explores in DIRECTIONS order, so these are deterministic; a change
# here means the map or the movement rule changed and must be re-verified by hand.
EXPECTED_PATH: dict[str, list[tuple[int, int]]] = {
    "S0": [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (3, 2), (4, 2), (4, 1), (4, 0), (5, 0)],
    "S1": [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (2, 4), (3, 4), (4, 4), (5, 4),
           (5, 3), (5, 2), (5, 1), (5, 0)],
    "S2": [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)],
    "S3": [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (3, 2), (4, 2), (4, 1), (4, 0), (5, 0)],
    "S4": [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (3, 2), (4, 2), (4, 1), (4, 0), (5, 0)],
    "S5": [(0, 0), (1, 0), (2, 0), (2, 1), (2, 2), (3, 2), (4, 2), (4, 1), (4, 0), (5, 0)],
    "S6": [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (2, 2), (3, 2), (4, 2), (4, 1),
           (4, 0), (5, 0)],
}

# Exact shortest pickup -> charger paths (S4 moves the charger to (5,5), 10 away).
EXPECTED_CHARGER_PATH: dict[str, list[tuple[int, int]]] = {
    "S0": [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5)],
    "S1": [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5)],
    "S2": [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5)],
    "S3": [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5)],
    "S4": [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3), (2, 4), (3, 4), (4, 4), (4, 5),
           (5, 5)],
    "S5": [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5)],
    "S6": [(0, 0), (0, 1), (0, 2), (0, 3), (0, 4), (0, 5)],
}


def test_golden_map_matches_the_spec_literally(base_grid: GridMap) -> None:
    """The code's map must equal the spec block character for character."""
    assert tuple(base_grid.cells) == GOLDEN_ROWS
    assert base_grid.ascii() == "\n".join(GOLDEN_ROWS)
    assert sorted(base_grid.walls) == GOLDEN_WALLS
    assert len(base_grid.walls) == 8
    assert sum(row.count("#") for row in GOLDEN_ROWS) == 8
    assert sum(row.count(c) for row in GOLDEN_ROWS for c in ".PDC") == 28


def test_y3_walls_are_at_x3_and_x4_not_x2(base_grid: GridMap) -> None:
    """The exact bug from ISSUES.md #11: '. . . # # .' encodes to '...##.'."""
    assert base_grid.cells[3] == "...##."
    assert base_grid.is_wall(3, 3) and base_grid.is_wall(4, 3)
    assert not base_grid.is_wall(2, 3), "(2,3) is free: the S1 detour passes through it"
    assert base_grid.is_free(2, 3)


def test_base_map_counts(base_grid: GridMap, cfg: Config) -> None:
    assert base_grid.n_cells == 28
    assert base_grid.pickup == (0, 0)
    assert base_grid.dropoff == (5, 0)
    assert base_grid.charger == (0, 5)
    assert cfg.env.base_free_cells == 28 and cfg.env.base_walls == 8


def test_state_space_is_the_union_of_all_scenarios(state_grid: GridMap, cfg: Config) -> None:
    """29 cells: S2 frees (3,0), which therefore needs a state (ISSUES.md #7)."""
    assert state_grid.n_cells == 29 == cfg.env.state_cells
    assert cfg.env.n_states == 580 and cfg.env.n_q_values == 2900
    assert state_grid.cell_id(0, 0) == 0
    assert state_grid.cell_id(5, 0) == 5, "drop-off id"
    assert state_grid.cell_id(3, 0) == 3, "the cell S2 frees"
    assert state_grid.cell_id(2, 3) == 17
    assert state_grid.cell_id(0, 5) == 24, "charger id"
    assert state_grid.cell_id(5, 5) == 28, "charger cell after S4"
    assert state_grid.cell_id(2, 2) == 11 and state_grid.cell_id(4, 2) == 13
    assert not state_grid.is_modelled(4, 3), "a wall nobody frees needs no state"
    assert state_grid.blocked_ids == frozenset({3}), "only (3,0) is a wall in the base map"
    assert len(state_grid.start_cells) == 26 == cfg.env.start_cells
    ys = [y for _, y in state_grid.state_cells]
    assert ys == sorted(ys), "ids must be in (y, x) order so they are stable"


def test_start_cells_exclude_pickup_and_dropoff(state_grid: GridMap) -> None:
    assert state_grid.pickup not in state_grid.start_cells
    assert state_grid.dropoff not in state_grid.start_cells
    for cell in state_grid.start_cells:
        assert cell not in state_grid.walls, "no episode may start inside a wall"


def test_scenario_maps_share_the_same_state_space(
    scenarios: list[tuple[str, Scenario, GridMap]],
) -> None:
    reference = scenarios[0][2].state_cells
    for name, _scenario, gmap in scenarios:
        assert gmap.state_cells == reference, f"scenario {name} changed the state space"
        assert gmap.start_cells == scenarios[0][2].start_cells, f"scenario {name} moved the starts"
        assert gmap.n_cells == 29


def test_exact_shortest_paths_match_the_hand_checked_ones(
    scenarios: list[tuple[str, Scenario, GridMap]],
) -> None:
    """Step-by-step equality, so any map or movement change fails loudly."""
    for name, _scenario, gmap in scenarios:
        expected = EXPECTED_PATH[name]
        path = gmap.shortest_path(gmap.pickup, gmap.dropoff)
        assert path == expected, f"{name}: pickup->dropoff path changed"
        assert len(path) - 1 == EXPECTED_DISTANCE_TO_DROPOFF[name]
        charger_path = gmap.shortest_path(gmap.pickup, gmap.charger)
        assert charger_path == EXPECTED_CHARGER_PATH[name], f"{name}: pickup->charger changed"
        assert len(charger_path) - 1 == EXPECTED_DISTANCE_TO_CHARGER[name]


def test_proven_shortest_paths(scenarios: list[tuple[str, Scenario, GridMap]]) -> None:
    for name, _scenario, gmap in scenarios:
        path = gmap.shortest_path(gmap.pickup, gmap.dropoff)
        validate_path(path, gmap, gmap.pickup, gmap.dropoff)
        assert len(path) - 1 == EXPECTED_DISTANCE_TO_DROPOFF[name], (
            f"{name}: pickup->dropoff {len(path) - 1}, expected {EXPECTED_DISTANCE_TO_DROPOFF[name]}"
        )
        for cell in MUST_VISIT.get(name, set()):
            assert cell in path, f"{name}: shortest path should pass through {cell}"
        for cell in MUST_AVOID.get(name, set()):
            assert cell not in path, f"{name}: path must avoid {cell}"
        assert path == gmap.shortest_path(gmap.pickup, gmap.dropoff), "must be deterministic"


def test_s2_path_walks_the_reopened_cell(state_grid: GridMap) -> None:
    """After S2 the top row is a straight 5-move corridor through (3,0)."""
    path = state_grid.with_changes(remove_walls=[(3, 0)]).shortest_path((0, 0), (5, 0))
    assert path == [(0, 0), (1, 0), (2, 0), (3, 0), (4, 0), (5, 0)]


def test_s1_path_uses_the_row4_corridor(state_grid: GridMap) -> None:
    """S1 cuts the y2 crossing, leaving the row-4 corridor through (3,4)."""
    path = state_grid.with_changes(add_walls=[(2, 2)]).shortest_path((0, 0), (5, 0))
    assert (2, 3) in path and (2, 4) in path and (3, 4) in path
    assert (2, 2) not in path
    assert len(path) - 1 == 13
    assert len(path) - 1 == manhattan((0, 0), (3, 4)) + manhattan((3, 4), (5, 0)), (
        "13 is exactly the sum of the Manhattan legs through the corridor, so it is minimal"
    )


def test_distance_is_at_least_manhattan_everywhere(
    scenarios: list[tuple[str, Scenario, GridMap]],
) -> None:
    """No move may cover more than one cell, so BFS >= Manhattan, always."""
    for name, _scenario, gmap in scenarios:
        for source in gmap.state_cells:
            if gmap.is_wall(*source):
                continue
            dist = gmap.distances(source)
            for target in gmap.state_cells:
                if gmap.is_wall(*target):
                    assert dist[gmap.cell_id(*target)] < 0, (
                        f"{name}: a wall must be unreachable from {source}"
                    )
                    continue
                value = int(dist[gmap.cell_id(*target)])
                assert value >= manhattan(source, target), (
                    f"{name}: d({source},{target})={value} < manhattan="
                    f"{manhattan(source, target)}"
                )


def test_every_shortest_path_is_a_legal_walk(
    scenarios: list[tuple[str, Scenario, GridMap]],
) -> None:
    for name, _scenario, gmap in scenarios:
        for source in gmap.state_cells:
            if gmap.is_wall(*source):
                continue
            dist = gmap.distances(source)
            for target in gmap.state_cells:
                if gmap.is_wall(*target):
                    continue
                path = gmap.shortest_path(source, target)
                validate_path(path, gmap, source, target)
                assert len(path) - 1 == int(dist[gmap.cell_id(*target)]), (
                    f"{name}: path length disagrees with the BFS distance {source}->{target}"
                )


def test_every_scenario_stays_connected(
    scenarios: list[tuple[str, Scenario, GridMap]],
) -> None:
    """The spec's required assert, for the base map and for every scenario."""
    for name, _scenario, gmap in scenarios:
        dist = gmap.distances(gmap.pickup)
        unreachable = [
            cell
            for cell in gmap.state_cells
            if gmap.cell_id(*cell) not in gmap.blocked_ids and dist[gmap.cell_id(*cell)] < 0
        ]
        assert unreachable == [], f"scenario {name}: unreachable cells {unreachable}"
        assert grid_is_connected(gmap), f"scenario {name}: connectivity flag is False"


def test_blocked_cells_are_unreachable(scenarios: list[tuple[str, Scenario, GridMap]]) -> None:
    for name, _scenario, gmap in scenarios:
        dist = gmap.distances(gmap.pickup)
        for cell_id in gmap.blocked_ids:
            assert dist[cell_id] < 0, f"scenario {name}: blocked cell {cell_id} is reachable"


def test_movement_always_lands_on_a_modelled_cell(
    scenarios: list[tuple[str, Scenario, GridMap]],
) -> None:
    """Guarantees the 580-state MDP is well defined in every scenario."""
    for name, _scenario, gmap in scenarios:
        for cell in gmap.state_cells:
            if gmap.cell_id(*cell) in gmap.blocked_ids:
                continue
            for dx, dy in DIRECTIONS:
                (nx, ny), moved = gmap.move(*cell, dx, dy)
                assert (nx, ny) in gmap.id_of, f"scenario {name}: landed off-model at {(nx, ny)}"
                assert gmap.cells[ny][nx] != "#", f"scenario {name}: landed on a wall"
                assert manhattan(cell, (nx, ny)) <= 1, "a move may cover at most one cell"
                if (nx, ny) == cell:
                    assert moved is False, "a bump must report moved=False"


def test_new_walls_do_not_change_the_state_count(
    scenarios: list[tuple[str, Scenario, GridMap]],
) -> None:
    for name, _scenario, gmap in scenarios:
        assert gmap.n_cells == 29, f"scenario {name} changed the state-cell count"


def test_charger_move_keeps_old_cell_free(state_grid: GridMap) -> None:
    s4 = adjust_map(state_grid, charger_cell=(5, 5))
    assert s4.charger == (5, 5)
    assert s4.cells[5][0] == "." and s4.cells[5][5] == "C"
    assert s4.is_modelled(0, 5) and s4.is_free(0, 5)
    path = s4.shortest_path((0, 0), (5, 5))
    validate_path(path, s4, (0, 0), (5, 5))
    assert len(path) - 1 == 10 == manhattan((0, 0), (5, 5))


def test_illegal_edits_are_rejected(state_grid: GridMap) -> None:
    with pytest.raises(ValueError):
        adjust_map(state_grid, add_walls=[(0, 0)])          # cannot block the pickup
    with pytest.raises(ValueError):
        adjust_map(state_grid, remove_walls=[(1, 0)])       # (1,0) is not a wall
    with pytest.raises(ValueError):
        adjust_map(state_grid, add_walls=[(9, 9)])          # outside the map
    with pytest.raises(ValueError):
        adjust_map(state_grid, charger_cell=(3, 0))         # charger on a wall


def test_parse_map_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        parse_map(["P.D", ".#"])                            # ragged
    with pytest.raises(ValueError):
        parse_map(["P.D", ".#X", "...", "..."])             # bad character
    with pytest.raises(ValueError):
        parse_map(["P.D", ".#.", "...", "..."])             # missing charger
    with pytest.raises(ValueError):
        parse_map(["P.D", ".#.", "..P", "..."])             # two pickups


def test_validate_path_rejects_illegal_walks(state_grid: GridMap) -> None:
    with pytest.raises(AssertionError):
        validate_path([(0, 0), (2, 0), (5, 0)], state_grid, (0, 0), (5, 0))   # 2-cell jump
    with pytest.raises(AssertionError):
        validate_path([(0, 0), (1, 0), (2, 0)], state_grid, (0, 0), (5, 0))   # wrong target
    with pytest.raises(AssertionError):
        validate_path([(0, 0), (1, 0), (3, 0)], state_grid, (0, 0), (3, 0))   # through a wall
    with pytest.raises(AssertionError):
        validate_path([], state_grid, (0, 0), (5, 0))                         # empty


def test_manhattan_distance() -> None:
    assert manhattan((0, 0), (5, 5)) == 10
    assert manhattan((2, 2), (2, 4)) == 2


def test_distances_returns_int_array(state_grid: GridMap) -> None:
    dist = state_grid.distances((2, 2), ids=False)
    assert dist.dtype == np.int32
    assert dist[2 * state_grid.width + 2] == 0


def test_scenario_edits_land_where_the_config_says(cfg: Config, state_grid: GridMap) -> None:
    for name in scenario_names(cfg):
        scenario = get_scenario(cfg, name)
        changed = state_grid.apply_scenario(scenario)
        if scenario.charger_cell is not None:
            assert changed.charger == scenario.charger_cell
        for wx, wy in scenario.add_walls:
            assert changed.cells[wy][wx] == "#", f"{name}: wall not added at {(wx, wy)}"
        for wx, wy in scenario.remove_walls:
            assert changed.cells[wy][wx] != "#", f"{name}: wall not removed at {(wx, wy)}"


def test_s6_route_differs_from_s1(scenarios: list[tuple[str, Scenario, GridMap]]) -> None:
    """Phase-3 decision rule for S6: an 11-move route that is not S1's route."""
    paths = {name: gmap.shortest_path(gmap.pickup, gmap.dropoff) for name, _s, gmap in scenarios}
    assert len(paths["S6"]) - 1 == 11
    assert paths["S6"] != paths["S1"]
    assert (3, 4) in paths["S1"] and (3, 4) not in paths["S6"]
