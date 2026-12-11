"""Static map geometry: parsing, state-cell ids, shortest paths, scenario edits.

Pure map primitives shared by the environment, the exact model and the config
validator -- they contain no dynamics.

State-space rule (ISSUES.md #7)
-------------------------------
The state space is the union of all cells that are free in ANY scenario, in
canonical (y, x) order, and it is identical for every scenario: a blocked cell is
merely unreachable. The union has 29 cells, not 28, because S2 frees the wall at
(3,0) -- and a freed cell must be occupiable, otherwise one move would have to
cover two cells and path lengths could drop below the Manhattan distance.
Moves always advance exactly one cell, so for every pair of cells
``distance >= manhattan`` holds, in every scenario.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, replace
from typing import Iterable, Mapping, Sequence

import numpy as np

from rlbot.config import Config, Scenario, get_scenario, scenario_names

__all__ = [
    "Cell",
    "DIRECTIONS",
    "GridMap",
    "parse_map",
    "adjust_map",
    "build_state_grid",
    "is_connected",
    "reachable_ids",
    "manhattan",
    "validate_path",
]

Cell = tuple[int, int]

# Move actions: 0=Up, 1=Down, 2=Left, 3=Right as (dx, dy).
DIRECTIONS: tuple[Cell, ...] = ((0, -1), (0, 1), (-1, 0), (1, 0))

VALID_CHARS = frozenset(".#PDC")


def manhattan(a: Cell, b: Cell) -> int:
    """Manhattan distance between two cells (used for local ST-Dyna regions)."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


@dataclass(frozen=True)
class GridMap:
    """A rectangular grid whose *state-cell ids* are fixed by the union map.

    Attributes
    ----------
    cells:
        Current occupancy, row-major: ``cells[y][x]`` is one of ``.#PDC``.
    state_cells:
        Cells that have a state id, in canonical (y, x) order (29 for this
        project). Identical for every scenario.
    start_cells:
        Cells an episode may start in (base map free cells minus P and D; fixed
        for every scenario so pre/post comparisons stay fair).
    """

    width: int
    height: int
    cells: tuple[str, ...]
    state_cells: tuple[Cell, ...]
    start_cells: tuple[Cell, ...]
    pickup: Cell
    dropoff: Cell
    charger: Cell

    # -- derived lookups --------------------------------------------------
    @property
    def id_of(self) -> Mapping[Cell, int]:
        """Mapping from a modelled cell to its state-cell id."""
        return {cell: index for index, cell in enumerate(self.state_cells)}

    @property
    def n_cells(self) -> int:
        """Number of state cells (29 for this project, in all scenarios)."""
        return len(self.state_cells)

    @property
    def walls(self) -> frozenset[Cell]:
        """All blocked cells in the CURRENT map."""
        return frozenset(
            (x, y)
            for y in range(self.height)
            for x in range(self.width)
            if self.cells[y][x] == "#"
        )

    @property
    def blocked_ids(self) -> frozenset[int]:
        """State-cell ids that are walls in the CURRENT map (unreachable)."""
        ids = self.id_of
        return frozenset(ids[cell] for cell in self.walls if cell in ids)

    # -- queries ----------------------------------------------------------
    def is_inside(self, x: int, y: int) -> bool:
        return 0 <= x < self.width and 0 <= y < self.height

    def is_wall(self, x: int, y: int) -> bool:
        return self.cells[y][x] == "#"

    def is_free(self, x: int, y: int) -> bool:
        return self.is_inside(x, y) and self.cells[y][x] != "#"

    def is_modelled(self, x: int, y: int) -> bool:
        """True when the cell has a state id."""
        return (x, y) in self.id_of

    def cell_id(self, x: int, y: int) -> int:
        """State-cell id of a modelled cell; KeyError for unmodelled cells."""
        return self.id_of[(x, y)]

    def cell_xy(self, cell: int) -> Cell:
        """Inverse of :meth:`cell_id`."""
        return self.state_cells[cell]

    def move(self, x: int, y: int, dx: int, dy: int) -> tuple[Cell, bool]:
        """Apply one unit move; returns (new cell, whether it actually moved).

        A bump (wall or border) keeps the position. Exactly one cell is covered
        per move, so path lengths respect the Manhattan lower bound.
        """
        nx, ny = x + dx, y + dy
        if self.is_free(nx, ny) and self.is_modelled(nx, ny):
            return (nx, ny), True
        return (x, y), False

    def successors(self, x: int, y: int) -> list[Cell]:
        """Modelled cells reachable by one move (bumps excluded)."""
        out: list[Cell] = []
        for dx, dy in DIRECTIONS:
            (nx, ny), moved = self.move(x, y, dx, dy)
            if moved:
                out.append((nx, ny))
        return out

    def distances(self, source: Cell, *, ids: bool = True) -> np.ndarray:
        """BFS distances in moves; ``-1`` for unreachable/blocked cells.

        Returns an array of length ``n_cells`` over state-cell ids by default, or
        over ``y * width + x`` when ``ids=False``.
        """
        if ids:
            dist = np.full(self.n_cells, -1, dtype=np.int32)
            if not self.is_modelled(*source) or self.is_wall(*source):
                return dist
            start = self.cell_id(*source)
            dist[start] = 0
            queue: deque[int] = deque([start])
            while queue:
                cell = queue.popleft()
                for nx, ny in self.successors(*self.cell_xy(cell)):
                    nid = self.cell_id(nx, ny)
                    if dist[nid] < 0:
                        dist[nid] = dist[cell] + 1
                        queue.append(nid)
            return dist

        dist = np.full(self.width * self.height, -1, dtype=np.int32)
        if not self.is_modelled(*source) or self.is_wall(*source):
            return dist
        dist[source[1] * self.width + source[0]] = 0
        queue = deque([source])
        while queue:
            x, y = queue.popleft()
            for nx, ny in self.successors(x, y):
                flat = ny * self.width + nx
                if dist[flat] < 0:
                    dist[flat] = dist[y * self.width + x] + 1
                    queue.append((nx, ny))
        return dist

    def shortest_path(self, source: Cell, target: Cell) -> list[Cell]:
        """Shortest sequence of cells from ``source`` to ``target`` ([] if none).

        Length in moves is ``len(path) - 1``. BFS explores in :data:`DIRECTIONS`
        order, so ties are broken deterministically.
        """
        if not (self.is_modelled(*source) and self.is_modelled(*target)):
            return []
        if self.is_wall(*source) or self.is_wall(*target):
            return []
        if source == target:
            return [source]

        parent: dict[Cell, Cell | None] = {source: None}
        queue: deque[Cell] = deque([source])
        while queue:
            cell = queue.popleft()
            for nxt in self.successors(*cell):
                if nxt not in parent:
                    parent[nxt] = cell
                    queue.append(nxt)
        if target not in parent:
            return []
        path: list[Cell] = []
        node: Cell | None = target
        while node is not None:
            path.append(node)
            node = parent[node]
        return path[::-1]

    def is_connected(self) -> bool:
        """True when every non-blocked state cell is reachable from pickup."""
        return is_connected(self)

    def ascii(self) -> str:
        """Readable dump used in tests, docs and console logs."""
        return "\n".join(self.cells)

    def with_changes(
        self,
        *,
        add_walls: Iterable[Cell] = (),
        remove_walls: Iterable[Cell] = (),
        charger_cell: Cell | None = None,
    ) -> "GridMap":
        """Return a new map with scenario edits applied (ids stay fixed)."""
        return adjust_map(
            self,
            add_walls=tuple(add_walls),
            remove_walls=tuple(remove_walls),
            charger_cell=charger_cell,
        )

    def apply_scenario(self, scenario: Scenario) -> "GridMap":
        """Return the map after applying a scenario's geometric changes."""
        return self.with_changes(
            add_walls=scenario.add_walls,
            remove_walls=scenario.remove_walls,
            charger_cell=scenario.charger_cell,
        )


def parse_map(rows: Sequence[str]) -> GridMap:
    """Parse the map as written (state cells = its own free cells).

    Use :func:`build_state_grid` for the project's fixed, wider state space.
    """
    if not rows:
        raise ValueError("map must have at least one row")
    height = len(rows)
    width = len(rows[0])
    for y, row in enumerate(rows):
        if len(row) != width:
            raise ValueError(f"map row {y} has length {len(row)}, expected {width}")
        bad = set(row) - VALID_CHARS
        if bad:
            raise ValueError(f"map row {y} contains invalid characters: {sorted(bad)}")

    cells = tuple(rows)
    positions: dict[str, Cell] = {}
    for y, row in enumerate(cells):
        for x, char in enumerate(row):
            if char in "PDC":
                if char in positions:
                    raise ValueError(f"map has more than one {char!r}")
                positions[char] = (x, y)
    for char in "PDC":
        if char not in positions:
            raise ValueError(f"map is missing {char!r}")

    free = tuple(free_cells(cells, width, height))
    return GridMap(
        width=width,
        height=height,
        cells=cells,
        state_cells=free,
        start_cells=free,
        pickup=positions["P"],
        dropoff=positions["D"],
        charger=positions["C"],
    )


def free_cells(cells: Sequence[str], width: int, height: int) -> list[Cell]:
    """Free cells of one occupancy grid, in canonical (y, x) order."""
    return [(x, y) for y in range(height) for x in range(width) if cells[y][x] != "#"]


def build_state_grid(cfg: Config, *, include_scenarios: bool = True) -> GridMap:
    """Build the fixed state space: union of free cells over all scenarios.

    Start cells are the BASE map's free cells minus P and D (config
    ``env.start_exclude_cells``), so the start distribution does not depend on the
    scenario, and no episode ever starts inside a wall.
    """
    base = parse_map(list(cfg.env.map))
    union: set[Cell] = set(base.state_cells)
    if include_scenarios:
        for name in scenario_names(cfg):
            scenario = get_scenario(cfg, name)
            changed = base.apply_scenario(scenario)
            union.update(free_cells(changed.cells, base.width, base.height))
            union.add(changed.charger)  # a moved charger must be modelled

    state_cells = tuple(
        (x, y) for y in range(base.height) for x in range(base.width) if (x, y) in union
    )
    exclude = {tuple(int(v) for v in cell) for cell in cfg.env.start_exclude_cells}
    start_cells = tuple(cell for cell in base.state_cells if cell not in exclude)
    return replace(base, state_cells=state_cells, start_cells=start_cells)


def adjust_map(
    gmap: GridMap,
    *,
    add_walls: Iterable[Cell] = (),
    remove_walls: Iterable[Cell] = (),
    charger_cell: Cell | None = None,
) -> GridMap:
    """Apply edits to a map, preserving the state-cell ids."""
    grid = [list(row) for row in gmap.cells]

    def _check(cell: Cell, what: str) -> Cell:
        x, y = int(cell[0]), int(cell[1])
        if not gmap.is_inside(x, y):
            raise ValueError(f"{what} {cell} is outside the map")
        return (x, y)

    for cell in add_walls:
        x, y = _check(cell, "wall")
        if gmap.cells[y][x] in "PDC":
            raise ValueError(f"cannot block {gmap.cells[y][x]!r} at {cell}")
        grid[y][x] = "#"
    for cell in remove_walls:
        x, y = _check(cell, "removed wall")
        if gmap.cells[y][x] != "#":
            raise ValueError(f"{cell} is not a wall, cannot remove it")
        grid[y][x] = "."

    cells = tuple("".join(row) for row in grid)

    charger = gmap.charger
    if charger_cell is not None:
        cx, cy = _check(charger_cell, "charger")
        if cells[cy][cx] == "#":
            raise ValueError(f"cannot place the charger on a wall at {charger_cell}")
        old_x, old_y = gmap.charger
        grid[cy][cx] = "C"
        grid[old_y][old_x] = "."  # the old charger cell stays plain floor
        cells = tuple("".join(row) for row in grid)
        charger = (cx, cy)

    return replace(gmap, cells=cells, charger=charger)


def is_connected(gmap: GridMap, source: Cell | None = None) -> bool:
    """Connectivity check over non-blocked state cells (BFS from pickup)."""
    start = gmap.pickup if source is None else source
    if not gmap.is_modelled(*start):
        return False
    distances = gmap.distances(start)
    blocked = gmap.blocked_ids
    return all(
        distances[index] >= 0
        for index, _cell in enumerate(gmap.state_cells)
        if index not in blocked
    )


def reachable_ids(gmap: GridMap, source: Cell | None = None) -> frozenset[int]:
    """State-cell ids reachable from ``source`` (pickup by default)."""
    start = gmap.pickup if source is None else source
    dist = gmap.distances(start)
    return frozenset(int(i) for i in np.flatnonzero(dist >= 0))


def validate_path(path: Sequence[Cell], gmap: GridMap, source: Cell, target: Cell) -> None:
    """Assert that ``path`` is a legal walk from ``source`` to ``target``.

    Raises AssertionError with a specific message. Tests and the geometry report
    use this so that a "shortest path" claim is backed by a legal walk.
    """
    assert path, f"empty path from {source} to {target}"
    assert tuple(path[0]) == tuple(source), f"path starts at {path[0]}, expected {source}"
    assert tuple(path[-1]) == tuple(target), f"path ends at {path[-1]}, expected {target}"
    for step, (cell, nxt) in enumerate(zip(path, path[1:])):
        assert manhattan(cell, nxt) == 1, f"step {step}: {cell} -> {nxt} is not a single-cell move"
        assert gmap.is_free(*nxt), f"step {step}: {nxt} is a wall"
        assert gmap.is_modelled(*nxt), f"step {step}: {nxt} has no state id"
