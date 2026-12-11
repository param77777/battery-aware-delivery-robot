"""Exact analytic model of the robot MDP (Phase 2, CO2).

Independence rule (B1)
----------------------
This module must NOT import :mod:`rlbot.env.robot_env` and must not share
transition code with it. The simulator and the model are two separate
implementations of the same written specification; the slow statistical test
``tests/test_model.py`` is what proves they agree. Only *constants* are shared,
through :mod:`rlbot.physics.dynamics` and :mod:`rlbot.env.grid`: the map, the
slip probability, the per-move energies, the perpendicular directions and the
reward numbers.

State layout (identical to the environment)
-------------------------------------------
::

    state = (cell * n_levels + battery) * n_carry + carrying
    cell    in 0..28   state ids over the fixed 29-cell union map
    battery in 0..9
    carrying in {0, 1}
    DELIVERED = 580 and DEAD = 581 are absorbing terminals.

The transition tensor ``P`` has shape ``(582, 5, 582)`` float64 (about 14 MB)
and ``R`` has shape ``(582, 5)``. For each non-terminal, physically possible
``(s, a)`` the outcomes are enumerated exactly: up to three slip directions,
each with a battery drop or no drop, plus death; delivery and death take the
same precedence as in the environment. ``R`` is the exact expectation over
those individual rewards, so no sampling is involved anywhere in the model.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from rlbot.config import Config, load_config
from rlbot.env.grid import DIRECTIONS, Cell, GridMap, build_state_grid
from rlbot.physics.dynamics import (
    PERPENDICULARS,
    Dynamics,
    EnvParams,
    build_dynamics,
    nominal_params,
    params_grid,
)

__all__ = ["Model", "build_model", "N_SUCC_MAX"]

# The spec allows at most 3 slip directions x (drop, no drop) + death.
N_SUCC_MAX = 7


@dataclass(frozen=True, eq=False)
class Model:
    """Exact tabular MDP for one scenario.

    ``P[s, a, t]`` is P(next = t | s, a), ``R[s, a]`` the expected immediate
    reward and ``R2[s, a]`` the expected squared immediate reward (both exact,
    enumerated over the individual outcomes). ``R2`` gives the sampling variance
    ``R2 - R^2`` used by the env-vs-model agreement test. Terminals are
    absorbing with reward 0; states that cannot be reached from the start
    distribution are self-loops with reward 0, so they can never influence a
    start-reachable value.
    """

    P: np.ndarray
    R: np.ndarray
    R2: np.ndarray
    start: np.ndarray
    reachable: np.ndarray
    n_succ_max: int
    n_states: int
    n_actions: int
    DELIVERED: int
    DEAD: int
    params: EnvParams
    grid: GridMap
    dynamics: Dynamics
    name: str
    n_start_states: int

    # -- derived -----------------------------------------------------------
    @property
    def dim(self) -> int:
        """Size of the state vector including the two terminal states."""
        return self.n_states + 2

    @property
    def terminal_ids(self) -> tuple[int, int]:
        return (self.DELIVERED, self.DEAD)

    @property
    def nonterminal_ids(self) -> np.ndarray:
        return np.arange(self.n_states)

    @property
    def reachable_nonterminal(self) -> np.ndarray:
        """Ids of reachable non-terminal states (the DP support)."""
        return np.flatnonzero(self.reachable[: self.n_states])

    def successors(self, state: int, action: int) -> list[tuple[int, float]]:
        """(next state, probability) pairs with probability > 0."""
        row = self.P[int(state), int(action)]
        return [(int(t), float(p)) for t in np.flatnonzero(row) for p in (row[t],)]

    def expected_reward(self, state: int, action: int) -> float:
        return float(self.R[int(state), int(action)])

    def reward_std(self, state: int, action: int) -> float:
        """Exact standard deviation of the immediate reward under (s, a)."""
        mean = float(self.R[int(state), int(action)])
        second = float(self.R2[int(state), int(action)])
        return float(np.sqrt(max(second - mean * mean, 0.0)))

    def as_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "n_states": self.n_states,
            "n_actions": self.n_actions,
            "dim": self.dim,
            "P_shape": list(self.P.shape),
            "R_shape": list(self.R.shape),
            "DELIVERED": self.DELIVERED,
            "DEAD": self.DEAD,
            "n_succ_max": self.n_succ_max,
            "n_reachable": int(self.reachable[: self.n_states].sum()),
            "n_start_states": self.n_start_states,
        }


def _decode(state: int, n_levels: int, n_carry: int) -> tuple[int, int, int]:
    """(cell, battery, carrying) -- written here to stay independent of the env."""
    carrying = state % n_carry
    rest = state // n_carry
    return rest // n_levels, rest % n_levels, carrying


def _encode(cell: int, battery: int, carrying: int, n_levels: int, n_carry: int) -> int:
    return (cell * n_levels + battery) * n_carry + carrying


def _landing(grid: GridMap, cell: int, action: int) -> tuple[int, bool]:
    """Resolve one move independently of GridMap.move: (target id, bumped)."""
    x, y = grid.cell_xy(cell)
    dx, dy = DIRECTIONS[action]
    nx, ny = x + dx, y + dy
    if 0 <= nx < grid.width and 0 <= ny < grid.height and grid.cells[ny][nx] != "#":
        return grid.cell_id(nx, ny), False
    return cell, True


def _clamped_probability(value: float) -> float:
    return min(max(float(value), 0.0), 1.0)


def build_model(params: EnvParams | None = None, cfg: Config | None = None) -> Model:
    """Build the exact model for one scenario (default: nominal, S0).

    The start distribution follows the SAME rule as the environment: uniform
    over the base map's free cells excluding P and D, minus any cell that is a
    wall in this scenario (renormalised), battery uniform over the configured
    start range, carrying 0.
    """
    cfg = cfg or load_config()
    if params is None:
        params = nominal_params(cfg)

    base_grid = build_state_grid(cfg)
    grid = params_grid(base_grid, params)
    dyn = build_dynamics(cfg, params)

    n_levels = int(cfg.battery.n_levels)
    n_carry = int(cfg.env.n_carry)
    n_actions = int(cfg.env.n_actions)
    n_states = int(cfg.env.n_states)
    dim = n_states + 2
    delivered = n_states
    dead = n_states + 1

    id_of = grid.id_of
    pickup_id = grid.cell_id(*grid.pickup)
    dropoff_id = grid.cell_id(*grid.dropoff)
    charger_id = grid.cell_id(*grid.charger)
    walls = grid.walls

    P = np.zeros((dim, n_actions, dim), dtype=np.float64)
    R = np.zeros((dim, n_actions), dtype=np.float64)
    R2 = np.zeros((dim, n_actions), dtype=np.float64)

    def resolve(carry: int, battery: int, target: int) -> tuple[int, bool]:
        """Apply pickup/delivery after a successful (non-fatal) move."""
        if carry == 0 and target == pickup_id:
            return _encode(target, battery, 1, n_levels, n_carry), False
        if carry == 1 and target == dropoff_id:
            return delivered, True
        return _encode(target, battery, carry, n_levels, n_carry), False

    def add_move_outcomes(outcomes: list, cell: int, battery: int, carry: int, action: int) -> None:
        cost = dyn.move_cost(carry)
        q_drop = _clamped_probability(dyn.drop_prob(cost))
        for direction, p_dir in dyn.move_outcomes(action):
            target, bumped = _landing(grid, cell, direction)
            base = dyn.reward_step + (dyn.reward_blocked if bumped else 0.0)
            if q_drop > 0.0:
                if battery == 0:
                    # Rule 3 before rule 5: death beats delivery.
                    outcomes.append((dead, p_dir * q_drop, base + dyn.reward_death))
                else:
                    nxt, is_delivery = resolve(carry, battery - 1, target)
                    reward = base + (dyn.reward_delivery if is_delivery else 0.0)
                    outcomes.append((nxt, p_dir * q_drop, reward))
            if q_drop < 1.0:
                nxt, is_delivery = resolve(carry, battery, target)
                reward = base + (dyn.reward_delivery if is_delivery else 0.0)
                outcomes.append((nxt, p_dir * (1.0 - q_drop), reward))

    def add_charge_outcomes(outcomes: list, cell: int, battery: int, carry: int) -> None:
        if cell == charger_id:
            for level, probability in dyn.charge_outcomes(battery):
                nxt = _encode(cell, level, carry, n_levels, n_carry)
                outcomes.append((nxt, probability, dyn.reward_step))
            return
        q_drop = _clamped_probability(dyn.drop_prob(dyn.idle_j))
        if q_drop > 0.0:
            if battery == 0:
                outcomes.append((dead, q_drop, dyn.reward_step + dyn.reward_death))
            else:
                nxt = _encode(cell, battery - 1, carry, n_levels, n_carry)
                outcomes.append((nxt, q_drop, dyn.reward_step))
        if q_drop < 1.0:
            nxt = _encode(cell, battery, carry, n_levels, n_carry)
            outcomes.append((nxt, 1.0 - q_drop, dyn.reward_step))

    # -- enumerate every physically possible row -------------------------
    physical_rows: list[int] = []
    for state in range(n_states):
        cell, battery, carry = _decode(state, n_levels, n_carry)
        if (grid.cell_xy(cell)) in walls:
            continue  # a wall cell is never occupied; row stays a self-loop
        physical_rows.append(state)
        for action in range(n_actions):
            outcomes: list[tuple[int, float, float]] = []
            if action < 4:
                add_move_outcomes(outcomes, cell, battery, carry, action)
            else:
                add_charge_outcomes(outcomes, cell, battery, carry)
            for nxt, probability, reward in outcomes:
                if probability <= 0.0:
                    continue
                P[state, action, nxt] += probability
                R[state, action] += probability * reward
                R2[state, action] += probability * reward * reward

    # Row sums must be exactly 1 for every physically possible (s, a).
    weird = np.abs(P[physical_rows].sum(axis=2) - 1.0)
    worst = float(weird.max()) if weird.size else 0.0
    if worst > 1e-12:
        bad = physical_rows[int(np.unravel_index(np.argmax(weird), weird.shape)[0])]
        raise AssertionError(f"model row does not sum to 1 at state {bad}: error {worst:.3e}")

    # -- start distribution (same rule as the environment) ----------------
    low, high = (int(v) for v in cfg.env.start_battery_range)
    support = [
        _encode(grid.cell_id(*cell), battery, 0, n_levels, n_carry)
        for cell in grid.start_cells
        if cell not in walls
        for battery in range(low, high + 1)
    ]
    start = np.zeros(dim, dtype=np.float64)
    start[support] = 1.0 / len(support)

    # -- reachability by graph search, never by hand ----------------------
    reachable = np.zeros(dim, dtype=bool)
    reachable[support] = True
    queue: deque[int] = deque(int(s) for s in support)
    while queue:
        state = queue.popleft()
        for action in range(n_actions):
            for nxt in np.flatnonzero(P[state, action]):
                nxt = int(nxt)
                if reachable[nxt]:
                    continue
                reachable[nxt] = True
                if nxt < n_states:
                    queue.append(nxt)

    # Unreachable non-terminal rows become self-loops with reward 0.
    for state in range(n_states):
        if reachable[state]:
            continue
        P[state, :, :] = 0.0
        R[state, :] = 0.0
        R2[state, :] = 0.0
        P[state, :, state] = 1.0

    # -- terminals are absorbing with reward 0 ----------------------------
    for terminal in (delivered, dead):
        P[terminal, :, :] = 0.0
        R[terminal, :] = 0.0
        R2[terminal, :] = 0.0
        P[terminal, :, terminal] = 1.0

    n_succ = np.count_nonzero(P, axis=2)
    n_succ_max = int(n_succ.max())
    if n_succ_max > N_SUCC_MAX:
        where = np.unravel_index(int(np.argmax(n_succ)), n_succ.shape)
        raise AssertionError(
            f"state {where[0]} action {where[1]} has {n_succ_max} successors "
            f"(max allowed {N_SUCC_MAX}); the spec allows 3 directions x drop + death"
        )

    return Model(
        P=P,
        R=R,
        R2=R2,
        start=start,
        reachable=reachable,
        n_succ_max=n_succ_max,
        n_states=n_states,
        n_actions=n_actions,
        DELIVERED=delivered,
        DEAD=dead,
        params=params,
        grid=grid,
        dynamics=dyn,
        name=params.name,
        n_start_states=len(support),
    )
