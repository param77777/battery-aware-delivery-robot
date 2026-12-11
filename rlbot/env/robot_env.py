"""The robot simulator (Gymnasium-style API, no gym dependency).

Independence rule (B1): this file implements the step rules directly and never
imports :mod:`rlbot.model.exact`. The model is a second, independent
implementation of the same rules; the slow agreement test is what proves they
agree. Only constants (slip/energy probabilities, the map, reward numbers) come
from :mod:`rlbot.physics.dynamics`.

Step order (must match the model exactly):
  1. move actions slip: intent 1-p_slip, each perpendicular p_slip/2;
  2. moving into a wall or off the grid is a bump (position unchanged);
  3. energy: a move attempt (bumps included) costs E_move(carrying BEFORE the
     step) * energy_factor, Charge off the charger costs E_idle, and each cost
     spends one level with probability cost/delta. Below level 0 the robot DIES;
  4. Charge ON the charger: +2 levels below the taper threshold (cap 9), else +1
     with probability taper_prob (one extra draw);
  5. death beats delivery; if alive, entering P while empty picks the package up
     and entering D while carrying delivers it (terminal);
  6. reward is additive: step cost, bump penalty, delivery bonus, death penalty.

RNG draws per step (needed to script tests):
  * move action: 1 draw for the slip, then 1 draw for the battery drop;
  * Charge off the charger: 1 draw for the idle drain;
  * Charge on the charger: 0 draws below the taper threshold, 1 at or above it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Sequence

import numpy as np

from rlbot.config import Config, load_config
from rlbot.env.grid import GridMap, build_state_grid
from rlbot.physics.dynamics import (
    PERPENDICULARS,
    Dynamics,
    EnvParams,
    build_dynamics,
    nominal_params,
    params_grid,
    scenario_params,
)
from rlbot.seeding import STREAMS, make_rng

__all__ = ["RobotEnv", "encode", "decode", "cell_of_state", "MOVE_DIRS"]

N_ACTIONS = 5  # 0=up, 1=down, 2=left, 3=right, 4=charge

# (dx, dy) of the four move actions, in action order.
MOVE_DIRS: tuple[tuple[int, int], ...] = ((0, -1), (0, 1), (-1, 0), (1, 0))


def encode(cell: int, battery: int, carrying: int, *, n_levels: int = 10, n_carry: int = 2) -> int:
    """State index for (cell id, battery level, carrying flag)."""
    if not 0 <= carrying < n_carry:
        raise ValueError(f"carrying must be 0 or 1, got {carrying}")
    if not 0 <= battery < n_levels:
        raise ValueError(f"battery must be in 0..{n_levels - 1}, got {battery}")
    return (int(cell) * n_levels + int(battery)) * n_carry + int(carrying)


def decode(state: int, *, n_levels: int = 10, n_carry: int = 2) -> tuple[int, int, int]:
    """Inverse of :func:`encode`: returns (cell id, battery level, carrying)."""
    if state < 0:
        raise ValueError("state must be >= 0")
    carrying = int(state) % n_carry
    rest = int(state) // n_carry
    battery = rest % n_levels
    cell = rest // n_levels
    return cell, battery, carrying


def cell_of_state(state: int, gmap: GridMap, **kwargs: Any) -> tuple[int, int]:
    """(x, y) of a state index."""
    cell, _battery, _carrying = decode(state, **kwargs)
    return gmap.cell_xy(cell)


class RobotEnv:
    """Battery-aware delivery robot on a 6x6 grid.

    Parameters
    ----------
    params:
        :class:`~rlbot.physics.dynamics.EnvParams`; ``None`` means nominal (S0).
    seed:
        Seed for the env RNG stream; ignored when ``rng`` is given.
    rng:
        Explicit generator (any object with ``random(n)``, ``integers(n)`` and
        optionally ``block_size``; tests pass a scripted stub).
    cfg:
        Config override (defaults to ``configs/default.yaml``).
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(
        self,
        params: EnvParams | None = None,
        seed: int | None = None,
        rng: Any | None = None,
        cfg: Config | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.base_grid: GridMap = build_state_grid(self.cfg)
        self.n_states = int(self.cfg.env.n_states)
        self.n_actions = int(self.cfg.env.n_actions)
        self.n_levels = int(self.cfg.battery.n_levels)
        self.max_steps = int(self.cfg.env.max_steps)
        self.DELIVERED = self.n_states
        self.DEAD = self.n_states + 1

        self._xy = list(self.base_grid.state_cells)
        self._cell_of = dict(self.base_grid.id_of)
        self._base_seed = int(self.cfg.project.base_seed)
        self._seed = int(seed) if seed is not None else 0
        self._rng: Any = (
            rng if rng is not None else make_rng(self._base_seed, self._seed, STREAMS["env"])
        )
        self._block = int(getattr(self._rng, "block_size", self.cfg.env.rng_block))
        self._buffer = np.zeros(0)
        self._buffer_index = 0

        self._t = 0
        self._done = True  # stepping before the first reset is an error
        self._cell = 0
        self._battery = 0
        self._carry = 0
        self.params = nominal_params(self.cfg)
        self.set_params(self.params)

    # ------------------------------------------------------------------
    # world setup
    # ------------------------------------------------------------------
    def set_params(self, params: EnvParams) -> None:
        """Set ABSOLUTE world parameters (nominal defaults plus ``params``).

        Whatever is passed is honoured as-is: build it with
        :func:`~rlbot.physics.dynamics.nominal_params` for the plain world or
        with :func:`~rlbot.physics.dynamics.scenario_params` for a scenario.
        """
        self.params = params
        self.dynamics: Dynamics = build_dynamics(self.cfg, params)
        self.grid: GridMap = params_grid(self.base_grid, params)
        self.walls = self.grid.walls
        self.charger = self.grid.charger
        self._charger_id = self.grid.cell_id(*self.charger)
        self._pickup_id = self.grid.cell_id(*self.grid.pickup)
        self._dropoff_id = self.grid.cell_id(*self.grid.dropoff)

        self.p_slip = self.dynamics.p_slip
        self.p_drop_empty = self.dynamics.p_drop_empty
        self.p_drop_loaded = self.dynamics.p_drop_loaded
        self.p_drop_idle = self.dynamics.p_drop_idle
        self._move_empty = self.dynamics.move_empty_j
        self._move_loaded = self.dynamics.move_loaded_j
        self._idle = self.dynamics.idle_j
        self._inv_delta = 1.0 / self.dynamics.delta_j
        self._half_slip = self.dynamics.p_slip_half

        # Movement tables: for each move action and cell, the landing cell and
        # whether the move bumped. Precomputed so a step needs no grid search.
        self._target: list[list[tuple[int, bool]]] = []
        for action in range(4):
            dx, dy = MOVE_DIRS[action]
            column: list[tuple[int, bool]] = []
            for x, y in self._xy:
                (nx, ny), moved = self.grid.move(x, y, dx, dy)
                column.append((self._cell_of[(nx, ny)], not moved))
            self._target.append(column)

        # Start states: uniform over the base map's free non-P/D cells minus any
        # cell that is a wall in this scenario, times battery in 3..9, empty.
        low, high = (int(v) for v in self.cfg.env.start_battery_range)
        self.start_states = np.array(
            [
                encode(self._cell_of[cell], battery, 0, n_levels=self.n_levels)
                for cell in self.grid.start_cells
                if not self.grid.is_wall(*cell)
                for battery in range(low, high + 1)
            ],
            dtype=np.int64,
        )
        self.n_start_states = int(self.start_states.size)

    def set_scenario(self, name: str) -> None:
        """ABSOLUTE scenario application: nominal world plus that scenario."""
        self.set_params(scenario_params(name, self.cfg))

    def set_params_fields(
        self,
        *,
        mu: float | None = None,
        energy_factor: float | None = None,
        name: str | None = None,
        randomized: bool = True,
    ) -> None:
        """Domain-randomisation hook: nominal world plus explicit overrides.

        ``mu`` and ``energy_factor`` default to the nominal values, so this is
        absolute just like :meth:`set_scenario`. Asserts E_move < delta.
        """
        base = nominal_params(self.cfg)
        params = replace(
            base,
            name=name or "randomized",
            mu=float(base.mu if mu is None else mu),
            energy_factor=float(base.energy_factor if energy_factor is None else energy_factor),
            randomized=randomized,
        )
        self.set_params(params)

    # ------------------------------------------------------------------
    # RNG
    # ------------------------------------------------------------------
    def set_rng(self, rng: Any) -> None:
        """Install a generator (unit tests use this to script the uniforms).

        ``block_size`` on the object overrides ``env.rng_block``, so a stub can
        hand out exactly one value per draw.
        """
        self._rng = rng
        self._block = int(getattr(rng, "block_size", self.cfg.env.rng_block))
        self._buffer = np.zeros(0)
        self._buffer_index = 0

    def reseed(self, seed: int | None) -> None:
        """Re-create the RNG from the env stream (used by reset)."""
        if seed is not None:
            self._seed = int(seed)
        self._rng = make_rng(self._base_seed, self._seed, STREAMS["env"])
        self._block = int(getattr(self._rng, "block_size", self.cfg.env.rng_block))
        self._buffer = np.zeros(0)
        self._buffer_index = 0

    def _u(self) -> float:
        """Next uniform in [0, 1), drawn in blocks for speed."""
        index = self._buffer_index
        if index >= self._buffer.size:
            self._buffer = np.asarray(self._rng.random(self._block), dtype=float)
            if self._buffer.size == 0:
                raise RuntimeError("RNG returned no values")
            index = 0
        self._buffer_index = index + 1
        return float(self._buffer[index])

    # ------------------------------------------------------------------
    # API
    # ------------------------------------------------------------------
    def start_distribution(self) -> np.ndarray:
        """Uniform distribution over ``start_states`` (for model comparison)."""
        vector = np.zeros(self.n_states, dtype=float)
        vector[self.start_states] = 1.0 / self.n_start_states
        return vector

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[int, dict[str, Any]]:
        """Start a new episode; ``options={"state": s}`` starts from a state."""
        if seed is not None:
            self.reseed(seed)
        if options is not None and "state" in options:
            state = int(options["state"])
            if not 0 <= state < self.n_states:
                raise ValueError(f"options['state'] must be a non-terminal state, got {state}")
        else:
            state = int(self.start_states[int(self._rng.integers(self.n_start_states))])
        self._cell, self._battery, self._carry = decode(state, n_levels=self.n_levels)
        self._t = 0
        self._done = False
        return state, self._info(None, False, False, False)

    def step(self, action: int, *, uniforms: tuple[float, float, float] | None = None
             ) -> tuple[int, float, bool, bool, dict[str, Any]]:
        """Advance one step, optionally pairing slip, drain and charge draws."""
        if self._done:
            raise RuntimeError("step() called on a finished episode: reset() first")
        a = int(action)
        if not 0 <= a < self.n_actions:
            raise ValueError(f"action must be in 0..{self.n_actions - 1}, got {action}")

        cell, battery, carry = self._cell, self._battery, self._carry
        self._t += 1
        bumped = False
        slipped = False
        dropped = False
        target = cell

        if a < 4:
            # Slip: P(perp 1) = P(perp 2) = p_slip/2, P(intent) = 1 - p_slip.
            u = self._u() if uniforms is None else uniforms[0]
            first, second = PERPENDICULARS[a]
            if u < self._half_slip:
                slipped = True
                a = first
            elif u < self.p_slip:
                slipped = True
                a = second
            target, bumped = self._target[a][cell]
            cost = self._move_loaded if carry else self._move_empty
        elif cell == self._charger_id:
            cost = 0.0
        else:
            cost = self._idle

        if cost > 0.0 and (self._u() if uniforms is None else uniforms[1]) < cost * self._inv_delta:
            dropped = True
            battery -= 1

        if battery < 0:
            # Rule 3 before rule 5: death beats delivery, position is post-move.
            reward = self.dynamics.reward_step + self.dynamics.reward_death
            if bumped:
                reward += self.dynamics.reward_blocked
            self._finish(cell=target, battery=0, carrying=carry, done=True)
            return (
                encode(target, 0, carry, n_levels=self.n_levels),
                reward,
                True,
                False,
                self._info("dead", bumped, slipped, dropped),
            )

        if a == 4 and cell == self._charger_id:
            # Below the taper threshold: deterministic gain (no draw). At or above
            # it: +1 with probability taper_prob (one draw). No energy cost.
            outcomes = self.dynamics.charge_outcomes(battery)
            if len(outcomes) == 1:
                battery = outcomes[0][0]
            else:
                gained, prob = outcomes[0]
                u = self._u() if uniforms is None else uniforms[2]
                battery = gained if u < prob else outcomes[1][0]

        delivered = False
        if carry == 0:
            if target == self._pickup_id:
                carry = 1
        elif target == self._dropoff_id:
            delivered = True

        reward = self.dynamics.reward_step
        if bumped:
            reward += self.dynamics.reward_blocked
        if delivered:
            reward += self.dynamics.reward_delivery

        truncated = False
        if delivered:
            self._finish(cell=target, battery=battery, carrying=0, done=True)
        elif self._t >= self.max_steps:
            truncated = True
            self._finish(cell=target, battery=battery, carrying=carry, done=True)
        else:
            self._finish(cell=target, battery=battery, carrying=carry, done=False)

        obs = encode(target, battery, 0 if delivered else carry, n_levels=self.n_levels)
        return obs, reward, delivered, truncated, self._info(
            "delivered" if delivered else None, bumped, slipped, dropped
        )

    # ------------------------------------------------------------------
    # internals and helpers
    # ------------------------------------------------------------------
    def _finish(self, *, cell: int, battery: int, carrying: int, done: bool) -> None:
        self._cell, self._battery, self._carry = cell, battery, carrying
        self._done = bool(done)

    def _info(
        self, outcome: str | None, bumped: bool, slipped: bool, dropped: bool
    ) -> dict[str, Any]:
        x, y = self._xy[self._cell]
        return {
            "outcome": outcome,
            "bumped": bool(bumped),
            "slipped": bool(slipped),
            "battery_dropped": bool(dropped),
            "x": x,
            "y": y,
            "battery": self._battery,
            "carrying": self._carry,
            "t": self._t,
            "state": encode(self._cell, self._battery, self._carry, n_levels=self.n_levels),
        }

    @property
    def state(self) -> int:
        """Current state index (the position is one of the 29 modelled cells)."""
        return encode(self._cell, self._battery, self._carry, n_levels=self.n_levels)

    @property
    def done(self) -> bool:
        return self._done

    def decoded(self, state: int | None = None) -> tuple[int, int, int, int]:
        """(x, y, battery, carrying) of a state (the current state by default)."""
        cell, battery, carrying = decode(
            self.state if state is None else state, n_levels=self.n_levels
        )
        x, y = self._xy[cell]
        return x, y, battery, carrying

    def neighbours(self) -> Sequence[tuple[int, bool]]:
        """Landing cells of the four move actions from the current cell."""
        return [self._target[a][self._cell] for a in range(4)]

    def render(self, mode: str = "rgb_array") -> np.ndarray:
        """Delegates to :mod:`rlbot.env.render` (imported lazily)."""
        if mode != "rgb_array":
            raise ValueError(f"unsupported render mode {mode!r}")
        from rlbot.env.render import render_env

        return render_env(self)

    def close(self) -> None:  # API compatibility; nothing to release
        return None
