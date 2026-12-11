"""World parameters and the shared constant layer.

Independence rule (Phase 2, B1): the environment and the exact model must not
share transition code. The only things allowed to be shared are *constants*: the
map, the slip probabilities, the per-move energies, the charge rule and the
reward numbers. That is exactly what :class:`Dynamics` provides -- probability
lists and energies, never a transition.

    p_slip(mu) = clip(p_slip_base + p_slip_gain*(mu_ref - mu), 0, p_slip_max)
    E_move     = (m_robot + c*m_pkg)*g*C_rr*d/eta + P_elec*d/v, times energy_factor
    E_idle     = P_elec*d/v
    drop probability = cost / delta        (stochastic rounding, Bernoulli)
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable

from rlbot.config import Config, get_scenario, load_config
from rlbot.env.grid import Cell, GridMap, build_state_grid
from rlbot.physics.energy import EnergyModel, build_energy_model

__all__ = [
    "EnvParams",
    "Dynamics",
    "nominal_params",
    "scenario_params",
    "build_dynamics",
    "PERPENDICULARS",
]

# Perpendicular directions for the four move actions: up/down -> left/right,
# left/right -> up/down. Indexed by action id (0=up, 1=down, 2=left, 3=right).
PERPENDICULARS: tuple[tuple[int, int], ...] = ((2, 3), (2, 3), (0, 1), (0, 1))


@dataclass(frozen=True)
class EnvParams:
    """Absolute world parameters: nominal physics plus one scenario's edits.

    A scenario is applied ABSOLUTELY (nominal + edits), never cumulatively, so
    ``set_params(nominal_params(cfg))`` always restores the default world.
    """

    name: str = "S0"
    mu: float | None = None
    energy_factor: float = 1.0
    add_walls: tuple[Cell, ...] = ()
    remove_walls: tuple[Cell, ...] = ()
    charger_cell: Cell | None = None
    tuning_only: bool = False
    randomized: bool = False  # True when produced by domain randomisation
    mission_stations: tuple[Cell, Cell, Cell] | None = None  # pickup, drop-off, charger

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "mu": self.mu,
            "energy_factor": self.energy_factor,
            "add_walls": [list(w) for w in self.add_walls],
            "remove_walls": [list(w) for w in self.remove_walls],
            "charger_cell": list(self.charger_cell) if self.charger_cell else None,
            "tuning_only": self.tuning_only,
            "randomized": self.randomized,
            **({"mission_stations": self.mission_stations} if self.mission_stations else {}),
        }


def nominal_params(cfg: Config | None = None) -> EnvParams:
    """The S0 world: nominal mu, energy factor 1, the map as written."""
    cfg = cfg or load_config()
    return EnvParams(name="S0", mu=float(cfg.physics.mu_nominal), energy_factor=1.0)


def scenario_params(name: str, cfg: Config | None = None) -> EnvParams:
    """Absolute parameters of one scenario (``"S0"`` restores nominal)."""
    cfg = cfg or load_config()
    scenario = get_scenario(cfg, name)
    return EnvParams(
        name=scenario.name,
        mu=scenario.mu if scenario.mu is not None else float(cfg.physics.mu_nominal),
        energy_factor=scenario.energy_factor,
        add_walls=scenario.add_walls,
        remove_walls=scenario.remove_walls,
        charger_cell=scenario.charger_cell,
        tuning_only=scenario.tuning_only,
    )


@dataclass(frozen=True)
class Dynamics:
    """Constants for one world: probabilities, energies and rewards."""

    mu: float
    energy_factor: float
    p_slip: float
    p_slip_half: float
    move_empty_j: float
    move_loaded_j: float
    idle_j: float
    delta_j: float
    p_drop_empty: float
    p_drop_loaded: float
    p_drop_idle: float
    full_level: int
    taper_threshold: int
    charge_levels: int
    taper_levels: int
    taper_prob: float
    reward_step: float
    reward_delivery: float
    reward_blocked: float
    reward_death: float
    energy: EnergyModel

    # -- constants used by both implementations ---------------------------
    def move_outcomes(self, action: int) -> tuple[tuple[int, float], ...]:
        """(direction, probability) triples for a move action.

        Probabilities are (intent, perpendicular 1, perpendicular 2) =
        (1 - p_slip, p_slip/2, p_slip/2). Charge (action 4) has no movement and
        returns an empty tuple.
        """
        if action >= 4:
            return ()
        first, second = PERPENDICULARS[action]
        return ((action, 1.0 - self.p_slip), (first, self.p_slip_half), (second, self.p_slip_half))

    def charge_outcomes(self, level: int) -> tuple[tuple[int, float], ...]:
        """(new level, probability) pairs for a Charge step ON the charger.

        Below the taper threshold the gain is deterministic and capped at 9; at
        or above it, one more level arrives with probability ``taper_prob``.
        Identical outcomes are merged so the model's successor count stays small.
        """
        if level < self.taper_threshold:
            return ((min(level + self.charge_levels, self.full_level), 1.0),)
        gained = min(level + self.taper_levels, self.full_level)
        if gained == level:
            return ((level, 1.0),)
        return ((gained, self.taper_prob), (level, 1.0 - self.taper_prob))

    def drop_prob(self, cost_j: float) -> float:
        """P(one level spent) for an energy cost, via stochastic rounding."""
        return cost_j / self.delta_j

    def move_cost(self, carrying: int | bool) -> float:
        """Energy of a move attempt, using the carrying flag BEFORE the step."""
        return self.move_loaded_j if int(carrying) else self.move_empty_j

    def assert_energy_ok(self) -> None:
        """Raise if any cost would exceed one battery level (breaks Bernoulli).

        ``move_*_j`` already include ``energy_factor`` (see :func:`build_dynamics`),
        so no factor is applied here -- applying it twice would wrongly reject S3.
        """
        worst = max(self.move_loaded_j, self.move_empty_j, self.idle_j)
        if worst >= self.delta_j:
            raise AssertionError(
                f"energy invariant violated: worst cost {worst:.2f} J >= delta {self.delta_j:.2f} J "
                f"(mu={self.mu}, energy_factor={self.energy_factor})"
            )


def build_dynamics(cfg: Config | None, params: EnvParams) -> Dynamics:
    """Compose the constant layer for ``params`` (asserts E_move < delta)."""
    cfg = cfg or load_config()
    energy = build_energy_model(cfg)
    mu = float(cfg.physics.mu_nominal if params.mu is None else params.mu)
    p_slip = energy.slip_prob(mu)
    battery = cfg.battery
    reward = cfg.reward
    factor = float(params.energy_factor)

    move_empty = energy.move_empty_j * factor
    move_loaded = energy.move_loaded_j * factor
    idle = energy.idle_j
    delta = energy.delta_j

    dynamics = Dynamics(
        mu=mu,
        energy_factor=factor,
        p_slip=p_slip,
        p_slip_half=0.5 * p_slip,
        move_empty_j=move_empty,
        move_loaded_j=move_loaded,
        idle_j=idle,
        delta_j=delta,
        p_drop_empty=move_empty / delta,
        p_drop_loaded=move_loaded / delta,
        p_drop_idle=idle / delta,
        full_level=int(battery.full_level),
        taper_threshold=int(battery.taper_threshold),
        charge_levels=int(battery.charge_levels_per_step),
        taper_levels=int(battery.taper_levels),
        taper_prob=float(battery.taper_prob),
        reward_step=float(reward.step),
        reward_delivery=float(reward.delivery),
        reward_blocked=float(reward.blocked),
        reward_death=float(reward.death),
        energy=energy,
    )
    dynamics.assert_energy_ok()
    return dynamics


def params_grid(gmap: GridMap, params: EnvParams) -> GridMap:
    """Scenario map for ``params`` (convenience for env, model and rendering)."""
    if params.mission_stations is not None:
        cells = params.mission_stations
        if len(set(cells)) != 3 or any(not gmap.is_modelled(*cell) or gmap.is_wall(*cell) for cell in cells):
            raise ValueError("mission stations must occupy three distinct free cells")
        rows = [list(row.translate(str.maketrans("PDC", "..."))) for row in gmap.cells]
        for symbol, (x, y) in zip("PDC", cells):
            rows[y][x] = symbol
        gmap = replace(
            gmap, cells=tuple("".join(row) for row in rows),
            pickup=cells[0], dropoff=cells[1], charger=cells[2],
            start_cells=tuple(cell for cell in gmap.state_cells
                              if not gmap.is_wall(*cell) and cell not in cells[:2]),
        )
    return gmap.with_changes(
        add_walls=params.add_walls,
        remove_walls=params.remove_walls,
        charger_cell=params.charger_cell,
    )


def with_wall_changes(params: EnvParams, *, add_walls: Iterable[Cell] = (), remove_walls: Iterable[Cell] = ()) -> EnvParams:
    """Copy of ``params`` with extra wall edits (used by gates and tests)."""
    return replace(
        params,
        add_walls=tuple(params.add_walls) + tuple(add_walls),
        remove_walls=tuple(params.remove_walls) + tuple(remove_walls),
    )
