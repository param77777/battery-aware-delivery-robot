"""Shared pytest fixtures, including a scriptable RNG for rule-level tests.

Session-scoped where the object is immutable, so the config is parsed once.
"""

from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import pytest

from rlbot.config import Config, Scenario, get_scenario, load_config, scenario_names
from rlbot.env.grid import GridMap, build_state_grid, parse_map
from rlbot.seeding import Rngs, make_rngs


class ScriptedRNG:
    """Deterministic stand-in for ``np.random.Generator``.

    ``block_size = 1`` makes the environment draw exactly one value per call, so
    a test can script each uniform in step order: slip first, then the battery
    drop (see the draw list in ``rlbot/env/robot_env.py``). Values are consumed
    in order; running out raises, which catches unexpected extra draws.
    """

    block_size = 1

    def __init__(self, values: Iterable[float] = ()) -> None:
        self.values: list[float] = [float(v) for v in values]
        self.calls = 0

    def random(self, n: int = 1) -> np.ndarray:
        n = int(n)
        if n != 1:
            raise AssertionError(f"ScriptedRNG only serves size-1 blocks, asked for {n}")
        if not self.values:
            raise AssertionError("ScriptedRNG ran out of values: an unexpected draw happened")
        self.calls += 1
        return np.array([self.values.pop(0)], dtype=float)

    def integers(self, high: int, size: Sequence[int] | None = None) -> int:
        """reset() samples a start state with this; always pick the first one."""
        return 0


@pytest.fixture(scope="session")
def cfg() -> Config:
    """The default configuration (validated on load)."""
    return load_config()


@pytest.fixture(scope="session")
def base_grid(cfg: Config) -> GridMap:
    """The map exactly as written in the config (28 free cells, no union)."""
    return parse_map(list(cfg.env.map))


@pytest.fixture(scope="session")
def state_grid(cfg: Config) -> GridMap:
    """The project's fixed state space: 29 cells (S2 frees (3,0))."""
    return build_state_grid(cfg)


@pytest.fixture(scope="session")
def scenarios(cfg: Config) -> list[tuple[str, Scenario, GridMap]]:
    """Every scenario paired with its post-change map (shared state space)."""
    grid = build_state_grid(cfg)
    return [
        (name, get_scenario(cfg, name), grid.apply_scenario(get_scenario(cfg, name)))
        for name in scenario_names(cfg)
    ]


@pytest.fixture
def rngs(cfg: Config) -> Rngs:
    """Fresh env/agent generator pair for run 0."""
    return make_rngs(run_id=0, cfg=cfg)


@pytest.fixture
def scripted() -> type[ScriptedRNG]:
    """The scripted-RNG class itself (tests instantiate it with their values)."""
    return ScriptedRNG
