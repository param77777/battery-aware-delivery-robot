"""Import smoke test: every package module must import cleanly.

Keeps typos and circular imports visible even for modules that no test exercises
directly yet. New modules are appended as the phases land.
"""

from __future__ import annotations

import importlib

import pytest

MODULES = [
    "rlbot",
    "rlbot.config",
    "rlbot.paths",
    "rlbot.seeding",
    "rlbot.env",
    "rlbot.env.grid",
    "rlbot.physics",
    "rlbot.physics.energy",
    "rlbot.bandits",
    "rlbot.bandits.testbed",
    "rlbot.bandits.agents",
    "rlbot.bandits.runner",
    "rlbot.stats",
    "rlbot.stats.bootstrap",
    "rlbot.agents",
    "rlbot.baselines",
    "rlbot.metrics",
]


@pytest.mark.parametrize("module", MODULES)
def test_module_imports(module: str) -> None:
    assert importlib.import_module(module) is not None


def test_experiment_scripts_are_importable() -> None:
    """E1 must be runnable both as a script and as a module of the tests."""
    assert importlib.import_module("experiments.e1_bandits") is not None
