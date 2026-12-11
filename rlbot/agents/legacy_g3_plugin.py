"""Pytest plugin that runs the Stage-B tests against the OLD (pre-Stage-B) code.

This is the G3 evidence harness, not production code. Loading it with

    python -m pytest tests/test_agents_stageb.py -p rlbot.agents.legacy_g3_plugin

rebinds the agent classes, the factory and the episode runner to the frozen
copies in :mod:`rlbot.agents.legacy` *before* the test module is imported, so
``from rlbot.agents.tabular import QLearning`` and
``from rlbot.agents.evaluation import _agent_factory, _run_episode`` inside the
tests pick up the old implementations. Every failure it produces is therefore a
failure of the old code against the tests written for ISSUES.md #16.

``experiments/b_g3_old_code.py`` runs this and stores the output in
``results/tables/b_g3_old_code_failures.txt``.
"""

from __future__ import annotations

import rlbot.agents.evaluation as _evaluation
import rlbot.agents.tabular as _tabular
from rlbot.agents import legacy as _legacy

_AGENT_CLASSES = (
    "BaseTabularAgent",
    "FirstVisitMonteCarlo",
    "Sarsa",
    "QLearning",
    "NStepSarsa",
    "DynaQ",
    "DynaQPlus",
)

# Classes: the old ones, under the production names.
for _name in _AGENT_CLASSES:
    setattr(_tabular, _name, getattr(_legacy, _name))
_tabular.STDyna = _legacy.STDyna

# Names that only exist after the Stage-B rewrite must NOT be available, or the
# old code would look better than it was.
for _name in ("EpsilonSchedule", "TERMINAL"):
    if hasattr(_tabular, _name):
        delattr(_tabular, _name)

# Factory and episode runner: the old ones.
_evaluation._agent_factory = _legacy.legacy_agent_factory
_evaluation._run_episode = _legacy.legacy_run_episode
for _name in _AGENT_CLASSES:
    setattr(_evaluation, _name, getattr(_legacy, _name))


def pytest_report_header(config) -> str:
    return ("LEGACY G3 HARNESS ACTIVE: rlbot.agents.tabular / evaluation are replaced by "
            "rlbot.agents.legacy (pre-Stage-B code, ISSUES.md #16). Failures below are the "
            "OLD code failing the Stage-B regression tests.")
