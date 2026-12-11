#!/usr/bin/env python
"""Show that the four Stage-C ST-Dyna root-cause tests fail on legacy.py.

    python experiments/c_legacy_regress.py
    python -m pytest experiments/c_legacy_regress.py --timeout=120

Writes ``results/tables/c_g3_legacy_failures.txt``. Exit 0 only if all four
assertions fail on ``rlbot.agents.legacy.STDyna``. The pytest entry points are
the same four assertions, so a normal ``tests/`` run does not collect them.
"""

from __future__ import annotations

import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.agents.legacy import STDyna as LegacySTDyna  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.env.grid import build_state_grid  # noqa: E402
from rlbot.env.robot_env import encode  # noqa: E402
from rlbot.paths import TABLES_DIR, ensure_dirs  # noqa: E402

OUT = TABLES_DIR / "c_g3_legacy_failures.txt"


def _legacy(**kwargs):
    cfg = kwargs.pop("cfg", load_config())
    return LegacySTDyna(
        n_states=kwargs.get("n_states", 4),
        n_actions=kwargs.get("n_actions", 2),
        gamma=0.9,
        alpha=1.0,
        epsilon=0.0,
        rng=np.random.default_rng(0),
        n_planning=0,
        kappa=0.1,
        cfg=cfg,
        **{k: v for k, v in kwargs.items() if k not in {"n_states", "n_actions"}},
    )


def cause_1_no_true_matrix():
    """New code rejects a true P; legacy accepts and uses it."""
    cfg = load_config()
    grid = build_state_grid(cfg)
    dim = int(cfg.env.n_states) + 2
    baseline = np.zeros((dim, int(cfg.env.n_actions), dim))
    agent = LegacySTDyna(
        n_states=dim,
        n_actions=int(cfg.env.n_actions),
        rng=np.random.default_rng(0),
        cfg=cfg,
        n_planning=0,
        transition_baseline=baseline,
        state_cells=grid.state_cells,
    )
    assert agent.transition_baseline is None, "legacy must not be given the true P"


def cause_2_global_emas():
    agent = _legacy()
    assert not hasattr(agent, "fast_surprise"), "legacy uses per-pair EMAs"
    assert hasattr(agent, "f") and hasattr(agent, "b")


def cause_3_global_consecutive_counter():
    cfg = load_config().override(
        {
            "st_dyna": {
                "n_sa_min": 1,
                "ema_fast": 0.9,
                "ema_slow": 0.01,
                "theta": 0.5,
                "alert_on_consecutive": 10,
                "warmup_episodes": 0,
            }
        }
    )
    grid = build_state_grid(cfg)
    dim = int(cfg.env.n_states) + 2
    n_actions = int(cfg.env.n_actions)
    baseline = np.zeros((dim, n_actions, dim))
    expected = encode(grid.cell_id(2, 2), 5, 0)
    unexpected = encode(grid.cell_id(3, 2), 5, 0)
    for action in range(n_actions):
        baseline[expected, action, expected] = 0.9
        baseline[expected, action, unexpected] = 0.1
        for offset in range(10):
            state = expected + offset
            if state < int(cfg.env.n_states):
                baseline[state, action, expected] = 0.9
                baseline[state, action, unexpected] = 0.1
    agent = LegacySTDyna(
        n_states=dim,
        n_actions=n_actions,
        rng=np.random.default_rng(0),
        cfg=cfg,
        n_planning=0,
        surprise_threshold=0.5,
        transition_baseline=baseline,
        state_cells=grid.state_cells,
    )
    agent.begin_episode(0)
    for offset in range(10):
        agent.update_surprise(expected + offset, 0, -1.0, unexpected, False)
    assert not agent.alert, "10 first visits of different pairs must not trip a global counter"


def cause_4_scale_not_delete():
    agent = _legacy()
    agent.record_transition(0, 0, 1, 1.0, False)
    agent.local_region = {0}
    before = dict(agent.model)
    agent._forget_local_model()
    assert (0, 0) in agent.model, "legacy must scale N, never delete"
    assert (0, 0) in before


CAUSES = [
    ("(1) no true-matrix baseline", cause_1_no_true_matrix),
    ("(2) global EMAs as specified", cause_2_global_emas),
    ("(3) a global consecutive counter", cause_3_global_consecutive_counter),
    ("(4) forgetting scales N once and never deletes", cause_4_scale_not_delete),
]


def test_legacy_cause_1_no_true_matrix_baseline():
    cause_1_no_true_matrix()


def test_legacy_cause_2_global_emas():
    cause_2_global_emas()


def test_legacy_cause_3_one_global_consecutive_counter():
    cause_3_global_consecutive_counter()


def test_legacy_cause_4_forgetting_scales_once_and_never_deletes():
    cause_4_scale_not_delete()


def main() -> int:
    ensure_dirs()
    blocks = [
        "Stage C C-G3: four ST-Dyna root-cause tests run against rlbot.agents.legacy.STDyna\n",
        "Each test asserts the NEW Stage-C behaviour, so a FAIL here is the required evidence.\n",
    ]
    n_fail = 0
    n_pass = 0
    for name, fn in CAUSES:
        try:
            fn()
        except Exception:
            n_fail += 1
            blocks.append(f"\n===== {name}: FAILED (expected) =====\n")
            blocks.append(traceback.format_exc())
        else:
            n_pass += 1
            blocks.append(f"\n===== {name}: PASSED (unexpected) =====\n")
    blocks.append(f"\nsummary: {n_fail} failed, {n_pass} passed (want 4 failed, 0 passed)\n")
    text = "".join(blocks)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(text, end="")
    return 0 if n_fail == 4 and n_pass == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
