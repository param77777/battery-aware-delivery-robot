#!/usr/bin/env python3
"""SMOKE TEST ONLY: run every algorithm for a few short episodes on the real simulator.

Checks that the pipeline runs end to end. Its output (results/tables/smoke/) is
NOT evidence of learning: runs are far shorter than the protocol (ISSUES.md #18).
Learning evidence comes from experiments/b_feasibility.py and the Stage-E runner.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from rlbot.agents.evaluation import run_agent_suite
from rlbot.config import load_config
from rlbot.paths import TABLES_DIR, ensure_dirs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithms", nargs="*", default=["mc", "qlearn", "sarsa", "nstep", "dyna", "dynaplus"])
    parser.add_argument("--scenarios", nargs="*", default=["S0", "S1", "S2", "S3", "S4", "S5"])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--output", type=str, default=str(TABLES_DIR / "smoke" / "robot_learning_smoke.csv"))
    args = parser.parse_args()

    ensure_dirs()
    cfg = load_config()
    started = time.perf_counter()
    rows = run_agent_suite(
        args.algorithms,
        scenarios=args.scenarios,
        cfg=cfg,
        seeds=args.seeds,
        episodes=args.episodes,
        out_dir=args.output,
    )
    elapsed = time.perf_counter() - started
    print(f"robot learning suite: {len(rows)} rows in {elapsed:.2f}s")
    print(f"output -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
