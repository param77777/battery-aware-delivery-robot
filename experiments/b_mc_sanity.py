#!/usr/bin/env python
"""Stage B-VERIFY Monte Carlo sanity check (diagnostic only; no tuning).

    python experiments/b_mc_sanity.py --workers 3
    python run.py b-mc-sanity --workers 3

First-visit epsilon-soft MC is run with the Stage-B feasibility settings:
constant alpha 0.1 (NOT sample-average), fixed epsilon 0.1 and Q0 = 0. Greedy
ties use ``np.argmax``, hence the LOWEST action index; exploratory actions are
uniform over all five actions.

For seeds 100-102 and 10,000 episodes the main S0 task reports, per 1,000
episode window:

* online delivery rate,
* fraction of the 580 x 5 non-terminal state-action table still exactly at Q0,
* exact rho of the greedy policy.

The easy diagnostic uses the unchanged S0 environment but overrides each start
with ``options={"state": s}``: carrying=1, battery >= 6, and a cell 1-3 BFS
steps from D (D itself is excluded because delivery occurs on ENTERING D). It
reports the same online delivery and untouched-Q fractions. This is a sanity
test, not a tuned experiment and never enters the protocol decision.

Outputs:
  results/tables/b_mc_sanity.csv
  results/tables/b_mc_sanity.txt
Raw cache:
  results/raw/mc_sanity/*.npz
"""

from __future__ import annotations

import argparse
import csv
import io
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.agents.evaluation import _run_episode, make_agent  # noqa: E402
from rlbot.agents.sweep import (  # noqa: E402
    MORE_WORK_EXIT_CODE,
    add_sweep_args,
    resolve_workers,
    run_jobs,
)
from rlbot.config import load_config  # noqa: E402
from rlbot.dp.value_iteration import J_gamma  # noqa: E402
from rlbot.env.robot_env import RobotEnv, encode  # noqa: E402
from rlbot.metrics.reference import J_star, scenario_model  # noqa: E402
from rlbot.paths import RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402
from rlbot.physics.dynamics import nominal_params  # noqa: E402
from rlbot.seeding import make_rngs  # noqa: E402

SEEDS = (100, 101, 102)
EPISODES = 10_000
WINDOW = 1_000
OVERRIDES = {
    "alpha": 0.1,
    "initial_q": 0.0,
    "epsilon": 0.1,
    "epsilon_schedule": "fixed",
}


def _raw_path(task: str, seed: int) -> Path:
    return RAW_DIR / "mc_sanity" / f"mc__{task}__seed{seed}__ep{EPISODES}.npz"


def _job_done(args: tuple[str, int]) -> bool:
    task, seed = args
    return _raw_path(task, seed).exists()


def _easy_states(env: RobotEnv) -> np.ndarray:
    distances = env.grid.distances(env.grid.dropoff)
    states: list[int] = []
    for cell, distance in enumerate(distances.tolist()):
        if 1 <= int(distance) <= 3:
            for battery in range(6, int(env.cfg.battery.full_level) + 1):
                states.append(encode(cell, battery, 1, n_levels=env.n_levels))
    if not states:
        raise RuntimeError("easy MC diagnostic found no valid start states")
    return np.asarray(states, dtype=np.int64)


def _job(args: tuple[str, int]) -> str:
    """Top-level spawn-safe worker for one task/seed."""
    task, seed = args
    path = _raw_path(task, seed)
    if path.exists():
        return f"{path.name} (cached)"
    cfg = load_config()
    rngs = make_rngs(base_seed=int(cfg.project.base_seed), run_id=seed, cfg=cfg)
    env = RobotEnv(cfg=cfg, rng=rngs.env)
    env.set_params(nominal_params(cfg))
    agent = make_agent("mc", cfg, rngs.agent, OVERRIDES)
    starts = _easy_states(env) if task == "easy" else None
    start_rng = rngs.named("model")
    model = scenario_model("S0", cfg)
    optimum = J_star("S0", float(cfg.rl.gamma), cfg)

    delivered = np.zeros(EPISODES, dtype=np.int8)
    checkpoint = np.arange(WINDOW, EPISODES + 1, WINDOW, dtype=np.int64)
    delivery_rate = np.zeros(checkpoint.size, dtype=np.float64)
    initial_fraction = np.zeros(checkpoint.size, dtype=np.float64)
    rho = np.full(checkpoint.size, np.nan, dtype=np.float64)
    started = time.perf_counter()
    for episode in range(EPISODES):
        state_override = (
            None
            if starts is None
            else int(starts[int(start_rng.integers(starts.size))])
        )
        _total, _length, ok, _dead, _planning = _run_episode(
            agent,
            env,
            episode_index=episode,
            state_override=state_override,
        )
        delivered[episode] = int(ok)
        if (episode + 1) % WINDOW == 0:
            index = (episode + 1) // WINDOW - 1
            lo = episode + 1 - WINDOW
            delivery_rate[index] = float(np.mean(delivered[lo : episode + 1]))
            initial_fraction[index] = float(
                np.mean(agent.Q[: int(cfg.env.n_states)] == float(cfg.rl.initial_q))
            )
            if task == "main":
                rho[index] = (
                    J_gamma(model, agent.greedy_policy(), gamma=float(cfg.rl.gamma))
                    / optimum
                )
    wall = time.perf_counter() - started
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        checkpoint=checkpoint,
        delivery_rate=delivery_rate,
        initial_fraction=initial_fraction,
        rho=rho,
        wall_seconds=wall,
        n_easy_states=0 if starts is None else int(starts.size),
    )
    return f"{path.name} {wall:.1f}s"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_sweep_args(parser)
    args = parser.parse_args(argv)
    ensure_dirs()
    workers = resolve_workers(args.workers)
    jobs = [(task, seed) for task in ("main", "easy") for seed in SEEDS]
    _results, remains = run_jobs(
        _job,
        jobs,
        workers=workers,
        chunk=args.chunk,
        is_done=_job_done,
        label="MC sanity run",
    )
    if remains or args.runs_only:
        return MORE_WORK_EXIT_CODE if remains else 0

    rows: list[dict[str, object]] = []
    lines = [
        "MC SANITY: first-visit, epsilon-soft, constant alpha=0.1 "
        "(not sample-average), fixed epsilon=0.1, Q0=0.",
        "Tie-breaking: np.argmax, lowest action index; random exploration: "
        "uniform over 5 actions.",
        "task seed checkpoint delivery_rate fraction_sa_still_initial exact_rho",
    ]
    for task in ("main", "easy"):
        for seed in SEEDS:
            data = np.load(_raw_path(task, seed))
            for checkpoint, delivery, untouched, rho in zip(
                data["checkpoint"],
                data["delivery_rate"],
                data["initial_fraction"],
                data["rho"],
            ):
                row = {
                    "task": task,
                    "seed": seed,
                    "checkpoint": int(checkpoint),
                    "delivery_rate_window": f"{float(delivery):.4f}",
                    "fraction_sa_still_initial": f"{float(untouched):.6f}",
                    "exact_rho": "" if np.isnan(rho) else f"{float(rho):.6f}",
                    "alpha_rule": "constant_0.1",
                    "epsilon": "fixed_0.1",
                    "q0": "0",
                    "tie_breaking": "lowest_index_np_argmax",
                }
                rows.append(row)
                lines.append(
                    f"{task:4s} {seed:4d} {int(checkpoint):10d} "
                    f"{float(delivery):13.4f} {float(untouched):25.6f} "
                    f"{'n/a' if np.isnan(rho) else f'{float(rho):.6f}'}"
                )
    output = io.StringIO()
    writer = csv.DictWriter(
        output, fieldnames=list(rows[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    (TABLES_DIR / "b_mc_sanity.csv").write_text(
        output.getvalue(), encoding="utf-8", newline=""
    )
    text = "\n".join(lines) + "\n"
    (TABLES_DIR / "b_mc_sanity.txt").write_text(
        text, encoding="utf-8", newline="\n"
    )
    print(text)
    print("table -> results/tables/b_mc_sanity.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
