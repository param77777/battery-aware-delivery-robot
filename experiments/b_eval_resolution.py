#!/usr/bin/env python
"""Stage B-VERIFY: diagnose and test the 5- vs 25-episode evaluation grid.

    python experiments/b_eval_resolution.py
    python experiments/b_eval_resolution.py --workers 3
    python run.py b-evalres

The authoritative check uses the ORIGINAL three stored curves: Dyna-Q,
scenario S1, tuning seeds 100-102, 10,000 episodes, exact rho every 5 episodes.
The 25-grid is an exact subset of each 5-grid; no interpolation is used.

Before applying the replacement metric, this command prints and preserves the
raw diagnosis requested in Stage B-VERIFY: number and episodes of rho=0.90
up-crossings, the old three-consecutive recovery, and the old all-points-for-50
episodes recovery under both grids. It also identifies the source of the
previously reported 3065-episode discrepancy.

Replacement recovery metric:

    rho_smooth(t) = mean(exact rho at evaluations in (t - 100, t])

After the first post-change drop below theta, recovery is the first later
evaluation with rho_smooth >= theta. A run whose smoothed curve never drops is
``not_applicable``; one that drops but does not return is ``censored``.
Theta 0.90 is primary; 0.80 and 0.85 are sensitivity analyses.

Resolution decision (preregistered before this rerun):

* every recovery difference must be <= 50 episodes (matching
  not-applicable/censored outcomes have difference 0; a status mismatch is
  infinite), and
* grid-normalised post-change regret must differ by < 1% for BOTH the first
  1,000 post-change episodes and the whole post-change phase, for every curve.

If both conditions hold, config ``metrics.eval_every_episodes`` must be 25.
Otherwise it must remain 5 and the table is the required sensitivity report.

Outputs:
  results/tables/b_recovery_diagnosis.txt
  results/tables/b_eval_resolution.csv
Raw curves:
  results/raw/eval_resolution/dyna__S1__seed{100,101,102}__ep10000__every5.npz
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

from rlbot.agents.runner import run_learning  # noqa: E402
from rlbot.agents.sweep import (  # noqa: E402
    MORE_WORK_EXIT_CODE,
    add_sweep_args,
    resolve_workers,
    run_jobs,
)
from rlbot.config import load_config  # noqa: E402
from rlbot.metrics.curves import (  # noqa: E402
    consecutive_crossing,
    recovery_episodes as legacy_recovery_episodes,
    regret,
    smooth_recovery,
    subsample,
)
from rlbot.paths import RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402

ALGO = "dyna"
SCENARIO = "S1"
SEEDS = (100, 101, 102)
OVERRIDES = {
    "alpha": 0.1,
    "initial_q": 0.0,
    "epsilon": 0.1,
    "epsilon_schedule": "fixed",
    "n_planning": 20,
}
FINE = 5
COARSE = 25
MAX_RECOVERY_DIFF = 50.0
MAX_REGRET_REL_DIFF = 0.01


def _raw_path(scenario: str, seed: int, episodes: int) -> Path:
    return (
        RAW_DIR
        / "eval_resolution"
        / f"{ALGO}__{scenario}__seed{seed}__ep{episodes}__every{FINE}.npz"
    )


def _job_done(args: tuple[str, int, int]) -> bool:
    scenario, seed, episodes = args
    return _raw_path(scenario, seed, episodes).exists()


def _job(args: tuple[str, int, int]) -> str:
    """Top-level spawn-safe worker for one fine-grid curve."""
    scenario, seed, episodes = args
    path = _raw_path(scenario, seed, episodes)
    if path.exists():
        return f"{path.name} (cached)"
    started = time.perf_counter()
    result = run_learning(
        ALGO, OVERRIDES, scenario, seed, episodes, FINE
    )
    wall = time.perf_counter() - started
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        eval_episode=result["eval_episode"],
        eval_rho=result["eval_rho"],
        train_seconds=result["train_seconds"],
        eval_seconds=result["eval_seconds"],
        wall=wall,
    )
    return (
        f"{path.name} {wall:7.1f}s "
        f"(train {result['train_seconds']:.1f}s, eval {result['eval_seconds']:.1f}s)"
    )


def _load(scenario: str, seed: int, episodes: int) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(_raw_path(scenario, seed, episodes))
    return data["eval_episode"], data["eval_rho"]


def _upward_crossings(
    episode: np.ndarray, rho: np.ndarray, *, change: int, threshold: float
) -> list[int]:
    mask = episode > change
    ep = episode[mask]
    above = rho[mask] >= threshold
    previous = np.r_[False, above[:-1]]
    return ep[above & ~previous].astype(int).tolist()


def _legacy_value(value: float) -> str:
    return "censored" if np.isnan(value) else str(int(value))


def _diagnosis(
    *, episodes: int, change: int, threshold: float, legacy_sustain: int
) -> list[str]:
    lines = [
        "PRE-FIX DIAGNOSIS: stored Dyna-Q curves; "
        f"change={change}; rho threshold={threshold:.2f}",
        "Intended original three curves: scenario S1, tuning seeds 100-102.",
        "Recovery columns are episodes AFTER the change.",
        (
            "scenario seed crossings>=.90 crossing_episodes "
            "consecutive3@5 consecutive3@25 sustained50@5 sustained50@25"
        ),
    ]
    for seed in SEEDS:
        ep5, rho5 = _load(SCENARIO, seed, episodes)
        ep25, rho25 = subsample(ep5, rho5, COARSE)
        crossings = _upward_crossings(
            ep5, rho5, change=change, threshold=threshold
        )
        consecutive5 = consecutive_crossing(
            ep5, rho5, threshold, 3, after=change
        )
        consecutive25 = consecutive_crossing(
            ep25, rho25, threshold, 3, after=change
        )
        sustained5 = legacy_recovery_episodes(
            ep5,
            rho5,
            change_episode=change,
            threshold=threshold,
            sustain_episodes=legacy_sustain,
        )
        sustained25 = legacy_recovery_episodes(
            ep25,
            rho25,
            change_episode=change,
            threshold=threshold,
            sustain_episodes=legacy_sustain,
        )
        lines.append(
            f"{SCENARIO:8s} {seed:4d} {len(crossings):14d} "
            f"{str(crossings):24s} "
            f"{_legacy_value(consecutive5 - change if not np.isnan(consecutive5) else consecutive5):>14s} "
            f"{_legacy_value(consecutive25 - change if not np.isnan(consecutive25) else consecutive25):>15s} "
            f"{_legacy_value(sustained5):>13s} "
            f"{_legacy_value(sustained25):>14s}"
        )

    lines.extend(["", "ORIGIN OF THE PREVIOUSLY REPORTED 3065-EPISODE GAP:"])
    s5_path = _raw_path("S5", 100, episodes)
    if s5_path.exists():
        ep5, rho5 = _load("S5", 100, episodes)
        ep25, rho25 = subsample(ep5, rho5, COARSE)
        consecutive5 = consecutive_crossing(
            ep5, rho5, threshold, 3, after=change
        )
        consecutive25 = consecutive_crossing(
            ep25, rho25, threshold, 3, after=change
        )
        sustained5 = legacy_recovery_episodes(
            ep5,
            rho5,
            change_episode=change,
            threshold=threshold,
            sustain_episodes=legacy_sustain,
        )
        sustained25 = legacy_recovery_episodes(
            ep25,
            rho25,
            change_episode=change,
            threshold=threshold,
            sustain_episodes=legacy_sustain,
        )
        lines.append(
            "S5 seed 100: consecutive3 recovery "
            f"@5={_legacy_value(consecutive5-change)}, "
            f"@25={_legacy_value(consecutive25-change)}; "
            f"absolute gap={int(abs(consecutive5-consecutive25))}"
        )
        lines.append(
            "S5 seed 100: sustained50 recovery "
            f"@5={_legacy_value(sustained5)}, "
            f"@25={_legacy_value(sustained25)}; "
            f"absolute gap={int(abs(sustained5-sustained25))}"
        )
        lines.append(
            "EVIDENCE: 3065 is the sustained50 gap; the three-consecutive gap "
            f"is {int(abs(consecutive5-consecutive25))}. Therefore the 3065 "
            "did NOT come from 15-vs-75 episode three-consecutive semantics."
        )
    else:
        lines.append(
            f"missing {s5_path}; cannot reproduce the historical 3065 claim"
        )
    return lines


def _recovery_diff(left, right) -> float:
    if left.status == right.status and left.status != "recovered":
        return 0.0
    if left.status != right.status:
        return float("inf")
    return abs(float(left.episode) - float(right.episode))


def _relative_difference(left: float, right: float) -> float:
    if left == 0.0:
        return 0.0 if right == 0.0 else float("inf")
    return abs(right - left) / abs(left)


def _value(value: float) -> str:
    if np.isnan(value):
        return ""
    if np.isinf(value):
        return "inf"
    return f"{value:.0f}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    add_sweep_args(parser)
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    episodes = int(cfg.scenarios.total_episodes)
    change = int(cfg.scenarios.change_episode)
    threshold = float(cfg.metrics.rho_threshold)
    thresholds = [float(v) for v in cfg.metrics.recovery_thresholds]
    smooth_window = int(cfg.metrics.recovery_smooth_window_episodes)
    early_window = int(cfg.metrics.regret_window_episodes)
    workers = resolve_workers(args.workers)

    jobs = [(SCENARIO, seed, episodes) for seed in SEEDS]
    _results, remains = run_jobs(
        _job,
        jobs,
        workers=workers,
        chunk=args.chunk,
        is_done=_job_done,
        label="curve",
    )
    if remains or args.runs_only:
        return MORE_WORK_EXIT_CODE if remains else 0

    diagnosis = _diagnosis(
        episodes=episodes,
        change=change,
        threshold=threshold,
        legacy_sustain=50,
    )
    diagnosis_text = "\n".join(diagnosis) + "\n"
    (TABLES_DIR / "b_recovery_diagnosis.txt").write_text(
        diagnosis_text, encoding="utf-8", newline="\n"
    )
    print("\n" + diagnosis_text)

    rows: list[dict[str, object]] = []
    recovery_diffs: list[float] = []
    regret_diffs: list[float] = []
    per_seed_regret: dict[int, tuple[float, float, float, float, float, float]] = {}
    for seed in SEEDS:
        ep5, rho5 = _load(SCENARIO, seed, episodes)
        ep25, rho25 = subsample(ep5, rho5, COARSE)
        regret_early5 = regret(
            ep5, rho5, start_episode=change, window_episodes=early_window
        )
        regret_early25 = regret(
            ep25, rho25, start_episode=change, window_episodes=early_window
        )
        regret_whole5 = regret(ep5, rho5, start_episode=change)
        regret_whole25 = regret(ep25, rho25, start_episode=change)
        regret_early_diff = _relative_difference(regret_early5, regret_early25)
        regret_whole_diff = _relative_difference(regret_whole5, regret_whole25)
        regret_diffs.extend((regret_early_diff, regret_whole_diff))
        per_seed_regret[seed] = (
            regret_early5,
            regret_early25,
            regret_early_diff,
            regret_whole5,
            regret_whole25,
            regret_whole_diff,
        )
        for theta in thresholds:
            recovery5 = smooth_recovery(
                ep5,
                rho5,
                change_episode=change,
                threshold=theta,
                window_episodes=smooth_window,
            )
            recovery25 = smooth_recovery(
                ep25,
                rho25,
                change_episode=change,
                threshold=theta,
                window_episodes=smooth_window,
            )
            difference = _recovery_diff(recovery5, recovery25)
            recovery_diffs.append(difference)
            rows.append(
                {
                    "algo": ALGO,
                    "scenario": SCENARIO,
                    "seed": seed,
                    "theta": f"{theta:.2f}",
                    "smooth_window_episodes": smooth_window,
                    "status_every5": recovery5.status,
                    "recovery_episode_every5": _value(recovery5.episode),
                    "recovery_delay_every5": _value(recovery5.delay),
                    "status_every25": recovery25.status,
                    "recovery_episode_every25": _value(recovery25.episode),
                    "recovery_delay_every25": _value(recovery25.delay),
                    "recovery_diff_episodes": _value(difference),
                    "regret_first1000_every5": f"{regret_early5:.6f}",
                    "regret_first1000_every25": f"{regret_early25:.6f}",
                    "regret_first1000_rel_diff": f"{regret_early_diff:.6f}",
                    "regret_whole_every5": f"{regret_whole5:.6f}",
                    "regret_whole_every25": f"{regret_whole25:.6f}",
                    "regret_whole_rel_diff": f"{regret_whole_diff:.6f}",
                }
            )

    recovery_ok = all(value <= MAX_RECOVERY_DIFF for value in recovery_diffs)
    regret_ok = all(value < MAX_REGRET_REL_DIFF for value in regret_diffs)
    resolution_pass = recovery_ok and regret_ok
    chosen_grid = COARSE if resolution_pass else FINE
    for row in rows:
        row["recovery_rule_pass"] = recovery_ok
        row["regret_rule_pass"] = regret_ok
        row["resolution_pass"] = resolution_pass
        row["chosen_eval_every"] = chosen_grid

    output = io.StringIO()
    writer = csv.DictWriter(
        output, fieldnames=list(rows[0]), lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    (TABLES_DIR / "b_eval_resolution.csv").write_text(
        output.getvalue(), encoding="utf-8", newline=""
    )

    print("== NEW TRAILING-100 SMOOTHED RECOVERY (absolute episode; delay) ==")
    print(
        "seed theta status@5 ep@5 delay@5 status@25 ep@25 delay@25 |diff|"
    )
    for row in rows:
        print(
            f"{int(row['seed']):4d} {row['theta']} "
            f"{str(row['status_every5']):14s} "
            f"{str(row['recovery_episode_every5'] or '-'):>5s} "
            f"{str(row['recovery_delay_every5'] or '-'):>7s} "
            f"{str(row['status_every25']):14s} "
            f"{str(row['recovery_episode_every25'] or '-'):>5s} "
            f"{str(row['recovery_delay_every25'] or '-'):>8s} "
            f"{str(row['recovery_diff_episodes']):>6s}"
        )
    print("\n== RECOVERY CENSORING / N/A RATE ==")
    print("theta grid recovered censored n/a censoring_rate")
    for theta in thresholds:
        selected = [row for row in rows if float(row["theta"]) == theta]
        for grid in (FINE, COARSE):
            statuses = [str(row[f"status_every{grid}"]) for row in selected]
            n_censored = statuses.count("censored")
            print(
                f"{theta:5.2f} {grid:4d} "
                f"{statuses.count('recovered'):9d} {n_censored:8d} "
                f"{statuses.count('not_applicable'):3d} "
                f"{n_censored / len(statuses):.3f}"
            )
    print("\n== GRID-NORMALISED POST-CHANGE REGRET ==")
    print(
        "seed first1000@5 first1000@25 rel_diff whole@5 whole@25 rel_diff"
    )
    for seed in SEEDS:
        values = per_seed_regret[seed]
        print(
            f"{seed:4d} {values[0]:11.3f} {values[1]:12.3f} "
            f"{values[2]:8.4f} {values[3]:8.3f} {values[4]:9.3f} "
            f"{values[5]:8.4f}"
        )
    print(
        f"\nrecovery rule: all differences <= {MAX_RECOVERY_DIFF:.0f}: "
        f"{recovery_ok}"
    )
    print(
        f"regret rule: all first-1000 and whole differences < "
        f"{MAX_REGRET_REL_DIFF:.0%}: {regret_ok}"
    )
    print(
        f"RESOLUTION CHECK: {'PASS' if resolution_pass else 'FAIL'}; "
        f"chosen eval_every={chosen_grid}"
    )
    print("table -> results/tables/b_eval_resolution.csv")

    configured = int(cfg.metrics.eval_every_episodes)
    if configured != chosen_grid:
        print(
            f"CONFIG MISMATCH: decision requires eval_every={chosen_grid}, "
            f"config has {configured}"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
