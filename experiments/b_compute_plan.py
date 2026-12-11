#!/usr/bin/env python
"""Stage B, Task 5b: total-project compute plan, from measured per-run seconds.

    python experiments/b_compute_plan.py
    python experiments/b_compute_plan.py --workers 8
    python run.py b-compute

Per-episode training cost and per-evaluation cost are MEASURED, read from
``results/tables/b_feasibility_timing.csv`` (serial run, ``--workers 1``, so no
contention is baked into the numbers). Everything else in the table is the
PLANNED size of each sweep: how many runs, how many episodes, how often the
greedy policy is evaluated exactly.

    seconds per run = per_episode_train[algo] * episodes
                    + per_evaluation * episodes / eval_every

If ``results/tables/c_timing.csv`` exists, ST-Dyna's per-episode training cost
is taken from that Stage-C4 measurement. Otherwise it is costed as Dyna-Q+ and
flagged.

The 300-second column is the sandbox rule: commands may be killed after 300 s,
so every sweep runs as ``--chunk N`` pieces, where N is the number of runs that
fit in 300 s at the chosen worker count.

Output: results/tables/b_compute_plan.csv (plus the printed table).
"""

from __future__ import annotations

import argparse
import csv
import io
import math
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.agents.sweep import resolve_workers  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.paths import TABLES_DIR, ensure_dirs  # noqa: E402

TIMING_CSV = "b_feasibility_timing.csv"
CHUNK_SECONDS = 300
ORIGINAL_E4_SECONDS = {
    "qlearn": 15.38,
    "dyna": 32.46,
    "dynaplus": 34.74,
    "stdyna": 34.74,  # Stage-B assumption: equal to Dyna-Q+
}
ORIGINAL_E4_REPORTED_CORE_HOURS = 4.88
ORIGINAL_EVAL_COST_SECONDS = 0.00662

# PLANNED sweep sizes. Each entry: label, what it is, and runs per algorithm.
# The counts come from the config (seeds.tuning = 10, seeds.eval = 30,
# tuning.max_configs = 12, 5 reported change scenarios S1-S5) and from the
# experiment definitions in README.md / docs/EVIDENCE.md.
PLAN: list[dict] = [
    {
        "key": "tuning-base",
        "what": "hyper-parameter search for the 5 base learners, S0, tuning seeds 100-109",
        "detail": "12 configs x 10 tuning seeds per algorithm (tuning.max_configs)",
        "runs": {"mc": 120, "sarsa": 120, "qlearn": 120, "nstep": 120, "dyna": 120},
    },
    {
        "key": "tuning-adapt",
        "what": "adaptation hyper-parameters, S6 ONLY (never reported), tuning seeds 100-109",
        "detail": "Dyna-Q+ kappa 3 configs + ST-Dyna coordinate search 9 configs, x 10 seeds",
        "runs": {"dynaplus": 30, "stdyna": 90},
    },
    {
        "key": "E2-stationary",
        "what": "E2: all learners on the stationary task S0, evaluation seeds 0-29",
        "detail": "6 algorithms x 30 seeds",
        "runs": {"mc": 30, "sarsa": 30, "qlearn": 30, "nstep": 30, "dyna": 30, "dynaplus": 30},
    },
    {
        "key": "E3-exploration",
        "what": "E3: exploration study (eps 0.05/0.1/0.2, decaying eps, optimistic Q0)",
        "detail": "5 exploration settings x 2 algorithms x 30 seeds",
        "runs": {"qlearn": 150, "dyna": 150},
    },
    {
        "key": "E4-adaptation",
        "what": "E4: adaptation to the change, scenarios S1-S5, evaluation seeds 0-29",
        "detail": "4 algorithms x 5 scenarios x 30 seeds",
        "runs": {"qlearn": 150, "dyna": 150, "dynaplus": 150, "stdyna": 150},
    },
    {
        "key": "E5-control",
        "what": "E5: planning budget / model-based control, S0 and S1",
        "detail": "n_planning in {5, 20, 50} x 2 scenarios x 30 seeds x 2 algorithms",
        "runs": {"dyna": 180, "stdyna": 180},
    },
    {
        "key": "E6-ablation",
        "what": "E6: ST-Dyna ablations (no forgetting, global bonus, no eps boost, theta x3, +weak global bonus)",
        "detail": "7 variants x 2 scenarios (S1, S3) x 30 seeds",
        "runs": {"stdyna": 420},
    },
    {
        "key": "E7-robustness",
        "what": "E7: domain randomisation; train once, then evaluate exactly on the 5 mu x 3 energy grid",
        "detail": "3 algorithms x 30 seeds trained once; the 15 grid points are exact evaluations (0.13 s per run)",
        "runs": {"dyna": 30, "dynaplus": 30, "stdyna": 30},
    },
]


def measured_costs(path: Path) -> tuple[dict[str, float], float, str]:
    """(per-episode train seconds per algorithm, per-evaluation seconds, provenance)."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise SystemExit(f"{path} is empty; run: python run.py b-feasibility")
    per_ep: dict[str, list[float]] = {}
    eval_each: list[float] = []
    for row in rows:
        if row["schedule"] != "fixed":
            continue
        episodes = int(row["episodes_run"])
        per_ep.setdefault(row["algo"], []).append(float(row["train_seconds"]) / episodes)
        eval_each.append(float(row["eval_seconds"]) / (episodes / 100))   # the study evaluates every 100
    costs = {algo: float(np.mean(values)) for algo, values in per_ep.items()}
    note = (f"{path.name}: {len(rows)} runs, fixed-epsilon rows only, "
            f"{len(costs)} algorithms measured")
    return costs, float(np.mean(eval_each)), note


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=None, help="worker count the wall-clock column assumes")
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    cores = int(os.cpu_count() or 1)
    workers = resolve_workers(args.workers)
    episodes = int(cfg.scenarios.total_episodes)
    eval_every = int(cfg.metrics.eval_every_episodes)

    costs, eval_cost, note = measured_costs(TABLES_DIR / TIMING_CSV)
    assumed: set[str] = set()
    extra_timing = TABLES_DIR / "c_timing.csv"
    if extra_timing.exists():
        with extra_timing.open(newline="", encoding="utf-8") as handle:
            extra_rows = [row for row in csv.DictReader(handle) if row["algo"] == "stdyna"]
        if extra_rows:
            costs["stdyna"] = float(np.mean([
                float(row["train_seconds"]) / int(row["episodes_run"]) for row in extra_rows
            ]))
            note += f"; ST-Dyna train cost from {extra_timing.name}"
    if "stdyna" not in costs:
        costs["stdyna"] = costs["dynaplus"]
        assumed.add("stdyna")

    def seconds_per_run(algo: str) -> float:
        return costs[algo] * episodes + eval_cost * episodes / eval_every

    rows: list[dict] = []
    for entry in PLAN:
        total_runs = sum(entry["runs"].values())
        core_seconds = sum(n * seconds_per_run(a) for a, n in entry["runs"].items())
        slowest = max(entry["runs"], key=seconds_per_run)
        per_run_slowest = seconds_per_run(slowest)
        runs_per_chunk = max(1, int(CHUNK_SECONDS // per_run_slowest) * workers)
        rows.append({
            "sweep": entry["key"],
            "what": entry["what"],
            "composition": entry["detail"],
            "algorithms": " ".join(f"{a}x{n}" for a, n in entry["runs"].items()),
            "runs": total_runs,
            "episodes_per_run": episodes,
            "eval_every": eval_every,
            "s_per_run_min": f"{min(seconds_per_run(a) for a in entry['runs']):.1f}",
            "s_per_run_max": f"{per_run_slowest:.1f}",
            "core_hours": f"{core_seconds / 3600:.2f}",
            f"wall_hours_at_{workers}_workers": f"{core_seconds / 3600 / workers:.2f}",
            "chunk_runs_per_300s": runs_per_chunk,
            "n_chunks": math.ceil(total_runs / runs_per_chunk),
            "stdyna_cost_assumed": "stdyna" in entry["runs"] and "stdyna" in assumed,
        })

    total_core_hours = sum(float(r["core_hours"]) for r in rows)
    total_runs = sum(int(r["runs"]) for r in rows)
    rows.append({
        "sweep": "TOTAL", "what": "every sweep above", "composition": "", "algorithms": "",
        "runs": total_runs, "episodes_per_run": episodes, "eval_every": eval_every,
        "s_per_run_min": "", "s_per_run_max": "",
        "core_hours": f"{total_core_hours:.2f}",
        f"wall_hours_at_{workers}_workers": f"{total_core_hours / workers:.2f}",
        "chunk_runs_per_300s": "", "n_chunks": sum(int(r["n_chunks"]) for r in rows),
        "stdyna_cost_assumed": bool(assumed),
    })

    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    (TABLES_DIR / "b_compute_plan.csv").write_text(buf.getvalue(), encoding="utf-8", newline="")

    current_e4_seconds = {
        algorithm: seconds_per_run(algorithm)
        for algorithm in ("qlearn", "dyna", "dynaplus", "stdyna")
    }
    comparison_rows = [
        {
            "algorithm": algorithm,
            "stageb_original_s_per_run": f"{ORIGINAL_E4_SECONDS[algorithm]:.2f}",
            "stageb_verify_s_per_run": f"{current_e4_seconds[algorithm]:.2f}",
            "difference_s_per_run": (
                f"{current_e4_seconds[algorithm] - ORIGINAL_E4_SECONDS[algorithm]:.2f}"
            ),
        }
        for algorithm in current_e4_seconds
    ]
    comparison = io.StringIO()
    comparison_writer = csv.DictWriter(
        comparison, fieldnames=list(comparison_rows[0]), lineterminator="\n"
    )
    comparison_writer.writeheader()
    comparison_writer.writerows(comparison_rows)
    (TABLES_DIR / "b_e4_runtime_comparison.csv").write_text(
        comparison.getvalue(), encoding="utf-8", newline=""
    )

    print(f"measured input: {note}")
    print(f"per-episode training seconds (measured): "
          + ", ".join(f"{a} {c * 1000:.3f} ms" for a, c in sorted(costs.items()))
          + (f"   [ASSUMED equal to dynaplus: {sorted(assumed)}]" if assumed else ""))
    print(f"per exact evaluation (measured): {eval_cost * 1000:.2f} ms; "
          f"{episodes} episodes per run, eval_every {eval_every} -> "
          f"{episodes // eval_every} evaluations = {eval_cost * episodes / eval_every:.1f} s per run")
    new_core_hours = sum(current_e4_seconds.values()) * 5 * 30 / 3600
    print("\nE4 per-run seconds, before -> Stage B-VERIFY measurement:")
    for algorithm in current_e4_seconds:
        print(
            f"  {algorithm:10s} {ORIGINAL_E4_SECONDS[algorithm]:6.2f} -> "
            f"{current_e4_seconds[algorithm]:6.2f} s/run"
        )
    print(
        f"  E4 30-seed total: {ORIGINAL_E4_REPORTED_CORE_HOURS:.2f} "
        f"(reported Stage B) -> {new_core_hours:.2f} core-hours"
    )
    print(
        f"  cause: exact evaluation {ORIGINAL_EVAL_COST_SECONDS*1000:.2f} -> "
        f"{eval_cost*1000:.2f} ms plus remeasured per-episode training; "
        f"the verified grid decision remains eval_every={eval_every}"
    )
    print(
        f"machine: user's machine, cpu_count {cores}; wall-clock column assumes "
        f"--workers {workers} (default cpu_count-1)\n"
    )
    width = max(len(r["sweep"]) for r in rows)
    print(f"  {'sweep'.ljust(width)} {'runs':>5s} {'s/run':>13s} {'core-h':>7s} "
          f"{'wall-h@' + str(workers):>10s} {'runs/300s':>9s} {'chunks':>6s}  composition")
    for r in rows:
        srun = f"{r['s_per_run_min']}-{r['s_per_run_max']}" if r["s_per_run_min"] else ""
        line = (
            f"  {r['sweep'].ljust(width)} {r['runs']:>5} {srun:>13s} "
            f"{r['core_hours']:>7s} "
            f"{r[f'wall_hours_at_{workers}_workers']:>10s} "
            f"{str(r['chunk_runs_per_300s']):>9s} "
            f"{r['n_chunks']:>6}  {r['composition']}"
        )
        print(line.rstrip())
    print(f"\n  every sweep exceeds the 300 s command limit on its own, so all of them run as "
          f"`--chunk N --runs-only` pieces\n  (N = runs that fit in 300 s at {workers} workers) followed by one "
          f"final call that writes the tables and figures.")
    print(f"  table -> results/tables/b_compute_plan.csv")
    print(f"  E4 comparison -> results/tables/b_e4_runtime_comparison.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
