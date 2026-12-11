#!/usr/bin/env python
"""Stage B, Task 4: protocol feasibility study and the T_pre decision rule.

    python experiments/b_feasibility.py                  # full study (resumable)
    python experiments/b_feasibility.py --workers 1      # serial: clean per-run timing
    python experiments/b_feasibility.py --algos mc --runs-only   # one algorithm, no tables
    python experiments/b_feasibility.py --chunk 20 --runs-only   # 20 runs, then exit 3
    python experiments/b_feasibility.py --quick          # 2 seeds, 1,500 episodes (debug)
    python run.py b-feasibility

Tuning seeds (``seeds.tuning``), scenario S0, alpha 0.1, Q0 0, up to 10,000
episodes. Algorithms: Q-learning, SARSA, n-step SARSA (n=4), Dyna-Q (n_p 20),
Dyna-Q+ (informational; kappa = rl.kappa) and **first-visit Monte Carlo**
(epsilon-soft, CONSTANT step size alpha = 0.1, Q0 = 0 -- the same alpha as every
other learner, not a sample average). Each runs with FIXED epsilon 0.1 and with
DECAYING epsilon 1.0 -> 0.05 over the first 200 episodes. The greedy policy is
evaluated EXACTLY every 100 episodes (rho = J/J*).

A seed stops early once rho >= 0.9 on 3 consecutive evaluations AND it has
passed the largest candidate T_pre (8,000). Its later evaluation points are
carried forward, which is counted per checkpoint in ``n_carried_<checkpoint>``
and spelled out per seed in ``stop_episode_per_seed``: for an early-stopped seed
the ``rho_*_10000`` columns hold the value AT ITS STOP EPISODE, not at 10,000.

"Episodes to 0.9" = the episode of the THIRD of the first 3 consecutive
evaluations with rho >= 0.9 (the criterion is fully met there); censored at the
last evaluation if never met.

DECISION RULE (Dyna-Q, fixed epsilon): the smallest T_pre in
{1000, 2000, 3000, 5000, 8000} with "episodes to 0.9" <= T_pre in at least 80%
of the seeds. If none qualifies: 8000, recorded as a limitation. Monte Carlo is
reported but plays no part in the rule.

Outputs (deterministic CSVs; timing separate):
  results/tables/b_feasibility_curves.csv     every evaluation point
  results/tables/b_feasibility_summary.csv    median/IQR rho at 600/1000/2000/5000/10000,
                                              episodes to 0.9, censoring, per-seed stop episodes
  results/tables/b_protocol_decision.csv      the decision rule per candidate
  results/tables/b_feasibility_timing.csv     wall-clock per run (non-deterministic)
  results/figures/b_feasibility_curves.png
Raw runs: results/raw/feasibility/*.npz (reruns skip finished work).
"""

from __future__ import annotations

import argparse
import csv
import io
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.agents.runner import run_learning  # noqa: E402
from rlbot.agents.sweep import MORE_WORK_EXIT_CODE, add_sweep_args, resolve_workers, run_jobs  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.paths import FIGURES_DIR, RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402

# Order fixes the row order of the CSVs. Monte Carlo is appended last so that the
# rows reported before it was added keep their position.
ALGOS = [("qlearn", {}), ("sarsa", {}), ("nstep", {"n_step": 4}), ("dyna", {"n_planning": 20}),
         ("dynaplus", {"n_planning": 20}), ("mc", {})]
SCHEDULES = {"fixed": {"epsilon": 0.1, "epsilon_schedule": "fixed"},
             "decay": {"epsilon_schedule": "decay", "decay_episodes": 200}}
CHECKPOINTS = [600, 1000, 2000, 5000, 10000]
CANDIDATES = [1000, 2000, 3000, 5000, 8000]
EVAL_EVERY = 100
THRESHOLD = 0.9
CONSECUTIVE = 3
QUALIFY = 0.8


def _raw_path(algo: str, schedule: str, seed: int, episodes: int) -> Path:
    return RAW_DIR / "feasibility" / f"{algo}__{schedule}__seed{seed}__ep{episodes}.npz"


def _job_done(args: tuple) -> bool:
    algo, _extra, schedule, seed, episodes, _stop_min = args
    return _raw_path(algo, schedule, seed, episodes).exists()


def _job(args: tuple) -> str:
    """Top-level (spawn-safe) worker: run one configuration and save it."""
    algo, extra, schedule, seed, episodes, stop_min = args
    path = _raw_path(algo, schedule, seed, episodes)
    if path.exists():
        return f"{path.name} (cached)"
    overrides = {"alpha": 0.1, "initial_q": 0.0, **SCHEDULES[schedule], **extra}
    t0 = time.perf_counter()
    res = run_learning(algo, overrides, "S0", seed, episodes, EVAL_EVERY,
                       stop_rule={"min_episodes": stop_min, "threshold": THRESHOLD, "consecutive": CONSECUTIVE})
    wall = time.perf_counter() - t0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, eval_episode=res["eval_episode"], eval_rho=res["eval_rho"], lengths=res["lengths"],
             returns=res["returns"], outcomes=res["outcomes"], real_steps=res["real_steps"],
             planning_updates=res["planning_updates"], train_seconds=res["train_seconds"],
             eval_seconds=res["eval_seconds"], wall=wall, episodes_run=res["episodes_run"])
    return f"{path.name} {wall:7.1f}s"


def episodes_to_threshold(ep: np.ndarray, rho: np.ndarray) -> float:
    """Episode of the third of the first k consecutive evaluations >= threshold, else nan."""
    streak = 0
    for e, r in zip(ep, rho):
        streak = streak + 1 if r >= THRESHOLD else 0
        if streak >= CONSECUTIVE:
            return float(e)
    return float("nan")


def rho_at(ep: np.ndarray, rho: np.ndarray, checkpoint: int) -> tuple[float, bool]:
    """rho at ``checkpoint``; carried forward (flag True) if the run stopped earlier."""
    hit = np.flatnonzero(ep == checkpoint)
    if hit.size:
        return float(rho[hit[0]]), False
    if ep.size and ep[-1] < checkpoint:
        return float(rho[-1]), True
    return float("nan"), False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--algos", default="", help="comma-separated subset to RUN (tables still need them all)")
    add_sweep_args(parser)
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    seeds = [int(s) for s in cfg.seeds.tuning]
    episodes = 10000
    checkpoints, candidates = CHECKPOINTS, CANDIDATES
    if args.quick:
        seeds, episodes = seeds[:2], 1500
        checkpoints, candidates = [600, 1000, 1500], [1000, 1500]
    stop_min = max(candidates)
    suffix = "_quick" if args.quick else ""
    workers = resolve_workers(args.workers)
    wanted = {a.strip() for a in args.algos.split(",") if a.strip()}
    jobs = [(a, extra, s, seed, episodes, stop_min) for a, extra in ALGOS for s in SCHEDULES for seed in seeds
            if not wanted or a in wanted]
    print(f"Stage B feasibility: {len(jobs)} runs, up to {episodes} episodes, seeds {seeds}, "
          f"workers {workers} (cpu_count {os.cpu_count()}), config {cfg.fingerprint()}", flush=True)
    _results, work_remains = run_jobs(_job, jobs, workers=workers, chunk=args.chunk,
                                      is_done=_job_done, label="run")
    if work_remains or args.runs_only:
        print(f"[runs-only] skipping tables and figures; work remains: {work_remains}")
        return MORE_WORK_EXIT_CODE if work_remains else 0

    curve_rows, summary_rows, timing_rows = [], [], []
    curves: dict[tuple[str, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    per_seed_e90: dict[tuple[str, str], list[float]] = {}
    for algo, _extra in ALGOS:
        for sched in SCHEDULES:
            e90s, at = [], {c: [] for c in checkpoints}
            carried = {c: 0 for c in checkpoints}
            stops: list[tuple[int, int]] = []
            for seed in seeds:
                d = np.load(_raw_path(algo, sched, seed, episodes))
                ep, rho = d["eval_episode"], d["eval_rho"]
                curves.setdefault((algo, sched), []).append((ep, rho))
                for e, r in zip(ep, rho):
                    curve_rows.append({"algo": algo, "schedule": sched, "seed": seed, "episode": int(e),
                                       "rho": f"{r:.8f}"})
                e90s.append(episodes_to_threshold(ep, rho))
                for c in checkpoints:
                    v, cf = rho_at(ep, rho, c)
                    at[c].append(v)
                    carried[c] += int(cf)
                stops.append((seed, int(d["episodes_run"])))
                timing_rows.append({"algo": algo, "schedule": sched, "seed": seed,
                                    "episodes_run": int(d["episodes_run"]), "real_steps": int(d["real_steps"]),
                                    "planning_updates": int(d["planning_updates"]),
                                    "train_seconds": f"{float(d['train_seconds']):.3f}",
                                    "eval_seconds": f"{float(d['eval_seconds']):.3f}"})
            per_seed_e90[(algo, sched)] = e90s
            row: dict[str, object] = {"algo": algo, "schedule": sched, "n_seeds": len(seeds)}
            for c in checkpoints:
                vals = np.asarray(at[c])
                row[f"rho_med_{c}"] = f"{np.median(vals):.4f}"
                row[f"rho_q25_{c}"] = f"{np.percentile(vals, 25):.4f}"
                row[f"rho_q75_{c}"] = f"{np.percentile(vals, 75):.4f}"
                row[f"n_carried_{c}"] = carried[c]
            e = np.asarray(e90s)
            censored = np.isnan(e)
            # median with censored values treated as +inf (a censored median is reported as ">last")
            sorted_e = np.sort(np.where(censored, np.inf, e))
            med = float(np.median(sorted_e))
            row["episodes_to_0.9_median"] = f">{episodes}" if np.isinf(med) else f"{med:.0f}"
            row["episodes_to_0.9_min"] = "nan" if censored.all() else f"{np.nanmin(e):.0f}"
            row["episodes_to_0.9_max"] = f">{episodes}" if censored.any() else f"{np.nanmax(e):.0f}"
            row["censoring_rate"] = f"{censored.mean():.2f}"
            # --- early-stopping honesty: which seeds stopped, and where -------
            stopped = [(s, n) for s, n in stops if n < episodes]
            row["n_stopped_early"] = len(stopped)
            row["stop_episode_min"] = min((n for _s, n in stopped), default=episodes)
            row["stop_episode_max"] = max((n for _s, n in stopped), default=episodes)
            row["stop_episode_per_seed"] = ";".join(f"{s}:{n}" for s, n in stops)
            summary_rows.append(row)

    # ---------------- decision rule (Dyna-Q, fixed epsilon) ----------------
    e_dyna = np.asarray(per_seed_e90[("dyna", "fixed")])
    decision_rows = []
    chosen = None
    for T in candidates:
        reached = int(np.sum(~np.isnan(e_dyna) & (e_dyna <= T)))
        frac = reached / len(seeds)
        ok = frac >= QUALIFY
        decision_rows.append({"T_pre": T, "seeds_reached_by_T_pre": reached, "n_seeds": len(seeds),
                              "fraction": f"{frac:.2f}", "qualifies": ok})
        if ok and chosen is None:
            chosen = T
    limitation = chosen is None
    if chosen is None:
        chosen = max(candidates)
    for r in decision_rows:
        r["chosen"] = r["T_pre"] == chosen
        r["limitation_no_candidate_qualified"] = limitation

    def dump(path: Path, rows: list[dict]) -> str:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
        path.write_text(buf.getvalue(), encoding="utf-8", newline="")
        return buf.getvalue()

    dump(TABLES_DIR / f"b_feasibility_curves{suffix}.csv", curve_rows)
    dump(TABLES_DIR / f"b_feasibility_summary{suffix}.csv", summary_rows)
    dump(TABLES_DIR / f"b_protocol_decision{suffix}.csv", decision_rows)
    dump(TABLES_DIR / f"b_feasibility_timing{suffix}.csv", timing_rows)

    # ---------------- print ----------------
    print(f"\n== Exact rho of the greedy policy, S0, {len(seeds)} tuning seeds: median [q25, q75] ==")
    print(f"   '*' = at least one seed stopped early, so that column is its value AT ITS STOP EPISODE")
    head = f"  {'algo':9s} {'eps':6s}" + "".join(f"{c:>23d}" for c in checkpoints) + "   ep->0.9 med  [min,max]  cens"
    print(head)
    for r in summary_rows:
        cells = ""
        for c in checkpoints:
            mark = "*" if int(r[f"n_carried_{c}"]) else " "
            cells += (f"{float(r[f'rho_med_{c}']):7.3f} [{float(r[f'rho_q25_{c}']):.2f},"
                      f"{float(r[f'rho_q75_{c}']):.2f}]{mark}").rjust(23)
        print(f"  {r['algo']:9s} {r['schedule']:6s}{cells}   {r['episodes_to_0.9_median']:>8s}  "
              f"[{r['episodes_to_0.9_min']},{r['episodes_to_0.9_max']}]  {r['censoring_rate']}")
    print("\n== Early stopping: episodes actually run per seed (stop rule: rho>=0.9 on 3 evals AND episode >= "
          f"{stop_min}) ==")
    for r in summary_rows:
        if int(r["n_stopped_early"]):
            print(f"  {r['algo']:9s} {r['schedule']:6s} {r['n_stopped_early']}/{r['n_seeds']} stopped early "
                  f"({r['stop_episode_min']}..{r['stop_episode_max']}): {r['stop_episode_per_seed']}")
        else:
            print(f"  {r['algo']:9s} {r['schedule']:6s} 0/{r['n_seeds']} stopped early (all ran {episodes})")
    print("\n== Decision rule: Dyna-Q fixed epsilon, episodes to rho>=0.9 (3 consecutive) per seed ==")
    print("  " + " ".join("cens" if np.isnan(x) else f"{x:.0f}" for x in e_dyna))
    for r in decision_rows:
        print(f"  T_pre {r['T_pre']:5d}: {r['seeds_reached_by_T_pre']}/{r['n_seeds']} = {r['fraction']} "
              f"qualifies={r['qualifies']} chosen={r['chosen']}")
    print(f"  CHOSEN T_pre = {chosen} (limitation: {limitation}); change_episode = {chosen}, "
          f"total_episodes = {2 * chosen}, decay over {int(0.2 * chosen)} episodes")

    # ---------------- runtime estimate for the full E4 sweep ----------------
    tr = {(r["algo"], r["schedule"]): [] for r in timing_rows}
    for r in timing_rows:
        tr[(r["algo"], r["schedule"])].append(float(r["train_seconds"]) / int(r["episodes_run"]))
    per_ep = {a: float(np.mean(tr[(a, "fixed")])) for a, _ in ALGOS}
    eval_cost = float(np.mean([float(r["eval_seconds"]) for r in timing_rows])) / max(
        1, int(np.mean([int(r["episodes_run"]) for r in timing_rows])) // EVAL_EVERY)
    total_ep = 2 * chosen
    eval_every_e4 = int(cfg.metrics.eval_every_episodes)
    per_run = {a: per_ep[a] * total_ep + eval_cost * total_ep / eval_every_e4 for a in per_ep}
    st_dyna_assumed = per_run["dynaplus"]
    e4_algos = {"qlearn": per_run["qlearn"], "dyna": per_run["dyna"], "dynaplus": per_run["dynaplus"],
                "stdyna (assumed = dynaplus)": st_dyna_assumed}
    cores = os.cpu_count() or 1
    print(f"\n== E4 runtime estimate: 4 algorithms x S1..S5 x seeds x {total_ep} episodes, exact rho every "
          f"{eval_every_e4} episodes ({eval_cost * 1000:.1f} ms per evaluation) ==")
    for a, s in e4_algos.items():
        print(f"  {a:28s} {s:7.1f} s per run")
    lines = [f"T_pre={chosen} total_episodes={total_ep} eval_every={eval_every_e4} cpu_count={cores}",
             f"eval_cost_s={eval_cost:.5f}",
             *[f"{a}: {s:.2f} s/run" for a, s in e4_algos.items()]]
    for n_seeds in (30, 20):
        core_hours = sum(e4_algos.values()) * 5 * n_seeds / 3600
        print(f"  {n_seeds} seeds: {core_hours:.2f} core-hours"
              + "".join(f" | {w} workers: {core_hours / w:.2f} h" for w in (1, 8, cores)))
        lines.append(f"{n_seeds} seeds: {core_hours:.3f} core-hours; "
                     + "; ".join(f"{w} workers {core_hours / w:.3f} h" for w in (1, 8, cores)))
    Path(TABLES_DIR / f"b_e4_runtime_estimate{suffix}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # ---------------- figure ----------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, sched in zip(axes, SCHEDULES):
        for algo, _ in ALGOS:
            runs = curves[(algo, sched)]
            grid = np.arange(EVAL_EVERY, episodes + 1, EVAL_EVERY)
            mat = np.full((len(runs), grid.size), np.nan)
            for i, (ep, rho) in enumerate(runs):
                for j, g in enumerate(grid):
                    mat[i, j] = rho_at(ep, rho, int(g))[0]
            med = np.median(mat, axis=0)
            ax.plot(grid, med, label=algo, lw=1.3)
            ax.fill_between(grid, np.percentile(mat, 25, axis=0), np.percentile(mat, 75, axis=0), alpha=0.18)
        ax.axhline(THRESHOLD, color="k", ls=":", lw=1)
        for T in candidates:
            ax.axvline(T, color="grey", lw=0.5, ls="--")
        ax.set_ylim(-3.0, 1.02)
        ax.set_xlabel("episode")
        ax.set_title(f"epsilon {sched}" + (" 0.1" if sched == "fixed" else " 1.0->0.05 over 200 ep"), fontsize=9)
    axes[0].set_ylabel("exact rho = J/J* of greedy policy")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.suptitle(f"Stage B feasibility, S0, {len(seeds)} tuning seeds: median and IQR; "
                 f"dashed = candidate T_pre; chosen T_pre = {chosen}; early-stopped seeds carried forward",
                 fontsize=9)
    fig.tight_layout()
    out = FIGURES_DIR / f"b_feasibility_curves{suffix}.png"
    fig.savefig(out, dpi=int(cfg.figures.dpi))
    plt.close(fig)
    print(f"figure -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
