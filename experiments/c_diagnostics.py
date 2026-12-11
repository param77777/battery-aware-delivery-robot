#!/usr/bin/env python
"""Stage C6 diagnostics (not used to pick hyperparameters).

    python experiments/c_diagnostics.py --workers 15

Chosen ST-Dyna parameters on tuning seeds 100-109, scenarios S0, S1, S2, S4, S3.
S6 is never included.
"""

from __future__ import annotations

import argparse
import csv
import json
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
from rlbot.analysis.severity import frozen_policy, stale_mask  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.metrics.reference import optimal_solution, scenario_model  # noqa: E402
from rlbot.paths import RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402

SCENARIOS = ("S0", "S1", "S2", "S4", "S3")
CHOSEN_PATH = TABLES_DIR / "c_tune_chosen.json"


def _raw(scenario: str, seed: int) -> Path:
    return RAW_DIR / "stagec" / "diag" / f"stdyna__{scenario}__seed{seed}.npz"


def _job(spec: dict) -> str:
    path = _raw(spec["scenario"], spec["seed"])
    if path.exists():
        return f"{path.name} (cached)"
    t0 = time.perf_counter()
    res = run_learning(
        "stdyna",
        spec["overrides"],
        spec["scenario"],
        spec["seed"],
        spec["episodes"],
        spec["eval_every"],
        change_episode=spec["change_episode"],
    )
    wall = time.perf_counter() - t0
    regions = res.get("alert_regions", [])
    tmp = path.with_suffix(path.suffix + ".tmp")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tmp.open("wb") as handle:
        np.savez(
            handle,
        eval_episode=res["eval_episode"],
        eval_rho=res["eval_rho"],
        train_seconds=res["train_seconds"],
        eval_seconds=res["eval_seconds"],
        wall=wall,
        episodes_run=res["episodes_run"],
        n_alerts=int(res.get("n_alerts", 0)),
        forgetting_events=int(res.get("forgetting_events", 0)),
        f_by_episode=res.get("f_by_episode", np.zeros(0, dtype=np.float64)),
        b_by_episode=res.get("b_by_episode", np.zeros(0, dtype=np.float64)),
        alert_start_episode=res.get("alert_start_episode", np.zeros(0, dtype=np.int64)),
        alert_start_step=res.get("alert_start_step", np.zeros(0, dtype=np.int64)),
        alert_end_episode=res.get("alert_end_episode", np.zeros(0, dtype=np.int64)),
        alert_region_size=res.get("alert_region_size", np.zeros(0, dtype=np.int64)),
        n_region_lists=len(regions),
            **{f"region_{i}": np.asarray(r, dtype=np.int64) for i, r in enumerate(regions)},
        )
    os.replace(tmp, path)
    return f"{path.name} {wall:7.1f}s"


def _done(spec: dict) -> bool:
    return _raw(spec["scenario"], spec["seed"]).exists()


def _stale_ids(scenario: str, cfg) -> np.ndarray:
    if scenario == "S0":
        return np.zeros(0, dtype=np.int64)
    gamma = float(cfg.dp.gamma)
    s0 = optimal_solution("S0", gamma, cfg)
    post = optimal_solution(scenario, gamma, cfg)
    model = scenario_model(scenario, cfg)
    policy = frozen_policy(
        s0.policy, scenario_model("S0", cfg).reachable, post.policy, "defaults"
    )
    ids, stale = stale_mask(model, policy, post.near_ties)
    return np.asarray(ids[stale], dtype=np.int64)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sweep_args(parser)
    args = parser.parse_args(argv)
    ensure_dirs()
    if not CHOSEN_PATH.exists():
        print("C6 requires C5 chosen parameters at results/tables/c_tune_chosen.json")
        return 1
    chosen = json.loads(CHOSEN_PATH.read_text(encoding="utf-8"))
    if not chosen.get("selection_complete"):
        print("C6 requires a complete C5 selection (selection_complete is not set).")
        print("Hyperparameters were not chosen from a finished grid. Diagnostics were not run.")
        return 1
    cfg = load_config()
    seeds = [int(s) for s in cfg.seeds.tuning]
    episodes = int(cfg.scenarios.total_episodes)
    eval_every = int(cfg.metrics.eval_every_episodes)
    change = int(cfg.scenarios.change_episode)
    warmup = int(cfg.st_dyna.warmup_episodes)
    workers = resolve_workers(args.workers)
    overrides = {
        "n_planning": 20,
        "epsilon": 0.1,
        "epsilon_schedule": "fixed",
        "alpha": 0.1,
        "initial_q": 0.0,
        "theta": float(chosen["theta"]),
        "kappa": float(chosen["kappa"]),
        "boost_decay_episodes": int(chosen["boost_decay_episodes"]),
    }
    jobs = [
        {
            "scenario": scenario,
            "seed": seed,
            "episodes": episodes,
            "eval_every": eval_every,
            "change_episode": change,
            "overrides": overrides,
        }
        for scenario in SCENARIOS
        for seed in seeds
    ]
    print(f"Stage C6 diagnostics: {len(jobs)} runs, workers {workers}, S6 excluded", flush=True)
    _, remaining = run_jobs(_job, jobs, workers=workers, chunk=args.chunk, is_done=_done, label="run")
    if remaining or args.runs_only:
        return MORE_WORK_EXIT_CODE if remaining else 0

    stale_cache = {name: _stale_ids(name, cfg) for name in SCENARIOS}
    rows = []
    print("scenario seed n_alerts FA_after_warmup detect_delay |R|_first stale_frac_in_R detected")
    for spec in jobs:
        data = np.load(_raw(spec["scenario"], spec["seed"]))
        starts = np.asarray(data["alert_start_episode"], dtype=np.int64)
        sizes = np.asarray(data["alert_region_size"], dtype=np.int64)
        scenario = spec["scenario"]
        if scenario == "S0":
            false_alerts = int(np.sum(starts >= warmup))
            delay = float("nan")
            detected = False
            first_post = None
        else:
            false_alerts = int(np.sum((starts >= warmup) & (starts < change)))
            post = np.flatnonzero(starts >= change)
            detected = bool(post.size)
            delay = float(starts[int(post[0])] - change) if detected else float("nan")
            first_post = int(post[0]) if detected else None
        region_size = int(sizes[first_post]) if first_post is not None and sizes.size else 0
        stale = stale_cache[scenario]
        frac = float("nan")
        if first_post is not None and stale.size and f"region_{first_post}" in data.files:
            region = np.asarray(data[f"region_{first_post}"], dtype=np.int64)
            frac = float(np.isin(stale, region).mean())
        elif first_post is not None and stale.size == 0:
            frac = float("nan")
        rows.append({
            "scenario": scenario,
            "seed": spec["seed"],
            "n_alerts": int(data["n_alerts"]),
            "false_alerts_after_warmup": false_alerts,
            "detection_delay_episodes": "" if np.isnan(delay) else f"{delay:.0f}",
            "detected": int(detected),
            "region_size_first_post_alert": region_size,
            "stale_fraction_in_R": "" if np.isnan(frac) else f"{frac:.6f}",
            "forgetting_events": int(data["forgetting_events"]),
        })
        delay_s = "n/a" if np.isnan(delay) else f"{delay:.0f}"
        frac_s = "n/a" if np.isnan(frac) else f"{frac:.3f}"
        print(
            f"{scenario:3s} {spec['seed']:4d} {int(data['n_alerts']):3d} {false_alerts:3d} "
            f"{delay_s:>8s} {region_size:6d} {frac_s:>8s} {detected}"
        )

    summary = []
    for scenario in SCENARIOS:
        part = [r for r in rows if r["scenario"] == scenario]
        fa = [r["false_alerts_after_warmup"] for r in part]
        detected = [r["detected"] for r in part]
        delays = [
            float(r["detection_delay_episodes"])
            for r in part
            if r["detection_delay_episodes"] != ""
        ]
        sizes = [r["region_size_first_post_alert"] for r in part if r["detected"]]
        fracs = [float(r["stale_fraction_in_R"]) for r in part if r["stale_fraction_in_R"] != ""]
        summary.append({
            "scenario": scenario,
            "n_seeds": len(part),
            "mean_false_alerts_after_warmup": f"{float(np.mean(fa)):.3f}",
            "n_detected": int(np.sum(detected)),
            "mean_detection_delay": "" if not delays else f"{float(np.mean(delays)):.1f}",
            "mean_|R|_first_post_alert": "" if not sizes else f"{float(np.mean(sizes)):.1f}",
            "mean_stale_fraction_in_R": "" if not fracs else f"{float(np.mean(fracs)):.4f}",
        })

    write_rows = TABLES_DIR / "c6_diagnostics.csv"
    with write_rows.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_sum = TABLES_DIR / "c6_diagnostics_summary.csv"
    with write_sum.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    lines = ["Stage C6 diagnostics (chosen params, seeds 100-109; S6 excluded)\n"]
    for row in summary:
        lines.append(
            f"{row['scenario']}: FA {row['mean_false_alerts_after_warmup']}  "
            f"detected {row['n_detected']}/{row['n_seeds']}  "
            f"delay {row['mean_detection_delay'] or 'n/a'}  "
            f"|R| {row['mean_|R|_first_post_alert'] or 'n/a'}  "
            f"stale_in_R {row['mean_stale_fraction_in_R'] or 'n/a'}\n"
        )
    s2 = next(r for r in summary if r["scenario"] == "S2")
    s3 = next(r for r in summary if r["scenario"] == "S3")
    if int(s2["n_detected"]) == 0:
        lines.append("S2 (shortcut) was NOT detected on any tuning seed; surprise only fires where the agent acts.\n")
    if int(s3["n_detected"]) == 0:
        lines.append("S3 (energy x2) was NOT detected on any tuning seed.\n")
    (TABLES_DIR / "c6_diagnostics.txt").write_text("".join(lines), encoding="utf-8", newline="\n")
    print("".join(lines), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
