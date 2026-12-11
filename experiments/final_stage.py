#!/usr/bin/env python
"""Final-stage E2, E3, E4, E5 and the RL-versus-baseline table.

Untuned shared base: alpha 0.1, epsilon 0.1 fixed, Q0 0, Dyna n_planning 20.
Seeds 0-9. Resumable via results/raw/final/.

    python -u experiments/final_stage.py --part e2 --workers 15 --allow-modified
    python -u experiments/final_stage.py --part all --workers 15 --allow-modified
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.agents.jobs import run_spec, spec_done, spec_path  # noqa: E402
from rlbot.agents.sweep import add_sweep_args, resolve_workers, run_jobs  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.paths import FIGURES_DIR, TABLES_DIR, ensure_dirs  # noqa: E402


def _need_analysis():
    """Import SciPy-backed helpers only in the parent, after worker pools close."""
    global episodes_to_smoothed, load_run, mean_rho_window, paired_table, rho_at, write_csv
    global J_gamma, J_star, scenario_model, bootstrap_mean_ci, holm_adjust
    global clipped_regret, mean_one_minus_rho, window_mask, recovery_at_thresholds
    global plot_bars_with_ci, plot_learning_curves, plot_value_policy
    from experiments.e_tables import (
        episodes_to_smoothed,
        load_run,
        mean_rho_window,
        paired_table,
        rho_at,
        write_csv,
    )
    from rlbot.analysis.plots import plot_value_policy
    from rlbot.dp.value_iteration import J_gamma
    from rlbot.metrics.reference import J_star, scenario_model
    from rlbot.stats import bootstrap_mean_ci, holm_adjust
    from rlbot.stats.metrics import clipped_regret, mean_one_minus_rho, recovery_at_thresholds, window_mask
    from rlbot.stats.plots import plot_bars_with_ci, plot_learning_curves

SEEDS = tuple(range(10))
EPISODES = 10000
CHANGE = 5000
CHECKPOINTS = (1000, 2000, 5000, 10000)
E2_ALGOS = ("mc", "sarsa", "qlearn", "nstep", "dyna")
E4_SCENARIOS = ("S1", "S2", "S4", "S3")
H1_SCENARIOS = ("S1", "S2", "S4")
REPRO_KEYS = (("qlearn", 0), ("qlearn", 1))
SKIP_REPRO = frozenset({"wall_s"})

BASE = {
    "alpha": 0.1,
    "epsilon": 0.1,
    "epsilon_schedule": "fixed",
    "initial_q": 0.0,
    "n_planning": 20,
    "n_step": 4,
}


def _f(value) -> str:
    number = float(value)
    if not np.isfinite(number):
        return "nan"
    return f"{number:.6f}"


def _job(algo: str, tag: str, scenario: str, seed: int, eval_every: int, overrides: dict, subdir: str) -> dict:
    return {
        "algo": algo,
        "tag": tag,
        "scenario": scenario,
        "seed": int(seed),
        "episodes": EPISODES,
        "eval_every": int(eval_every),
        "change_episode": CHANGE,
        "overrides": dict(overrides),
        "subdir": subdir,
        "visit_probe": False,
    }


def _e2_jobs() -> list[dict]:
    return [
        _job(algo, "untuned", "S0", seed, 100, BASE, "final/e2")
        for algo in E2_ALGOS
        for seed in SEEDS
    ]


def _e3_jobs() -> list[dict]:
    specs = (
        ("dyna", "eps_fixed", dict(BASE)),
        ("dyna", "eps_decay", {**BASE, "epsilon_schedule": "decay", "decay_episodes": 1000}),
        ("dyna_optimistic", "q0_120", {**BASE, "initial_q": 120.0, "epsilon": 0.0}),
        ("dynaplus", "kappa", {**BASE, "kappa": 0.0001}),
    )
    return [
        _job(algo, tag, "S0", seed, 100, overrides, "final/e3")
        for algo, tag, overrides in specs
        for seed in SEEDS
    ]


def _e4_overrides(algo: str) -> tuple[str, dict]:
    if algo == "qlearn":
        return "untuned", dict(BASE)
    if algo == "dyna":
        return "untuned", dict(BASE)
    if algo == "dynaplus":
        return "kappa", {**BASE, "kappa": 0.0001}
    if algo == "stdyna":
        return "radius0", {
            **BASE,
            "theta": 0.8,
            "kappa": 0.01,
            "local_radius": 0,
            "boost_decay_episodes": 100,
        }
    raise ValueError(algo)


def _e4_jobs() -> list[dict]:
    jobs = []
    for scenario in E4_SCENARIOS:
        for algo in ("qlearn", "dyna", "dynaplus", "stdyna"):
            tag, overrides = _e4_overrides(algo)
            for seed in SEEDS:
                jobs.append(_job(algo, tag, scenario, seed, 5, overrides, "final/e4"))
    return jobs


def _e5_jobs() -> list[dict]:
    jobs = []
    for algo in ("dyna", "stdyna"):
        tag, overrides = _e4_overrides(algo)
        for seed in SEEDS:
            jobs.append(_job(algo, tag, "S0", seed, 5, overrides, "final/e5"))
    return jobs


def _run(jobs: list[dict], args, label: str) -> None:
    workers = resolve_workers(args.workers)
    run_jobs(
        run_spec,
        jobs,
        workers=workers,
        chunk=int(args.chunk),
        is_done=spec_done,
        label=label,
        allow_modified=bool(args.allow_modified),
    )


def _stack(runs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    episode = np.asarray(runs[0]["eval_episode"])
    rho = np.vstack([np.asarray(run["eval_rho"], dtype=np.float64) for run in runs])
    return episode, rho


def _gap(policy, scenario: str, cfg) -> float:
    model = scenario_model(scenario, cfg)
    j_star = float(J_star(scenario, cfg=cfg))
    return j_star - float(J_gamma(model, np.asarray(policy, dtype=np.int64)))


def _rate(outcomes, code: int, start: int | None = None, end: int | None = None) -> float:
    arr = np.asarray(outcomes)
    if start is not None or end is not None:
        arr = arr[start:end]
    if arr.size == 0:
        return float("nan")
    return float(np.mean(arr == code))


def _planning(run: dict) -> float:
    real = float(run["real_steps"])
    if real <= 0:
        return float("nan")
    return float(run["planning_updates"]) / real


def _e2_seed_row(run: dict, algo: str, seed: int, cfg) -> dict:
    ep = run["eval_episode"]
    rho = run["eval_rho"]
    to_goal = episodes_to_smoothed(ep, rho, threshold=0.9, window=100)
    row = {
        "algo": algo,
        "seed": int(seed),
        "protocol": "untuned",
        "rho_1000": _f(rho_at(ep, rho, 1000)),
        "rho_2000": _f(rho_at(ep, rho, 2000)),
        "rho_5000": _f(rho_at(ep, rho, 5000)),
        "rho_10000": _f(rho_at(ep, rho, 10000)),
        "mean_rho_0_5000": _f(mean_rho_window(ep, rho, 0, 5000)),
        "episodes_to_rho09": _f(to_goal),
        "censored_rho09": "1" if not np.isfinite(to_goal) else "0",
        "gap": _f(_gap(run["policy_final"], "S0", cfg)),
        "delivery_last500": _f(_rate(run["outcomes"], 1, -500, None)),
        "death_last500": _f(_rate(run["outcomes"], 2, -500, None)),
        "planning_per_real": _f(_planning(run)),
        "wall_s": _f(run["wall"]),
        "memory_bytes": str(int(run["memory_bytes"])),
    }
    return row


def _mean_std(rows: list[dict], key: str) -> tuple[str, str]:
    values = np.array([float(row[key]) for row in rows], dtype=np.float64)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return "nan", "nan"
    std = float(np.std(finite, ddof=1)) if finite.size > 1 else float("nan")
    return _f(np.mean(finite)), _f(std)


def aggregate_e2(cfg) -> list[dict]:
    _need_analysis()
    seed_rows = []
    by_algo: dict[str, list[dict]] = {algo: [] for algo in E2_ALGOS}
    runs_by_algo: dict[str, list[dict]] = {algo: [] for algo in E2_ALGOS}
    for algo in E2_ALGOS:
        for seed in SEEDS:
            path = spec_path(_job(algo, "untuned", "S0", seed, 100, BASE, "final/e2"))
            run = load_run(path)
            row = _e2_seed_row(run, algo, seed, cfg)
            seed_rows.append(row)
            by_algo[algo].append(row)
            runs_by_algo[algo].append(run)
    write_csv(TABLES_DIR / "final_e2_seeds.csv", seed_rows)
    summary = []
    for algo in E2_ALGOS:
        rows = by_algo[algo]
        censored = sum(int(row["censored_rho09"]) for row in rows) / len(rows)
        item = {"algo": algo, "n": len(rows), "protocol": "untuned"}
        for key in (
            "rho_1000", "rho_2000", "rho_5000", "rho_10000", "mean_rho_0_5000",
            "gap", "delivery_last500", "death_last500", "planning_per_real",
            "wall_s", "memory_bytes",
        ):
            mean, std = _mean_std(rows, key)
            item[key] = mean
            item[f"std_{key}"] = std
        finite_to = [float(row["episodes_to_rho09"]) for row in rows if row["censored_rho09"] == "0"]
        item["episodes_to_rho09"] = _f(np.mean(finite_to)) if finite_to else "nan"
        item["censoring_rate_rho09"] = _f(censored)
        summary.append(item)
    write_csv(TABLES_DIR / "final_e2.csv", summary)
    pairs = []
    raw_p = []
    for i, left in enumerate(E2_ALGOS):
        for right in E2_ALGOS[i + 1:]:
            a = np.array([float(row["rho_10000"]) for row in by_algo[left]])
            b = np.array([float(row["rho_10000"]) for row in by_algo[right]])
            table = paired_table(a, b, alternative="two-sided", names=(left, right))
            table["metric"] = "rho_10000"
            pairs.append(table)
            raw_p.append(float(table["p"]) if table["identical"] in (False, "False", "") else 1.0)
            if str(table["identical"]) in ("True", "true", "1"):
                raw_p[-1] = 1.0
    adjusted = holm_adjust(np.asarray(raw_p, dtype=np.float64))
    for row, p_holm in zip(pairs, adjusted):
        row["p_holm"] = f"{float(p_holm):.6g}"
    write_csv(TABLES_DIR / "final_e2_pairwise.csv", pairs)
    series = {}
    for algo in E2_ALGOS:
        series[algo] = _stack(runs_by_algo[algo])
    plot_learning_curves(
        series,
        FIGURES_DIR / "final_e2_curves.png",
        title="E2 untuned shared base, S0, seeds 0-9",
    )
    labels, means, lo, hi = [], [], [], []
    for episode in CHECKPOINTS:
        for algo in E2_ALGOS:
            values = np.array([float(row[f"rho_{episode}"]) for row in by_algo[algo]])
            ci = bootstrap_mean_ci(values, resamples=10000, rng=np.random.default_rng(0))
            labels.append(f"{algo}@{episode}")
            means.append(ci.mean)
            lo.append(ci.lo)
            hi.append(ci.hi)
    plot_bars_with_ci(
        labels, means, lo, hi,
        FIGURES_DIR / "final_e2_bars.png",
        ylabel="exact rho",
        title="E2 untuned rho at fixed budgets (95% bootstrap CI)",
    )
    print("E2 untuned shared base (alpha 0.1, epsilon 0.1 fixed, Q0 0, Dyna n_planning 20)")
    _print_csv(TABLES_DIR / "final_e2.csv")
    _print_csv(TABLES_DIR / "final_e2_pairwise.csv")
    dyna_plan = float(next(row["planning_per_real"] for row in summary if row["algo"] == "dyna"))
    others = [float(row["planning_per_real"]) for row in summary if row["algo"] != "dyna"]
    print(
        f"planning_per_real dyna {dyna_plan:.6f}; other algorithms "
        f"{', '.join(f'{v:.6f}' for v in others)}. "
        f"Dyna-Q also applies one real learning update, so its updates per real step "
        f"are {dyna_plan + 1:.6f}; the others are {others[0] + 1:.6f}."
    )
    return seed_rows


def reproduce_e2(cfg, args) -> None:
    _need_analysis()
    saved = list(csv.DictReader((TABLES_DIR / "final_e2_seeds.csv").open(encoding="utf-8")))
    wanted = {(row["algo"], int(row["seed"])): row for row in saved}
    for algo, seed in REPRO_KEYS:
        path = spec_path(_job(algo, "untuned", "S0", seed, 100, BASE, "final/e2"))
        path.unlink()
        print(f"deleted {path.name}", flush=True)
    jobs = [_job(algo, "untuned", "S0", seed, 100, BASE, "final/e2") for algo, seed in REPRO_KEYS]
    _run(jobs, args, "e2-repro")
    mismatches = []
    for algo, seed in REPRO_KEYS:
        path = spec_path(_job(algo, "untuned", "S0", seed, 100, BASE, "final/e2"))
        fresh = _e2_seed_row(load_run(path), algo, seed, cfg)
        old = wanted[(algo, seed)]
        for key, value in fresh.items():
            if key in SKIP_REPRO:
                continue
            if str(old.get(key)) != str(value):
                mismatches.append((algo, seed, key, old.get(key), value))
        print(f"repro {algo} seed {seed} wall_s old {old['wall_s']} new {fresh['wall_s']}")
    if mismatches:
        for item in mismatches:
            print("MISMATCH", item)
        raise SystemExit(1)
    print("E2 reproduce: the two seed rows match on every column except wall_s")
    aggregate_e2(cfg)


def aggregate_e3(cfg) -> None:
    _need_analysis()
    specs = (
        ("dyna", "eps_fixed"),
        ("dyna", "eps_decay"),
        ("dyna_optimistic", "q0_120"),
        ("dynaplus", "kappa"),
    )
    seed_rows = []
    grouped: dict[tuple[str, str], list[dict]] = {spec: [] for spec in specs}
    runs: dict[tuple[str, str], list[dict]] = {spec: [] for spec in specs}
    for algo, tag in specs:
        overrides = _e3_override(algo, tag)
        for seed in SEEDS:
            path = spec_path(_job(algo, tag, "S0", seed, 100, overrides, "final/e3"))
            run = load_run(path)
            ep, rho = run["eval_episode"], run["eval_rho"]
            row = {
                "algo": algo,
                "tag": tag,
                "seed": seed,
                "rho_1000": _f(rho_at(ep, rho, 1000)),
                "rho_2000": _f(rho_at(ep, rho, 2000)),
                "rho_5000": _f(rho_at(ep, rho, 5000)),
                "rho_10000": _f(rho_at(ep, rho, 10000)),
                "mean_rho_0_5000": _f(mean_rho_window(ep, rho, 0, 5000)),
                "death_rate": _f(_rate(run["outcomes"], 2)),
                "visit_frac_1000": _f(rho_at(ep, run["eval_visit_frac"], 1000)),
                "visit_frac_5000": _f(rho_at(ep, run["eval_visit_frac"], 5000)),
            }
            seed_rows.append(row)
            grouped[(algo, tag)].append(row)
            runs[(algo, tag)].append(run)
    write_csv(TABLES_DIR / "final_e3_seeds.csv", seed_rows)
    summary = []
    for algo, tag in specs:
        rows = grouped[(algo, tag)]
        item = {"algo": algo, "tag": tag, "n": len(rows)}
        for key in (
            "rho_1000", "rho_2000", "rho_5000", "rho_10000", "mean_rho_0_5000",
            "death_rate", "visit_frac_1000", "visit_frac_5000",
        ):
            mean, std = _mean_std(rows, key)
            item[key] = mean
            item[f"std_{key}"] = std
        summary.append(item)
    write_csv(TABLES_DIR / "final_e3.csv", summary)
    series = {f"{algo}:{tag}": _stack(runs[(algo, tag)]) for algo, tag in specs}
    plot_learning_curves(
        series,
        FIGURES_DIR / "final_e3_curves.png",
        title="E3-lite exploration on Dyna-Q, S0, seeds 0-9",
    )
    print("E3-lite (exploration only; untuned Dyna-Q base)")
    _print_csv(TABLES_DIR / "final_e3.csv")


def _e3_override(algo: str, tag: str) -> dict:
    if tag == "eps_fixed":
        return dict(BASE)
    if tag == "eps_decay":
        return {**BASE, "epsilon_schedule": "decay", "decay_episodes": 1000}
    if tag == "q0_120":
        return {**BASE, "initial_q": 120.0, "epsilon": 0.0}
    if tag == "kappa":
        return {**BASE, "kappa": 0.0001}
    raise ValueError((algo, tag))


def _median_one_minus(ep, rho, start: int, window: int) -> float:
    mask = window_mask(ep, start=start, window=window)
    if not np.any(mask):
        return float("nan")
    return float(np.median(1.0 - np.asarray(rho, dtype=np.float64)[mask]))


def _e4_seed_row(run: dict, algo: str, scenario: str, seed: int) -> dict:
    ep = run["eval_episode"]
    rho = run["eval_rho"]
    primary = mean_one_minus_rho(ep, rho, start=CHANGE, window=1000)
    whole = mean_one_minus_rho(ep, rho, start=CHANGE, window=None)
    rec = recovery_at_thresholds(ep, rho, change_episode=CHANGE, thresholds=(0.80, 0.85, 0.90), window_episodes=100)
    row = {
        "algo": algo,
        "scenario": scenario,
        "seed": int(seed),
        "primary_regret": _f(primary),
        "whole_regret": _f(whole),
        "median_primary": _f(_median_one_minus(ep, rho, CHANGE, 1000)),
        "clipped_primary": _f(clipped_regret(ep, rho, start=CHANGE, window=1000)),
        "online_return_post500": _f(np.mean(np.asarray(run["returns"], dtype=np.float64)[CHANGE:CHANGE + 500])),
        "death_post500": _f(_rate(run["outcomes"], 2, CHANGE, CHANGE + 500)),
        "planning_per_real": _f(_planning(run)),
        "wall_s": _f(run["wall"]),
        "rho_4000_5000": _f(mean_rho_window(ep, rho, 4000, 5000)),
        "return_4000_5000": _f(np.mean(np.asarray(run["returns"], dtype=np.float64)[3999:5000])),
        "n_alerts": str(int(run["n_alerts"])),
    }
    for theta, key in (("0.80", "rec80"), ("0.85", "rec85"), ("0.90", "rec90")):
        result = rec[theta]
        row[f"{key}_status"] = result.status
        row[f"{key}_delay"] = _f(result.delay)
    return row


def _recovery_summary(rows: list[dict], key: str) -> dict:
    statuses = [row[f"{key}_status"] for row in rows]
    delays = [float(row[f"{key}_delay"]) for row in rows if row[f"{key}_status"] == "recovered"]
    n = len(rows)
    recovered = statuses.count("recovered")
    censored = statuses.count("censored")
    na = statuses.count("not_applicable")
    return {
        f"{key}_recovered": str(recovered),
        f"{key}_censored": str(censored),
        f"{key}_na": str(na),
        f"{key}_censoring_rate": _f(censored / n if n else float("nan")),
        f"{key}_mean_delay": _f(np.mean(delays)) if delays else "n/a",
    }


def aggregate_e4(cfg) -> None:
    _need_analysis()
    seed_rows = []
    grouped: dict[tuple[str, str], list[dict]] = {}
    runs: dict[tuple[str, str], list[dict]] = {}
    for scenario in E4_SCENARIOS:
        for algo in ("qlearn", "dyna", "dynaplus", "stdyna"):
            tag, overrides = _e4_overrides(algo)
            bucket = []
            run_bucket = []
            for seed in SEEDS:
                path = spec_path(_job(algo, tag, scenario, seed, 5, overrides, "final/e4"))
                run = load_run(path)
                row = _e4_seed_row(run, algo, scenario, seed)
                seed_rows.append(row)
                bucket.append(row)
                run_bucket.append(run)
            grouped[(scenario, algo)] = bucket
            runs[(scenario, algo)] = run_bucket
    write_csv(TABLES_DIR / "final_e4_seeds.csv", seed_rows)
    summary = []
    for scenario in E4_SCENARIOS:
        for algo in ("qlearn", "dyna", "dynaplus", "stdyna"):
            rows = grouped[(scenario, algo)]
            item = {"scenario": scenario, "algo": algo, "n": len(rows)}
            for key in (
                "primary_regret", "whole_regret", "median_primary", "clipped_primary",
                "online_return_post500", "death_post500", "planning_per_real", "wall_s",
                "rho_4000_5000", "return_4000_5000",
            ):
                mean, std = _mean_std(rows, key)
                item[key] = mean
                item[f"std_{key}"] = std
            item["n_alerts_mean"] = _f(np.mean([float(row["n_alerts"]) for row in rows]))
            item["n_alerts_max"] = str(max(int(row["n_alerts"]) for row in rows))
            for key in ("rec80", "rec85", "rec90"):
                item.update(_recovery_summary(rows, key))
            summary.append(item)
    write_csv(TABLES_DIR / "final_e4.csv", summary)
    _e4_tests(grouped)
    _e4_figures(cfg, runs)
    print("E4 adaptation")
    _print_csv(TABLES_DIR / "final_e4.csv")
    _print_csv(TABLES_DIR / "final_h1.csv")
    _print_csv(TABLES_DIR / "final_h2.csv")
    _print_csv(TABLES_DIR / "final_e4_tests.csv")


def _family(grouped, scenario: str, left: str, right: str, metric: str, alternative: str) -> dict:
    a = np.array([float(row[metric]) for row in grouped[(scenario, left)]])
    b = np.array([float(row[metric]) for row in grouped[(scenario, right)]])
    table = paired_table(a, b, alternative=alternative, names=(left, right))
    table["scenario"] = scenario
    table["metric"] = metric
    table["alternative"] = alternative
    return table


def _e4_tests(grouped) -> None:
    families = []
    for scenario in E4_SCENARIOS:
        for right, alternative in (("dyna", "less"), ("dynaplus", "less")):
            families.append(_family(grouped, scenario, "stdyna", right, "primary_regret", alternative))
    for family_name, right in (("dyna", "dyna"), ("dynaplus", "dynaplus")):
        subset = [row for row in families if row["right"] == right and row["scenario"] in H1_SCENARIOS]
        adjusted = holm_adjust(np.array([1.0 if str(row["identical"]) in ("True", "true") else float(row["p"]) for row in subset]))
        holm = {row["scenario"]: float(p) for row, p in zip(subset, adjusted)}
        for row in families:
            if row["right"] == right:
                row["p_holm"] = f"{holm[row['scenario']]:.6g}" if row["scenario"] in holm else ""
                row["family"] = f"stdyna_vs_{family_name}"
    write_csv(TABLES_DIR / "final_e4_tests.csv", families)
    h1_rows = []
    passes = []
    for scenario in H1_SCENARIOS:
        row = next(item for item in families if item["scenario"] == scenario and item["right"] == "dyna")
        identical = str(row["identical"]) in ("True", "true")
        lower = float(row["mean_left"]) < float(row["mean_right"])
        p_holm = float(row["p_holm"])
        ok = bool(lower and p_holm < 0.05 and not identical)
        passes.append(ok)
        h1_rows.append({
            "scenario": scenario,
            "mean_stdyna": row["mean_left"],
            "mean_dyna": row["mean_right"],
            "mean_diff": row["mean_diff"],
            "diff_lo": row["diff_lo"],
            "diff_hi": row["diff_hi"],
            "p": row["p"],
            "p_holm": row["p_holm"],
            "identical": row["identical"],
            "rank_biserial": row["rank_biserial"],
            "lower_mean": str(lower),
            "scenario_verdict": "PASS" if ok else "FAIL",
        })
    n_pass = int(sum(passes))
    overall = "PASS" if n_pass == 3 else "PARTIAL" if n_pass >= 1 else "FAIL"
    h1_rows.append({
        "scenario": "OVERALL",
        "mean_stdyna": "",
        "mean_dyna": "",
        "mean_diff": "",
        "diff_lo": "",
        "diff_hi": "",
        "p": "",
        "p_holm": "",
        "identical": "",
        "rank_biserial": "",
        "lower_mean": "",
        "scenario_verdict": overall,
    })
    write_csv(TABLES_DIR / "final_h1.csv", h1_rows)
    print(f"H1 {overall} ({n_pass}/3 of S1,S2,S4)")
    s3 = next(item for item in families if item["scenario"] == "S3" and item["right"] == "dyna")
    print(
        f"S3 reported, not in H1: ST-Dyna {s3['mean_left']} Dyna-Q {s3['mean_right']} "
        f"diff {s3['mean_diff']} CI {s3['diff_lo']} {s3['diff_hi']} p {s3['p']} identical {s3['identical']}"
    )
    h2_metrics = []
    for metric, alternative in (("rho_4000_5000", "greater"), ("return_4000_5000", "greater")):
        h2_metrics.append(_family(grouped, "S1", "stdyna", "dynaplus", metric, alternative))
    adjusted = holm_adjust(np.array([
        1.0 if str(row["identical"]) in ("True", "true") else float(row["p"]) for row in h2_metrics
    ]))
    h2_rows = []
    oks = []
    for row, p_holm in zip(h2_metrics, adjusted):
        identical = str(row["identical"]) in ("True", "true")
        higher = float(row["mean_left"]) > float(row["mean_right"])
        ok = bool(higher and float(p_holm) < 0.05 and not identical)
        oks.append(ok)
        row["p_holm"] = f"{float(p_holm):.6g}"
        row["higher_mean"] = str(higher)
        row["metric_verdict"] = "PASS" if ok else "FAIL"
        h2_rows.append(row)
    h2_overall = "PASS" if all(oks) else "FAIL"
    h2_rows.append({
        "scenario": "S1",
        "metric": "OVERALL",
        "left": "stdyna",
        "right": "dynaplus",
        "mean_left": "",
        "mean_right": "",
        "mean_diff": "",
        "diff_lo": "",
        "diff_hi": "",
        "p": "",
        "identical": "",
        "rank_biserial": "",
        "n": "",
        "alternative": "",
        "p_holm": "",
        "higher_mean": "",
        "metric_verdict": h2_overall,
    })
    write_csv(TABLES_DIR / "final_h2.csv", h2_rows)
    print(f"H2 {h2_overall}")


def _e4_figures(cfg, runs) -> None:
    for scenario in E4_SCENARIOS:
        series = {algo: _stack(runs[(scenario, algo)]) for algo in ("qlearn", "dyna", "dynaplus", "stdyna")}
        plot_learning_curves(
            series,
            FIGURES_DIR / f"final_e4_{scenario}_curves.png",
            change_episode=CHANGE,
            title=f"E4 {scenario} seeds 0-9",
        )
        labels, means, lo, hi = [], [], [], []
        for algo in ("qlearn", "dyna", "dynaplus", "stdyna"):
            values = np.array([float(row["primary_regret"]) for row in _rows_from_runs(runs[(scenario, algo)], algo, scenario)])
            ci = bootstrap_mean_ci(values, resamples=10000, rng=np.random.default_rng(0))
            labels.append(algo)
            means.append(ci.mean)
            lo.append(ci.lo)
            hi.append(ci.hi)
        plot_bars_with_ci(
            labels, means, lo, hi,
            FIGURES_DIR / f"final_e4_{scenario}_regret_bars.png",
            ylabel="mean(1-rho) first 1000 post-change",
            title=f"E4 {scenario} primary regret",
        )
    _surprise_and_policy(cfg, runs)


def _rows_from_runs(run_list, algo: str, scenario: str) -> list[dict]:
    return [_e4_seed_row(run, algo, scenario, seed) for seed, run in zip(SEEDS, run_list)]


def _surprise_and_policy(cfg, runs) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    theta = 0.8
    for scenario in ("S1", "S4"):
        data = runs[(scenario, "stdyna")][0]
        f = np.asarray(data.get("f_by_episode", []), dtype=float)
        b = np.asarray(data.get("b_by_episode", []), dtype=float)
        if f.size == 0:
            print(f"no surprise trace for {scenario} seed 0")
            continue
        fig, ax = plt.subplots(figsize=(7.2, 3.6))
        ep = np.arange(f.size)
        ax.plot(ep, f, label="f")
        ax.plot(ep, b, label="b")
        ax.axhline(theta, color="k", ls=":", label="theta")
        ax.axvline(CHANGE, color="k", ls="--", label="change")
        starts = np.asarray(data.get("alert_start_episode", []), dtype=int)
        ends = np.asarray(data.get("alert_end_episode", []), dtype=int)
        for start, end in zip(starts, ends):
            right = int(end) if int(end) >= 0 else int(f.size - 1)
            ax.axvspan(int(start), right, color="C3", alpha=0.15)
        ax.set_xlabel("episode")
        ax.set_ylabel("surprise EMA")
        ax.legend(fontsize=8)
        ax.set_title(f"ST-Dyna {scenario} seed 0")
        path = FIGURES_DIR / f"final_e4_{scenario}_surprise_seed0.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.tight_layout()
        fig.savefig(path, dpi=150)
        plt.close(fig)
    data = runs[("S1", "stdyna")][0]
    model = scenario_model("S1", cfg)
    slices = [tuple(item) for item in cfg.analysis.value_slices]

    class _Pol:
        def __init__(self, policy, values):
            self.policy = np.asarray(policy)
            self.V = np.asarray(values, dtype=np.float64)

    before_q = np.asarray(data["Q_at_change"], dtype=np.float64)
    after_q = np.asarray(data["Q"], dtype=np.float64)
    plot_value_policy(
        model, _Pol(data["policy_at_change"], before_q.max(axis=1)), slices,
        "ST-Dyna S1 seed 0 policy before the change",
        FIGURES_DIR / "final_e4_S1_policy_before_seed0.png", 150, changes=((2, 2),),
    )
    plot_value_policy(
        model, _Pol(data["policy_final"], after_q.max(axis=1)), slices,
        "ST-Dyna S1 seed 0 policy after the change",
        FIGURES_DIR / "final_e4_S1_policy_after_seed0.png", 150, changes=((2, 2),),
    )


def aggregate_e5() -> None:
    _need_analysis()
    grouped = {}
    seed_rows = []
    for algo in ("dyna", "stdyna"):
        tag, overrides = _e4_overrides(algo)
        rows = []
        for seed in SEEDS:
            path = spec_path(_job(algo, tag, "S0", seed, 5, overrides, "final/e5"))
            run = load_run(path)
            ep, rho = run["eval_episode"], run["eval_rho"]
            alerts = int(run["n_alerts"])
            row = {
                "algo": algo,
                "seed": seed,
                "rho_4000_5000": _f(mean_rho_window(ep, rho, 4000, 5000)),
                "rho_9000_10000": _f(mean_rho_window(ep, rho, 9000, 10000)),
                "n_alerts": str(alerts),
            }
            rows.append(row)
            seed_rows.append(row)
        grouped[algo] = rows
    write_csv(TABLES_DIR / "final_e5_seeds.csv", seed_rows)
    st_alerts = np.array([int(row["n_alerts"]) for row in grouped["stdyna"]], dtype=np.float64)
    summary = [{
        "algo": "stdyna",
        "n": len(st_alerts),
        "alerts_mean": _f(np.mean(st_alerts)),
        "alerts_max": str(int(np.max(st_alerts))),
        "fraction_zero_alerts": _f(np.mean(st_alerts == 0)),
    }]
    h3_rows = []
    oks = []
    for metric in ("rho_4000_5000", "rho_9000_10000"):
        left = np.array([float(row[metric]) for row in grouped["stdyna"]])
        right = np.array([float(row[metric]) for row in grouped["dyna"]])
        table = paired_table(left, right, alternative="two-sided", names=("stdyna", "dyna"))
        table["metric"] = metric
        inside = float(table["diff_lo"]) >= -0.02 and float(table["diff_hi"]) <= 0.02
        table["inside_pm_0.02"] = str(bool(inside))
        table["window_verdict"] = "PASS" if inside else "FAIL"
        oks.append(bool(inside))
        h3_rows.append(table)
    overall = "PASS" if all(oks) else "FAIL"
    h3_rows.append({
        "left": "stdyna",
        "right": "dyna",
        "metric": "OVERALL",
        "mean_left": "",
        "mean_right": "",
        "mean_diff": "",
        "diff_lo": "",
        "diff_hi": "",
        "p": "",
        "identical": "",
        "rank_biserial": "",
        "n": "",
        "inside_pm_0.02": "",
        "window_verdict": overall,
    })
    write_csv(TABLES_DIR / "final_e5.csv", summary)
    write_csv(TABLES_DIR / "final_h3.csv", h3_rows)
    print("E5 control")
    _print_csv(TABLES_DIR / "final_e5.csv")
    _print_csv(TABLES_DIR / "final_h3.csv")
    print(f"H3 {overall}")


def aggregate_co1() -> None:
    _need_analysis()
    base_path = TABLES_DIR / "e8_baselines_exact.csv"
    base_lines = [
        line for line in base_path.read_text(encoding="utf-8").splitlines()
        if line and not line.startswith("#")
    ]
    baselines = list(csv.DictReader(base_lines))
    methods = ("qlearn", "dyna", "dynaplus", "stdyna")
    base_names = ("astar_static", "astar_replan", "imitation_unrestricted", "battery_blind")
    out = []
    for scenario in ("S1", "S2", "S3", "S4"):
        for algo in methods:
            rhos = []
            tag, overrides = _e4_overrides(algo)
            for seed in SEEDS:
                run = load_run(spec_path(_job(algo, tag, scenario, seed, 5, overrides, "final/e4")))
                rhos.append(float(rho_at(run["eval_episode"], run["eval_rho"], 10000)))
            out.append({
                "scenario": scenario,
                "method": algo,
                "rho": _f(float(np.median(rhos))),
                "kind": "median_across_seeds_at_episode_10000",
            })
        for name in base_names:
            match = next(row for row in baselines if row["scenario"] == scenario and row["baseline"] == name)
            out.append({
                "scenario": scenario,
                "method": name,
                "rho": f"{float(match['rho']):.6f}",
                "kind": "exact_policy",
            })
    write_csv(TABLES_DIR / "final_co1.csv", out)
    _co1_bars(out)
    print("Part 6 RL versus non-RL (median rho at episode 10000 next to exact baselines)")
    _print_csv(TABLES_DIR / "final_co1.csv")
    _print_co1_paragraph(out)


def _co1_bars(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenarios = ("S1", "S2", "S3", "S4")
    methods = (
        "qlearn", "dyna", "dynaplus", "stdyna",
        "astar_static", "astar_replan", "imitation_unrestricted", "battery_blind",
    )
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    x = np.arange(len(scenarios))
    width = 0.1
    for i, method in enumerate(methods):
        vals = []
        for scenario in scenarios:
            match = next(row for row in rows if row["scenario"] == scenario and row["method"] == method)
            vals.append(float(match["rho"]))
        ax.bar(x + (i - 3.5) * width, vals, width, label=method)
    ax.set_xticks(x)
    ax.set_xticklabels(scenarios)
    ax.set_ylabel("exact rho")
    ax.set_title("Episode-10000 RL median rho and exact non-RL policies")
    ax.legend(fontsize=7, ncol=4)
    fig.tight_layout()
    path = FIGURES_DIR / "final_co1_bars.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _print_co1_paragraph(rows: list[dict]) -> None:
    rl = ("qlearn", "dyna", "dynaplus", "stdyna")
    lines = []
    for scenario in ("S1", "S2", "S3", "S4"):
        replan = float(next(row["rho"] for row in rows if row["scenario"] == scenario and row["method"] == "astar_replan"))
        beats = []
        loses = []
        for method in rl:
            rho = float(next(row["rho"] for row in rows if row["scenario"] == scenario and row["method"] == method))
            if replan > rho:
                beats.append(f"{method} {rho:.6f}")
            else:
                loses.append(f"{method} {rho:.6f}")
        lines.append(
            f"{scenario}: A*-replan rho {replan:.6f} is higher than {', '.join(beats) if beats else 'none'}"
            f" and is not higher than {', '.join(loses) if loses else 'none'}."
        )
    text = " ".join(lines)
    print(text)
    (TABLES_DIR / "final_co1_paragraph.txt").write_text(text + "\n", encoding="utf-8")


def _print_csv(path: Path) -> None:
    print(f"--- {path.name} ---")
    print(path.read_text(encoding="utf-8"), end="" if path.read_text(encoding="utf-8").endswith("\n") else "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Final-stage 10-seed sweeps")
    add_sweep_args(parser)
    parser.add_argument(
        "--part",
        default="all",
        choices=("e2", "e3", "e4", "e5", "tables", "reproduce", "co1", "all"),
    )
    args = parser.parse_args()
    ensure_dirs()
    cfg = load_config()
    workers = resolve_workers(args.workers)
    print(f"cpu_count {os_cpu()}; workers {workers}", flush=True)
    if args.part in ("e2", "all"):
        _run(_e2_jobs(), args, "e2")
        if not args.runs_only:
            aggregate_e2(cfg)
            reproduce_e2(cfg, args)
    if args.part == "reproduce":
        reproduce_e2(cfg, args)
    if args.part in ("e3", "all"):
        _run(_e3_jobs(), args, "e3")
        if not args.runs_only:
            aggregate_e3(cfg)
    if args.part in ("e4", "all"):
        _run(_e4_jobs(), args, "e4")
        if not args.runs_only:
            aggregate_e4(cfg)
    if args.part in ("e5", "all"):
        _run(_e5_jobs(), args, "e5")
        if not args.runs_only:
            aggregate_e5()
    if args.part == "tables":
        aggregate_e2(cfg)
        aggregate_e3(cfg)
        aggregate_e4(cfg)
        aggregate_e5()
    if args.part in ("co1", "tables", "all"):
        aggregate_co1()
    if args.part == "tables":
        return 0
    return 0


def os_cpu() -> int:
    import os
    return int(os.cpu_count() or 1)


if __name__ == "__main__":
    raise SystemExit(main())
