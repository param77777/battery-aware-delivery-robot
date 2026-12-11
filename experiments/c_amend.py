#!/usr/bin/env python
"""Amendment 1 runs: region radius, locality null, Dyna-Q / Dyna-Q+ kappa.

    python -u experiments/c_amend.py --family radius
    python -u experiments/c_amend.py --family kappa
    python -u experiments/c_amend.py --family s3
    python -u experiments/c_amend.py --family s2ref
    python -u experiments/c_amend.py --family report

Tuning seeds 100-109 only. S6 is tuning-only and is not an evaluation result.
The decision rule is docs/PREREGISTRATION.md Amendment 1. This script does not
touch evaluation seeds 0-29.

CSV header states the evaluation grid. Regret is eval_every * sum(1-rho) over
the first 1000 post-change episodes. mean(1-rho) is the mean of those same
eval points. Standard errors are the sample SD across the 10 seeds, divided
by sqrt(10).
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
from rlbot.env.robot_env import decode  # noqa: E402
from rlbot.metrics.curves import regret  # noqa: E402
from rlbot.metrics.reference import optimal_solution, scenario_model  # noqa: E402
from rlbot.paths import RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402
from rlbot.physics.dynamics import build_dynamics, scenario_params  # noqa: E402

RADII = ("none", "0", "1", "2")
RADIUS_SCENARIOS = ("S6", "S0", "S1", "S2", "S4")
LOCALITY_SCENARIOS = ("S1", "S2", "S4")
KAPPA_GRID = (0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03)
KAPPA_EXTRA = 0.00003
N_PAIRS = 2900
N_NULL = 1000
NULL_SEED = 20261005
CACHE = RAW_DIR / "stagec" / "camend"
TUNE_CACHE = RAW_DIR / "stagec" / "tune"
CHOSEN_PATH = TABLES_DIR / "c_amend_chosen.json"
YAML_PATH = ROOT / "configs" / "default.yaml"
HEADER = (
    "# eval_every=5; window=first 1000 post-change episodes; "
    "regret=eval_every*sum(1-rho) on eval points with change < t <= change+1000; "
    "mean_1_minus_rho=mean(1-rho) on those points; "
    "se is the sample standard error across seeds 100-109\n"
)


def _stem(algo: str, tag: str, scenario: str, seed: int) -> str:
    return f"{algo}__{tag}__{scenario}__seed{seed}"


def _path(algo: str, tag: str, scenario: str, seed: int) -> Path:
    return CACHE / f"{_stem(algo, tag, scenario, seed)}.npz"


def _atomic_savez(path: Path, **payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez(handle, **payload)
    os.replace(tmp, path)


def _base_overrides() -> dict:
    return {
        "n_planning": 20,
        "epsilon": 0.1,
        "epsilon_schedule": "fixed",
        "alpha": 0.1,
        "initial_q": 0.0,
    }


def _radius_tag(radius: str) -> str:
    return f"r{radius}"


def _stdyna_overrides(radius: str) -> dict:
    mode: str | int = "none" if radius == "none" else int(radius)
    return {
        **_base_overrides(),
        "theta": 0.8,
        "kappa": 0.01,
        "boost_decay_episodes": 100,
        "local_radius": mode,
    }


def _job(spec: dict) -> str:
    path = _path(spec["algo"], spec["tag"], spec["scenario"], spec["seed"])
    if path.exists():
        return f"{path.name} (cached)"
    t0 = time.perf_counter()
    res = run_learning(
        spec["algo"],
        spec["overrides"],
        spec["scenario"],
        spec["seed"],
        spec["episodes"],
        spec["eval_every"],
        change_episode=spec["change_episode"],
        visit_probe=bool(spec.get("visit_probe", False)),
    )
    wall = time.perf_counter() - t0
    regions = res.get("alert_regions", [])
    payload = {
        "eval_episode": res["eval_episode"],
        "eval_rho": res["eval_rho"],
        "episodes_run": res["episodes_run"],
        "n_alerts": int(res.get("n_alerts", 0)),
        "alert_start_episode": res.get("alert_start_episode", np.zeros(0, dtype=np.int64)),
        "alert_region_size": res.get("alert_region_size", np.zeros(0, dtype=np.int64)),
        "f_by_episode": res.get("f_by_episode", np.zeros(0, dtype=np.float64)),
        "b_by_episode": res.get("b_by_episode", np.zeros(0, dtype=np.float64)),
        "z_mean_by_episode": res.get("z_mean_by_episode", np.zeros(0, dtype=np.float64)),
        "fb_by_episode": res.get("fb_by_episode", np.zeros(0, dtype=np.float64)),
        "enter_30": int(res.get("enter_30", -1)),
        "try_right": int(res.get("try_right", -1)),
        "first_enter_ep": int(res.get("first_enter_ep", -1)),
        "first_try_ep": int(res.get("first_try_ep", -1)),
        "wall": wall,
        "n_region_lists": len(regions),
    }
    for i, region in enumerate(regions):
        payload[f"region_{i}"] = np.asarray(region, dtype=np.int64)
    _atomic_savez(path, **payload)
    return f"{path.name} {wall:7.1f}s"


def _done(spec: dict) -> bool:
    return _path(spec["algo"], spec["tag"], spec["scenario"], spec["seed"]).exists()


def _make_jobs(cfg, *, algo: str, tag: str, scenarios: tuple[str, ...], overrides: dict, probe: bool) -> list[dict]:
    seeds = [int(s) for s in cfg.seeds.tuning]
    episodes = int(cfg.scenarios.total_episodes)
    eval_every = int(cfg.metrics.eval_every_episodes)
    change = int(cfg.scenarios.change_episode)
    jobs = []
    for scenario in scenarios:
        for seed in seeds:
            jobs.append({
                "algo": algo,
                "tag": tag,
                "scenario": scenario,
                "seed": int(seed),
                "episodes": episodes,
                "eval_every": eval_every,
                "change_episode": change,
                "overrides": dict(overrides),
                "visit_probe": probe and scenario == "S2",
            })
    return jobs


def _load(path: Path) -> dict:
    data = np.load(path)
    return {key: data[key] for key in data.files}


def _window_gap(ep, rho, change: int, window: int) -> np.ndarray:
    ep = np.asarray(ep)
    rho = np.asarray(rho, dtype=np.float64)
    mask = (ep > int(change)) & (ep <= int(change) + int(window))
    return 1.0 - rho[mask]


def _se(values: list[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        return float("nan")
    return float(arr.std(ddof=1) / np.sqrt(arr.size))


def _false_alerts(starts: np.ndarray, *, warmup: int, change: int, scenario: str) -> int:
    if starts.size == 0:
        return 0
    if scenario == "S0":
        return int(np.sum(starts >= warmup))
    return int(np.sum((starts >= warmup) & (starts < change)))


def _first_post(starts: np.ndarray, change: int) -> int | None:
    post = np.flatnonzero(np.asarray(starts) >= int(change))
    if post.size == 0:
        return None
    return int(post[0])


def _cells_of(states: np.ndarray, n_levels: int, n_carry: int) -> int:
    if states.size == 0:
        return 0
    cells = []
    for state in states.tolist():
        if int(state) < 0:
            continue
        cell, _b, _c = decode(int(state), n_levels=n_levels, n_carry=n_carry)
        cells.append(cell)
    return len(set(cells))


def _summarise_curve(data: dict, *, change: int, window: int, eval_every: int) -> tuple[float, float]:
    gap = _window_gap(data["eval_episode"], data["eval_rho"], change, window)
    if gap.size == 0:
        return float("nan"), float("nan")
    regret_value = regret(
        data["eval_episode"], data["eval_rho"],
        start_episode=change, window_episodes=window, eval_every=eval_every,
    )
    return float(regret_value), float(gap.mean())


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        handle.write(HEADER)
        if not rows:
            return
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _run_family(name: str, jobs: list[dict], workers: int, chunk: int) -> bool:
    pending = [job for job in jobs if not _done(job)]
    print(f"{name}: {len(jobs)} jobs, {len(pending)} missing, workers {workers}", flush=True)
    if not pending:
        return False
    _results, remaining = run_jobs(_job, jobs, workers=workers, chunk=chunk, is_done=_done, label="run")
    return remaining


def _stale_ids(scenario: str, cfg) -> np.ndarray:
    gamma = float(cfg.dp.gamma)
    s0 = optimal_solution("S0", gamma, cfg)
    post = optimal_solution(scenario, gamma, cfg)
    model = scenario_model(scenario, cfg)
    policy = frozen_policy(s0.policy, scenario_model("S0", cfg).reachable, post.policy, "defaults")
    ids, stale = stale_mask(model, policy, post.near_ties)
    return np.asarray(ids[stale], dtype=np.int64)


def _csv_n_stale(scenario: str) -> int | None:
    path = TABLES_DIR / "dp_stale_locality.csv"
    with path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["scenario"] == scenario and row["version"] == "defaults" and row["subset"] == "all":
                return int(row["n_stale"])
    return None


def _null_coverage(n_pairs: int, stale: np.ndarray, rng: np.random.Generator) -> float:
    """Mean fraction of stale states hit by a uniform random pair-set of this size."""
    if stale.size == 0 or n_pairs <= 0:
        return 0.0
    n_pairs = min(int(n_pairs), N_PAIRS)
    hits = np.empty(N_NULL, dtype=np.float64)
    stale_list = stale.astype(np.int64)
    for i in range(N_NULL):
        drawn = rng.choice(N_PAIRS, size=n_pairs, replace=False)
        covered = np.unique(drawn // 5)
        hits[i] = float(np.isin(stale_list, covered).mean())
    return float(hits.mean())


def _dynaplus_cached(kappa: float, seed: int) -> Path | None:
    tag = f"dynaplus_kappa_{kappa:g}"
    path = TUNE_CACHE / f"dynaplus__{tag}__seed{seed}.npz"
    if path.exists():
        return path
    alt = _path("dynaplus", tag, "S6", seed)
    return alt if alt.exists() else None


def _load_kappa_curve(kappa: float, seed: int) -> dict | None:
    if kappa == 0.0:
        path = _path("dyna", "dyna", "S6", seed)
        return _load(path) if path.exists() else None
    cached = _dynaplus_cached(kappa, seed)
    if cached is None:
        return None
    return _load(cached)


def _kappa_jobs(cfg, kappa: float) -> list[dict]:
    if kappa == 0.0:
        return _make_jobs(
            cfg, algo="dyna", tag="dyna", scenarios=("S6",),
            overrides=_base_overrides(), probe=False,
        )
    tag = f"dynaplus_kappa_{kappa:g}"
    return _make_jobs(
        cfg, algo="dynaplus", tag=tag, scenarios=("S6",),
        overrides={**_base_overrides(), "kappa": float(kappa)}, probe=False,
    )


def _missing_kappa(cfg, kappa: float) -> list[dict]:
    if kappa in (0.003, 0.01, 0.03):
        seeds = [int(s) for s in cfg.seeds.tuning]
        missing = []
        for seed in seeds:
            if _dynaplus_cached(kappa, seed) is None:
                missing.extend([job for job in _kappa_jobs(cfg, kappa) if job["seed"] == seed])
        return missing
    return [job for job in _kappa_jobs(cfg, kappa) if not _done(job)]


def family_radius(cfg, workers: int, chunk: int) -> int:
    remaining = False
    for scenario in RADIUS_SCENARIOS:
        for radius in RADII:
            jobs = _make_jobs(
                cfg, algo="stdyna", tag=_radius_tag(radius), scenarios=(scenario,),
                overrides=_stdyna_overrides(radius), probe=True,
            )
            if _run_family(f"radius {radius} {scenario}", jobs, workers, chunk):
                remaining = True
                if chunk:
                    return MORE_WORK_EXIT_CODE
    return MORE_WORK_EXIT_CODE if remaining else 0


def family_kappa(cfg, workers: int, chunk: int) -> int:
    jobs = _kappa_jobs(cfg, 0.0)
    if _run_family("plain Dyna-Q S6", jobs, workers, chunk):
        return MORE_WORK_EXIT_CODE
    for kappa in KAPPA_GRID:
        missing = _missing_kappa(cfg, kappa)
        if not missing:
            print(f"kappa {kappa:g}: cached", flush=True)
            continue
        if _run_family(f"dynaplus kappa {kappa:g}", missing, workers, chunk):
            return MORE_WORK_EXIT_CODE
    rows = _kappa_rows(cfg)
    if not rows or any(row["n_seeds_done"] != row["n_seeds"] for row in rows if row["kappa"] != ""):
        print("kappa grid incomplete", flush=True)
        return MORE_WORK_EXIT_CODE
    best = min(rows, key=lambda row: float(row["mean_regret_first1000"]))
    lowest = min(float(row["kappa"]) for row in rows)
    if abs(float(best["kappa"]) - lowest) <= 1e-15:
        extra = _missing_kappa(cfg, KAPPA_EXTRA)
        print(f"best kappa is the lowest ({lowest:g}); running {KAPPA_EXTRA:g}", flush=True)
        if extra and _run_family(f"dynaplus kappa {KAPPA_EXTRA:g}", extra, workers, chunk):
            return MORE_WORK_EXIT_CODE
    return 0


def _iter_radius_files(cfg, radius: str, scenario: str):
    for seed in cfg.seeds.tuning:
        path = _path("stdyna", _radius_tag(radius), scenario, int(seed))
        if not path.exists():
            return None
    return [
        (int(seed), _load(_path("stdyna", _radius_tag(radius), scenario, int(seed))))
        for seed in cfg.seeds.tuning
    ]


def _kappa_rows(cfg) -> list[dict]:
    change = int(cfg.scenarios.change_episode)
    window = int(cfg.metrics.regret_window_episodes)
    eval_every = int(cfg.metrics.eval_every_episodes)
    values = list(KAPPA_GRID)
    if all(_load_kappa_curve(KAPPA_EXTRA, int(seed)) is not None for seed in cfg.seeds.tuning):
        values = [KAPPA_EXTRA, *values]
    rows = []
    dyna_regrets = []
    dyna_gaps = []
    dyna_ok = all(_load_kappa_curve(0.0, int(seed)) is not None for seed in cfg.seeds.tuning)
    if dyna_ok:
        for seed in cfg.seeds.tuning:
            data = _load_kappa_curve(0.0, int(seed))
            regret_value, gap = _summarise_curve(data, change=change, window=window, eval_every=eval_every)
            dyna_regrets.append(regret_value)
            dyna_gaps.append(gap)
        rows.append({
            "eval_every": eval_every,
            "window": f"first_{window}_post_change",
            "algo": "dyna",
            "kappa": 0.0,
            "n_seeds": 10,
            "n_seeds_done": 10,
            "mean_regret_first1000": f"{float(np.mean(dyna_regrets)):.6f}",
            "se_regret": f"{_se(dyna_regrets):.6f}",
            "mean_1_minus_rho": f"{float(np.mean(dyna_gaps)):.6f}",
            "se_1_minus_rho": f"{_se(dyna_gaps):.6f}",
            "note": "plain Dyna-Q reference; kappa 0 is not Dyna-Q+",
        })
    for kappa in values:
        regrets = []
        gaps = []
        done = 0
        for seed in cfg.seeds.tuning:
            data = _load_kappa_curve(float(kappa), int(seed))
            if data is None:
                continue
            done += 1
            regret_value, gap = _summarise_curve(data, change=change, window=window, eval_every=eval_every)
            regrets.append(regret_value)
            gaps.append(gap)
        row = {
            "eval_every": eval_every,
            "window": f"first_{window}_post_change",
            "algo": "dynaplus",
            "kappa": float(kappa),
            "n_seeds": 10,
            "n_seeds_done": done,
            "mean_regret_first1000": "",
            "se_regret": "",
            "mean_1_minus_rho": "",
            "se_1_minus_rho": "",
            "note": "",
        }
        if done == 10:
            row["mean_regret_first1000"] = f"{float(np.mean(regrets)):.6f}"
            row["se_regret"] = f"{_se(regrets):.6f}"
            row["mean_1_minus_rho"] = f"{float(np.mean(gaps)):.6f}"
            row["se_1_minus_rho"] = f"{_se(gaps):.6f}"
        rows.append(row)
    return rows


def _select_kappa(rows: list[dict]) -> dict:
    plus = [row for row in rows if row["algo"] == "dynaplus" and row["mean_regret_first1000"] != ""]
    if len(plus) < len(KAPPA_GRID):
        raise SystemExit("refusing to select Dyna-Q+ kappa; the grid is incomplete")
    best = min(plus, key=lambda row: float(row["mean_regret_first1000"]))
    band = float(best["mean_regret_first1000"]) + float(best["se_regret"])
    near = [row for row in plus if float(row["mean_regret_first1000"]) <= band + 1e-9]
    chosen = min(near, key=lambda row: float(row["kappa"]))
    dyna = next((row for row in rows if row["algo"] == "dyna" and row["mean_regret_first1000"] != ""), None)
    note = (
        f"selected kappa {chosen['kappa']} "
        f"(lowest regret {best['mean_regret_first1000']}, "
        f"within 1 SE band {band:.6f}; smaller kappa preferred)"
    )
    if dyna is not None and abs(float(chosen["kappa"]) - min(float(row["kappa"]) for row in plus)) <= 1e-15:
        note += "; no better than plain Dyna-Q on S6" if float(chosen["mean_regret_first1000"]) >= float(dyna["mean_regret_first1000"]) - float(chosen["se_regret"]) else ""
        if "no better" not in note and float(chosen["kappa"]) <= min(KAPPA_GRID):
            # still say it when the selected value is the bottom of the grid and the gap is inside the noise
            gap = float(dyna["mean_regret_first1000"]) - float(chosen["mean_regret_first1000"])
            if gap <= float(chosen["se_regret"]):
                note += "; no better than plain Dyna-Q on S6"
    chosen = dict(chosen)
    chosen["selection_note"] = note
    return chosen


def _select_radius(cfg) -> tuple[list[dict], str, str]:
    change = int(cfg.scenarios.change_episode)
    window = int(cfg.metrics.regret_window_episodes)
    eval_every = int(cfg.metrics.eval_every_episodes)
    warmup = int(cfg.st_dyna.warmup_episodes)
    n_levels = int(cfg.battery.n_levels)
    n_carry = int(cfg.env.n_carry)
    rows = []
    for radius in RADII:
        s6 = _iter_radius_files(cfg, radius, "S6")
        s0 = _iter_radius_files(cfg, radius, "S0")
        if s6 is None or s0 is None:
            raise SystemExit(f"radius {radius} S6/S0 runs are missing")
        regrets, gaps, fas, pairs, cells = [], [], [], [], []
        for (_seed, data), (_seed0, data0) in zip(s6, s0):
            regret_value, gap = _summarise_curve(data, change=change, window=window, eval_every=eval_every)
            regrets.append(regret_value)
            gaps.append(gap)
            starts0 = np.asarray(data0["alert_start_episode"], dtype=np.int64)
            fas.append(_false_alerts(starts0, warmup=warmup, change=change, scenario="S0"))
            starts = np.asarray(data["alert_start_episode"], dtype=np.int64)
            sizes = np.asarray(data["alert_region_size"], dtype=np.int64)
            index = _first_post(starts, change)
            if index is None or sizes.size <= index:
                pairs.append(0)
                cells.append(0)
            else:
                pairs.append(int(sizes[index]))
                key = f"region_{index}"
                region = np.asarray(data[key], dtype=np.int64) if key in data else np.zeros(0, dtype=np.int64)
                cells.append(_cells_of(region, n_levels, n_carry))
        rows.append({
            "eval_every": eval_every,
            "window": f"first_{window}_post_change",
            "radius": radius,
            "n_seeds": 10,
            "mean_regret_first1000": float(np.mean(regrets)),
            "se_regret": _se(regrets),
            "mean_1_minus_rho": float(np.mean(gaps)),
            "se_1_minus_rho": _se(gaps),
            "mean_s0_false_alerts": float(np.mean(fas)),
            "max_s0_false_alerts": int(np.max(fas)),
            "mean_R_pairs": float(np.mean(pairs)),
            "mean_R_cells": float(np.mean(cells)),
        })
    finite = [row for row in rows if np.isfinite(row["mean_regret_first1000"])]
    minimum = min(row["mean_regret_first1000"] for row in finite)
    band = minimum * 1.05
    reason = (
        f"minimum mean S6 first-1000 regret {minimum:.6f}; "
        f"5% band <= {band:.6f}; S0 false alerts must be <= 2 on every run"
    )
    eligible = [
        row for row in rows
        if row["max_s0_false_alerts"] <= 2 and row["mean_regret_first1000"] <= band + 1e-9
    ]
    if not eligible:
        selected = "none"
        reason += "; NO radius met both constraints"
    else:
        selected = eligible[0]["radius"]
        reason += f"; selected smallest region {selected}"
    return rows, selected, reason


def _locality_rows(cfg) -> tuple[list[dict], str]:
    n_levels = int(cfg.battery.n_levels)
    n_carry = int(cfg.env.n_carry)
    change = int(cfg.scenarios.change_episode)
    rng = np.random.default_rng(NULL_SEED)
    rows = []
    lines = [
        "Locality null: 1000 uniform random regions with the same number of pairs, "
        f"drawn from {N_PAIRS} pairs. RNG seed {NULL_SEED}. "
        "Observed coverage is the fraction of exact stale states inside R at the first post-change alert. "
        "Lift = observed / null mean. A lift near 1 is what a random region of that size produces.\n"
    ]
    supported_any = False
    withheld = []
    for scenario in LOCALITY_SCENARIOS:
        stale = _stale_ids(scenario, cfg)
        expected = _csv_n_stale(scenario)
        if expected is None or int(stale.size) != expected:
            raise SystemExit(
                f"stale count for {scenario} is {stale.size}, dp_stale_locality.csv defaults/all is {expected}"
            )
        for radius in RADII:
            loaded = _iter_radius_files(cfg, radius, scenario)
            if loaded is None:
                raise SystemExit(f"missing {scenario} radius {radius}")
            observed_vals = []
            null_vals = []
            pair_vals = []
            for _seed, data in loaded:
                starts = np.asarray(data["alert_start_episode"], dtype=np.int64)
                sizes = np.asarray(data["alert_region_size"], dtype=np.int64)
                index = _first_post(starts, change)
                if index is None:
                    continue
                key = f"region_{index}"
                region = np.asarray(data[key], dtype=np.int64) if key in data else np.zeros(0, dtype=np.int64)
                n_pairs = int(sizes[index]) if sizes.size > index else 0
                observed = float(np.isin(stale, region).mean()) if stale.size else float("nan")
                null_mean = _null_coverage(n_pairs, stale, rng)
                observed_vals.append(observed)
                null_vals.append(null_mean)
                pair_vals.append(n_pairs)
            if not observed_vals:
                obs = null_mean = lift = float("nan")
                n_det = 0
                verdict = "no post-change alert; locality not supported"
                withheld.append(f"{scenario} r={radius}")
            else:
                obs = float(np.mean(observed_vals))
                null_mean = float(np.mean(null_vals))
                lift = float(obs / null_mean) if null_mean > 0 else float("nan")
                n_det = len(observed_vals)
                if np.isfinite(lift) and lift > 1.0 and obs > null_mean:
                    verdict = "lift above 1 on the detected seeds"
                    supported_any = True
                else:
                    verdict = "locality not supported"
                    withheld.append(f"{scenario} r={radius}")
            rows.append({
                "eval_every": int(cfg.metrics.eval_every_episodes),
                "window": "R at first post-change alert",
                "scenario": scenario,
                "radius": radius,
                "n_detected": n_det,
                "n_stale_checked_against_csv": int(stale.size),
                "mean_R_pairs": "" if not pair_vals else f"{float(np.mean(pair_vals)):.3f}",
                "observed_stale_coverage": "" if not np.isfinite(obs) else f"{obs:.6f}",
                "null_mean": "" if not np.isfinite(null_mean) else f"{null_mean:.6f}",
                "lift": "" if not np.isfinite(lift) else f"{lift:.6f}",
                "verdict": verdict,
            })
            lines.append(
                f"{scenario} r={radius}: detected {n_det}/10  observed {rows[-1]['observed_stale_coverage'] or 'n/a'}  "
                f"null {rows[-1]['null_mean'] or 'n/a'}  lift {rows[-1]['lift'] or 'n/a'}  {verdict}\n"
            )
    if withheld:
        lines.append(
            "LOCALITY CLAIM WITHHELD. The numbers do not support "
            "\"re-explores only the affected area\".\n"
        )
    elif supported_any:
        lines.append("Locality is supported on every reported scenario that raised an alert.\n")
    return rows, "".join(lines)


def _upsert_yaml(updates: dict[str, dict[str, str]]) -> None:
    text = YAML_PATH.read_text(encoding="utf-8")
    for section, keys in updates.items():
        for key, value in keys.items():
            lines = text.splitlines(keepends=True)
            in_section = False
            replaced = False
            for i, line in enumerate(lines):
                stripped = line.split("#", 1)[0].rstrip()
                if stripped == f"{section}:":
                    in_section = True
                    continue
                if in_section and stripped and not line.startswith((" ", "\t")):
                    in_section = False
                if in_section and line.startswith(f"  {key}:"):
                    comment = ""
                    if "#" in line:
                        comment = "  #" + line.split("#", 1)[1].rstrip("\n")
                    newline = "\n" if line.endswith("\n") else ""
                    lines[i] = f"  {key}: {value}{comment}{newline}"
                    replaced = True
                    break
            if not replaced:
                inserted = False
                in_section = False
                last_in_section = None
                for i, line in enumerate(lines):
                    stripped = line.split("#", 1)[0].rstrip()
                    if stripped == f"{section}:":
                        in_section = True
                        last_in_section = i
                        continue
                    if in_section and stripped and not line.startswith((" ", "\t")):
                        break
                    if in_section and line.startswith((" ", "\t")) and stripped:
                        last_in_section = i
                if last_in_section is not None:
                    lines.insert(last_in_section + 1, f"  {key}: {value}\n")
                    inserted = True
                if not inserted:
                    lines.append(f"  {key}: {value}\n")
            text = "".join(lines)
    YAML_PATH.write_text(text, encoding="utf-8", newline="\n")


def _s3_arithmetic(cfg) -> str:
    base = build_dynamics(cfg, scenario_params("S0", cfg))
    aged = build_dynamics(cfg, scenario_params("S3", cfg))
    lines = ["S3 surprise arithmetic from the code's battery-drop probabilities.\n"]
    lines.append(
        f"S0 p_drop empty {base.p_drop_empty:.6f} loaded {base.p_drop_loaded:.6f} idle {base.p_drop_idle:.6f}\n"
    )
    lines.append(
        f"S3 p_drop empty {aged.p_drop_empty:.6f} loaded {aged.p_drop_loaded:.6f} idle {aged.p_drop_idle:.6f}\n"
    )

    def rise(p_old: float, p_new: float) -> float:
        if not 0.0 < p_old < 1.0:
            return float("nan")
        return float((p_new - p_old) * np.log((1.0 - p_old) / p_old))

    lines.append(
        "Bernoulli rise in expected -log p, predictor kept at the old drop probability: "
        f"empty {rise(base.p_drop_empty, aged.p_drop_empty):.6f} nats, "
        f"loaded {rise(base.p_drop_loaded, aged.p_drop_loaded):.6f} nats.\n"
    )
    old = scenario_model("S0", cfg)
    new = scenario_model("S3", cfg)
    clip = float(cfg.st_dyna.surprise_clip)
    rises = []
    n_levels = int(cfg.battery.n_levels)
    for state in range(old.n_states):
        if not old.reachable[state]:
            continue
        _cell, battery, _carry = decode(state, n_levels=n_levels, n_carry=2)
        if battery <= 0:
            continue
        for action in range(4):
            p_old = np.asarray(old.P[state, action], dtype=np.float64)
            p_new = np.asarray(new.P[state, action], dtype=np.float64)
            support = p_old > 0
            if not np.any(support):
                continue
            z = np.minimum(-np.log(np.maximum(p_old, 1e-300)), clip)
            before = float(p_old @ z)
            after = float(p_new @ z)
            rises.append(after - before)
    arr = np.asarray(rises, dtype=np.float64)
    lines.append(
        f"Full next-state surprise, p_hat = pre-change P, z = min(-log p_hat, {clip:g}), "
        f"mean rise over reachable move actions with battery > 0: {float(arr.mean()):.6f} nats "
        f"(n={arr.size}, median {float(np.median(arr)):.6f}).\n"
    )
    lines.append(f"theta = {float(cfg.st_dyna.theta):.3f}.\n")
    return "".join(lines)


def _s3_empirical(cfg, radius: str) -> str:
    change = int(cfg.scenarios.change_episode)
    loaded = _iter_radius_files(cfg, radius, "S3")
    if loaded is None:
        return "S3 empirical trace is not on disk yet.\n"
    pre_z, post_z, pre_fb, post_fb = [], [], [], []
    for _seed, data in loaded:
        z = np.asarray(data["z_mean_by_episode"], dtype=np.float64)
        fb = np.asarray(data["fb_by_episode"], dtype=np.float64)
        if z.size < change:
            continue
        pre_z.append(float(np.nanmean(z[:change])))
        post_z.append(float(np.nanmean(z[change:])))
        if fb.size >= change:
            pre_fb.append(float(np.nanmean(fb[:change])))
            post_fb.append(float(np.nanmean(fb[change:])))
    theta = float(cfg.st_dyna.theta)
    lines = [
        f"S3 empirical per-episode mean surprise, selected radius {radius}, seeds 100-109.\n"
    ]
    if not pre_z:
        lines.append("no z trace in the saved runs.\n")
        return "".join(lines)
    lines.append(
        f"mean z before change {float(np.mean(pre_z)):.6f} (se {_se(pre_z):.6f}); "
        f"after {float(np.mean(post_z)):.6f} (se {_se(post_z):.6f}); "
        f"rise {float(np.mean(post_z) - np.mean(pre_z)):.6f}.\n"
    )
    if pre_fb:
        after_fb = float(np.mean(post_fb))
        lines.append(
            f"mean (f-b) before {float(np.mean(pre_fb)):.6f} (se {_se(pre_fb):.6f}); "
            f"after {after_fb:.6f} (se {_se(post_fb):.6f}). "
            f"theta {theta:.3f}.\n"
        )
        if after_fb < theta:
            lines.append(
                f"VERDICT S3 empirical: post-change mean (f-b) is {after_fb:.6f}, "
                f"below theta {theta:.3f}, so this diffuse battery change does not cross the alert threshold.\n"
            )
        else:
            lines.append(
                f"VERDICT S3 empirical: post-change mean (f-b) is {after_fb:.6f}, "
                f"which is not below theta {theta:.3f}.\n"
            )
    return "".join(lines)


def _s3_verdict(text: str) -> str:
    # The verdict is attached by report() after both halves exist. This helper
    # only marks the comparison the amendment asked for: is the rise about 0.3 nat
    # and is post-change (f-b) below theta 0.8?
    return text


def _s2_rows(cfg, radius: str, kappa: float) -> tuple[list[dict], str]:
    specs = [
        ("stdyna", _radius_tag(radius), "S2"),
        ("dyna", "s2ref", "S2"),
        ("dynaplus", "s2ref", "S2"),
    ]
    # selected stdyna lives in the radius cache; references use s2ref tags
    rows = []
    lines = [
        "S2 shortcut probe: first 1000 post-change episodes. "
        "enter_(3,0) counts transitions into that cell. "
        "try_(2,0)_right counts chosen action Right from cell (2,0), before slip.\n"
    ]
    stdyna_enter = None
    dyna_enter = None
    stdyna_alerts = None
    paired_enter = None
    for algo, tag, scenario in (
        ("stdyna", _radius_tag(radius), "S2"),
        ("dyna", "s2ref", "S2"),
        ("dynaplus", "s2ref", "S2"),
    ):
        enters, tries, first_e, first_t, alerts = [], [], [], [], []
        missing = False
        for seed in cfg.seeds.tuning:
            path = _path(algo, tag, scenario, int(seed))
            if not path.exists():
                missing = True
                break
            data = _load(path)
            if "enter_30" not in data:
                missing = True
                break
            enters.append(int(data["enter_30"]))
            tries.append(int(data["try_right"]))
            first_e.append(int(data["first_enter_ep"]))
            first_t.append(int(data["first_try_ep"]))
            alerts.append(int(np.asarray(data["n_alerts"]).reshape(-1)[0]) if "n_alerts" in data else -1)
        if missing:
            rows.append({
                "algo": algo, "tag": tag, "n_seeds_done": 0, "mean_enter_30": "",
                "mean_try_right": "", "median_first_enter_ep": "", "median_first_try_ep": "",
            })
            lines.append(f"{algo}: missing\n")
            continue
        fe = [v for v in first_e if v >= 0]
        ft = [v for v in first_t if v >= 0]
        row = {
            "eval_every": int(cfg.metrics.eval_every_episodes),
            "window": "first_1000_post_change",
            "algo": algo,
            "tag": tag,
            "n_seeds_done": 10,
            "mean_enter_30": f"{float(np.mean(enters)):.3f}",
            "se_enter_30": f"{_se([float(v) for v in enters]):.3f}",
            "mean_try_right": f"{float(np.mean(tries)):.3f}",
            "se_try_right": f"{_se([float(v) for v in tries]):.3f}",
            "median_first_enter_ep": "" if not fe else f"{float(np.median(fe)):.1f}",
            "median_first_try_ep": "" if not ft else f"{float(np.median(ft)):.1f}",
            "n_seeds_entered": int(sum(v > 0 for v in enters)),
            "n_seeds_tried_right": int(sum(v > 0 for v in tries)),
            "mean_n_alerts": f"{float(np.mean(alerts)):.3f}" if alerts and min(alerts) >= 0 else "",
        }
        rows.append(row)
        lines.append(
            f"{algo}: enter (3,0) mean {row['mean_enter_30']} (se {row['se_enter_30']}), "
            f"seeds entered {row['n_seeds_entered']}/10, median first ep {row['median_first_enter_ep'] or 'n/a'}; "
            f"try (2,0)->right mean {row['mean_try_right']} (se {row['se_try_right']}), "
            f"seeds {row['n_seeds_tried_right']}/10, median first ep {row['median_first_try_ep'] or 'n/a'}"
            + (f"; alerts mean {row['mean_n_alerts']}\n" if row["mean_n_alerts"] != "" else "\n")
        )
        if algo == "stdyna":
            stdyna_enter = np.asarray(enters, dtype=np.float64)
            stdyna_alerts = alerts
        if algo == "dyna":
            dyna_enter = np.asarray(enters, dtype=np.float64)
    if stdyna_enter is not None and dyna_enter is not None:
        paired_enter = stdyna_enter - dyna_enter
    if stdyna_enter is None or dyna_enter is None:
        lines.append("VERDICT S2: incomplete.\n")
    elif stdyna_alerts is not None and all(v == 0 for v in stdyna_alerts):
        paired_mean = float(np.mean(paired_enter))
        paired_se = _se(paired_enter.tolist())
        within = abs(paired_mean) <= paired_se + 1e-9
        lines.append(
            "VERDICT S2: ST-Dyna raised 0 alerts on every seed, so the region, the forget step "
            "and the epsilon boost stayed off. It reduces to Dyna-Q on this scenario. "
            f"Paired enter_(3,0) difference (ST-Dyna minus Dyna-Q) is {paired_mean:.3f} "
            f"(se {paired_se:.3f})"
            + (", within 1 SE.\n" if within else ", larger than 1 SE; the means above are the record.\n")
        )
    else:
        lines.append(
            "VERDICT S2: ST-Dyna did alert on S2, so it did not reduce to Dyna-Q. "
            "See the enter and try counts above.\n"
        )
    lines.append(f"(Dyna-Q+ reference uses kappa {kappa:g}.)\n")
    return rows, "".join(lines)


def family_s3(cfg, workers: int, chunk: int) -> int:
    if not CHOSEN_PATH.exists():
        print("s3 requires c_amend_chosen.json from report")
        return 1
    chosen = json.loads(CHOSEN_PATH.read_text(encoding="utf-8"))
    radius = str(chosen["radius"])
    jobs = _make_jobs(
        cfg, algo="stdyna", tag=_radius_tag(radius), scenarios=("S3",),
        overrides=_stdyna_overrides(radius), probe=False,
    )
    if _run_family(f"S3 radius {radius}", jobs, workers, chunk):
        return MORE_WORK_EXIT_CODE
    return 0


def family_s2ref(cfg, workers: int, chunk: int) -> int:
    if not CHOSEN_PATH.exists():
        print("s2ref requires c_amend_chosen.json")
        return 1
    chosen = json.loads(CHOSEN_PATH.read_text(encoding="utf-8"))
    kappa = float(chosen["dynaplus_kappa"])
    jobs = _make_jobs(
        cfg, algo="dyna", tag="s2ref", scenarios=("S2",),
        overrides=_base_overrides(), probe=True,
    )
    jobs += _make_jobs(
        cfg, algo="dynaplus", tag="s2ref", scenarios=("S2",),
        overrides={**_base_overrides(), "kappa": kappa}, probe=True,
    )
    if _run_family("S2 Dyna-Q and Dyna-Q+ reference", jobs, workers, chunk):
        return MORE_WORK_EXIT_CODE
    return 0


def family_report(cfg) -> int:
    rows, selected, reason = _select_radius(cfg)
    printable = []
    for row in rows:
        printable.append({
            key: (f"{value:.6f}" if isinstance(value, float) else value)
            for key, value in row.items()
        })
    _write_csv(TABLES_DIR / "c_radius_tuning.csv", printable)
    text = ["Amendment 1 radius tuning on S6, seeds 100-109. S6 is not an evaluation result.\n", reason + "\n"]
    for row in printable:
        text.append(
            f"r={row['radius']}: regret {row['mean_regret_first1000']} (se {row['se_regret']})  "
            f"mean(1-rho) {row['mean_1_minus_rho']} (se {row['se_1_minus_rho']})  "
            f"S0 FA mean {row['mean_s0_false_alerts']} max {row['max_s0_false_alerts']}  "
            f"|R| pairs {row['mean_R_pairs']} cells {row['mean_R_cells']}\n"
        )
    text.append(f"SELECTED {selected}\n")
    (TABLES_DIR / "c_radius_tuning.txt").write_text("".join(text), encoding="utf-8", newline="\n")
    print("".join(text), end="")

    loc_rows, loc_text = _locality_rows(cfg)
    _write_csv(TABLES_DIR / "c_radius_null.csv", loc_rows)
    (TABLES_DIR / "c_radius_null.txt").write_text(loc_text, encoding="utf-8", newline="\n")
    print(loc_text, end="")

    kappa_rows = _kappa_rows(cfg)
    if any(row["mean_regret_first1000"] == "" for row in kappa_rows):
        print("kappa table incomplete; yaml not patched")
        _write_csv(TABLES_DIR / "c5_kappa_extension.csv", kappa_rows)
        return 1
    chosen_k = _select_kappa(kappa_rows)
    for row in kappa_rows:
        if row["algo"] == "dynaplus" and float(row["kappa"]) == float(chosen_k["kappa"]):
            row["note"] = chosen_k["selection_note"]
    _write_csv(TABLES_DIR / "c5_kappa_extension.csv", kappa_rows)
    ktext = ["Dyna-Q and Dyna-Q+ on S6, seeds 100-109. S6 is not an evaluation result.\n", chosen_k["selection_note"] + "\n"]
    for row in kappa_rows:
        ktext.append(
            f"{row['algo']} kappa {row['kappa']}: regret {row['mean_regret_first1000']} "
            f"(se {row['se_regret']})  mean(1-rho) {row['mean_1_minus_rho']} "
            f"(se {row['se_1_minus_rho']})\n"
        )
    (TABLES_DIR / "c5_kappa_extension.txt").write_text("".join(ktext), encoding="utf-8", newline="\n")
    print("".join(ktext), end="")

    arith = _s3_arithmetic(cfg)
    empirical = _s3_empirical(cfg, selected)
    s3 = arith + empirical
    # Verdict from the arithmetic rise and, when present, the empirical (f-b).
    if "mean rise" in arith:
        rise_line = [line for line in arith.splitlines() if "mean rise" in line][0]
        # pull the mean rise token after the colon phrase
        rise = float(rise_line.split("mean rise over")[1].split(":")[1].split("nats")[0])
        about = abs(rise - 0.3) <= 0.15
        s3 += (
            f"VERDICT S3 arithmetic: the full-state mean surprise rise is {rise:.6f} nats. "
            + ("The ~0.3 nat claim is confirmed. " if about else "The ~0.3 nat claim is not confirmed. ")
            + f"theta 0.8 is larger than this rise, so a threshold tuned on an S6 wall miss is consistent with missing this diffuse change.\n"
        )
    if "VERDICT S3 empirical" not in empirical and "mean (f-b) before" in empirical:
        s3 += "VERDICT S3 empirical: see the (f-b) line above against theta 0.8.\n"
    (TABLES_DIR / "c_s3_surprise_check.txt").write_text(s3, encoding="utf-8", newline="\n")
    print(s3, end="")

    s2_rows, s2_text = _s2_rows(cfg, selected, float(chosen_k["kappa"]))
    if s2_rows:
        _write_csv(TABLES_DIR / "c_s2_shortcut_probe.csv", s2_rows)
    (TABLES_DIR / "c_s2_shortcut_probe.txt").write_text(s2_text, encoding="utf-8", newline="\n")
    print(s2_text, end="")

    payload = {
        "radius": selected,
        "radius_reason": reason,
        "dynaplus_kappa": float(chosen_k["kappa"]),
        "dynaplus_note": chosen_k["selection_note"],
        "theta": 0.8,
        "stdyna_kappa": 0.01,
        "boost_decay_episodes": 100,
    }
    CHOSEN_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    _upsert_yaml({
        "st_dyna": {
            "region_mode": selected,
            "weak_global_bonus": "false",
            "weak_global_kappa": str(float(chosen_k["kappa"])),
        },
        "rl": {"kappa": str(float(chosen_k["kappa"]))},
    })
    print(f"patched configs/default.yaml region_mode={selected} rl.kappa={chosen_k['kappa']}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    add_sweep_args(parser)
    parser.add_argument(
        "--family",
        required=True,
        choices=("radius", "kappa", "s3", "s2ref", "report"),
    )
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    workers = resolve_workers(args.workers)
    if args.family == "radius":
        return family_radius(cfg, workers, int(args.chunk))
    if args.family == "kappa":
        return family_kappa(cfg, workers, int(args.chunk))
    if args.family == "s3":
        return family_s3(cfg, workers, int(args.chunk))
    if args.family == "s2ref":
        return family_s2ref(cfg, workers, int(args.chunk))
    return family_report(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
