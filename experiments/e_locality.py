#!/usr/bin/env python
"""Part 1.1: corrected locality nulls (stale-pair coverage + changed-pair P/R).

Prints the old pair-null (F1) beside the new cell/pair nulls. Copies the old
table to c_radius_null_OLDNULL.csv. Writes new verdicts to c_radius_null.csv.

    python -u experiments/e_locality.py
    python -u experiments/e_locality.py --workers 15 --chunk 20 --runs-only
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rlbot.agents.jobs import run_spec, spec_done  # noqa: E402
from rlbot.agents.sweep import MORE_WORK_EXIT_CODE, add_sweep_args, resolve_workers, run_jobs  # noqa: E402
from rlbot.analysis.changed import changed_pair_ids, decode_pair, encode_pair, stale_pairs  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.env.robot_env import decode  # noqa: E402
from rlbot.paths import RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402

RADII = ("none", "0", "1", "2")
SCENARIOS = ("S1", "S4")
N_NULL = 1000
NULL_SEED = 20261005
N_PAIRS = 2900
N_CELLS = 29
CAMEND = RAW_DIR / "stagec" / "camend"
OLD_CSV = TABLES_DIR / "c_radius_null.csv"
OLDNULL = TABLES_DIR / "c_radius_null_OLDNULL.csv"
NEW_CSV = TABLES_DIR / "c_radius_null.csv"
CHANGED_CSV = TABLES_DIR / "c_changed_pairs.csv"
HEADER = (
    "# corrected locality (Part 1.1). stale pairs = (s, pi*_S0(s)) at post-change "
    "reachable stale states. cell-aligned null (r>=0): random CELLS of the same "
    "count, all pairs of each cell. none: random pairs of the same count. "
    "1000 draws, RNG seed 20261005. locality supported only if observed exceeds "
    "the 97.5th percentile of the null; else not distinguishable from chance.\n"
)


def _stdyna_overrides(radius: str) -> dict:
    mode: str | int = "none" if radius == "none" else int(radius)
    return {
        "n_planning": 20, "epsilon": 0.1, "epsilon_schedule": "fixed", "alpha": 0.1,
        "initial_q": 0.0, "theta": 0.8, "kappa": 0.01, "boost_decay_episodes": 100,
        "local_radius": mode,
    }


def _camend_path(radius: str, scenario: str, seed: int) -> Path:
    return CAMEND / f"stdyna__r{radius}__{scenario}__seed{seed}.npz"


def _jobs(cfg) -> list[dict]:
    """Re-run only radius 'none' (pair identity is not recoverable from saved states)."""
    jobs = []
    for scenario in SCENARIOS:
        for seed in cfg.seeds.tuning:
            jobs.append({
                "algo": "stdyna",
                "tag": "loc_rnone",
                "scenario": scenario,
                "seed": int(seed),
                "episodes": int(cfg.scenarios.total_episodes),
                "eval_every": int(cfg.metrics.eval_every_episodes),
                "change_episode": int(cfg.scenarios.change_episode),
                "overrides": _stdyna_overrides("none"),
                "subdir": "stagee/locality",
            })
    return jobs


def _first_post(starts, change: int):
    post = np.flatnonzero(np.asarray(starts) >= int(change))
    if post.size == 0:
        return None
    return int(post[0])


def _cells_of_states(states: np.ndarray, n_levels: int, n_carry: int) -> np.ndarray:
    cells = []
    for state in np.asarray(states, dtype=np.int64).tolist():
        if int(state) < 0:
            continue
        cell, _b, _c = decode(int(state), n_levels=n_levels, n_carry=n_carry)
        cells.append(cell)
    return np.asarray(sorted(set(cells)), dtype=np.int64)


def _pairs_of_cells(cells: np.ndarray, cfg) -> np.ndarray:
    n_levels = int(cfg.battery.n_levels)
    n_carry = int(cfg.env.n_carry)
    n_actions = int(cfg.env.n_actions)
    out = []
    for cell in np.asarray(cells, dtype=np.int64).tolist():
        for battery in range(n_levels):
            for carry in range(n_carry):
                state = (int(cell) * n_levels + battery) * n_carry + carry
                for action in range(n_actions):
                    out.append(encode_pair(state, action, n_actions))
    return np.asarray(out, dtype=np.int64)


def _region_pairs_from_data(data, index: int, radius: str, cfg) -> np.ndarray | None:
    pair_key = f"region_pairs_{index}"
    if pair_key in data.files if hasattr(data, "files") else pair_key in data:
        return np.asarray(data[pair_key], dtype=np.int64)
    key = f"region_{index}"
    if key not in (data.files if hasattr(data, "files") else data):
        return None
    states = np.asarray(data[key], dtype=np.int64)
    if radius == "none":
        return None
    n_actions = int(cfg.env.n_actions)
    n_levels = int(cfg.battery.n_levels)
    n_carry = int(cfg.env.n_carry)
    cells = _cells_of_states(states, n_levels, n_carry)
    return _pairs_of_cells(cells, cfg)


def _load_npz(path: Path) -> dict:
    data = np.load(path)
    return {k: data[k] for k in data.files}


def _old_null_state_coverage(n_pairs: int, stale_states: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """F1: random PAIRS; a stale STATE is covered if ANY of its 5 actions is drawn."""
    hits = np.empty(N_NULL, dtype=np.float64)
    n_pairs = min(int(n_pairs), N_PAIRS)
    for i in range(N_NULL):
        drawn = rng.choice(N_PAIRS, size=n_pairs, replace=False)
        covered = np.unique(drawn // 5)
        hits[i] = float(np.isin(stale_states, covered).mean()) if stale_states.size else 0.0
    return hits


def _new_null_pairs(n_draw: int, radius: str, n_cells: int, rng: np.random.Generator, cfg) -> list[np.ndarray]:
    draws = []
    if radius == "none":
        n_draw = min(int(n_draw), N_PAIRS)
        for _ in range(N_NULL):
            draws.append(rng.choice(N_PAIRS, size=n_draw, replace=False).astype(np.int64))
        return draws
    n_cells = max(0, min(int(n_cells), N_CELLS))
    for _ in range(N_NULL):
        cells = rng.choice(N_CELLS, size=n_cells, replace=False) if n_cells else np.zeros(0, dtype=np.int64)
        draws.append(_pairs_of_cells(cells, cfg))
    return draws


def _coverage(region: np.ndarray, target: np.ndarray) -> float:
    if target.size == 0:
        return float("nan")
    return float(np.isin(target, region).mean())


def _precision_recall(region: np.ndarray, changed: np.ndarray) -> tuple[float, float, float]:
    rset = set(int(v) for v in np.asarray(region).tolist())
    cset = set(int(v) for v in np.asarray(changed).tolist())
    inter = len(rset & cset)
    precision = inter / len(rset) if rset else float("nan")
    recall = inter / len(cset) if cset else float("nan")
    base = len(cset) / float(N_PAIRS)
    lift = precision / base if base > 0 and np.isfinite(precision) else float("nan")
    return precision, recall, lift


def _verdict(observed: float, null: np.ndarray) -> str:
    if not np.isfinite(observed) or null.size == 0:
        return "no post-change alert; not distinguishable from chance"
    p975 = float(np.quantile(null, 0.975))
    if observed > p975:
        return "locality supported"
    return "not distinguishable from chance"


def _fmt(value: float) -> str:
    if value is None or not np.isfinite(value):
        return ""
    return f"{float(value):.6f}"


def _write_csv(path: Path, rows: list[dict], header: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        handle.write(header)
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sweep_args(parser)
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    workers = resolve_workers(args.workers)
    jobs = _jobs(cfg)
    _, remains = run_jobs(run_spec, jobs, workers=workers, chunk=args.chunk, is_done=spec_done, label="locality", allow_modified=args.allow_modified)
    if remains or args.runs_only:
        return MORE_WORK_EXIT_CODE if remains else 0

    if OLD_CSV.exists() and not OLDNULL.exists():
        shutil.copyfile(OLD_CSV, OLDNULL)
        print(f"copied {OLD_CSV.name} -> {OLDNULL.name}", flush=True)

    n_levels = int(cfg.battery.n_levels)
    n_carry = int(cfg.env.n_carry)
    n_actions = int(cfg.env.n_actions)
    change = int(cfg.scenarios.change_episode)
    rows = []
    changed_rows = []
    print("OLD NULL (F1): random PAIRS; a stale STATE is covered if ANY of its 5 actions is in the draw.", flush=True)
    print("NEW NULL: r>=0 random CELLS (all pairs of each cell); none = random pairs. Coverage is of STALE PAIRS.", flush=True)
    print(
        "F1 check: old code in experiments/c_amend.py::_null_coverage draws rng.choice(N_PAIRS) then "
        "covered = unique(drawn // 5). That is exactly random pairs with any-action state coverage. CONFIRMED.",
        flush=True,
    )
    print(
        "scenario radius n_det old_obs old_null old_p975 new_obs new_null new_p975 new_verdict "
        "prec rec lift",
        flush=True,
    )
    for scenario in SCENARIOS:
        stale_p = stale_pairs(scenario, cfg)
        stale_states = np.unique(np.array([decode_pair(int(p), n_actions)[0] for p in stale_p.tolist()], dtype=np.int64))
        changed = changed_pair_ids(scenario, cfg)
        changed_rows.append({
            "scenario": scenario,
            "n_changed_pairs": int(changed.size),
            "n_stale_pairs": int(stale_p.size),
            "n_all_pairs": N_PAIRS,
            "changed_base_rate": f"{changed.size / N_PAIRS:.6f}",
        })
        for radius in RADII:
            observed_new = []
            observed_old = []
            n_pairs_vals = []
            n_cells_vals = []
            prec_vals, rec_vals, lift_vals = [], [], []
            n_det = 0
            rng_old = np.random.default_rng(NULL_SEED)
            rng_new = np.random.default_rng(NULL_SEED)
            old_null_all = []
            new_null_all = []
            for seed in cfg.seeds.tuning:
                new_path = RAW_DIR / "stagee" / "locality" / f"stdyna__loc_r{radius}__{scenario}__seed{int(seed)}.npz"
                old_path = _camend_path(radius, scenario, int(seed))
                path = new_path if new_path.exists() else old_path
                if not path.exists():
                    continue
                data = _load_npz(path)
                starts = np.asarray(data["alert_start_episode"], dtype=np.int64)
                sizes = np.asarray(data["alert_region_size"], dtype=np.int64)
                index = _first_post(starts, change)
                if index is None:
                    continue
                n_det += 1
                n_pairs = int(sizes[index]) if sizes.size > index else 0
                region = _region_pairs_from_data(data, index, radius, cfg)
                if region is None:
                    continue
                cells = _cells_of_states(
                    np.unique(np.array([decode_pair(int(p), n_actions)[0] for p in region.tolist()], dtype=np.int64)),
                    n_levels, n_carry,
                )
                n_pairs_vals.append(n_pairs if n_pairs else int(region.size))
                n_cells_vals.append(int(cells.size))
                observed_new.append(_coverage(region, stale_p))
                states_in_r = np.unique(np.array([decode_pair(int(p), n_actions)[0] for p in region.tolist()], dtype=np.int64))
                observed_old.append(float(np.isin(stale_states, states_in_r).mean()) if stale_states.size else float("nan"))
                old_null_all.append(_old_null_state_coverage(n_pairs_vals[-1], stale_states, rng_old))
                new_draws = _new_null_pairs(n_pairs_vals[-1], radius, int(cells.size), rng_new, cfg)
                new_null_all.append(np.array([_coverage(d, stale_p) for d in new_draws], dtype=np.float64))
                prec, rec, lift = _precision_recall(region, changed)
                prec_vals.append(prec)
                rec_vals.append(rec)
                lift_vals.append(lift)
            if not observed_new:
                old_obs = new_obs = old_mean = new_mean = old_p = new_p = float("nan")
                verdict = "no post-change alert; not distinguishable from chance"
                prec = rec = lift = float("nan")
            else:
                old_obs = float(np.mean(observed_old))
                new_obs = float(np.mean(observed_new))
                old_pool = np.concatenate(old_null_all)
                new_pool = np.concatenate(new_null_all)
                old_mean = float(old_pool.mean())
                new_mean = float(new_pool.mean())
                old_p = float(np.quantile(old_pool, 0.975))
                new_p = float(np.quantile(new_pool, 0.975))
                verdict = _verdict(new_obs, new_pool)
                prec = float(np.nanmean(prec_vals))
                rec = float(np.nanmean(rec_vals))
                lift = float(np.nanmean(lift_vals))
            rows.append({
                "scenario": scenario, "radius": radius, "n_detected": n_det,
                "old_null_definition": "random pairs; state covered if any of 5 actions drawn",
                "new_null_definition": "random cells all-pairs" if radius != "none" else "random pairs",
                "old_observed_stale_state_coverage": _fmt(old_obs),
                "old_null_mean": _fmt(old_mean),
                "old_null_p975": _fmt(old_p),
                "new_observed_stale_pair_coverage": _fmt(new_obs),
                "new_null_mean": _fmt(new_mean),
                "new_null_p975": _fmt(new_p),
                "verdict": verdict,
                "changed_precision": _fmt(prec),
                "changed_recall": _fmt(rec),
                "changed_lift": _fmt(lift),
                "mean_R_pairs": _fmt(float(np.mean(n_pairs_vals)) if n_pairs_vals else float("nan")),
                "mean_R_cells": _fmt(float(np.mean(n_cells_vals)) if n_cells_vals else float("nan")),
            })
            print(
                f"{scenario} r={radius}: det {n_det}/10  "
                f"OLD obs {_fmt(old_obs) or 'n/a'} null {_fmt(old_mean) or 'n/a'} p975 {_fmt(old_p) or 'n/a'}  "
                f"NEW obs {_fmt(new_obs) or 'n/a'} null {_fmt(new_mean) or 'n/a'} p975 {_fmt(new_p) or 'n/a'}  "
                f"{verdict}  prec {_fmt(prec) or 'n/a'} rec {_fmt(rec) or 'n/a'} lift {_fmt(lift) or 'n/a'}",
                flush=True,
            )
    _write_csv(NEW_CSV, rows, HEADER)
    _write_csv(CHANGED_CSV, changed_rows, "# reachable (s,a) with TV(P_S0, P_post) > 1e-9\n")
    print(f"table -> {NEW_CSV}", flush=True)
    print(f"changed pairs -> {CHANGED_CSV}", flush=True)
    print("OLD verdicts 'locality not supported' were from the F1 null and are invalid.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
