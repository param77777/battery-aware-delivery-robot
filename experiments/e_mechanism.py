#!/usr/bin/env python
"""Part 1.3: S2/S3 mechanism diagnostics (tuning seeds 100-109).

    python -u experiments/e_mechanism.py --workers 15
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

from rlbot.agents.jobs import run_spec, spec_done  # noqa: E402
from rlbot.agents.sweep import MORE_WORK_EXIT_CODE, add_sweep_args, resolve_workers, run_jobs  # noqa: E402
from rlbot.config import load_config  # noqa: E402
from rlbot.paths import RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402

OVERRIDES = {
    "n_planning": 20, "epsilon": 0.1, "epsilon_schedule": "fixed", "alpha": 0.1,
    "initial_q": 0.0, "theta": 0.8, "kappa": 0.01, "boost_decay_episodes": 100,
    "local_radius": 0,
}


def _jobs(cfg) -> list[dict]:
    jobs = []
    for scenario in ("S2", "S3"):
        for seed in cfg.seeds.tuning:
            jobs.append({
                "algo": "stdyna", "tag": "mech", "scenario": scenario, "seed": int(seed),
                "episodes": int(cfg.scenarios.total_episodes),
                "eval_every": int(cfg.metrics.eval_every_episodes),
                "change_episode": int(cfg.scenarios.change_episode),
                "overrides": dict(OVERRIDES), "visit_probe": scenario == "S2",
                "subdir": "stagee/mechanism",
            })
    return jobs


def _fmt(value: float) -> str:
    if not np.isfinite(value):
        return "n/a"
    return f"{float(value):.6f}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sweep_args(parser)
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    workers = resolve_workers(args.workers)
    jobs = _jobs(cfg)
    _, remains = run_jobs(run_spec, jobs, workers=workers, chunk=args.chunk, is_done=spec_done, label="mechanism", allow_modified=args.allow_modified)
    if remains or args.runs_only:
        return MORE_WORK_EXIT_CODE if remains else 0

    rows = []
    print("seed scenario max_f_minus_b longest_run_fb>theta  try1_z try1_e ... try5", flush=True)
    theta = float(cfg.st_dyna.theta)
    for spec in jobs:
        path = RAW_DIR / "stagee" / "mechanism" / f"stdyna__mech__{spec['scenario']}__seed{spec['seed']}.npz"
        data = np.load(path)
        max_fb = float(data["max_fb_after_change"])
        longest = int(data["longest_high_run"])
        zs = np.asarray(data["try20_right_z"], dtype=np.float64)
        es = np.asarray(data["try20_right_e"], dtype=np.float64)
        row = {
            "scenario": spec["scenario"], "seed": spec["seed"],
            "max_f_minus_b": f"{max_fb:.6f}",
            "longest_run_fb_gt_theta": longest,
            "theta": theta,
            "n_try20_right": int(zs.size),
        }
        for i in range(5):
            row[f"try{i+1}_z"] = "" if i >= zs.size else f"{float(zs[i]):.6f}"
            row[f"try{i+1}_e"] = "" if i >= es.size else f"{float(es[i]):.6f}"
        rows.append(row)
        tries = " ".join(
            f"z={float(zs[i]):.3f}/e={float(es[i]):.3f}" if i < zs.size else "n/a"
            for i in range(5)
        )
        print(
            f"{spec['seed']} {spec['scenario']} max(f-b)={max_fb:.4f} longest={longest} {tries}",
            flush=True,
        )

    out = TABLES_DIR / "e_s2s3_mechanism.csv"
    with out.open("w", newline="", encoding="utf-8") as handle:
        handle.write("# S2/S3 mechanism; tuning seeds 100-109; theta 0.8; radius 0\n")
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    s2 = [r for r in rows if r["scenario"] == "S2"]
    s3 = [r for r in rows if r["scenario"] == "S3"]
    s2_max = max(float(r["max_f_minus_b"]) for r in s2)
    s3_max = max(float(r["max_f_minus_b"]) for r in s3)
    s2_run = max(int(r["longest_run_fb_gt_theta"]) for r in s2)
    s3_run = max(int(r["longest_run_fb_gt_theta"]) for r in s3)
    print(
        f"S2 verdict: max(f-b) after the change is {s2_max:.4f} (theta {theta}); "
        f"longest consecutive (f-b)>theta run is {s2_run} steps. "
        + (
            "F2 CONFIRMED: the detector cannot raise an alert on S2 because the "
            "capped surprise never holds f-b above theta for 10 consecutive steps."
            if s2_max < theta or s2_run < 10
            else "F2 REFUTED: f-b did cross theta long enough for an alert on S2."
        ),
        flush=True,
    )
    print(
        f"S3 verdict: max(f-b) after the change is {s3_max:.4f} (theta {theta}); "
        f"longest consecutive (f-b)>theta run is {s3_run} steps. "
        + (
            "F2 CONFIRMED for S3: the diffuse energy shift does not produce a sustained alert."
            if s3_max < theta or s3_run < 10
            else "F2 REFUTED for S3: the detector did have a sustained threshold crossing."
        ),
        flush=True,
    )
    print(f"table -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
