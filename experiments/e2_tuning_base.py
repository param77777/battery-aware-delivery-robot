#!/usr/bin/env python
"""Part 3: general tuning on seeds 100-109, S0, episodes 1-5000, eval every 100.

    python -u experiments/e2_tuning_base.py --workers 15
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.e_tables import load_run, mean_rho_window, write_csv  # noqa: E402
from rlbot.agents.jobs import run_spec, spec_done  # noqa: E402
from rlbot.agents.sweep import MORE_WORK_EXIT_CODE, add_sweep_args, resolve_workers, run_jobs  # noqa: E402
from rlbot.config import clear_config_cache, load_config  # noqa: E402
from rlbot.paths import RAW_DIR, TABLES_DIR, ensure_dirs  # noqa: E402

ALPHAS = (0.05, 0.1, 0.2)
EPSILONS = (0.05, 0.1, 0.2)
NS = (2, 4, 8)
YAML_PATH = ROOT / "configs" / "default.yaml"


def _ov(**kwargs):
    base = {"initial_q": 0.0, "epsilon_schedule": "fixed"}
    base.update(kwargs)
    return base


def _job(algo, tag, ov, seed, cfg):
    return {
        "algo": algo, "tag": tag, "scenario": "S0", "seed": int(seed),
        "episodes": 5000, "eval_every": 100, "change_episode": 5000,
        "overrides": ov, "subdir": "stagee/tune",
    }


def _mean_rho(path: Path) -> float:
    data = load_run(path)
    return mean_rho_window(data["eval_episode"], data["eval_rho"], 1, 5000)


def _se_paired(best: list[float], other: list[float]) -> float:
    d = np.asarray(best, dtype=float) - np.asarray(other, dtype=float)
    if d.size < 2:
        return float("nan")
    return float(d.std(ddof=1) / np.sqrt(d.size))


def _select(rows: list[dict], cheaper_keys: list[str]) -> dict:
    done = [r for r in rows if r.get("_rhos")]
    best = max(done, key=lambda r: float(np.mean(r["_rhos"])))
    near = []
    for row in done:
        se = _se_paired(best["_rhos"], row["_rhos"])
        if float(np.mean(row["_rhos"])) + 1e-15 >= float(np.mean(best["_rhos"])) - se:
            near.append(row)

    def cost(row):
        return tuple(float(row[k]) if row[k] != "" else 0.0 for k in cheaper_keys)

    return min(near, key=cost)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_sweep_args(parser)
    args = parser.parse_args(argv)
    ensure_dirs()
    cfg = load_config()
    seeds = [int(s) for s in cfg.seeds.tuning]
    workers = resolve_workers(args.workers)
    print(f"cpu_count {os.cpu_count()}; workers {workers}", flush=True)
    jobs = []
    for alpha in ALPHAS:
        for eps in EPSILONS:
            tag = f"a{alpha}_e{eps}"
            for algo in ("mc", "sarsa", "qlearn"):
                jobs.append(_job(algo, tag, _ov(alpha=alpha, epsilon=eps), 0, cfg))
            jobs.append(_job("dyna", tag, _ov(alpha=alpha, epsilon=eps, n_planning=20), 0, cfg))
    for n in NS:
        for alpha in ALPHAS:
            tag = f"n{n}_a{alpha}_e0.1"
            jobs.append(_job("nstep", tag, _ov(n_step=n, alpha=alpha, epsilon=0.1), 0, cfg))
    # expand seeds
    expanded = []
    for job in jobs:
        for seed in seeds:
            item = dict(job)
            item["seed"] = seed
            expanded.append(item)
    # first pass
    _, remains = run_jobs(run_spec, expanded, workers=workers, chunk=args.chunk, is_done=spec_done, label="tune", allow_modified=args.allow_modified)
    if remains:
        return MORE_WORK_EXIT_CODE

    def path(job):
        return RAW_DIR / "stagee" / "tune" / f"{job['algo']}__{job['tag']}__S0__seed{job['seed']}.npz"

    def summarise(algo, tags_ov):
        rows = []
        for tag, ov in tags_ov:
            rhos = []
            for seed in seeds:
                p = RAW_DIR / "stagee" / "tune" / f"{algo}__{tag}__S0__seed{seed}.npz"
                if p.exists():
                    rhos.append(_mean_rho(p))
            row = {"algo": algo, "tag": tag, **{k: ov.get(k, "") for k in ("alpha", "epsilon", "n_step", "n_planning")},
                   "n_seeds": len(rhos), "mean_rho": "", "se": ""}
            if len(rhos) == 10:
                row["mean_rho"] = f"{float(np.mean(rhos)):.6f}"
                row["se"] = f"{float(np.std(rhos, ddof=1)/np.sqrt(10)):.6f}"
                row["_rhos"] = rhos
            rows.append(row)
        return rows

    mc_ov = [(f"a{a}_e{e}", _ov(alpha=a, epsilon=e)) for a in ALPHAS for e in EPSILONS]
    tables = {}
    for algo in ("mc", "sarsa", "qlearn"):
        tables[algo] = summarise(algo, mc_ov)
    tables["dyna"] = summarise("dyna", [(f"a{a}_e{e}", _ov(alpha=a, epsilon=e, n_planning=20)) for a in ALPHAS for e in EPSILONS])
    tables["nstep"] = summarise("nstep", [(f"n{n}_a{a}_e0.1", _ov(n_step=n, alpha=a, epsilon=0.1)) for n in NS for a in ALPHAS])

    # extra n-step epsilons and dyna n_p after first selection
    extra = []
    n_best = _select(tables["nstep"], ["n_step", "alpha"])
    for eps in (0.05, 0.2):
        tag = f"n{n_best['n_step']}_a{n_best['alpha']}_e{eps}"
        ov = _ov(n_step=int(float(n_best["n_step"])), alpha=float(n_best["alpha"]), epsilon=eps)
        for seed in seeds:
            extra.append(_job("nstep", tag, ov, seed, cfg))
    for np_ in (5, 50):
        tag = f"a0.1_e0.1_np{np_}"
        ov = _ov(alpha=0.1, epsilon=0.1, n_planning=np_)
        for seed in seeds:
            extra.append(_job("dyna", tag, ov, seed, cfg))
    _, remains = run_jobs(run_spec, extra, workers=workers, chunk=args.chunk, is_done=spec_done, label="tune-extra", allow_modified=args.allow_modified)
    if remains or args.runs_only:
        return MORE_WORK_EXIT_CODE if remains else 0

    tables["nstep"].extend(summarise("nstep", [
        (f"n{n_best['n_step']}_a{n_best['alpha']}_e{eps}", _ov(n_step=int(float(n_best["n_step"])), alpha=float(n_best["alpha"]), epsilon=eps))
        for eps in (0.05, 0.2)
    ]))
    tables["dyna"].extend(summarise("dyna", [
        (f"a0.1_e0.1_np{np_}", _ov(alpha=0.1, epsilon=0.1, n_planning=np_)) for np_ in (5, 50)
    ]))

    chosen = {
        "mc": _select(tables["mc"], ["alpha", "epsilon"]),
        "sarsa": _select(tables["sarsa"], ["alpha", "epsilon"]),
        "qlearn": _select(tables["qlearn"], ["alpha", "epsilon"]),
        "nstep": _select(tables["nstep"], ["n_step", "alpha", "epsilon"]),
        "dyna": _select(tables["dyna"], ["n_planning", "alpha", "epsilon"]),
    }
    all_rows = []
    for algo, rows in tables.items():
        for row in rows:
            row = {k: v for k, v in row.items() if k != "_rhos"}
            row["selected"] = row["tag"] == chosen[algo]["tag"]
            all_rows.append(row)
            print(f"{algo:6s} {row['tag']:20s} mean={row['mean_rho'] or 'n/a'} se={row['se'] or 'n/a'} sel={row['selected']}", flush=True)
    write_csv(TABLES_DIR / "e_tuning.csv", all_rows, "# S0 seeds 100-109; mean exact rho episodes 1-5000; eval_every=100; MC uses constant step size alpha\n")
    tuned = {}
    for algo, row in chosen.items():
        tuned[algo] = {"alpha": float(row["alpha"]), "epsilon": float(row["epsilon"])}
        if algo == "nstep":
            tuned[algo]["n_step"] = int(float(row["n_step"]))
        if algo == "dyna":
            tuned[algo]["n_planning"] = int(float(row["n_planning"] or 20))
    text = YAML_PATH.read_text(encoding="utf-8")
    block = "  tuned:\n"
    for algo, kv in tuned.items():
        inner = ", ".join(f"{k}: {kv[k]}" for k in kv)
        block += f"    {algo}: {{{inner}}}\n"
    import re
    if re.search(r"^  tuned:", text, flags=re.M):
        text = re.sub(r"^  tuned:.*?(?=^  [a-z_]+:)", block, text, count=1, flags=re.M | re.S)
    else:
        text = text.replace("  decaying_epsilon:", block + "  decaying_epsilon:", 1)
    YAML_PATH.write_text(text, encoding="utf-8")
    clear_config_cache()
    print("wrote rl.tuned.* to configs/default.yaml", flush=True)
    print(tuned, flush=True)
    print("E4-E6 keep ONE shared Dyna-family base (alpha 0.1, epsilon 0.1, n_p 20).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
